#!/usr/bin/env python3
"""Ground-control station web UI, served by the drone's Orin over the local link.

Open  http://<orin-ip>:8080  from any browser on the team's local network
(no internet needed - everything is inline).  It shows, all live:
  * the 2D map being built (rooms/corridors shaded, arena grid + labels,
    survivor markers with grid box, drone pose, planned path, start/exit)
  * live camera feed with detection boxes
  * mission state, elapsed time, battery, survivors list, progress
and offers only the operator actions the rules allow: START, ABORT (land),
RC RUN (pilot flies, everything but autonomy runs), TAKE RC CONTROL (PX4 Position
mode for the safety pilot), EMERGENCY STOP.
"""
import json
import socket
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from nidar_msgs.msg import DetectionArray, MissionStatus, SurvivorArray
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import Empty
from visualization_msgs.msg import MarkerArray

from .footprint import Footprint
from .grid_utils import ArenaGrid, col_label
from .ros_util import QOS_LATCHED, QOS_RELIABLE, QOS_SENSOR, image_to_numpy, yaw_from_quat

HTML = r"""<!doctype html><html><head><meta charset="utf-8"><title>NIDAR AirMouse GCS</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#10151c;--panel:#18202b;--ink:#e6edf3;--mute:#8b98a8;--ok:#3fb950;--warn:#d29922;--bad:#f85149;--acc:#58a6ff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.4 system-ui,sans-serif}
header{display:flex;gap:16px;align-items:center;padding:10px 16px;background:var(--panel);border-bottom:1px solid #2a3544;flex-wrap:wrap}
h1{font-size:16px;margin:0;flex:1}.pill{padding:3px 10px;border-radius:99px;background:#2a3544;font-weight:600}
main{display:grid;grid-template-columns:minmax(0,2fr) minmax(0,1fr);gap:12px;padding:12px}
@media(max-width:900px){main{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid #2a3544;border-radius:8px;padding:10px}
.card h2{margin:0 0 8px;font-size:12px;color:var(--mute);text-transform:uppercase;letter-spacing:.06em}
img{width:100%;display:block;border-radius:4px;background:#000}
.stats{display:grid;grid-template-columns:repeat(2,1fr);gap:6px 12px}.stats b{display:block;font-size:18px}
.stats span{color:var(--mute);font-size:12px}
table{width:100%;border-collapse:collapse}td,th{padding:4px 6px;text-align:left;border-bottom:1px solid #2a3544}
button{font:inherit;font-weight:700;border:0;border-radius:6px;padding:10px 16px;cursor:pointer;color:#fff}
#start{background:var(--ok)}#abort{background:var(--warn)}#rc{background:#1f6feb}#rcrun{background:#8957e5}#estop{background:var(--bad)}
.col{display:flex;flex-direction:column;gap:12px}.btns{display:flex;gap:8px;flex-wrap:wrap}
.bar{height:8px;background:#2a3544;border-radius:4px;overflow:hidden}.bar>i{display:block;height:100%;background:var(--acc)}
</style></head><body>
<header><h1>NIDAR AirMouse &middot; Ground Control</h1>
<span class="pill" id="state">-</span><span class="pill" id="clock">00:00</span><span class="pill" id="batt">batt -</span></header>
<main>
<div class="col"><div class="card"><h2>2D map &middot; live</h2><img id="map" alt="map" style="width:100%;max-width:1200px;height:auto;image-rendering:pixelated"></div></div>
<div class="col">
<div class="card"><h2>Live camera</h2><img id="video" alt="camera" style="width:100%"></div>
<div class="card"><h2>Mission</h2>
<div class="stats">
<div><b id="surv">0 / 6</b><span>survivors tagged</span></div><div><b id="cell">-</b><span>drone grid box</span></div>
<div><b id="area">0</b><span>explored m&sup2;</span></div><div><b id="fr">0</b><span>frontiers left</span></div></div>
<p id="detail" style="color:var(--mute);margin:8px 0 4px"></p>
<div class="bar"><i id="tbar" style="width:0"></i></div><small style="color:var(--mute)">flight time vs 30 min limit</small></div>
<div class="card"><h2>Survivors</h2><table><thead><tr><th>#</th><th>Grid box</th><th>x,y (m)</th><th>conf</th></tr></thead><tbody id="sv"></tbody></table></div>
<div class="card"><h2>Operator</h2><div class="btns">
<button id="start">START MISSION</button><button id="rcrun">RC RUN</button><button id="abort">ABORT / LAND</button><button id="rc">TAKE RC CONTROL</button><button id="estop">E-STOP</button></div>
<small style="color:var(--mute);display:block;margin-top:6px"><b>START MISSION</b>: fully autonomous flight through the maze.<br>
<b>RC RUN</b>: you fly with the RC (Position mode); 2D mapping, position estimation to PX4, camera and survivor detection/tagging all run - no autonomous navigation.<br>
<b>TAKE RC CONTROL</b>: during an autonomous mission, switches the Pixhawk to Position mode so the RC flies the drone. Autonomy stops.</small></div>
</div></main>
<script>
const $=id=>document.getElementById(id);
function post(p){return fetch(p,{method:'POST'}).catch(()=>{})}
$('start').onclick=()=>{if(confirm('Start autonomous mission?'))post('/api/start')};
$('abort').onclick=()=>{if(confirm('Abort and land now?'))post('/api/abort')};
$('rcrun').onclick=()=>{if(confirm('RC RUN: you fly with the RC in POSITION mode.\n\nMapping, estimation, camera and survivor tagging run; the drone is NOT flown autonomously. The current position becomes the grid origin / entry point.'))post('/api/rc_run')};
$('rc').onclick=()=>{if(confirm('Hand control to the RC pilot?\n\nPixhawk switches to POSITION mode. Make sure the RC transmitter is ON and the pilot is ready. Autonomy stops.'))post('/api/rc')};
$('estop').onclick=()=>{if(confirm('EMERGENCY STOP: cut motors now?'))post('/api/estop')};
function fmt(s){s=Math.floor(s);return String(Math.floor(s/60)).padStart(2,'0')+':'+String(s%60).padStart(2,'0')}
async function poll(){try{const r=await (await fetch('/api/state')).json();
$('state').textContent=r.state;$('clock').textContent=fmt(r.elapsed_s);
$('batt').textContent='batt '+(r.battery_pct>=0?r.battery_pct.toFixed(0)+'%':'-');
$('surv').textContent=r.survivors.length+' / '+r.expected;$('cell').textContent=r.drone_cell;
$('area').textContent=r.explored_area_m2.toFixed(1);$('fr').textContent=r.frontiers;
$('detail').textContent=r.detail+(r.slam_ok?'':'  [SLAM POSE LOST]')+(r.bubble?'  |  bubble: '+r.bubble.state+(r.bubble.gap_m!==null?' (gap '+r.bubble.gap_m.toFixed(2)+' m)':''):'');
$('tbar').style.width=Math.min(100,100*r.elapsed_s/r.time_limit_s)+'%';
$('sv').innerHTML=r.survivors.map(s=>`<tr><td>${s.id}</td><td><b>${s.cell}</b></td><td>${s.x.toFixed(1)}, ${s.y.toFixed(1)}</td><td>${s.conf.toFixed(2)}</td></tr>`).join('');
}catch(e){$('state').textContent='NO LINK'}}
// live camera: fetch the newest JPEG, show it, ask for the next one. Works in every browser /
// webview (some show only the FIRST frame of an MJPEG stream) and recovers by itself after a
// GCS restart or Wi-Fi drop. /video.mjpg still exists for VLC etc.
let vidBusy=0;
function nextFrame(){if(vidBusy&&Date.now()-vidBusy<3000)return;vidBusy=Date.now();
const i=new Image();i.onload=()=>{$('video').src=i.src;vidBusy=0;setTimeout(nextFrame,100)};
i.onerror=()=>{vidBusy=0;setTimeout(nextFrame,1000)};i.src='/frame.jpg?'+Date.now()}
setInterval(nextFrame,1000);nextFrame();
function refreshMap(){const i=new Image();i.onload=()=>{$('map').src=i.src};i.src='/map.png?'+Date.now()}
setInterval(poll,500);setInterval(refreshMap,700);poll();refreshMap();
</script></body></html>"""


class GcsServer(Node):
    def __init__(self):
        super().__init__("nidar_gcs")
        d = self.declare_parameter
        d("port", 8080)
        d("map_frame", "map")
        d("base_frame", "base_link")
        d("image_topic", "/camera/color/image_raw")
        d("video_width", 424)
        d("video_fps", 8.0)
        d("jpeg_quality", 50)
        d("bubble_radius", 0.44)   # drone bubble (prop circle)
        d("bubble_margin", 0.25)   # keep-out margin
        d("self_filter", 0.25)
        d("scan_topic", "/scan_level")
        d("raw_scan_topic", "/scan")    # live lidar overlay on the map (incl. points the self-filter drops)
        d("px_per_m", 40)
        d("expected_survivors", 6)
        d("cell_size", 1.0)
        d("start_col", 0)
        d("start_row", 0)
        d("start_off_x", 0.5)
        d("start_off_y", 0.5)
        d("grid_yaw_deg", 0.0)
        d("flip_rows", False)
        g = lambda n: self.get_parameter(n).value
        self.map_frame, self.base_frame = g("map_frame"), g("base_frame")
        self.vw, self.vfps, self.q = int(g("video_width")), g("video_fps"), int(g("jpeg_quality"))
        self.ppm = int(g("px_per_m"))
        self.expected = int(g("expected_survivors"))
        self.grid = ArenaGrid(cell_size=g("cell_size"), start_col=int(g("start_col")),
                              start_row=int(g("start_row")), start_off_x=g("start_off_x"),
                              start_off_y=g("start_off_y"), grid_yaw=math.radians(g("grid_yaw_deg")),
                              flip_rows=g("flip_rows"))
        self.lock = threading.Lock()
        self.map = None
        self.status = None
        self.survivors = []
        self.contacts = []                       # lidar contacts [(x, y, state, label)] from explore_node
        self.path = []
        self.goal = None
        self.start = None
        self.frame = None            # latest BGR frame (already shrunk to video_width)
        self.frame_scale = 1.0
        self.img_msg = None          # newest camera message (converted in encoder_loop)
        self.jpg, self.jpg_id = None, 0
        self.jpg_cond = threading.Condition()
        self.dets = (0.0, [])

        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self, spin_thread=False)
        self.create_subscription(OccupancyGrid, "/map", self.on_map, QOS_RELIABLE)
        self.create_subscription(MissionStatus, "/nidar/mission_status", self.on_status, QOS_RELIABLE)
        self.create_subscription(SurvivorArray, "/nidar/survivors", self.on_surv, QOS_LATCHED)
        self.create_subscription(MarkerArray, "/nidar/lidar_contacts", self.on_contacts, QOS_RELIABLE)
        self.create_subscription(Path, "/nidar/nav/path", self.on_path, QOS_RELIABLE)
        self.create_subscription(PoseStamped, "/nidar/nav/goal", self.on_goal, QOS_RELIABLE)
        self.create_subscription(PoseStamped, "/nidar/start_pose", self.on_start, QOS_LATCHED)
        # camera frames cost CPU in Python: subscribe only while a browser shows the video
        self.image_topic, self.img_sub, self.viewers = g("image_topic"), None, 0
        self.snap_t = 0.0             # last /frame.jpg request (the page polls snapshots)
        self.create_timer(1.0, self.update_image_sub)
        self.map_png, self.map_png_t = None, 0.0   # rendered map cache (render <= 2 Hz)
        # safety bubble: nearest lidar obstacle (distance from centre, bearing in body frame)
        self.b_in, self.b_out = g("bubble_radius"), g("bubble_radius") + g("bubble_margin")
        self.fp = Footprint()          # X500 V2 + 10" props, drawn to scale
        self.self_filter, self.nearest, self.nearest_t = g("self_filter"), None, 0.0
        self.create_subscription(LaserScan, g("scan_topic"), self.on_scan, QOS_SENSOR)
        self.raw_scan, self.laser_yaw = None, None
        self.create_subscription(LaserScan, g("raw_scan_topic"), self.on_raw_scan, QOS_SENSOR)
        self.create_subscription(DetectionArray, "/nidar/detections", self.on_dets, QOS_RELIABLE)
        self.start_pub = self.create_publisher(Empty, "/nidar/cmd/start", QOS_RELIABLE)
        self.abort_pub = self.create_publisher(Empty, "/nidar/cmd/abort", QOS_RELIABLE)
        self.estop_pub = self.create_publisher(Empty, "/nidar/cmd/estop", QOS_RELIABLE)
        self.rc_pub = self.create_publisher(Empty, "/nidar/cmd/rc", QOS_RELIABLE)
        self.rc_run_pub = self.create_publisher(Empty, "/nidar/cmd/rc_run", QOS_RELIABLE)

        self.httpd = ThreadingHTTPServer(("0.0.0.0", int(g("port"))), self.make_handler())
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        threading.Thread(target=self.encoder_loop, daemon=True).start()
        self.get_logger().info(f"GCS web UI on http://0.0.0.0:{int(g('port'))}")

    # ---------------------------------------------------------- subscriptions
    def on_map(self, m):
        with self.lock:
            self.map = m

    def on_status(self, m):
        with self.lock:
            self.status = m

    def on_surv(self, m):
        with self.lock:
            self.survivors = list(m.survivors)

    def on_contacts(self, m):
        with self.lock:
            self.contacts = [(k.pose.position.x, k.pose.position.y, k.ns, k.text) for k in m.markers]

    def on_path(self, m):
        with self.lock:
            self.path = [(p.pose.position.x, p.pose.position.y) for p in m.poses]

    def on_goal(self, m):
        with self.lock:
            self.goal = (m.pose.position.x, m.pose.position.y)

    def on_start(self, m):
        with self.lock:
            self.start = (m.pose.position.x, m.pose.position.y, yaw_from_quat(m.pose.orientation))
            self.grid.set_origin(*self.start)

    def on_dets(self, m):
        with self.lock:
            self.dets = (time.time(), list(m.detections))

    def on_scan(self, m):
        r = np.asarray(m.ranges, dtype=np.float32)
        ok = np.isfinite(r) & (r > max(self.self_filter, m.range_min)) & (r < m.range_max)
        if not ok.any():
            self.nearest, self.nearest_t = None, time.time()
            return
        i = int(np.argmin(np.where(ok, r, np.inf)))
        self.nearest = (float(r[i]), m.angle_min + i * m.angle_increment)
        self.nearest_t = time.time()

    def on_raw_scan(self, m):
        r = np.asarray(m.ranges, dtype=np.float32)
        a = m.angle_min + np.arange(r.size, dtype=np.float32) * m.angle_increment
        with self.lock:
            self.raw_scan = (r, a, max(m.range_min, 0.05), m.range_max, m.header.frame_id, time.time())

    def lidar_yaw(self, frame_id):
        """Mounting yaw of the lidar relative to the drone's nose (from TF base_link->laser), cached."""
        if self.laser_yaw is None:
            try:
                tf = self.tf_buffer.lookup_transform(self.base_frame, frame_id, Time())
                self.laser_yaw = yaw_from_quat(tf.transform.rotation)
            except Exception:
                return 0.0
        return self.laser_yaw

    def draw_scan(self, crop, px, ppm, pose):
        """Live lidar layer: scan fan (gaps = blind directions), red = used points, orange = self-filtered,
        magenta arrow = lidar 0 deg direction."""
        with self.lock:
            sc = self.raw_scan
        if sc is None or pose is None or time.time() - sc[5] > 1.0:
            return
        r, a, rmin, rmax, frame, _ = sc
        ly = self.lidar_yaw(frame)
        valid = np.isfinite(r) & (r > rmin) & (r < rmax)
        rv = np.where(valid, r, 0.0)
        bx, by = rv * np.cos(a + ly), rv * np.sin(a + ly)
        dropped = valid & self.fp.contains(np.where(valid, bx, 99.0), np.where(valid, by, 99.0))
        X, Y, yaw = pose
        c, sn = math.cos(yaw), math.sin(yaw)
        mx, my = X + c * bx - sn * by, Y + sn * bx + c * by
        # fan: every 3rd beam, blind beams collapse to the drone -> visible gaps
        k = np.arange(0, r.size, 3)
        rr = np.where(valid[k], r[k], 0.0)
        fx = X + c * rr * np.cos(a[k] + ly) - sn * rr * np.sin(a[k] + ly)
        fy = Y + sn * rr * np.cos(a[k] + ly) + c * rr * np.sin(a[k] + ly)
        poly = np.array([px(x, y) for x, y in zip(fx, fy)], np.int32)
        if len(poly) > 2:
            ov = crop.copy()
            cv2.fillPoly(ov, [poly], (90, 90, 255))
            cv2.addWeighted(ov, 0.16, crop, 0.84, 0, crop)
        for i in np.nonzero(valid & ~dropped)[0][::2]:
            cv2.circle(crop, px(mx[i], my[i]), 1, (0, 0, 220), -1)
        for i in np.nonzero(dropped)[0]:
            cv2.circle(crop, px(mx[i], my[i]), 1, (0, 140, 255), -1)
        # lidar 0-deg mark
        d0 = (X, Y)
        d1 = (X + 0.7 * math.cos(yaw + ly), Y + 0.7 * math.sin(yaw + ly))
        cv2.arrowedLine(crop, px(*d0), px(*d1), (200, 0, 200), 2, cv2.LINE_AA, tipLength=0.25)
        cv2.putText(crop, "lidar 0", px(*d1), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 0, 200), 1, cv2.LINE_AA)
        seen = 100.0 * valid.mean()
        cv2.putText(crop, f"lidar: {seen:.0f}% of beams return  |  red = used, orange = own frame (filtered)",
                    (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 60), 1, cv2.LINE_AA)

    def bubble_state(self):
        """(clearance from drone centre [m] or None, 'clear'|'keep-out'|'STRIKE'|'no lidar')."""
        if self.nearest is None or time.time() - self.nearest_t > 1.0:
            return None, "no lidar"
        d = self.nearest[0]
        return d, ("STRIKE" if d < self.b_in else "keep-out" if d < self.b_out else "clear")

    def watching(self) -> bool:
        """Someone shows the video: an open MJPEG stream or a snapshot asked for in the last 3 s."""
        return self.viewers > 0 or time.time() - self.snap_t < 3.0

    def update_image_sub(self):
        if self.watching() and self.img_sub is None:
            self.img_sub = self.create_subscription(Image, self.image_topic, self.on_image, QOS_SENSOR)
        elif not self.watching() and self.img_sub is not None:
            self.destroy_subscription(self.img_sub)
            self.img_sub = None
            with self.lock:
                self.img_msg, self.frame = None, None

    def map_png_cached(self) -> bytes:
        now = time.time()
        with self.lock:
            if self.map_png is not None and now - self.map_png_t < 0.5:
                return self.map_png
        png = self.render_map()
        with self.lock:
            self.map_png, self.map_png_t = png, now
        return png

    def on_image(self, m):
        # keep only the newest message; conversion + JPEG happen in the encoder thread
        with self.lock:
            self.img_msg = m

    def encoder_loop(self):
        """Encode the newest camera frame ONCE at video_fps and share the JPEG with every viewer."""
        period = 1.0 / max(1.0, self.vfps)
        last_msg = None
        while rclpy.ok():
            t0 = time.time()
            if not self.watching():
                time.sleep(0.5)
                continue
            with self.lock:
                m = self.img_msg
            if m is not None and m is not last_msg:
                last_msg = m
                try:
                    a = image_to_numpy(m)
                    if m.encoding == "rgb8":
                        a = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
                    elif m.encoding == "mono8":
                        a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
                    if a.shape[1] > self.vw:     # shrink first: cheaper drawing + encoding
                        a = cv2.resize(a, (self.vw, int(a.shape[0] * self.vw / a.shape[1])),
                                       interpolation=cv2.INTER_AREA)
                    with self.lock:
                        self.frame, self.frame_scale = a, a.shape[1] / float(m.width)
                except ValueError:
                    pass
                jpg = self.video_frame()
                with self.jpg_cond:
                    self.jpg, self.jpg_id = jpg, self.jpg_id + 1
                    self.jpg_cond.notify_all()
            elif self.jpg is None:
                jpg = self.video_frame()          # "no camera frame" placeholder
                with self.jpg_cond:
                    self.jpg, self.jpg_id = jpg, self.jpg_id + 1
                    self.jpg_cond.notify_all()
            time.sleep(max(0.0, period - (time.time() - t0)))

    # --------------------------------------------------------------- pose
    def pose(self):
        try:
            tf = self.tf_buffer.lookup_transform(self.map_frame, self.base_frame, Time())
        except Exception:
            return None
        t = tf.transform.translation
        return t.x, t.y, yaw_from_quat(tf.transform.rotation)

    # ------------------------------------------------------------ rendering
    def render_map(self) -> bytes:
        with self.lock:
            m, surv, path, goal, start = self.map, list(self.survivors), list(self.path), self.goal, self.start
            conts = list(self.contacts)
        pose = self.pose()
        if m is None:
            img = np.full((240, 480, 3), 40, np.uint8)
            cv2.putText(img, "waiting for SLAM map...", (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
            return cv2.imencode(".png", img)[1].tobytes()

        res = m.info.resolution
        arr = np.asarray(m.data, dtype=np.int8).reshape(m.info.height, m.info.width)
        occ, free = arr >= 65, (arr >= 0) & (arr < 65)

        # corridor vs room shading from clearance (rooms have >=0.8 m clearance to a wall)
        shade = np.zeros(arr.shape, np.uint8)
        if occ.any() and free.any():
            dist = cv2.distanceTransform((~occ).astype(np.uint8), cv2.DIST_L2, 5) * res
            core = ((dist >= 0.8) & free).astype(np.uint8)
            k = int(0.8 / res) * 2 + 1
            room = (cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0) & free
            shade[free] = 1
            shade[room] = 2
        img = np.full(arr.shape + (3,), 205, np.uint8)           # unknown
        img[free] = (250, 250, 250)
        img[shade == 1] = (235, 245, 250)                        # corridor (BGR: warm white)
        img[shade == 2] = (250, 235, 215)                        # room (light blue)
        img[occ] = (225, 225, 225)                              # wall cells: light; drawn as dots below
        # 1.5 m unknown border around the SLAM grid, so a drone at the edge of the map is fully visible
        B = int(1.5 / res)
        img = cv2.copyMakeBorder(img, B, B, B, B, cv2.BORDER_CONSTANT, value=(205, 205, 205))
        arr = np.pad(arr, B, constant_values=-1)
        org_x, org_y = m.info.origin.position.x - B * res, m.info.origin.position.y - B * res

        # crop to known area + margin, to ~full image of map
        ys, xs = np.nonzero(arr >= 0)
        pad = int(1.0 / res)
        if xs.size:
            x0, x1 = max(0, xs.min() - pad), min(arr.shape[1], xs.max() + pad)
            y0, y1 = max(0, ys.min() - pad), min(arr.shape[0], ys.max() + pad)
        else:
            x0, y0, x1, y1 = 0, 0, arr.shape[1], arr.shape[0]
        # also keep drone (+ its keep-out bubble) and start visible
        pad = max(pad, int((self.b_out + 0.5) / res))
        for p in ([pose] if pose else []) + ([start] if start else []):
            cx = int((p[0] - org_x) / res)
            cy = int((p[1] - org_y) / res)
            x0, x1 = min(x0, max(0, cx - pad)), max(x1, min(arr.shape[1], cx + pad))
            y0, y1 = min(y0, max(0, cy - pad)), max(y1, min(arr.shape[0], cy + pad))
        crop = img[y0:y1, x0:x1]
        # fit the known map into a fixed 1200 x 800 canvas (the panel's shape): whole map visible,
        # sharp, never stretched by the browser; the drone is always inside (see crop above)
        CW, CH = 1200, 800
        wm, hm = max(x1 - x0, 1) * res, max(y1 - y0, 1) * res
        ppm = float(max(10.0, min(160.0, (CW - 20) / wm, (CH - 20) / hm)))
        s = ppm * res                                            # px per map cell
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        crop = np.ascontiguousarray(crop[::-1])                  # +y up
        h, w = crop.shape[:2]
        canvas = np.full((CH, CW, 3), 205, np.uint8)
        offx, offy = max(0, (CW - w) // 2), max(0, (CH - h) // 2)
        canvas[offy:offy + min(h, CH), offx:offx + min(w, CW)] = crop[:CH, :CW]
        crop = canvas
        Hc = h
        ox, oy = org_x + x0 * res, org_y + y0 * res

        def px(x, y):
            return offx + int((x - ox) * ppm), offy + int(Hc - (y - oy) * ppm)

        # walls / obstacles as small dots at the cell centres (crisp thin lines instead of big squares)
        oy_i, ox_i = np.nonzero(arr[y0:y1, x0:x1] >= 65)
        if ox_i.size:
            cx = (offx + (ox_i + 0.5) * s).astype(np.int32)
            cy = (offy + Hc - (oy_i + 0.5) * s).astype(np.int32)
            rdot = 1 if s < 5 else 2
            okp = (cx >= 0) & (cx < crop.shape[1]) & (cy >= 0) & (cy < crop.shape[0])
            for xx, yy in zip(cx[okp], cy[okp]):
                cv2.circle(crop, (int(xx), int(yy)), rdot, (25, 25, 25), -1)

        # arena grid + labels
        if start is not None:
            cs = self.grid.cell_size
            n = 24
            for i in range(-n, n + 1):
                for a, b in ((self.grid.grid_xy_to_map(i * cs, -n * cs), self.grid.grid_xy_to_map(i * cs, n * cs)),
                             (self.grid.grid_xy_to_map(-n * cs, i * cs), self.grid.grid_xy_to_map(n * cs, i * cs))):
                    cv2.line(crop, px(*a), px(*b), (190, 170, 150), 1, cv2.LINE_AA)
            for col in range(0, 20):
                for row in range(0, 20):
                    cx, cy = px(*self.grid.cell_center_map(col, row))
                    if 10 < cx < crop.shape[1] - 10 and 10 < cy < crop.shape[0] - 10:
                        cv2.putText(crop, f"{col_label(col)}{row + 1}", (cx - 12, cy + 4),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 130, 110), 1, cv2.LINE_AA)

        if len(path) > 1:
            cv2.polylines(crop, [np.array([px(*p) for p in path], np.int32)], False, (200, 60, 200), 2, cv2.LINE_AA)
        if goal is not None:
            gx, gy = px(*goal)
            cv2.drawMarker(crop, (gx, gy), (0, 140, 255), cv2.MARKER_TILTED_CROSS, 14, 2)
        if start is not None:
            sx, sy = px(start[0], start[1])
            cv2.rectangle(crop, (sx - 8, sy - 8), (sx + 8, sy + 8), (60, 160, 60), 2)
            cv2.putText(crop, "ENTRY/EXIT", (sx + 10, sy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 120, 40), 1, cv2.LINE_AA)
        # lidar contacts (person-sized objects the lidar found; the camera checks each one)
        ccol = {"look": (0, 140, 255), "checked": (150, 150, 150), "unreachable": (0, 200, 255),
                "survivor": (40, 170, 40)}
        for cx_, cy_, st, lab in conts:
            if st == "survivor":
                continue                                         # drawn as the survivor below
            q = px(cx_, cy_)
            col = ccol.get(st, (150, 150, 150))
            cv2.drawMarker(crop, q, col, cv2.MARKER_DIAMOND, 16, 2, cv2.LINE_AA)
            cv2.putText(crop, lab + ("?" if st == "look" else ""), (q[0] + 9, q[1] - 7), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, col, 1, cv2.LINE_AA)
        for sv in surv:
            sx, sy = px(sv.position.x, sv.position.y)
            cv2.circle(crop, (sx, sy), 11, (0, 0, 230), -1, cv2.LINE_AA)
            cv2.circle(crop, (sx, sy), 14, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(crop, f"#{sv.id} {sv.grid_cell}", (sx + 16, sy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 200), 2, cv2.LINE_AA)
        self.draw_scan(crop, px, ppm, pose)
        if pose is not None:
            dx, dy = px(pose[0], pose[1])
            yaw = pose[2]
            tip = (dx + int(16 * math.cos(yaw)), dy - int(16 * math.sin(yaw)))
            l = (dx + int(10 * math.cos(yaw + 2.5)), dy - int(10 * math.sin(yaw + 2.5)))
            r = (dx + int(10 * math.cos(yaw - 2.5)), dy - int(10 * math.sin(yaw - 2.5)))
            cv2.fillPoly(crop, [np.array([tip, l, r], np.int32)], (230, 120, 20))
            # safety bubble (to scale): inner = drone/prop circle, outer = keep-out zone
            d, state = self.bubble_state()
            col = {"clear": (60, 170, 60), "keep-out": (0, 140, 255), "STRIKE": (0, 0, 230)}.get(state, (150, 150, 150))
            r_in, r_out = max(3, int(self.b_in * ppm)), max(4, int(self.b_out * ppm))
            ov = crop.copy()
            cv2.circle(ov, (dx, dy), r_out, col, -1, cv2.LINE_AA)
            cv2.addWeighted(ov, 0.18, crop, 0.82, 0, crop)
            cv2.circle(crop, (dx, dy), r_out, col, 1, cv2.LINE_AA)
            cv2.circle(crop, (dx, dy), r_in, col, 2, cv2.LINE_AA)
            # the drone itself, to scale: centre plate, arms, motors, 10" prop discs
            c, sn = math.cos(yaw), math.sin(yaw)
            def bp(bx, by):              # body frame (x fwd, y left) -> image px
                return (dx + int((c * bx - sn * by) * ppm), dy - int((sn * bx + c * by) * ppm))
            h = self.fp.plate_half
            cv2.fillPoly(crop, [np.array([bp(h, h), bp(-h, h), bp(-h, -h), bp(h, -h)], np.int32)], (90, 90, 90))
            for k, (mx, my) in enumerate(self.fp.motors):
                cv2.line(crop, (dx, dy), bp(mx, my), (70, 70, 70), 2, cv2.LINE_AA)
                pr = max(2, int(self.fp.prop_r * ppm))
                front = mx > 0
                cv2.circle(crop, bp(mx, my), pr, (40, 40, 200) if front else (60, 60, 60), 1, cv2.LINE_AA)
                cv2.circle(crop, bp(mx, my), 2, (40, 40, 40), -1, cv2.LINE_AA)
            if d is not None and self.nearest is not None:
                a = yaw + self.nearest[1]
                ex, ey = dx + int(d * ppm * math.cos(a)), dy - int(d * ppm * math.sin(a))
                cv2.line(crop, (dx, dy), (ex, ey), col, 1, cv2.LINE_AA)
                cv2.circle(crop, (ex, ey), 3, col, -1, cv2.LINE_AA)
                gap = d - self.b_in
                txt = f"{state}  gap {gap:+.2f} m" if state != "clear" else f"clear  gap {gap:.2f} m"
                cv2.putText(crop, txt, (dx + r_out + 4, dy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        bx0, by0 = 12, crop.shape[0] - 14                        # 1 m scale bar
        cv2.line(crop, (bx0, by0), (bx0 + int(ppm), by0), (40, 40, 40), 3)
        cv2.putText(crop, "1 m", (bx0, by0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1, cv2.LINE_AA)
        if pose is None:
            cv2.putText(crop, "no drone pose (map->base_link TF missing)", (bx0, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 200), 2, cv2.LINE_AA)
        return cv2.imencode(".png", crop)[1].tobytes()

    def state_json(self) -> bytes:
        with self.lock:
            st, surv = self.status, list(self.survivors)
        d = {"state": "NO DATA", "detail": "", "elapsed_s": 0.0, "time_limit_s": 1800.0, "battery_pct": -1,
             "explored_area_m2": 0.0, "frontiers": 0, "slam_ok": False, "drone_cell": "-",
             "expected": self.expected, "survivors": []}
        if st is None:            # no mission manager (e.g. flight tests): judge SLAM ourselves
            d.update(state="NO MISSION", detail="mapping only", slam_ok=self.pose() is not None and self.map is not None)
        if st is not None:
            d.update(state=st.state, detail=st.detail, elapsed_s=st.elapsed_s, time_limit_s=st.time_limit_s,
                     battery_pct=st.battery_pct, explored_area_m2=st.explored_area_m2,
                     frontiers=st.frontiers_remaining, slam_ok=st.slam_ok, drone_cell=st.drone_cell)
        d["survivors"] = [{"id": s.id, "cell": s.grid_cell, "x": s.position.x, "y": s.position.y,
                           "conf": s.confidence} for s in surv]
        clear, bstate = self.bubble_state()
        d["bubble"] = {"state": bstate, "nearest_m": None if clear is None else round(clear, 2),
                       "gap_m": None if clear is None else round(clear - self.b_in, 2),
                       "drone_radius_m": self.b_in, "keepout_radius_m": round(self.b_out, 2)}
        return json.dumps(d).encode()

    def video_frame(self):
        with self.lock:
            f = None if self.frame is None else self.frame.copy()
            k = getattr(self, "frame_scale", 1.0)
            t, dets = self.dets
        if f is None:
            f = np.full((270, 480, 3), 40, np.uint8)
            cv2.putText(f, "no camera frame", (130, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
        elif time.time() - t < 0.6:
            for dt in dets:     # detection boxes are in full camera pixels; frame is shrunk by k
                p1, p2 = (int(dt.x_min * k), int(dt.y_min * k)), (int(dt.x_max * k), int(dt.y_max * k))
                cv2.rectangle(f, p1, p2, (0, 255, 0), 2)
                cv2.putText(f, f"{dt.label} {dt.score:.2f}", (p1[0], max(12, p1[1] - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        if f.shape[1] > self.vw:
            f = cv2.resize(f, (self.vw, int(f.shape[0] * self.vw / f.shape[1])))
        return cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, self.q])[1].tobytes()

    # ----------------------------------------------------------------- http
    def make_handler(self):
        node = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body, ctype):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                try:
                    path = self.path.split("?")[0]
                    if path == "/":
                        self._send(200, HTML.encode(), "text/html; charset=utf-8")
                    elif path == "/api/state":
                        self._send(200, node.state_json(), "application/json")
                    elif path == "/map.png":
                        self._send(200, node.map_png_cached(), "image/png")
                    elif path == "/frame.jpg":
                        node.snap_t = time.time()
                        with node.jpg_cond:
                            jpg = node.jpg
                        self._send(200, jpg if jpg is not None else node.video_frame(), "image/jpeg")
                    elif path == "/video.mjpg":
                        # small send buffer: on a slow link frames are DROPPED instead of queued,
                        # so the picture stays live (no growing delay)
                        try:
                            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 64 * 1024)
                            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        except OSError:
                            pass
                        self.send_response(200)
                        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        sent = -1
                        with node.lock:
                            node.viewers += 1
                        try:
                            while rclpy.ok():
                                with node.jpg_cond:
                                    node.jpg_cond.wait_for(lambda: node.jpg_id != sent, timeout=2.0)
                                    jpg, sent = node.jpg, node.jpg_id
                                if jpg is None:
                                    continue
                                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                                 + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                                self.wfile.flush()
                        finally:
                            with node.lock:
                                node.viewers -= 1
                    else:
                        self._send(404, b"not found", "text/plain")
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_POST(self):
                try:
                    pub = {"/api/start": node.start_pub, "/api/abort": node.abort_pub,
                           "/api/estop": node.estop_pub, "/api/rc": node.rc_pub,
                           "/api/rc_run": node.rc_run_pub}.get(self.path)
                    if pub is None:
                        self._send(404, b"not found", "text/plain")
                        return
                    pub.publish(Empty())
                    node.get_logger().warn(f"operator command: {self.path}")
                    self._send(200, b"ok", "text/plain")
                except (BrokenPipeError, ConnectionResetError):
                    pass

        return H


def main(args=None):
    rclpy.init(args=args)
    node = GcsServer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception:            # ExternalShutdownException on SIGTERM; anything else is real
        if rclpy.ok():
            raise
    finally:
        node.httpd.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
