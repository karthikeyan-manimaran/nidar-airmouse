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
from sensor_msgs.msg import Image
from std_msgs.msg import Empty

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
<div class="col"><div class="card"><h2>2D map &middot; live</h2><img id="map" alt="map"></div></div>
<div class="col">
<div class="card"><h2>Live camera</h2><img src="/video.mjpg" alt="camera"></div>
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
$('detail').textContent=r.detail+(r.slam_ok?'':'  [SLAM POSE LOST]');
$('tbar').style.width=Math.min(100,100*r.elapsed_s/r.time_limit_s)+'%';
$('sv').innerHTML=r.survivors.map(s=>`<tr><td>${s.id}</td><td><b>${s.cell}</b></td><td>${s.x.toFixed(1)}, ${s.y.toFixed(1)}</td><td>${s.conf.toFixed(2)}</td></tr>`).join('');
}catch(e){$('state').textContent='NO LINK'}}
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
        d("video_width", 480)
        d("video_fps", 10.0)
        d("jpeg_quality", 65)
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
        self.path = []
        self.goal = None
        self.start = None
        self.frame = None            # latest BGR frame
        self.dets = (0.0, [])

        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self, spin_thread=False)
        self.create_subscription(OccupancyGrid, "/map", self.on_map, QOS_RELIABLE)
        self.create_subscription(MissionStatus, "/nidar/mission_status", self.on_status, QOS_RELIABLE)
        self.create_subscription(SurvivorArray, "/nidar/survivors", self.on_surv, QOS_LATCHED)
        self.create_subscription(Path, "/nidar/nav/path", self.on_path, QOS_RELIABLE)
        self.create_subscription(PoseStamped, "/nidar/nav/goal", self.on_goal, QOS_RELIABLE)
        self.create_subscription(PoseStamped, "/nidar/start_pose", self.on_start, QOS_LATCHED)
        self.create_subscription(Image, g("image_topic"), self.on_image, QOS_SENSOR)
        self.create_subscription(DetectionArray, "/nidar/detections", self.on_dets, QOS_RELIABLE)
        self.start_pub = self.create_publisher(Empty, "/nidar/cmd/start", QOS_RELIABLE)
        self.abort_pub = self.create_publisher(Empty, "/nidar/cmd/abort", QOS_RELIABLE)
        self.estop_pub = self.create_publisher(Empty, "/nidar/cmd/estop", QOS_RELIABLE)
        self.rc_pub = self.create_publisher(Empty, "/nidar/cmd/rc", QOS_RELIABLE)
        self.rc_run_pub = self.create_publisher(Empty, "/nidar/cmd/rc_run", QOS_RELIABLE)

        self.httpd = ThreadingHTTPServer(("0.0.0.0", int(g("port"))), self.make_handler())
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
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

    def on_image(self, m):
        try:
            a = image_to_numpy(m)
        except ValueError:
            return
        if m.encoding == "rgb8":
            a = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
        elif m.encoding == "mono8":
            a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
        with self.lock:
            self.frame = a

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
        img[occ] = (30, 30, 30)

        # crop to known area + margin, to ~full image of map
        ys, xs = np.nonzero(arr >= 0)
        pad = int(1.0 / res)
        if xs.size:
            x0, x1 = max(0, xs.min() - pad), min(arr.shape[1], xs.max() + pad)
            y0, y1 = max(0, ys.min() - pad), min(arr.shape[0], ys.max() + pad)
        else:
            x0, y0, x1, y1 = 0, 0, arr.shape[1], arr.shape[0]
        # also keep drone + start visible
        for p in ([pose] if pose else []) + ([start] if start else []):
            cx = int((p[0] - m.info.origin.position.x) / res)
            cy = int((p[1] - m.info.origin.position.y) / res)
            x0, x1 = min(x0, max(0, cx - pad)), max(x1, min(arr.shape[1], cx + pad))
            y0, y1 = min(y0, max(0, cy - pad)), max(y1, min(arr.shape[0], cy + pad))
        crop = img[y0:y1, x0:x1]
        s = self.ppm * res                                       # px per map cell
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        crop = np.ascontiguousarray(crop[::-1])                  # +y up
        Hc = crop.shape[0]
        ox, oy = m.info.origin.position.x + x0 * res, m.info.origin.position.y + y0 * res

        def px(x, y):
            return int((x - ox) * self.ppm), int(Hc - (y - oy) * self.ppm)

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
        for sv in surv:
            sx, sy = px(sv.position.x, sv.position.y)
            cv2.circle(crop, (sx, sy), 11, (0, 0, 230), -1, cv2.LINE_AA)
            cv2.circle(crop, (sx, sy), 14, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(crop, f"#{sv.id} {sv.grid_cell}", (sx + 16, sy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 200), 2, cv2.LINE_AA)
        if pose is not None:
            dx, dy = px(pose[0], pose[1])
            yaw = pose[2]
            tip = (dx + int(16 * math.cos(yaw)), dy - int(16 * math.sin(yaw)))
            l = (dx + int(10 * math.cos(yaw + 2.5)), dy - int(10 * math.sin(yaw + 2.5)))
            r = (dx + int(10 * math.cos(yaw - 2.5)), dy - int(10 * math.sin(yaw - 2.5)))
            cv2.fillPoly(crop, [np.array([tip, l, r], np.int32)], (230, 120, 20))
            cv2.circle(crop, (dx, dy), 18, (230, 120, 20), 1, cv2.LINE_AA)
        return cv2.imencode(".png", crop)[1].tobytes()

    def state_json(self) -> bytes:
        with self.lock:
            st, surv = self.status, list(self.survivors)
        d = {"state": "NO DATA", "detail": "", "elapsed_s": 0.0, "time_limit_s": 1800.0, "battery_pct": -1,
             "explored_area_m2": 0.0, "frontiers": 0, "slam_ok": False, "drone_cell": "-",
             "expected": self.expected, "survivors": []}
        if st is not None:
            d.update(state=st.state, detail=st.detail, elapsed_s=st.elapsed_s, time_limit_s=st.time_limit_s,
                     battery_pct=st.battery_pct, explored_area_m2=st.explored_area_m2,
                     frontiers=st.frontiers_remaining, slam_ok=st.slam_ok, drone_cell=st.drone_cell)
        d["survivors"] = [{"id": s.id, "cell": s.grid_cell, "x": s.position.x, "y": s.position.y,
                           "conf": s.confidence} for s in surv]
        return json.dumps(d).encode()

    def video_frame(self):
        with self.lock:
            f = None if self.frame is None else self.frame.copy()
            t, dets = self.dets
        if f is None:
            f = np.full((270, 480, 3), 40, np.uint8)
            cv2.putText(f, "no camera frame", (130, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
        elif time.time() - t < 0.6:
            for dt in dets:
                p1, p2 = (int(dt.x_min), int(dt.y_min)), (int(dt.x_max), int(dt.y_max))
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
                        self._send(200, node.render_map(), "image/png")
                    elif path == "/video.mjpg":
                        self.send_response(200)
                        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                        self.end_headers()
                        period = 1.0 / node.vfps
                        while rclpy.ok():
                            jpg = node.video_frame()
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                            time.sleep(period)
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
