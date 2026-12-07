# Setup, bench test and flight-test ladder

Target: Ubuntu 20.04 (JetPack 5.x) + ROS 2 Foxy on the Orin NX; PX4 v1.14/v1.15 on the Pixhawk 6X Pro.
(Everything here was only *run* on ROS 2 Humble with simulated sensors – see README "Honest status".)

## 1. Software on the Orin

```bash
cd ~/nidar && ./scripts/setup_jetson.sh      # apt packages, rtabmap, udev rule, dialout, sllidar_ros2, build, `nidar` command
# log out / in once, then:
nidar
```

What the setup script does (in case a step fails and you do it by hand):
`ros-foxy-mavros ros-foxy-mavros-extras ros-foxy-slam-toolbox ros-foxy-rtabmap-ros ros-foxy-realsense2-camera`,
MAVROS geographiclib datasets, installs `scripts/99-nidar.rules` to `/etc/udev/rules.d/` (`/dev/ttyTHS1` mode 0666,
RPLidar → `/dev/rplidar`), adds you to `dialout`, disables `nvgetty` if present, clones `sllidar_ros2` into `src/`,
`colcon build`, and links `/usr/local/bin/nidar` → `scripts/nidar.sh`.

Ports used: Pixhawk `serial:///dev/ttyTHS1:921600` (override: `nidar --fcu serial:///dev/ttyTHSx:921600`),
RPLidar `/dev/rplidar` (falls back to the first `/dev/ttyUSB*`), D455 on USB 3.

* **RPLidar S3**: build Slamtec's `sllidar_ros2` into the workspace (`git clone https://github.com/Slamtec/sllidar_ros2`).
  S3 runs at **1,000,000 baud**. Check the node name/args in `launch/sensors.launch.py` against that repo's
  `sllidar_s3_launch.py`.
* **RealSense D455**: install librealsense (JetPack build from source, `-DFORCE_RSUSB_BACKEND=ON` is the usual route) and the
  ROS 2 wrapper release that supports Foxy (`ros2-legacy` branch). Depth **must be aligned to colour**
  (`align_depth`) – `survivor_localizer` and `depth_safety` use `/camera/aligned_depth_to_color/image_raw`.
  Adjust topic names in `config/nidar.yaml` if your wrapper differs.
* **YOLO**: `pip install ultralytics` with NVIDIA's JetPack torch wheel; export `yolo export format=engine half=True imgsz=640`
  and give the `.engine` to `yolo_node`. If you already have a node, publish `nidar_msgs/DetectionArray`
  (header.stamp = image stamp) on `/nidar/detections` instead and don't start `yolo_node`.
* **Visual odometry**: `rtabmap` (`ros-foxy-rtabmap-ros`) runs `rgbd_odometry` on the D455 (`launch/vo.launch.py`).
  It needs texture: bare, uniform walls make it lose tracking. The fusion then keeps going on flow + gyro and the lidar SLAM
  keeps correcting, but put the camera where it sees textured surfaces (floor edges, posters, the dummies) when you can.
* Clocks: nothing uses `use_sim_time`. The Orin is the only clock that matters (MAVROS timesync handles the FCU).

## 2. Hardware mounting (edit `launch/sensors.launch.py` – metres from the FC centre, x fwd, y left, z up)

* **Lidar**: centred, on top, unobstructed 360° (keep the stack, battery and props out of its plane – at least the props
  *are* in the plane if it is mounted below prop height; mount it above them). Zero angle direction: set `lidar_yaw` (3.14159 if backwards).
  Rays hitting your own frame/props become phantom obstacles: see §5 "lidar self-hits".
* **D455**: front, level, looking forward (`cam_x/y/z`). Mount rigidly – vibration ruins depth and YOLO.
* **Flow + rangefinder**: down, with a clear view of the floor and no prop wash on the flow lens. Enter their positions in PX4 (`EKF2_OF_POS_*`, `EKF2_RNG_POS_*`).
* **Prop guards** are required by the rules; use full guards and re-measure the envelope.

## 3. PX4

1. Flash a stable PX4 (v1.14/v1.15) to the Pixhawk 6X Pro. Calibrate sensors/radio in QGroundControl and get the airframe flying well **manually / Position mode with flow** first.
2. Apply [`docs/px4_params.txt`](px4_params.txt) (QGC > Vehicle Setup > Parameters; names shift between versions, check each) and fill the flow/rangefinder offsets for your hardware.
3. Optical flow: confirm in QGC that flow quality is high over the arena floor type, the rangefinder reads correctly, and the EKF reports a valid local position with GPS disabled. A plain, shiny or very dark floor ruins flow: test on the real surface.
4. In **Position mode** the drone must hold within ~10 cm hands-off. If it can't, the autonomy can't either: fix this first.
5. Wiring: Pixhawk TELEM2 <-> Orin UART `/dev/ttyTHS1`, 921600 (`MAV_1_CONFIG=102`, `MAV_1_MODE=2` Onboard). Common ground, matching logic level.
   Optical flow on the Pixhawk CAN port (DroneCAN): enable it in PX4 (`UAVCAN_ENABLE`, flow/range subscriptions) and confirm flow + distance data in QGC.
7. **External vision** (from the Orin): `EKF2_EV_CTRL=9` (horizontal position + yaw), `EKF2_MAG_TYPE=5` (mag off - vision gives yaw).
   On the bench, carry the drone with everything running: QGC's local position must follow the movement and match the GCS map.
   If it moves the wrong way or rotates the opposite direction, stop: the frames are wrong (lidar yaw / camera mount / EV settings).
6. How the stack flies PX4: `flight_interface` streams setpoints for 1.5 s, switches to **OFFBOARD**, arms, and climbs with an OFFBOARD velocity command to 1.2 m (no separate take-off command). Landing uses **AUTO.LAND**. If the setpoint stream stops (>0.5 s), PX4's offboard-loss failsafe fires, which is why that action must be Land.

**Yaw source.** Yaw comes from the external-vision pose (lidar SLAM), not the magnetometer, which is unreliable indoors.
`nidar_fusion` stops sending vision when its own estimate is unhealthy; PX4 then falls back to flow + gyro.

## 4. Bench test (PROPS OFF)

```bash
nidar                                             # in terminal 1; then in terminal 2 (source ~/nidar/install/setup.bash):
ros2 topic hz /scan /vo/odom /mavros/local_position/velocity_body /camera/aligned_depth_to_color/image_raw /map
ros2 topic echo /nidar/fusion/status              # vo_ok, vel_ok, range_ok, vision_ok must all be true
ros2 topic list | grep distance_sensor            # set range_topic in config/nidar.yaml to what you see
ros2 run tf2_ros tf2_echo map base_link          # must print a pose that follows when you carry the drone
ros2 topic echo /mavros/state --once             # connected: true
```

Open `http://<orin-ip>:8080` from a laptop on the same local network (Wi-Fi hotspot/router **without** internet). Carry the drone around a
corridor mock-up: the map must build, the drone arrow must move correctly, and a person/dummy in front of the camera must get a green box
and (after ~3 frames, ≤ 5 m) a red survivor marker with a grid box. Check the marker lands where the dummy is.

Fix, in this order, if wrong: lidar orientation (`lidar_yaw`) → mount offsets → depth alignment → grid settings (`start_*`, `grid_yaw_deg`).

## 5. Flight-test ladder (stop at the first step that misbehaves)

0. **RC RUN hover by hand** (RC, no autonomy): run `nidar`, press **RC RUN** on the GCS, hover in
   **Position** mode with sticks centred for 1 minute. It must stay within ~10 cm and keep its heading. Tune
   `EKF2_EV_DELAY` (README section 4) and PX4 position gains here until it does.
1. **Tethered / net hover** (Offboard): `ros2 topic pub --once /nidar/flight/cmd std_msgs/String "{data: takeoff}"`;
   it climbs to 1.2 m and holds (carrot = fixed position target). `{data: land}` lands it.
2. **Direction check**: still tethered, publish a small `/nidar/cmd_vel` (`linear.x: 0.2`) for 2 s: it must move
   **forward**; `linear.y: 0.2` → **left**; `angular.z: 0.5` → turns **counter-clockwise** seen from above while
   staying on the spot (position held during the spin). If a direction is wrong, stop: check the lidar/camera
   mounting TFs (`lidar_yaw`) and the EV frame. When you stop publishing, it must hold position (0.5 s watchdog).
3. **Takeover drill**: practise both ways of taking over: the GCS **TAKE RC CONTROL** button and flipping the RC
   switch to **Position**. In both, the pilot has the drone holding position and the GCS shows `MANUAL_RC`. Also
   practise **ABORT / LAND**.
4. **Autonomous in one open room, then one 1 m corridor** with `v_max: 0.3`. Watch `/nidar/nav/path` and
   `/nidar/fusion/status` (`compass_ok` true). Raise `v_max` only while the map stays crisp; if walls smear when it
   accelerates, lower `v_max` or PX4 `MPC_TILTMAX_AIR`.
5. **Full maze mock-up** with dummies, timed, full GCS. Tune `camera_range`, `spin_min_new_cells`, `min_score`, `min_hits`, `target_labels`.

### Lidar self-hits
If the scan shows returns at < 0.4 m from the centre (X500 V2 props reach 0.377 m) that are your own frame/props, slam_toolbox maps them as obstacles and the
reactive layer brakes. Raise the lidar, or add a `laser_filters` box filter, or increase `range_min` on the driver.

## 6. Interfaces (for reference / debugging)

| Topic | Type | Purpose |
|---|---|---|
| `/nidar/cmd/start`, `/nidar/cmd/abort`, `/nidar/cmd/estop` | `std_msgs/Empty` | operator commands (what the GCS buttons publish) |
| `/nidar/mission_status` | `nidar_msgs/MissionStatus` | state, timers, battery, progress |
| `/nidar/survivors` | `nidar_msgs/SurvivorArray` | confirmed survivors (map frame + grid box), latched |
| `/nidar/detections` | `nidar_msgs/DetectionArray` | **input**: your YOLO output |
| `/nidar/nav/goal`, `/nidar/nav/cmd`, `/nidar/nav/status`, `/nidar/nav/path` | PoseStamped / String | manager ↔ navigator |
| `/nidar/cmd_vel` | `TwistStamped` (body FLU) | navigator → flight interface (turned into carrot position + velocity + yaw setpoints) |
| `/nidar/cmd/rc` | `std_msgs/Empty` | hand over to the RC pilot (PX4 Position mode) |
| `/scan_level` | `LaserScan` | tilt-levelled scan (SLAM + lidar compass) |
| `/nidar/flight/cmd`, `/nidar/flight/status` | `String` | `takeoff`/`land`/`kill`; `STANDBY…AIRBORNE…LANDED` |
| `/nidar/depth_front_min` | `Float32` | nearest depth return in the drone's forward tunnel |

## 7. Mission Planner

The brief says "Mission Planner / Ground Control Station" and asks for the live map, camera feed and survivor tags there. This repo
provides its own browser GCS (works with no extra software and shows everything). If the organisers require the stock Mission Planner
window specifically, set `gcs_url` for MAVROS to forward MAVLink to it (flight state/battery/attitude) and keep the
browser GCS for map/video/survivors – check with the organisers whether that satisfies "designated Mission Planner / GCS".
