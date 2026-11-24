# NIDAR AirMouse – GPS-denied indoor autonomy

Autonomous indoor drone for the **NIDAR Track 1 "AirMouse"** challenge: fly without GPS, hold position, explore an
unknown maze, build a live 2D map, find survivors with a camera and tag their grid box on the map, then return to
the exit, all from one command on a Jetson.

| Part | Hardware |
|---|---|
| Companion computer | NVIDIA Jetson Orin NX 16 GB, Ubuntu 20.04 / JetPack 5, **ROS 2 Foxy** |
| Flight controller | Pixhawk 6X Pro running **PX4**, connected to the Orin on **`/dev/ttyTHS1` @ 921600** |
| Optical flow + rangefinder | On the Pixhawk **CAN** port (fused by PX4) |
| Lidar | RPLidar S3 on Orin USB |
| Camera | Intel RealSense D455 on Orin USB 3 |
| Survivor detection | Your own YOLO model (not part of this repo – see [YOLO](#yolo)) |

---

## Contents
1. [Quick start](#1-quick-start)
2. [Copy from laptop to Jetson](#2-copy-from-laptop-to-jetson)
3. [One-time Jetson setup](#3-one-time-jetson-setup)
4. [PX4 setup](#4-px4-setup)
5. [Running](#5-running)
6. [Competition-day checklist](#6-competition-day-checklist)
7. [How it works](#7-how-it-works)
8. [Configuration reference](#8-configuration-reference)
9. [Testing without the drone](#9-testing-without-the-drone)
10. [Troubleshooting](#10-troubleshooting)
11. [Status and known risks](#11-status-and-known-risks)

---

## 1. Quick start

```bash
git clone https://github.com/karthikeyan-manimaran/nidar-airmouse.git ~/nidar
cd ~/nidar && ./scripts/setup_jetson.sh      # once (asks for sudo password), then log out and back in
nidar                                        # starts EVERYTHING
```

`nidar` prints the ground-station address, e.g. `http://192.168.1.20:8080`. Open it in a browser on any
laptop/phone on the same local network and press **START MISSION**.

## 2. Copy from laptop to Jetson

The code is developed on the laptop and run on the Jetson. Only source is in git; each machine builds its own
`build/` and `install/` (they are git-ignored, never copy them).

**With internet on the Jetson** (easiest):
```bash
git clone https://github.com/karthikeyan-manimaran/nidar-airmouse.git ~/nidar     # first time
cd ~/nidar && git pull                                                             # later updates
```
The repo is private: log in once on the Jetson with `gh auth login`, or use a GitHub personal access token as the
password when git asks.

**Without internet** (arena network is offline): copy from the laptop over the local network or a USB stick:
```bash
# on the laptop, from inside the repo
git bundle create /tmp/nidar.bundle --all
scp /tmp/nidar.bundle <user>@<jetson-ip>:~/
# on the Jetson
git clone ~/nidar.bundle ~/nidar          # first time
cd ~/nidar && git pull ~/nidar.bundle     # later updates
```
`nidar` rebuilds automatically whenever the source changed, so after pulling just run `nidar` again.

## 3. One-time Jetson setup

```bash
cd ~/nidar
./scripts/setup_jetson.sh
```
It does the following (each step is printed; if one fails, fix it and re-run, it is safe to repeat):

| Step | What |
|---|---|
| ROS packages | `mavros`, `mavros-extras`, `slam-toolbox`, `rtabmap-ros` (visual odometry), `realsense2-camera`, numpy, OpenCV |
| MAVROS datasets | `install_geographiclib_datasets.sh` (MAVROS will not start without it) |
| Serial permissions | installs [`scripts/99-nidar.rules`](scripts/99-nidar.rules): `/dev/ttyTHS1` usable **without sudo**; RPLidar always appears as `/dev/rplidar`; adds you to `dialout`; disables `nvgetty` if present |
| Lidar driver | clones Slamtec `sllidar_ros2` into `src/` |
| Build | `colcon build` |
| Command | links `/usr/local/bin/nidar` → `scripts/nidar.sh` |

**Log out and back in once** afterwards (the `dialout` group only applies to new logins).

If `apt` has no `realsense2-camera` for your JetPack, build librealsense (with `-DFORCE_RSUSB_BACKEND=ON`) and the
RealSense ROS 2 wrapper from source into `~/nidar/src`, then run `nidar --build`.

### YOLO
Your model only has to publish `nidar_msgs/DetectionArray` on **`/nidar/detections`**, with `header.stamp` = the
stamp of the colour image it ran on and boxes in colour-image pixels. Two ways:
- **Use the bundled adapter**: `pip install ultralytics` (with NVIDIA's JetPack torch wheel), export your model with
  `yolo export model=best.pt format=engine half=True imgsz=640`, then run `nidar --yolo /path/best.engine`.
- **Your own node**: depend on `nidar_msgs` and publish the message above; run it alongside `nidar`.

Set which class names count as survivors in `config/nidar.yaml` → `nidar_survivors.target_labels`.

## 4. PX4 setup

Do this in QGroundControl before the first autonomous flight. Full parameter list with comments:
[`docs/px4_params.txt`](docs/px4_params.txt) (check every name against your PX4 version).

| Topic | Key parameters |
|---|---|
| Orin link | `MAV_1_CONFIG=102` (TELEM2), `MAV_1_MODE=2` (Onboard), `SER_TEL2_BAUD=921600` |
| No GPS | `EKF2_GPS_CTRL=0`, `COM_ARM_WO_GPS=1` |
| Flow + range (CAN) | `UAVCAN_ENABLE`, `EKF2_OF_CTRL=1`, `EKF2_RNG_CTRL=1`, `EKF2_HGT_REF=2` + your sensor offsets |
| Vision from the Orin | `EKF2_EV_CTRL=9` (horizontal position + yaw), `EKF2_MAG_TYPE=5` (magnetometer off indoors) |
| Failsafes | offboard loss → Land (`COM_OF_LOSS_T=0.5`, `COM_OBL_RC_ACT=4`), low battery → Land, geofence ceiling 2.2 m → Land |

Before any autonomy, the drone must hold position by hand in **Position mode** over the arena floor type. If PX4
can't hold, the autonomy can't either.

## 5. Running

```bash
nidar                                   # everything
nidar --yolo /path/model.engine         # + the bundled YOLO adapter
nidar --build                           # force a rebuild first
nidar --fcu serial:///dev/ttyTHS0:921600   # different UART
sudo nidar                              # also fine: fixes device permissions as root, runs ROS as your user
```

What starts: MAVROS (PX4) · RPLidar · RealSense · rtabmap visual odometry · slam_toolbox · fusion ·
flight interface · navigator · mission manager · survivor localiser · depth safety · web ground station.

**Ground station** (`http://<jetson-ip>:8080`): live 2D map (rooms/corridors shaded, arena grid labels, drone,
path, entry/exit, survivor markers with grid box), live camera with detection boxes, mission state, timer vs 30 min,
battery, survivor table. Buttons: **START MISSION**, **ABORT / LAND**, **E-STOP** (motors off) – the only operator
actions the rules allow.

**Mission flow** after START: take off to 1.2 m (OFFBOARD) → explore frontiers → scan rooms with the camera →
tag survivors → return to the entry/exit when the map is complete, all 6 survivors are found, the time budget
runs low or the battery is low → land.

Stop everything: `Ctrl+C` in the `nidar` terminal.

## 6. Competition-day checklist

During the 5-minute setup:
1. **Grid**: edit `src/nidar_nav/config/nidar.yaml` → `cell_size`, `start_col`, `start_row`, `start_off_x/y`
   (which grid box the launch pad is in). Prepare a copy per layout in advance.
2. **Place the drone facing the +column direction** of the arena grid (or set `grid_yaw_deg` / `flip_rows`).
3. Power on, run `nidar`, open the ground station.
4. Wait until the map appears, the camera shows, and the status has no `SLAM POSE LOST`.
5. Optional sanity check in a second terminal: `ros2 topic echo /nidar/fusion/status` → `vo_ok`, `vel_ok`,
   `range_ok`, `vision_ok` all `true`.
6. Press **START MISSION**. Hands off – any input counts as manual intervention.

## 7. How it works

### Sensor fusion (flying without GPS)
```
 D455 colour+depth ─► rtabmap RGB-D visual odometry ─► /vo/odom ──────────┐
 optical flow (CAN) ─► PX4 EKF2 ─► /mavros/local_position/velocity_body ───┤
 Pixhawk gyro ─────────────────────────────► /mavros/imu/data ─────────────┤  nidar_fusion (Kalman filter)
 rangefinder ─► /mavros/distance_sensor (outlier filter) ──────────────────┘   → TF odom→base_link
 RPLidar S3 ─► slam_toolbox (scan matching) ───────────────────────────────►    TF map→odom (drift removed)
                                                                                     │
          map→base_link (SLAM-corrected) ─► /mavros/vision_pose/pose ─► PX4 EKF2 ◄───┘
          PX4 fuses vision + flow + range + IMU  ⇒  stable position hold
```
- Visual odometry is applied as increments, so a VO reset/restart never makes the estimate jump.
- Flow velocity cross-checks VO (steps that disagree by > 0.6 m/s are rejected) and carries the estimate
  through VO dropouts.
- Height uses the rangefinder through an outlier filter: a jump > 0.5 m is ignored unless 35 readings agree.
- When the drone is stopped, the flight interface sends PX4 a **position setpoint** at the current spot (PX4 holds
  it on the fused estimate) instead of zero velocity (which drifts).

Based on ideas from [nickrehm/AutoQuad](https://github.com/nickrehm/AutoQuad). AutoQuad's odometry came from a
T265 tracking camera; the D455 has no on-board odometry, so visual odometry runs on the Orin with rtabmap. Its
flow-velocity fusion and rangefinder outlier filter are ported in `fusion.py`.

### Navigation and obstacle avoidance
- **Exploration**: frontier-based on the live SLAM map (nearest reachable unexplored edge, with turn penalty and
  hysteresis).
- **Planning**: A\* on a 0.10 m grid; never closer than 0.30 m to a wall; cost pulls the path to the corridor
  centre; replans every 0.7 s.
- **Heading**: snapped to the maze axes (smaller footprint in 1 m corridors, camera looks down corridors).
- **Reactive layer** (every control cycle, on raw lidar): brakes so the drone can always stop before contact,
  and pushes away from close walls.
- **Depth "tunnel" check**: D455 depth catches obstacles above/below the lidar plane.

### Survivors
YOLO box → D455 depth (median of the box centre) → range **cross-checked with the lidar on the same bearing**
(lidar range used when it agrees; it is more precise) → map position → confirmed after 3 separate frames
within 0.6 m → marker + grid box (e.g. `D4`) on the map, max 6. The drone spins in place where much floor has not
been seen by the camera yet, and revisits unseen areas before returning, so no room corner is skipped.

### Safety / failsafes
Return to exit when the estimated way home would exceed the 30-minute limit (plus margin); battery return at 25 %
and land at 12 %; geofence box around the arena and a 2.0 m ceiling; land if SLAM pose is lost for 6 s or PX4
odometry stops; hover if the autonomy stops commanding; PX4's own failsafes for offboard/RC/data-link loss.

### Repository layout
```
scripts/nidar.sh            the one command
scripts/setup_jetson.sh     one-time setup
scripts/99-nidar.rules      udev rules (ttyTHS1 permission, /dev/rplidar)
docs/SETUP.md               hardware mounting, bench test, flight-test ladder
docs/px4_params.txt         PX4 parameters
src/nidar_msgs/             messages (DetectionArray, Survivor(Array), MissionStatus)
src/nidar_nav/
  config/nidar.yaml         all tunables
  config/slam_toolbox.yaml  SLAM settings
  launch/bringup.launch.py  everything (mavros, sensors, vo, autonomy)
  nidar_nav/fusion*.py      sensor fusion + vision bridge to PX4
  nidar_nav/flight_interface_node.py   PX4 OFFBOARD take-off/land, velocity + position-hold setpoints
  nidar_nav/navigator_node.py, planner.py, costmap.py, reactive.py
  nidar_nav/mission_manager_node.py, frontier.py, coverage.py
  nidar_nav/survivor_localizer_node.py, lidar_refine.py, survivor_tracker.py
  nidar_nav/gcs_server_node.py         web ground station
  nidar_nav/yolo_node.py               optional YOLO adapter
  test/                                unit + exploration tests
tools/fake_world.py         headless test harness (fake sensors + PX4)
```

### Main ROS topics
| Topic | Meaning |
|---|---|
| `/nidar/detections` | **input**: your YOLO detections |
| `/nidar/survivors` | confirmed survivors (map position + grid box) |
| `/nidar/mission_status` | state, timer, battery, progress |
| `/nidar/fusion/status` | fusion health (JSON) |
| `/nidar/cmd/start`, `/nidar/cmd/abort`, `/nidar/cmd/estop` | operator commands (`std_msgs/Empty`) |
| `/vo/odom` | D455 visual odometry |
| `/map`, `/scan` | SLAM map, lidar |

## 8. Configuration reference

Everything is in [`src/nidar_nav/config/nidar.yaml`](src/nidar_nav/config/nidar.yaml) (comments explain each value).
Most important:

| Setting | Default | Meaning |
|---|---|---|
| `cell_size`, `start_col`, `start_row`, `start_off_x/y`, `grid_yaw_deg`, `flip_rows` | 1.0, 0, 0, 0.5, 0.5, 0, false | arena grid labelling |
| `nidar_flight.target_alt` | 1.2 m | cruise height (ceiling 2.44 m) |
| `nidar_navigator.v_max` | 0.55 m/s | cruise speed |
| `r_hard` / `nidar_navigator.r_swept` | 0.30 / 0.36 m | wall clearance / drone radius – **set from the real prop envelope** |
| `nidar_mission.camera_range` | 3.5 m | how far your YOLO reliably detects |
| `nidar_survivors.target_labels` | `[""]` (all) | YOLO class names that are survivors |
| `nidar_fusion.range_topic` | `/mavros/distance_sensor/rangefinder_pub` | check with `ros2 topic list \| grep distance` |
| `nidar_gcs.port` | 8080 | ground-station port |

Sensor mounting offsets (lidar/camera position and lidar yaw) are launch arguments in
`src/nidar_nav/launch/sensors.launch.py` – measure your frame and set them.

## 9. Testing without the drone

On the laptop (Ubuntu 22.04 + ROS 2 Humble works too):
```bash
cd ~/nidar/src/nidar_nav && python3 -m pytest test -q          # 30 tests, no ROS needed
```
Full-mission dry run with fake sensors (real nodes, simulated lidar/VO/flow/PX4):
```bash
cd ~/nidar && source /opt/ros/humble/setup.bash && colcon build && source install/setup.bash
python3 tools/fake_world.py --cells 5 --fusion &               # fake world
for n in fusion navigator mission_manager survivor_localizer depth_safety gcs_server; do
  ros2 run nidar_nav $n --ros-args --params-file src/nidar_nav/config/nidar.yaml & done
# open http://localhost:8080 and press START
```
Result in a 5×5 maze (VO with 2 % scale error, yaw drift and dropouts, noisy flow, rangefinder spikes):
3/3 survivors in the correct grid boxes, returned and landed, 0 collisions, localisation error 3 cm mean / 10 cm max.

## 10. Troubleshooting

| Symptom | Fix |
|---|---|
| `Package 'nidar_nav' not found` | run through `nidar` (it sources everything), or `source ~/nidar/install/setup.bash` |
| `Permission denied: /dev/ttyTHS1` | run `./scripts/setup_jetson.sh` once and re-login; or `sudo nidar` |
| `!! Pixhawk serial ... missing` | check the UART wiring / port name; `nidar --fcu serial:///dev/ttyTHSx:921600` |
| `!! RPLidar not found` | replug; `ls /dev/rplidar /dev/ttyUSB*` |
| `package 'realsense2_camera' not found` | install the RealSense wrapper (step 3) |
| `rtabmap not installed` | `sudo apt install ros-foxy-rtabmap-ros` |
| Build fails after copying a `build/` folder | `nidar` cleans its own build output and retries; otherwise `rm -rf build install log && nidar` |
| `Address already in use` (port 8080) | an old run is still alive: `pkill -f gcs_server` or change `nidar_gcs.port` |
| GCS shows "waiting for SLAM map" | lidar not publishing `/scan`, or wrong `lidar_port` |
| `vo_ok: false` in fusion status | camera sees blank walls / is blocked; check `/vo/odom` rate |
| Drone drifts in hover | check PX4 EV fusion (`EKF2_EV_CTRL`), flow quality, and `/nidar/fusion/status` → `vision_ok` |

More detail (mounting, bench test, flight-test ladder): [`docs/SETUP.md`](docs/SETUP.md).

## 11. Status and known risks

**Verified:** algorithms (unit tests), node wiring and the full mission with fusion on simulated sensors
(ROS 2 Humble), PX4 OFFBOARD take-off / position-hold setpoint sequence against a mock PX4, the `nidar` launcher
(build, device checks, URL).

**Not yet verified – needs the real drone:** visual odometry quality on the arena walls, PX4 external-vision fusion
on your firmware, MAVROS topic names on your setup, sensor driver arguments on Foxy, YOLO latency, all tuning.
Follow the bench test and flight-test ladder in `docs/SETUP.md` before the first autonomous flight.

**Open items:**
- Prop envelope: assumed 0.5 m square; 1.0 m corridors leave little margin. Set `r_swept` / `r_hard` once known.
- Grid cell size: the brief doesn't give one; `cell_size: 1.0` is our default.
