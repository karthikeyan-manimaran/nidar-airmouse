# NIDAR AirMouse – GPS-denied indoor autonomy

Autonomous indoor drone for the **NIDAR Track 1 "AirMouse"** challenge: fly without GPS, hold position, explore an
unknown maze, build a live 2D map, find survivors with a camera and tag their grid box on the map, then return to
the exit, all from one command on a Jetson.

| Part | Hardware |
|---|---|
| Companion computer | NVIDIA Jetson Orin NX 16 GB, Ubuntu 20.04 / JetPack 5, **ROS 2 Foxy** |
| Airframe | **Holybro X500 V2**: 500 mm wheelbase, 1045 (10") props → reaches **0.377 m** from centre in any direction, 0.304 m sideways with arms aligned to the walls |
| Flight controller | Pixhawk 6X Pro running **PX4 1.14**, linked to the Orin by **serial: TELEM2 ↔ `/dev/ttyTHS0` @ 921600** (internal on the Holybro baseboard; JetPack 5 name - Holybro's JetPack 6 docs say `ttyTHS1`). PX4 TELEM2 MAVLink must run with **flow control off** (`MAV_1_CONFIG=0` + `extras.txt`, see [docs/px4_params.txt](docs/px4_params.txt)). Fallback: Ethernet `udp://:14540@192.168.0.3:14540` |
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
6a. [RC test flights with the estimation (RC RUN)](#6a-rc-test-flights-with-the-estimation-rc-run)
6b. [First flights – step by step](#6b-first-flights--step-by-step)
6c. [Flight-test missions (Offboard) and RC obstacle stop](#6c-flight-test-missions-offboard-and-rc-obstacle-stop)
6d. [Autonomous exploration (no goal) + survivor detection](#6d-autonomous-exploration-no-goal--survivor-detection)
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
**Team survivor detector** (`models/NIDAR_survivor_FINAL_stageB.pt`, YOLO26s-seg, classes `whole_body`,
`head`, `torso`, `limb`; not in git, `*.pt` is ignored) - copy it once from the laptop:
`ssh holybro-nx@<orin-ip> mkdir -p nidar/models; scp ~/nidar/models/NIDAR_survivor_FINAL_stageB.pt holybro-nx@<orin-ip>:~/nidar/models/`, then on the Orin run
`~/nidar/scripts/setup_survivor_model.sh` once. It checks
torch/CUDA/ultralytics/TensorRT and builds `models/NIDAR_survivor_FINAL_stageB.engine` (engines only run on
the machine that built them). A `whole_body` box ≥ 0.5 seen in ≥ 3 frames becomes a survivor.

Any model only has to publish `nidar_msgs/DetectionArray` on **`/nidar/detections`**, with `header.stamp` = the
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

### Which PX4 flight mode? → **OFFBOARD** for the autonomous mission

| Mode | Who flies | Use it for |
|---|---|---|
| **Offboard** | the Orin (this software) | **the whole autonomous mission**: take-off, maze navigation, scans, return. The only PX4 mode that follows a companion computer's setpoints. `nidar` switches to it automatically when you press START. |
| **Position** (POSCTL) | RC pilot, PX4 holds position when sticks are centred | testing hover, and the **safety takeover** (the TAKE RC CONTROL button or the RC switch) |
| **Land** | PX4 | abort, failsafes, end of mission (`nidar` uses it automatically) |
| Hold / Return / Mission | – | **don't use**: Hold/Mission/Return need GPS waypoints or a home position and a known map |

Do **not** pre-select Offboard on the RC: leave the RC switch in **Position** and press START; the software
arms and switches to Offboard itself (PX4 refuses Offboard unless setpoints are already streaming, which the
software handles). If anything looks wrong, flip the RC switch to Position (or press TAKE RC CONTROL) and the
pilot has the drone, holding position.

**RC transmitter setup** (QGC → Flight Modes): one 3-position switch = **Position / Offboard / Land**, plus a
**kill switch** (`RC_MAP_KILL_SW`). Keep the transmitter on and in the pilot's hands for every flight.

### Tune the vision delay once
`EKF2_EV_DELAY` is the latency of the vision pose. Wrong delay = position hold that wobbles. With the drone in
hand and everything running, rotate it sharply around the vertical axis a few times, then in a flight-review /
PlotJuggler log compare `vehicle_visual_odometry` yaw with `sensor_combined` gyro: shift the delay until they line
up (start at 60 ms). EKF2 needs vision at 30–50 Hz; `nidar_fusion` sends 30 Hz.

## 5. Running

```bash
nidar                                   # everything
nidar --yolo /path/model.engine         # + the bundled YOLO adapter
nidar --build                           # force a rebuild first
nidar --fcu serial:///dev/ttyTHS0:921600   # different UART
sudo nidar                              # also fine: fixes device permissions as root, runs ROS as your user
```

What starts: MAVROS (PX4) · RPLidar · RealSense · rtabmap visual odometry · scan leveller · slam_toolbox · fusion ·
flight interface · navigator · mission manager · survivor localiser · depth safety · web ground station.

**Ground station** (`http://<jetson-ip>:8080`): live 2D map (rooms/corridors shaded, arena grid labels, drone,
path, entry/exit, survivor markers with grid box), live camera with detection boxes, mission state, timer vs 30 min,
battery, survivor table. Buttons:
- **START MISSION**: autonomous mission through the maze (PX4 Offboard)
- **RC RUN**: **you fly with the RC** (Position mode). Everything except autonomous navigation runs: 2D mapping,
  position estimation sent to PX4, lidar compass, camera, survivor detection and grid tagging, timer. Nothing
  commands the drone. Use it to test the estimation and mapping in a GPS-denied area (section 6a).
- **ABORT / LAND**: lands where it is
- **TAKE RC CONTROL**: switches the Pixhawk to **Position mode**, so the RC transmitter flies the drone
  (centred sticks = hold position). Autonomy stops; the GCS shows `MANUAL_RC`. Flipping the RC mode switch
  out of Offboard does the same.
- **E-STOP**: motors off immediately (the drone falls; last resort)

**Mission flow** after START: take off to 1.2 m (OFFBOARD) → explore frontiers → scan rooms with the camera →
tag survivors → return to the entry/exit when the map is complete, all 6 survivors are found, the time budget
runs low or the battery is low → land.

Stop everything: `Ctrl+C` in the `nidar` terminal.

## 6. Competition-day checklist

During the 5-minute setup:
1. **Grid**: edit `src/nidar_nav/config/nidar.yaml` → `cell_size`, `start_col`, `start_row`, `start_off_x/y`
   (which grid box the launch pad is in). Prepare a copy per layout in advance.
2. **Place the drone facing the +column direction** of the arena grid (or set `grid_yaw_deg` / `flip_rows`).
3. RC transmitter **on**, mode switch on **Position** (not Offboard), pilot ready on the kill switch.
4. Power on, run `nidar`, open the ground station (`http://<jetson-ip>:8080`).
5. Wait until the map appears, the camera shows, and the status has no `SLAM POSE LOST`.
6. Sanity check in a second terminal (`source ~/nidar/install/setup.bash`):
   `ros2 topic echo /nidar/fusion/status` → `vo_ok`, `vel_ok`, `range_ok`, `vision_ok`, `compass_ok`,
   `compass_axis_learnt` all `true`.
7. Press **START MISSION**. Hands off – any input counts as manual intervention. In an emergency:
   **TAKE RC CONTROL** (pilot flies), **ABORT / LAND**, or the RC kill switch / **E-STOP**.

## 6a. RC test flights with the estimation (RC RUN)

Fly by hand in a GPS-denied area while the whole estimation runs, to check position hold, the map and survivor
tagging before trusting the autonomy. In this mode the software never arms, takes off or steers.

**Before the flight**
1. PX4 parameters loaded ([`docs/px4_params.txt`](docs/px4_params.txt)): GPS off, flow + range on, external vision
   on (`EKF2_EV_CTRL=9`), magnetometer off, RC switch **Position / Offboard / Land** + kill switch.
2. Drone on the floor at the start point, **facing the +column direction** of the grid; props on; RC on; mode
   switch on **Position**.
3. Run `nidar` on the Jetson and open `http://<jetson-ip>:8080`.
4. Wait until the GCS shows the **map** and the **camera**, and no `SLAM POSE LOST`.
5. Check the estimation in a second terminal (`source ~/nidar/install/setup.bash`):
   ```bash
   ros2 topic echo /nidar/fusion/status      # vo_ok, vel_ok, range_ok, vision_ok, compass_ok: true
   ros2 topic hz /mavros/vision_pose/pose     # ~30 Hz: PX4 is receiving the fused pose
   ```
   In QGroundControl the vehicle must show a **valid local position** (it will not arm in Position mode without one).
   Carry the drone 1 m forward by hand: the GCS drone arrow and QGC's local position must both move forward.
6. Press **RC RUN** on the GCS. The current position becomes the grid origin / entry point; the timer starts.

**Flight**
7. Arm and take off with the RC **in Position mode**, climb to ~1.2 m, centre the sticks.
   - **Position hold test**: hands off for 30–60 s. Good: stays within ~10 cm, heading steady.
   - **Spin test**: yaw slowly 360°. Good: no sideways drift, heading correct on the GCS afterwards.
   - **Corridor test**: fly a corridor and back. Good: the GCS map stays crisp (walls don't double), the drone
     arrow matches reality, the drone returns to the same map spot.
   - **Survivor test**: fly past a dummy. Good: a red marker appears at the right place with the right grid box.
8. Land with the RC. **ABORT / LAND** and **E-STOP** on the GCS also work during an RC run; the RC kill switch always does.

**If something is wrong:** drifting hover → `EKF2_EV_DELAY` / flow quality (section 4, Troubleshooting);
heading slowly rotating → `compass_ok`, `lidar_yaw` mounting; map doubles walls → lower speed, check
`/scan_level` and the lidar mounting. Restart `nidar` to begin a new run (the GCS returns to IDLE).

Only when RC runs are clean, try **START MISSION** (autonomous), first tethered (section 6b).

## 6b. First flights – step by step

Never skip a step; stop at the first one that misbehaves. Details in [`docs/SETUP.md`](docs/SETUP.md) section 5.

| # | Test | Pass when |
|---|---|---|
| 1 | **Bench, props off**: run `nidar`, carry the drone around a corridor mock-up | map builds, drone arrow moves the right way, QGC local position follows, all `/nidar/fusion/status` flags true, a person in front of the camera becomes a survivor marker |
| 2 | **RC RUN** (section 6a): hover by hand in Position mode, spin, fly a corridor | holds within ~10 cm and keeps heading for 1 min, hands off; map crisp; tune `EKF2_EV_DELAY` here |
| 3 | **Tethered Offboard take-off** (`/nidar/flight/cmd` → `takeoff`, then `land`) | climbs to 1.2 m, holds still |
| 4 | **Direction check** (tethered): small `/nidar/cmd_vel` forward / left / yaw | moves forward / left, spins on the spot without drifting, holds when commands stop |
| 5 | **Takeover drill**: TAKE RC CONTROL button and RC switch → Position; ABORT / LAND | pilot gets the drone holding position; abort lands |
| 6 | **Autonomous, one room then one corridor**, `v_max: 0.3` | no wall contact, map crisp, `compass_ok` true |
| 7 | **Full mock maze with dummies**, timed | survivors tagged in the right grid boxes, returns and lands |

## 6c. Flight-test missions (Offboard) and RC obstacle stop

**Pixhawk link:** serial **TELEM2 ↔ Orin `/dev/ttyTHS0` @ 921600** (JetPack 5 name; Holybro's JetPack 6
guide says `ttyTHS1`).  PX4's own TELEM2 instance waits for hardware flow control and sends nothing, so
`MAV_1_CONFIG=0` and `/fs/microsd/etc/extras.txt` starts it with flow control off (docs/px4_params.txt).
TELEM1 stays the telemetry radio (57600).  `nidar` / `square_test.sh` pick `ttyTHS0` automatically.

**Missions** (`scripts/square_test.sh`, only MAVROS + lidar + SLAM + GCS + the mission run - stop `nidar` first):

| command | flight |
|---|---|
| `square_test.sh` | 1 m up, 1 m square clockwise, **right turn at every corner (nose-first)**, back to start, land |
| `square_test.sh --line` | 1 m up, 1 m forward, back (no turn), land |
| `square_test.sh --dry-run` | link test: OFFBOARD while **disarmed**, no flight |

Start it, wait for `READY`, arm in Position, flip CH6 to Offboard (or arm/Offboard from the Orin via
MAVROS).  CH6 up = take over.  Every flight is logged to `~/square_test_<time>.csv`.
- **Lidar drift correction:** slam_toolbox runs with PX4's flow position as odometry; the corners are
  fixed to the room and re-projected into PX4's frame (≤ 0.1 m/s, ≤ 0.5 m), so flow drift does not bend
  the square.  First full square: corners within ~0.15 m, landed 0.19 m from take-off.
- **Obstacle avoidance:** X500 V2 bubble (prop circle 0.39 m, keep-out 0.64 m): brake, hold, land after
  15 s blocked; inactive below 0.3 m; target never pushed more than 0.3 m off the plan.
- **Safety stops → Land:** heading off > 60° for 2 s, climb too slow, safety box, flow lost, lidar lost.

**RC obstacle stop (DJI-style), Position mode:** `obstacle_bridge` sends the 360° lidar to PX4 as
OBSTACLE_DISTANCE; with `CP_DIST 0.6`, `CP_GUIDE_ANG 0`, `MPC_POS_MODE 3` PX4 **will not move the drone
towards an obstacle, whatever the sticks command** (it is not pushed back; other directions stay free).
Not available in Altitude / Stabilized / Acro.  The message is tagged BODY_FRD (sectors relative to the
nose; MAVROS' default GLOBAL rotated the picture with the heading so moving *away* was blocked), and
`CP_GO_NO_DATA 1` keeps the sticks free whenever the Orin is not sending.

**Lidar:** RPLidar S3 mounted with its triangle towards the nose → `/scan` +x points backwards →
`lidar_yaw = 180°` (sensors.launch.py).  It must sit above every part of the drone (props, Orin, GPS
mast): the GCS map shows the live scan fan, blind sectors and the % of beams returning.
A footprint self-filter (X500 V2 plate, arms, 10" props + flex margin) removes the drone's own returns.

**GCS** draws the X500 V2 to scale with both bubbles, the live lidar scan, and the SLAM map (lidar-only
SLAM when no D455 is connected).

## 6d. Autonomous exploration (no goal) + survivor detection

```bash
~/nidar/scripts/explore.sh            # wait for READY, arm in POSITION, CH6 -> OFFBOARD
~/nidar/scripts/explore.sh --fence 6 --time 240     # geofence radius around take-off, exploring time
```
Take off from the **2 ft × 2 ft pad**, explore **everything** reachable, come back, **land on the same pad**.
- **What gets explored.** Lidar frontiers on the live SLAM map, plus **camera coverage**. A side room that
  the lidar mapped from its door still gets a visit: the drone flies to a viewpoint, turns the D455 into the
  room and holds 1.5 s for YOLO.
- **When it's done.** The mission ends when every reachable free place inside the geofence has been mapped
  *and* seen by the camera, or when time or battery runs out.
- **Narrow mazes.** Built for corridors down to **1.0 m** (X500 prop span 0.754 m, so 12 cm each side) and walls
  from **1 cm** to thick:
  - it plans on the 5 cm SLAM grid, on the corridor centre line;
  - the hard limit is 0.42 m from the drone centre to the wall;
  - lidar hits are remembered for 30 s, so thin walls that SLAM erodes stay solid;
  - the carrot is locked to the path, with slow speeds in narrow places.
- **Precision landing.** RETURN, then ALIGN over the take-off point with lidar SLAM until the error is
  < 5 cm, then DESCEND in OFFBOARD holding that point, then AUTO.LAND for the last 20 cm.
- **Survivors.** With the D455 plugged in, the script also starts the camera, the survivor detector and
  the localizer, and survivors appear on the GCS map.
- **Simulation results** (1.0 m corridors, 1–30 cm walls, 0.45 m flow drift, ~3 cm gusts):
  - 100% explored;
  - every survivor in view of the camera;
  - minimum prop-to-wall clearance 5–7 cm;
  - landed 1–4 cm from the take-off point.

## 7. How it works

### Sensor fusion (flying without GPS, without drift)
```
 D455 colour+depth ─► rtabmap RGB-D visual odometry ─► /vo/odom ──────────────┐
 optical flow (CAN) ─► PX4 EKF2 ─► /mavros/local_position/velocity_body ───────┤
 Pixhawk gyro ─────────────────────────────► /mavros/imu/data ─────────────────┤  nidar_fusion
 rangefinder ─► /mavros/distance_sensor (outlier filter) ──────────────────────┤  (8-state Kalman filter:
 RPLidar ─► scan_leveler (roll/pitch) ─► /scan_level ─► LIDAR COMPASS ─────────┘   pos, vel, yaw, gyro bias)
                                         │                                          → TF odom→base_link
                                         └─► slam_toolbox (scan matching) ────────►  TF map→odom (drift removed)
                                                                                         │
          map→base_link (SLAM-corrected) ─► /mavros/vision_pose/pose (30 Hz) ─► PX4 EKF2 ◄┘
          PX4 fuses vision + flow + range + IMU  ⇒  position estimate as good as GPS, indoors
```
What removes each kind of drift:

| Error source | Fix |
|---|---|
| **Yaw drift** (gyro bias, VO yaw drift) | **Lidar compass**: maze walls are axis-aligned, so the dominant wall direction in every scan gives an *absolute* heading (mod 90°, resolved by the gyro). Yaw error stays bounded instead of growing. |
| Gyro bias | Estimated online: VO yaw change vs integrated gyro (only while turning slowly, so VO scale error can't corrupt it) + the compass |
| Position drift of VO / flow | lidar SLAM `map→odom` correction; the corrected pose goes to PX4 |
| VO jumps / resets / lost tracking | VO applied as increments only; steps disagreeing with flow by > 0.6 m/s rejected; flow carries the estimate through dropouts |
| Tilted lidar while accelerating | `scan_leveler` projects every beam with the Pixhawk roll/pitch into the level plane and removes floor/ceiling hits, so SLAM walls stay sharp |
| Rangefinder spikes | outlier filter (jump > 0.5 m ignored unless 35 readings agree) |
| Compass errors | skipped when the scan has no clear wall direction, when it disagrees with the gyro by > 8°, or while turning fast (a scan taken mid-spin is skewed) |

Measured in the fake-world harness with a **0.5°/s biased gyro** and VO with 1 % yaw scale error:
heading drift of the fused odometry **24.9° without the compass → 2.2° with it**. In the unit test with a 1°/s
gyro bias and even a broken VO (1°/s yaw drift), the compass keeps yaw within **0.3°**.

### Position hold – also during spins
Every setpoint sent to PX4 (20 Hz, Offboard) is a **position target + velocity feed-forward + yaw target**
(PX4 supports position with velocity feed-forward in Offboard). The position target – the "carrot" – moves with
the navigator's velocity command and is leashed 0.30 m to the drone:

| Situation | Carrot | Result |
|---|---|---|
| flying a corridor | slides ahead with the commanded velocity | tight tracking, velocity errors never add up to drift |
| stopped | stands still | hard position hold |
| **360° room scan** | **stands still, only the yaw target turns** | **position held during the spin** |
| blocked / lagging | held within 0.30 m of the drone | no wind-up, no lunge when free again |

Heading is also a target angle (not a rate), so PX4 holds yaw firmly too.

Based on ideas from [nickrehm/AutoQuad](https://github.com/nickrehm/AutoQuad). AutoQuad's odometry came from a
T265 tracking camera; the D455 has no on-board odometry, so visual odometry runs on the Orin with rtabmap. Its
flow-velocity fusion and rangefinder outlier filter are ported in `fusion.py`.

### Navigation and obstacle avoidance
- **Exploration**: frontier-based on the live SLAM map (nearest reachable unexplored edge, with turn penalty and
  hysteresis).
- **Planning**: A\* on a 0.10 m grid; drone centre never closer than 0.34 m to a wall (X500 V2 side reach 0.304 m);
  path shortcuts keep ≥ 0.40 m so props never clip corners; cost pulls the path to the corridor centre; replans every 0.7 s.
- **Spins** (camera coverage) only where every wall is ≥ 0.43 m away – a full turn sweeps the 0.377 m prop circle.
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
odometry stops; hold position if the autonomy stops commanding (carrot stands still); PX4's own failsafes for
offboard/RC/data-link loss. The safety pilot can always take over: GCS **TAKE RC CONTROL** or RC switch →
Position mode (autonomy stops, state `MANUAL_RC`), RC kill switch, or GCS **E-STOP**.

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
  launch/sensors.launch.py  RPLidar, RealSense, mounting offsets (static TFs)
  launch/vo.launch.py       rtabmap RGB-D visual odometry
  nidar_nav/fusion*.py      sensor fusion (8-state KF) + vision bridge to PX4
  nidar_nav/lidar_compass.py, scan_leveler_node.py   absolute yaw from walls, tilt-levelled scans
  nidar_nav/setpoint.py     carrot (position + velocity feed-forward + yaw) setpoints
  nidar_nav/flight_interface_node.py   PX4 Offboard take-off/land, carrot setpoints, RC takeover (Position mode)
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
| `/nidar/cmd/start`, `/nidar/cmd/rc_run`, `/nidar/cmd/abort`, `/nidar/cmd/rc`, `/nidar/cmd/estop` | operator commands (`std_msgs/Empty`) |
| `/scan_level` | gravity-levelled lidar scan (used by SLAM and the compass) |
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
| `r_hard` / `nidar_navigator.r_swept` / `path_min_clear` / `spin_min_clear` | 0.34 / 0.39 / 0.40 / 0.43 m | X500 V2 + 10" props: centre-to-wall limit / prop circle / corner clearance / room needed to spin. **Prop guards add to the reach – raise all four by the guard thickness** |
| `nidar_mission.camera_range` | 3.5 m | how far your YOLO reliably detects |
| `nidar_survivors.target_labels` | `[""]` (all) | YOLO class names that are survivors |
| `nidar_fusion.range_topic` | `/mavros/distance_sensor/rangefinder_pub` | check with `ros2 topic list \| grep distance` |
| `nidar_fusion.compass_enable` | true | lidar compass (absolute yaw) |
| `nidar_flight.control_mode` | carrot | carrot setpoints (`velocity` = old behaviour) |
| `nidar_flight.manual_mode` | POSCTL | PX4 mode for TAKE RC CONTROL |
| `nidar_gcs.port` | 8080 | ground-station port |

Sensor mounting offsets (lidar/camera position and lidar yaw) are launch arguments in
`src/nidar_nav/launch/sensors.launch.py` – measure your frame and set them.

## 9. Testing without the drone

On the laptop (Ubuntu 22.04 + ROS 2 Humble works too):
```bash
cd ~/nidar/src/nidar_nav && python3 -m pytest test -q          # 37 tests, no ROS needed
```
Full-mission dry run with fake sensors (real nodes, simulated lidar/VO/flow/PX4):
```bash
cd ~/nidar && source /opt/ros/humble/setup.bash && colcon build && source install/setup.bash
python3 tools/fake_world.py --cells 5 --fusion &               # fake world
for n in scan_leveler fusion navigator mission_manager survivor_localizer depth_safety gcs_server; do
  ros2 run nidar_nav $n --ros-args --params-file src/nidar_nav/config/nidar.yaml & done
# open http://localhost:8080 and press START
# stop everything afterwards:
pkill -f fake_world.py; pkill -f "lib/nidar_nav/"
```
Result in a 5×5 maze (VO with 2 % scale error, yaw drift and dropouts, gyro with 0.5°/s bias, noisy flow,
rangefinder spikes): 3/3 survivors in the correct grid boxes, returned and landed, 0 collisions, localisation
error 3 cm mean / 10 cm max, fused heading drift 2.2° max (24.9° with the compass switched off).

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
| Drone drifts in hover | check PX4 EV fusion (`EKF2_EV_CTRL`), `EKF2_EV_DELAY`, flow quality, and `/nidar/fusion/status` → `vision_ok` |
| Hover wobbles / oscillates | `EKF2_EV_DELAY` wrong (see section 4), or PX4 position gains too high (`MPC_XY_P`) |
| Heading slowly rotates | `/nidar/fusion/status` → `compass_ok` must be true in the maze; check `lidar_yaw` mounting offset |
| `compass_axis_learnt: false` | the lidar sees no straight walls at start (open area); it learns as soon as it does |

More detail (mounting, bench test, flight-test ladder): [`docs/SETUP.md`](docs/SETUP.md).

## 11. Status and known risks

**Verified:** algorithms (unit tests), node wiring and the full mission with fusion + lidar compass on simulated
sensors (ROS 2 Humble), against a mock PX4: Offboard take-off, carrot setpoints (position held fixed during a 4 s
spin while only the yaw target turned), and the RC takeover (switch to Position mode, setpoints stop), plus the
`nidar` launcher (build, device checks, URL).

**Not yet verified – needs the real drone:** visual odometry quality on the arena walls, PX4 external-vision fusion
on your firmware, MAVROS topic names on your setup, sensor driver arguments on Foxy, YOLO latency, all tuning.
Follow the bench test and flight-test ladder in `docs/SETUP.md` before the first autonomous flight.

**Open items:**
- X500 V2 in 1 m corridors: 0.196 m prop-to-wall gap each side when centred and aligned, 0.123 m while turning.
  Position hold must stay within ~10 cm; prop guards eat into this (add their thickness to the four clearances).
- Grid cell size: the brief doesn't give one; `cell_size: 1.0` is our default.
