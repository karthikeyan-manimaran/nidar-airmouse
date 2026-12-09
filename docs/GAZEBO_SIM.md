# NIDAR in Gazebo: PX4 SITL + the full NIDAR stack

`sim/gazebo/run_gazebo_sim.sh` flies the complete exploration mission in a 3D Gazebo copy of the
competition arena. It uses the same ROS 2 nodes that run on the Orin and PX4 itself in place of the
Pixhawk. The drone auto-arms, climbs to 1 m, explores every corridor and room, looks for the mannequins
with the YOLO detector, flies home and precision-lands on the take-off pad. You watch it in the Gazebo
window and in the GCS (http://localhost:8080). At the end you get a video and a result summary.

The 2D mock simulator (`sim/run_sim.sh`) is still the quick check (seconds to start, no GPU). Gazebo is
the realistic one: real PX4 flight control and EKF, optical flow from rendered images, a ray-traced lidar,
a rendered camera for YOLO, and collisions. If a propeller touches a wall, the drone crashes.

## What is simulated

| On the drone | In Gazebo |
|---|---|
| Holybro X500 V2, 10" props | PX4's `x500` model (props 0.39 m from the centre; real 0.377 m) |
| Pixhawk 6X, PX4 1.14.3 | PX4 SITL (`~/PX4-Autopilot`, built `px4_sitl_default`), lockstep with Gazebo |
| HereFlow optical flow + rangefinder, no GPS | PX4 airframe 4021 `gz_x500_flow`: flow camera + LW20 rangefinder, GPS off |
| RPLidar S3 on top | 360° `gpu_lidar`, 1440 beams, 10 Hz, 0.15–25 m, 1 cm noise, frame `laser` (0° = nose) |
| IMX219 camera, 30° down | camera 1280×720, 73° HFOV, 10 Hz, tilted 30° down, at the nose |
| Orin NX | this laptop: same nodes, all on the simulator clock (`use_sim_time`) |
| Arena | same generator as the mock (`sim/arena.py`): 2×2 m rooms, 1 m corridors, 1 cm partitions 2.44 m high, textured floor |
| Survivors (mannequins) | Gazebo Fuel "Rescue Randy" (lying + sitting), same places as in the mock for that seed |

A camera 2.6 m behind and above the drone, and one above the arena, film the run for the video.
The stack never uses them.

## One-time setup (Ubuntu 22.04)

1. **ROS 2 Humble and the NIDAR workspace**
   ```bash
   cd ~/nidar && colcon build --symlink-install
   ```
2. **Gazebo Harmonic + the ROS bridge for Humble** (`packages.osrfoundation.org` apt source):
   ```bash
   sudo apt install gz-harmonic ros-humble-ros-gzharmonic
   ```
3. **PX4 SITL.** Clone into `~/PX4-Autopilot`, or set `PX4_DIR` to another path:
   ```bash
   git clone --recursive https://github.com/PX4/PX4-Autopilot.git ~/PX4-Autopilot
   cd ~/PX4-Autopilot && bash Tools/setup/ubuntu.sh --no-nuttx && make px4_sitl
   ```
   `make px4_sitl` also builds the Gazebo plugins, including the optical-flow sensor. Building can stop
   with a message that Gazebo is not running; that is fine.
4. **MAVROS**
   ```bash
   sudo apt install ros-humble-mavros ros-humble-mavros-extras
   sudo /opt/ros/humble/lib/mavros/install_geographiclib_datasets.sh
   ```
5. **slam_toolbox**
   ```bash
   sudo apt install ros-humble-slam-toolbox
   ```
   *Without sudo:* unpack it into `~/nidar_sim_deps/root`. `sim/gazebo/env.sh` picks it up from there.
   ```bash
   mkdir -p ~/nidar_sim_deps/debs && cd ~/nidar_sim_deps/debs
   apt download ros-humble-slam-toolbox libceres2 libgoogle-glog0v5 libspqr2 libcholmod3 libcxsparse3 \
       libamd2 libcamd2 libccolamd2 libcolamd2 libsuitesparseconfig5 libmetis5
   for f in *.deb; do dpkg -x "$f" ~/nidar_sim_deps/root; done
   ```
6. **Survivor detector.** Run `pip install ultralytics` and put the team model at
   `~/nidar/models/NIDAR_survivor_FINAL_stageB.pt` (it is not in git). Without it, run with `--no-yolo`:
   the drone still explores and covers every room with the camera, but nothing detects survivors.
   *Without pip:* a copy of the Python packages in `~/nidar_sim_deps/pylib` is used automatically.
7. **Mannequin models** (Gazebo Fuel, CC-BY 4.0, Open Robotics). Download them once:
   ```bash
   gz fuel download -u "https://fuel.gazebosim.org/1.0/OpenRobotics/models/Rescue Randy"
   gz fuel download -u "https://fuel.gazebosim.org/1.0/OpenRobotics/models/Rescue Randy Sitting"
   ```

## Run it

```bash
cd ~/nidar
sim/gazebo/run_gazebo_sim.sh                       # 15 x 15 m arena, Gazebo window, video at the end
```

| Option | Meaning |
|---|---|
| `--size 9 --seed 5` | smaller arena (12 rooms instead of 42), much quicker; any size/seed gives the same layout as the mock |
| `--flight 1500` | whole flight limit in simulated seconds (default 1500 = 25 min; the full 15 m arena takes ~19 min); exploring stops in time to fly home and land |
| `--headless` | no Gazebo window (faster; the GCS and the video still work) |
| `--view top` | Gazebo window camera: `top` follows the drone from 8 m straight above (default; walls never hide it), `arena` shows the whole arena from above, `chase` follows behind the drone |
| `--keep` | leave Gazebo and the GCS open after landing, so you can look around; Ctrl-C closes them |
| `--no-yolo` | no survivor detector |
| `--no-video` | no video recording |

**Unattended runs with a watchdog** (ends a run when Gazebo freezes or the drone is stuck, so the next can
start; the video and results are still written):

```bash
setsid sim/gazebo/run_gazebo_sim.sh --flight 1500 & python3 sim/gazebo/watchdog.py --pid $!
```

Run it with nothing else flying on the same ROS domain. `env.sh` uses `ROS_DOMAIN_ID=42` unless you set
another, for example `ROS_DOMAIN_ID=77 sim/gazebo/run_gazebo_sim.sh`. Keep it away from the real drone's.

**What happens, in order** (each step is printed with `[gazebo-sim]`):

1. `make_world.py` writes the world for that size/seed into `sim/gazebo/generated/`.
2. The Gazebo server starts, then the Gazebo window. It first shows the whole arena from the south. Once
   PX4 has put the drone on the pad, the view follows the drone from behind and above (PX4's camera
   follow). Scroll to zoom. To look around freely, right-click the drone in the window or in the
   entity tree and choose to stop following.
3. PX4 SITL starts with the NIDAR drone on the take-off pad. With no RC in the simulation, the script
   sets `COM_RC_IN_MODE 4`, `NAV_RCL_ACT 0`, `NAV_DLL_ACT 0`, `COM_RCL_EXCEPT 4`, `COM_OBL_RC_ACT 1`,
   `COM_ARM_WO_GPS 1`, `MPC_XY_VEL_MAX 1.0` and `COM_DISARM_PRFLT 60`.
4. The ROS bridge (`bridge.yaml`) and the NIDAR stack start: MAVROS, scan leveler, slam_toolbox, GCS,
   YOLO + survivor localizer, video recorder.
5. The explore node runs its pre-flight checks, waits until it has learned its lidar self-mask, then
   switches to OFFBOARD and arms (`auto_arm`, simulation only). On the real drone the pilot arms and flips
   CH6.
6. Mission: CLIMB → EXPLORE → RETURN → precision landing. Progress lines (goals, survivors, phases) are
   printed. On the GCS page you see the live map, the camera with YOLO boxes and the survivor list.
7. After landing the recorder writes the video, and the script prints the `RESULT` lines and closes
   everything (unless `--keep`).

On a 16-core laptop with an Intel iGPU the simulation runs at about 0.6–0.75× real time. All times in
the results are simulated time.

## Results and files

Everything goes to `sim/gazebo/out/<date_time>/`:

| File | What |
|---|---|
| `nidar_gazebo.mp4` | the video: arena from above with the true path (green), the drone's own estimate (orange), the planned path and survivors; on the right the drone camera with YOLO boxes, the chase camera and the mission status |
| `result.txt` | the `RESULT` lines: flight time, survivors found (with position error), false reports, own-position error vs truth, PX4 flow-only error, landing error, closest prop tip to a wall |
| `explore_*_map.png`, `explore_*_survivors.csv` | the mission report the drone writes (same as on the Orin) |
| `explore_*.csv` | the 20 Hz flight log of the explore node (setpoints, pose, drift correction, clearance) |
| `explore.log`, `survivors.log`, `yolo.log`, `slam.log`, `mavros.log`, `px4.log`, `gz_server.log` | logs of each part |
| `truth.json` | the arena: walls, rooms, survivors, start |
| `map_compare.png`, `slam_map.npz` | the drone's final map against the true arena: mapped floor green, unmapped blue, true walls grey, misplaced wall cells red, true track yellow. `result.txt` adds `RESULT map coverage` (% of the floor mapped, rooms mapped / entered) and `RESULT map accuracy` (wall cells vs true walls). Offline: `python3 sim/gazebo/compare_map.py <out dir>` |
| `plans/` | every plan's inputs (`NIDAR_EXPLORE_DEBUG`), for offline analysis; ~250 MB per run, delete when done |
| `watchdog.txt` | why the watchdog ended the run, if it did |

PX4's own flight log (`.ulg`) is in `~/PX4-Autopilot/build/px4_sitl_default/rootfs/log/<date>/`. Open it in
https://review.px4.io or with `pyulog`. It also has the true pose (`vehicle_local_position_groundtruth`).

"Closest prop tip to a wall" below 0 cm means a propeller touched a wall. In Gazebo that usually ends in a
crash.

## Stop and clean up

Ctrl-C in the terminal stops everything. If something was left running (for example after closing the
terminal):

```bash
pkill -f "gz sim"; pkill -f px4_sitl_default/bin/px4; pkill -f "ros2 run"
```

The script refuses to start while Gazebo or PX4 SITL is still running.

## How it differs from the real drone

- **PX4 version:** SITL is PX4 `main` (1.18 dev); the Pixhawk runs 1.14.3. Same flow-only EKF setup
  (airframe 4021 = no GPS).
- **No RC and no pilot:** auto-arm in the explore node (`-p auto_arm:=true`) and the RC/datalink failsafes
  are switched off. On the drone: arm in Position mode, then CH6 → OFFBOARD; CH7 is the kill switch.
- **Lidar mounting:** in Gazebo 0° is the nose (`lidar_yaw:=0.0`); on the drone sllidar's 0° points
  backwards (`lidar_yaw` = π, the default).
- **One camera:** there is no stereo visual odometry in Gazebo (`/nidar/vo/velocity` stays silent). The
  drift fusion uses lidar scan matching + SLAM only, which is also the drone's fallback.
- **Mannequins:** Rescue Randy is a grey rescue dummy, not the competition mannequins. Detection rates
  in Gazebo say little about the real ones. `scripts/eval_survivor_model.py` on real photos is the test
  for that.
- **Physics:** Gazebo's flow, IMU and wind are cleaner than reality, and the props only collide as thin
  bars. A run that passes here can still fail on the drone, but one that fails here will almost
  certainly fail there too.

## What the Gazebo runs changed in the stack

The first Gazebo flights crashed in the 1 m entry corridor. The 2D mock could not show this: its
position control and SLAM walls are perfect. Each run below was compared with the arena it flew in
(`compare_map.py`) and the stack tuned. These changes are in the stack and are active on the real
drone too, unless marked "sim only".

**Heading (the root of most crashes)**
- **Magnetometer off, heading from the lidar.** With PX4's default magnetometer fusion, EKF2 switched
  from heading to 3D mag fusion in flight and the heading jumped 8° at once. Gyro-only, it drifted
  13° in 11 min. Both times slam_toolbox, seeded with that heading, inserted rotated scans and the map
  broke. Now `EKF2_MAG_TYPE=5` (off) and `EKF2_EV_CTRL=8` (external-vision yaw only). `explore_node`
  (`ev_yaw`) sends PX4 its own heading corrected by the lidar drift filter on `/mavros/vision_pose/pose`;
  the heading correction stays below 1°. **Set the same two parameters on the Pixhawk** (and
  `EKF2_EV_NOISE_MD=1`, `EKF2_EVA_NOISE=0.05`).
- **Turning needs room** (`turn_clear` 0.55 m, hysteresis 0.05 m). A turn sweeps the prop tips round
  the full 0.377 m circle and smears the flow position. The heading changes only while no lidar return
  is closer than 0.55 m, so never in a 1 m corridor. There the drone keeps its heading and only squares
  up slowly to the walls (half `yaw_rate`, when more than 8° off).
- **Faces where it flies, turning only when stopped** (`face_travel`, `face_deadband` 20°). The nose
  (camera) turns along the path, so it looks into each room it flies into. It stops, turns in place,
  then flies, and ignores heading changes under 20°. While flying, the camera no longer chases unseen
  floor (`gaze_fly` off): in run 5 that swung it 0 → 150 → 0 → −160°.
- **Camera viewpoints only where the drone can turn** (`view_turn` = `turn_clear` + 5 cm). A viewpoint in
  a 1 m corridor cannot turn the camera into the room behind a door (run 12 missed 2 mannequins that
  way). Viewpoints are now inside rooms.

**Corridors and planning**
- **Braking with the real X-frame shape.** Braking and the wall push used a 0.42 m circle, which left
  7.5 cm per side in a 0.99 m corridor and stopped the drone at every corridor entrance. They now use
  4 prop discs + hub (`motor_xy`, `prop_r`, `hub_r`), grown by the same margin. Squared up to the
  walls, the props reach 0.30 m sideways.
- **Planning radius** `plan_r_hard` 0.34 m (on the SLAM map + live lidar). With 0.38 m a few cm of wall
  error closed 1 m corridors and the way home (run 11).
- **SLAM loop closures limited to ±1 m** (`slam_toolbox.yaml`). Rooms and doors repeat every 2 m; with a
  3 m / 8 m search slam_toolbox closed loops onto the look-alike section 2 m away (run 9).
- **No path home:** first a fresh lidar scan only, then the SLAM map only, and land in place only after
  30 s (it used to land after 10 s).
- **Blocked lidar-contact viewpoints** are not chosen again (the drone hovered 4 min on one, run 6).
- **Self-mask** (legs, cables) learned from the median of many scans; auto-arm waits for it.

**Survivors**
- **One marker per mannequin.** A far view puts a mannequin 0.5–1.6 m off; the close views then made
  a second and third "survivor" and used up `max_survivors` (run 8: 6 markers on 2 mannequins). Now
  positions are weighted by 1/range², the merge distance is 1.2 m (wider for far views), and tracks
  that drift together are merged.
- **Camera height from the rangefinder.** The floor cue (box bottom → floor) used the camera's map-frame
  height. slam_toolbox is 2D: its map→odom cancels the flight height, so the camera sat at ~0 m and every
  range came out ~3× too short (run 14: median −1.15 m). Now the camera height is the median of the
  downward rangefinder over 2 s + `rng_cam_dz` (camera above the rangefinder; sim 0.07 m, **measure it on
  the drone**). MAVROS on Humble publishes `/mavros/rangefinder_pub`, Foxy `/mavros/distance_sensor/...`:
  the localizer listens to both.
- **Not behind a wall.** A mannequin seen through a door has its near part hidden by the frame, so the
  floor range is too long. Estimates more than 0.3 m beyond the lidar's free range on that bearing are
  dropped.
- **No lidar ranging of survivors** (`use_lidar: false`). At ~1 m flight height the lidar plane passes over
  lying (0.36 m) and sitting (0.73 m) mannequins and only hits the wall behind (run 18: 0.88 m median
  error with it, 0.41 m without).

**Height**
- **Barometer above 0.3 m** (`EKF2_RNG_A_HMAX=0.3`). PX4's "conditional" rangefinder height assumes a flat
  floor: over a 0.5 m box it climbed to 1.5 m, then dropped to 0.55 m (run 14). Below 0.3 m (take-off,
  landing on the pad) the rangefinder is still used. **Set this on the Pixhawk too.** The flight height
  now wanders ±15 cm.

**Camera coverage**
- **Every unseen floor patch gets a viewpoint.** A mannequin in the middle of a 2 × 2 m room had none:
  the turnable cells (0.6 m clear) were right next to it and a 1 m corridor has none, so the patch was
  skipped and "everything seen" was declared (run 19 missed 2 sitting mannequins). Now such a patch gets a
  goal INSIDE it (its most open cell); the drone faces where it flies, so the camera sweeps the room on
  the way in. These fly-in goals come last, after all frontiers and normal camera goals (first tried
  before them in run 20: it ran out of time at 80 %).
- **A failed viewpoint no longer drops its patch.** Viewpoints already visited are excluded before one is
  chosen, so the patch gets the next one.

**Flying through 1 m openings**
- **Corners: reach the corner first** (`corner_leash` 0.08 m). With 0.35 m of carrot lag the drone cut a
  corridor → door corner by 0.2 m (prop 0.9 cm from the door frame, run 18).
- **Square up before going on** (`square_hold` 15°). With no room to turn and the frame rotated 35° the
  props reach 0.37 m sideways instead of 0.30 m (prop touched a corridor wall, run 20). Now it stops and
  squares up first.
- **Return time** (`return_speed` 0.15 m/s, measured 0.16): with 0.30 the 25 min limit ran out during
  the precision landing (run 21; PX4 landed it 13 cm from the pad).

**Exploration end**
- **"Done" is confirmed on the SLAM map alone.** Optical flow can miss a jolt; the lidar fusion catches up
  ~1 s later. For that second the live scan is drawn ~25 cm off and can close a 1 m corridor in the plan:
  run 15 declared exploration complete at 37 %. Now a "done" from the live scan is re-planned on the map
  only; if the map has a goal, exploration goes on (capped at 4 overrides without new area).

**Sim only:** Gazebo and ROS run on loopback (`GZ_IP=127.0.0.1`, `ROS_LOCALHOST_ONLY=1`): a Wi-Fi drop
broke Gazebo's discovery mid-run and the sensors stopped (run 17). The "lying" mannequins really lie now
(the Fuel mesh is a standing T-pose; until run 17 they stood 1.8 m tall and run 16 flew into an arm).
YOLO limited to 4 CPU threads (it took 6+ cores and slowed Gazebo); a watchdog
(`watchdog.py`) ends a run when Gazebo freezes or the drone stays within 0.7 m for 120 s while
exploring.

### Results so far (15 × 15 m arena, 42 rooms, default seed 3)

| Run | Change | Mapped | Survivors | Landed | Notes |
|---|---|---|---|---|---|
| 8 | magnetometer off | 79 m² | 2/6 (6 markers) | 0.00 m | stopped at every 1 m corridor |
| 9 | X-frame braking, merge | 95 m² | 2/6 | 1.38 m | SLAM aliasing jump 2.2 m |
| 10 | loop closure ±1 m | 72 % | 2/6 | 4.7 m | gyro heading drift 13° → map broke |
| 11 | lidar heading → PX4 | 31 % | 0/6 | 10.4 m | 1 m corridors closed for the planner |
| 12 | plan radius 0.34 m | **99 %, 42/42 rooms** | 4/6, 1 false | **0.03 m** | first complete mission, 18.8 min |
| 13 | camera viewpoints in rooms | 99 %, 42/42 | 3/6, 2 false | 0.01 m | prop tip 1.1 cm from a wall |
| 14 | image-time TF for survivors | 99 %, 42/42 | 3/6, 3 false | 0.03 m | ranges 3× short (found: map-frame height) |
| 15 | baro height, rangefinder camera height | 37 % | 1/6 | 0.01 m | live scan 25 cm off for 2 s → "done" too early |
| 16 | "done" confirmed on the map | 37 % | 3/6, 0 false | crash | flew into a standing "lying" mannequin |
| 17 | mannequins really lying | 17 % | 1/6 | crash | Wi-Fi dropped → Gazebo discovery broke |
| 18 | loopback only | **100 %, 42/42** | **6/6, 0 false** | **0.02 m** | 18.0 min; survivors 18–94 cm off; prop tip 0.9 cm |
| 19 | corner leash, no lidar ranging | 100 %, 42/42 | 4/6, 0 false | 0.02 m | prop 5.3 cm; 2 room-centre mannequins never looked at |
| 20 | fly-in camera goals (first) | 80 % | 5/6, 0 false | 0.03 m | out of time; prop −1 cm (rotated in a corridor) |
| 21 | fly-in last, square up first | **100 %, 42/42** | **6/6, 0 false** | 0.13 m | prop 5.2 cm; time ran out in the landing → `return_speed` 0.15 |
| 22 | `return_speed` 0.15 | **100 %, 42/42** | **6/6, 0 false** | **0.04 m** | 24.4 min, precision landing; prop 4.3 cm; survivors 13–87 cm off; position 11 cm mean |

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Gazebo or PX4 SITL is already running` | run the cleanup command above |
| `PX4 SITL not built` | `cd ~/PX4-Autopilot && make px4_sitl` |
| `slam_toolbox missing` | setup step 5 |
| no mannequins in the world / `make_world.py` stops | setup step 7 |
| `no survivor detector` | setup step 6, or run with `--no-yolo` |
| Gazebo window black or very slow | run `--headless` and watch the GCS; the Intel iGPU renders the sensors and the window at the same time |
| drone never takes off (`NOT READY` repeated in `explore.log`) | the pre-flight line says what is missing: flow position, SLAM map or MAVROS link. Check `px4.log` for `Ready for takeoff` and `mavros.log` for the connection |
| video is large / not playable in a browser | without ffmpeg it is saved as MPEG-4 Part 2; play it in VLC or `ffmpeg -i nidar_gazebo.mp4 -c:v libx264 out.mp4` |

Files: `sim/gazebo/run_gazebo_sim.sh` (launcher), `env.sh` (paths), `make_world.py` (arena → SDF),
`models/nidar_x500/` (the drone), `bridge.yaml` (Gazebo → ROS topics), `record_video.py` (video +
results).
