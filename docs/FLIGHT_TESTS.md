# Flight tests: how to run them, what to expect, what we learned

Status as of **17 Dec 2026**. This page covers the two real-drone flight programs: the **square test** (navigation
accuracy) and **autonomous exploration** (the mission). It also covers checks before a flight, how to get the
logs afterwards, and the findings from the 16–17 Dec flights. Installing software and setting up PX4 is in
[SETUP.md](SETUP.md).

> No passwords are in this file. Ask the team for the Orin login.

---

## 1. The drone in one paragraph

X500 V2 frame with a Pixhawk 6X (PX4 1.14) and a Jetson Orin NX (ROS 2 Foxy). Indoors there is no GPS, so PX4 flies
on the **CAN optical-flow sensor and its rangefinder**. The flow sensor reads 0.13 m on the floor; it is back
in its original mounting place, and `EKF2_OF_POS_*` / `EKF2_RNG_POS_*` are 0. An **RPLidar S3** (mounted
rotated by π, `lidar_yaw = pi`) does three jobs:
- obstacle avoidance;
- SLAM mapping;
- removing the optical-flow drift.

One **IMX219** camera (the left camera, CAM1) runs YOLO human detection (TensorRT engine
`models/NIDAR_survivor_FINAL_stageB.engine`). The Orin power mode stays at **10 W**, for flight time.

| What | Where |
|---|---|
| Orin | `ssh holybro-nx@<orin-ip>` (on the test network: 172.16.61.138) |
| Pixhawk link | `/dev/ttyTHS0` at 921600 (TELEM2) |
| GCS (map, camera, survivors) | `http://<orin-ip>:8080` |
| Code the Orin actually runs | `~/nidar/install/nidar_nav/lib/python3.8/site-packages/nidar_nav/` |
| Source on the Orin | `~/nidar/src/nidar_nav/nidar_nav/` |

**Changed a Python file?** Copy it to *both* folders on the Orin; the installed copy is the one that runs. You can
also rebuild instead: `cd ~/nidar && colcon build --packages-select nidar_nav`.

### Services that run at power-up

- **`nidar-avoid`** (user service): lidar → PX4 collision prevention for RC flight in Position mode. The
  square test and explore scripts **stop it while they run and start it again when they end**. Commands:
  `systemctl --user status nidar-avoid`, and the same with `stop` or `start`.
- **`nidar-cam-rebind`** (system service): after a cold power-on the IMX219 often misses its boot probe, so there is
  no `/dev/video0`. This service retries for 10 minutes. Log: `journalctl -u nidar-cam-rebind`.

---

## 2. Before every flight

1. Battery charged, props on and tight, kill switch on the RC working.
2. Drone on the floor at the take-off point, **nose pointing where you want "forward"**.
3. RC on, **CH6 UP** (Position).
4. If you want human detection, check that the camera is there:
   ```bash
   ls /dev/video0          # must exist
   ```
   If it is missing, run `sudo systemctl restart nidar-cam-rebind` and wait about 30 s. If it is still missing,
   re-seat the ribbon or reboot the Orin. `explore.sh --lidar-coverage` now **refuses to start** without a camera,
   so you cannot fly a whole mission with no detection by accident. Add `--no-camera` to fly without one on
   purpose.
5. QGroundControl may stay open; the scripts don't need it closed.

**Taking over:** at any time, flip **CH6 UP**. The script stops commanding at once, and PX4 collision prevention
stays active.

---

## 3. Square test (navigation accuracy)

The drone flies a 1 m square clockwise (forward, right, back, left), turning 90° at each corner. It then comes
back over the take-off point and lands there.

```bash
~/nidar/scripts/square_test.sh --auto-arm              # arms itself when every pre-flight check is OK
~/nidar/scripts/square_test.sh                         # you arm in Position, then flip CH6 DOWN (Offboard)
~/nidar/scripts/square_test.sh --dry-run               # bench check, props off: OFFBOARD while DISARMED
```

| Option | Meaning |
|---|---|
| `--alt 0.87` | height above the take-off point (PX4 z). **0.87 gives 1.0 m on the rangefinder** (it reads 0.13 on the floor) |
| `--side 1.5` | side of the square in m (default 1) |
| `--speed 0.3` | m/s |
| `--line` | 1 m forward and back, no turns |
| `--no-turn` | square without turning (always facing forward) |
| `--no-avoid` | no obstacle avoidance |
| `--no-drift` | optical flow only, no lidar drift correction (SLAM still recorded for comparison) |
| `--r-swept 0.39` | avoidance bubble radius (default 0.44; 0.39 is the 7 Dec value) |

**What it does**
- **Lidar drift correction:** at hover it takes a *reference scan* (about 8 scans → a small grid).
  - Every scan after that is matched to the reference, giving PX4-frame → room position **and heading**.
  - A Kalman filter smooths the result, and the applied correction is rate-limited.
  - This replaced the old SLAM-based correction (see §6).
- **Corners:** after every leg and every turn, the drone holds until it is within 10 cm of the corner (3 s at most).
- **Landing:** OFFBOARD descent over the take-off point (0.30 m/s, then 0.15 m/s below 0.35 m). On touchdown
  (PX4 land detector) the script **disarms**. It **does not use AUTO.LAND** (§6).
- **Aborts** land where the drone is, in OFFBOARD. PX4 AUTO.LAND is used only when the flow position is lost.

**Output**
- `~/square_test_<time>.csv` on the Orin: setpoint, position, drift correction, `drift_yaw_deg`, `lidar_match`.
- The end of the run prints the applied and estimated heading correction and the scan-match counts.

---

## 4. Autonomous exploration (the mission)

The drone takes off and explores every reachable place inside the geofence:
- lidar frontiers on the live SLAM map;
- camera coverage, so every floor patch is looked at for people.

It marks people on the map, flies back, lines up on the take-off pad with the lidar, and lands.

### The command we use

```bash
~/nidar/scripts/explore.sh --alt 0.75 --fence 8 --lidar-coverage --narrow --auto-arm
```

- `--alt 0.75`: 0.75 m above the take-off point (PX4 height). The rangefinder will read about 0.88. For
  0.75 m *on the rangefinder*, use `--alt 0.62`.
- `--fence 8`: explore within 8 m of the take-off point.
- `--lidar-coverage`: this is the mode that works with our **single** IMX219.
  - It starts the camera picture (GCS + recording) and YOLO human detection.
  - Humans go on the map.
  - The drone flies to *look* at every floor patch.
  - The plain default camera mode needs **two** cameras (stereo, `/dev/video0` and `/dev/video1`). With only
    one camera it silently flies with no camera at all.
- `--narrow`: for **1 m wide gaps** (added 17 Dec).
  - The camera must see every floor patch from ≤ 1.5 m (default 3 m), so the drone flies *into* every gap and
    room instead of ticking it off from outside.
  - Paths keep 0.32 m from the map walls (default 0.34).
  - The "too close → land" limit is 0.38 m (default 0.42), just above the 0.377 m prop-tip circle.
    - **Why:** in the 1.05 m gap of the 17 Dec flight the nearest wall came to 0.41 m, already under the old
      limit.
  - Exploring takes longer with this option.
- `--auto-arm`: arms and takes off by itself as soon as every pre-flight check is OK. Without it, arm in
  Position mode and flip CH6 DOWN.

### Other options

| Option | Meaning |
|---|---|
| `--time 300` | seconds of exploring, then return (default 300) |
| `--flight 900` | whole flight time limit, take-off to landed (default 480); exploring stops in time to get home |
| `--speed 0.3` | cruise speed, m/s (default 0.5) |
| `--no-return` | land where exploration ends |
| `--no-face` | keep the take-off heading (no turning along the path) |
| `--clearance 0.42` | hard minimum, drone centre to wall, for braking (live lidar, X-frame shape) |
| `--cam-range 2.5` | how far the camera reliably finds a person (default 3.0) |
| `--cam-pitch 10.8` | camera tilt down in degrees (measured 16 Dec; measure again after touching the mount) |
| `--no-camera` | no camera, no detection (lidar frontiers only) |
| `--no-detect` | camera picture without human detection |
| `--no-record` | don't record |
| `--avoid-only` | no autonomy: only lidar → PX4 collision prevention for RC flight (what `nidar-avoid` runs) |

### What happens in flight

```
PREFLIGHT ─► CLIMB ─► EXPLORE ─► RETURN ─► ALIGN ─► DESCEND ─► DONE (disarmed)
```

1. **PREFLIGHT:** MAVROS, flow, lidar, SLAM map, self-mask and the height check (PX4 height on the floor =
   rangefinder). The GCS already shows the first goal.
2. **EXPLORE:** frontier goals and camera goals.
   - In 1 m corridors the drone does **not turn**. It needs 0.55 m of room to turn, so it keeps its heading
     and squares up to the walls.
   - It ends when everything reachable is mapped and seen, or at `--time` / low battery (30 %).
3. **RETURN** to the take-off point on the map.
4. **ALIGN** over the pad until the lidar position error is < 5 cm for 2 s (25 s at most).
5. **DESCEND** in OFFBOARD all the way to touchdown, then disarm (changed 17 Dec, see §6).
   - Below 0.30 m the lidar drift correction is **frozen**: near the floor the lidar sees the floor and the
     legs, and the correction jumped 0.67 m on 17 Dec.
   - **No AUTO.LAND.**

**Aborts** land **where the drone is**, in OFFBOARD with the same descent. Abort reasons:
- lidar lost or SLAM map lost;
- too close to something;
- too high, or outside the geofence;
- heading not followed;
- time-out.

PX4 AUTO.LAND is used only if the flow position becomes invalid, or the descent itself fails (tracking error,
or no touchdown within 30 s).

**Output (on the Orin)**
- `~/explore_<time>.csv`: the flight log.
- `~/explore_<time>_map.png` and `_survivors.csv`: the map with survivors #1, #2, …
- Recording in `~/flights/<date_time>/`:
  - camera mjpeg with detection boxes;
  - map pngs;
  - `state.jsonl`;
  - ROS bag;
  - every node's log in `logs/`.

**Watching a flight live:** open the GCS at `http://<orin-ip>:8080`. On the Orin you can also run
`tail -f ~/flights/<newest>/state.jsonl`, which gives the phase, battery, explored m² and survivors twice per
second.

---

## 5. After the flight

```bash
# laptop: fetch the newest recording and make the mp4 (camera with boxes | map | mission state)
scripts/flight_video.py holybro-nx@<orin-ip>
scripts/flight_video.py holybro-nx@<orin-ip> --all        # every flight that has no video yet
```

**PX4 logs (.ulg)**
- The drone must be **disarmed**, and `nidar-avoid` stopped (it holds the serial port).
- Download with QGroundControl (Analyze Tools → Log Download), or over MAVLink from the Orin.
- Start `nidar-avoid` again afterwards.

---

## 6. What we learned (16–17 Dec 2026)

1. **PX4's heading is wrong indoors.**
   - The compass, near the steel and the net arena, pulls the heading **10–33° per 50 s flight**.
   - The raw gyro (sensor_combined, integrated) and lidar scan matching agree within about 2°.
   - So the lidar must correct the **heading** as well as the position.
   - Don't judge this from `vehicle_angular_velocity`: it contains the EKF's compass-influenced bias.
2. **The old SLAM-based square correction made things worse.**
   - It took its reference on the ground, so it jumped 0.25–0.3 m at take-off.
   - It corrected only the position of the first corner, not the heading.
   - It froze above 0.5 m.
   - Replaced by the hover reference scan (`nidar_nav/ref_scan.py`). Run 14: 413 matches accepted, 1 rejected;
     heading −27.7° corrected; turns within 3° of the room; corners within 0.08 m after a leg.
3. **PX4 AUTO.LAND without GPS lands towards PX4's local origin.**
   - If the flow position drifted before arming, AUTO.LAND slides sideways while coming down: 0.74 m at
     0.6 m/s in log 123.
   - Both scripts now land in OFFBOARD to touchdown and disarm themselves.
4. **Drift while turning (0.2–0.4 m), cause not yet known.**
   - The motors are not saturated (max 1719 of 1900), and the drift doesn't fit a consistent sensor offset.
   - PX4 logs the flow at only 2 Hz. A high-rate logging profile (`SDLOG_PROFILE`) would be needed to find it.
   - The square test now settles on each corner after a turn: 0.22–0.36 m off before settling.
5. **Flow only (`--no-drift`) drifts less at take-off (0.06 m) but the heading goes 33° wrong.** The flow
   sensor alone cannot see heading errors.
6. **The IMX219 camera drops out after some cold boots.**
   - On 17 Dec 15:13 a whole exploration flew with no camera.
   - `explore.sh` now stops at start if the camera is missing.
7. **Explore, 17 Dec 15:13:** 170 m² mapped.
   - It flew through the 1.05 m centre gap.
   - It did **not** enter the 1 m gap beside the lower wall: that floor already counted as "seen" from 3 m away.
     Hence `--narrow`.
   - 21 frontiers were left unreachable. They are outside the net, which is closed on the map.

---

## 7. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ERROR: no camera (/dev/video0 missing)` | IMX219 missed its boot probe: `sudo systemctl restart nidar-cam-rebind`, re-seat the ribbon, or reboot. `--no-camera` to fly without |
| No picture on the GCS during a run | check `/dev/shm/camera_view.log` (`stereo up … 15 fps` expected); the camera must exist **before** the script starts |
| Script waits, never READY | the pre-flight report (every 2 s) names the failing item: flow, height check, lidar, SLAM map |
| `height check failed` | PX4 height on the floor ≠ rangefinder: wait for the EKF, or reboot the Pixhawk |
| `lidar lost` right after arming | lidar USB / power; check `/dev/rplidar` |
| `no room to turn (nearest wall 0.45 < 0.55)` | normal in narrow places: the heading is held, the drone squares up to the walls |
| `N frontier(s) left that no path … reaches` | those places are closed, or too narrow for the planning clearance (`--narrow` lowers it) |
| Drone slides sideways while landing | it was AUTO.LAND (old code, or a flow-invalid abort). Current code lands in OFFBOARD |
| Pixhawk log download fails | drone must be disarmed and `nidar-avoid` stopped |

## 8. Tests (laptop, ROS 2 Humble)

```bash
cd ~/nidar && source /opt/ros/humble/setup.bash && source install/setup.bash
PYTHONPATH=src/nidar_nav:$PYTHONPATH python3 -m pytest -q src/nidar_nav/test
```

| Test file | Covers |
|---|---|
| `test_square_landing.py` | square test landing |
| `test_explore_landing.py` | explore landing: offboard to touchdown, correction frozen near the floor, aborts land in place |
| `test_ref_scan.py` | the reference-scan lidar correction |
| `test_square_scan.py` | lidar seen in every phase; drift errors don't break avoidance |
