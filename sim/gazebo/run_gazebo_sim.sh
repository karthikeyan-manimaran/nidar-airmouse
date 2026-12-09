#!/bin/bash
# =============================================================================
#  NIDAR exploration mission in GAZEBO (PX4 SITL + the real NIDAR ROS 2 stack).
#  See docs/GAZEBO_SIM.md.
#
#    sim/gazebo/run_gazebo_sim.sh                     15 x 15 m arena, Gazebo GUI, video at the end
#    sim/gazebo/run_gazebo_sim.sh --size 9 --seed 5   smaller arena (quicker on a laptop)
#    sim/gazebo/run_gazebo_sim.sh --headless          no Gazebo window
#    sim/gazebo/run_gazebo_sim.sh --no-yolo           no survivor detector (lidar + coverage only)
#    sim/gazebo/run_gazebo_sim.sh --flight 1500       whole flight limit in s (default 1500 = 25 min; the 15 m arena takes ~19)
#    sim/gazebo/run_gazebo_sim.sh --keep              leave Gazebo + GCS open after the mission (Ctrl-C ends)
#    sim/gazebo/run_gazebo_sim.sh --view arena        Gazebo window: top (follow the drone from 8 m above,
#                                                     default) | arena (whole arena from above) | chase
#
#  Same software as on the drone: MAVROS -> PX4 (airframe 4021: optical flow + rangefinder, NO GPS),
#  scan_leveler + slam_toolbox (map, flow-drift correction), explore (frontiers + camera coverage +
#  lidar/SLAM drift fusion), YOLO survivor detector + survivor localizer, GCS at http://localhost:8080.
#  Gazebo replaces the hardware: X500 + flow + rangefinder, 360 deg lidar, camera tilted 30 deg down.
#  Output: sim/gazebo/out/<time>/ (logs, video nidar_gazebo.mp4, map report, survivors csv)
# =============================================================================
set -e
GZ_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
SIZE=15; SEED=3; GUI=1; YOLO=1; FLIGHT=1500; VIDEO=1; KEEP=0; VIEW=top
while [ $# -gt 0 ]; do
  case "$1" in
    --size) SIZE="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --headless) GUI=0; shift ;;
    --no-yolo) YOLO=0; shift ;;
    --no-video) VIDEO=0; shift ;;
    --flight) FLIGHT="$2"; shift 2 ;;
    --keep) KEEP=1; shift ;;
    --view) VIEW="$2"; shift 2 ;;
    -h|--help) sed -n 2,19p "$0"; exit 0 ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
done
source "$GZ_DIR/env.sh"
WORLD=nidar_arena
STAMP=$(date +%Y%m%d_%H%M%S)
OUT="$GZ_DIR/out/$STAMP"; mkdir -p "$OUT"
export ROS_LOG_DIR="$OUT/roslog"
# everything on loopback: a Wi-Fi drop mid-run broke Gazebo's multicast discovery ("Network is
# unreachable") -> sensors stopped -> crash (run 17).  The GCS web page (HTTP) is not affected.
export GZ_IP=127.0.0.1 ROS_LOCALHOST_ONLY=1
SHARE="$NIDAR_WS/install/nidar_nav/share/nidar_nav/config"
fl() { awk "BEGIN{printf \"%.3f\", $1}"; }
say() { echo "[gazebo-sim] $*"; }

if pgrep -f "[g]z sim" >/dev/null || pgrep -f "[b]in/px4 -d" >/dev/null || pgrep -f "[_]_node:=nidar_" >/dev/null \
   || pgrep -f "[m]avros_node" >/dev/null; then
  say "Gazebo, PX4 SITL or NIDAR nodes are already running - stop them first:"
  say "  pkill -f 'gz sim'; pkill -f 'bin/px4 -d'; pkill -f '__node:=nidar_'; pkill -f mavros_node"
  exit 1
fi
[ -x "$PX4_DIR/build/px4_sitl_default/bin/px4" ] || { say "PX4 SITL not built: cd $PX4_DIR && make px4_sitl"; exit 1; }
ros2 pkg prefix slam_toolbox >/dev/null 2>&1 || { say "slam_toolbox missing - see docs/GAZEBO_SIM.md (setup)"; exit 1; }

PIDS=()
descendants() { local c; for c in $(pgrep -P "$1" 2>/dev/null); do echo "$c"; descendants "$c"; done; }
cleanup() {
  set +e
  say "stopping ..."
  local all=() p
  for p in "${PIDS[@]}"; do all+=("$p" $(descendants "$p")); done   # `ros2 run` wrappers AND their nodes
  [ ${#all[@]} -gt 0 ] && kill -INT "${all[@]}" 2>/dev/null
  pkill -INT -f "[p]x4_sitl_default/bin/px4" 2>/dev/null
  sleep 2
  [ ${#all[@]} -gt 0 ] && kill -9 "${all[@]}" 2>/dev/null
  pkill -9 -f "[p]x4_sitl_default/bin/px4" 2>/dev/null
  pkill -9 -f "[g]z sim" 2>/dev/null
  wait 2>/dev/null
  return 0
}
trap cleanup EXIT

# 1. world (same arena as the 2D mock simulator for this size / seed)
python3 "$GZ_DIR/make_world.py" --size "$SIZE" --seed "$SEED" --name $WORLD | tee "$OUT/world.txt"
cp "$GZ_DIR/generated/$WORLD.json" "$OUT/truth.json"
read SX SY SYAW < <(python3 -c "import json; d=json.load(open('$OUT/truth.json')); print(d['start'][0], d['start'][1], d['start_yaw'])")

# 2. Gazebo server (+ GUI window)
gz sim -r -s "$GZ_DIR/generated/$WORLD.sdf" > "$OUT/gz_server.log" 2>&1 &
PIDS+=($!)
for i in $(seq 60); do gz topic -l 2>/dev/null | grep -q "/world/$WORLD/clock" && break; sleep 1; done
if [ $GUI -eq 1 ]; then
  gz sim -g > "$OUT/gz_gui.log" 2>&1 &
  PIDS+=($!)
  say "Gazebo GUI opened"
  # GUI camera, --view arena: the whole arena straight from above (top and chase follow the drone: PX4
  # sets that up when it spawns the model, below).  Drag / scroll in the window to change it.
  [ "$VIEW" = arena ] && ( read CX CY CZ QX QY QZ QW < <(python3 -c "
import math; S = $SIZE; p, y = math.radians(89), math.pi / 2
print(S / 2, S / 2 - 0.02 * S, 1.45 * S, -math.sin(p / 2) * math.sin(y / 2), math.sin(p / 2) * math.cos(y / 2),
      math.cos(p / 2) * math.sin(y / 2), math.cos(p / 2) * math.cos(y / 2))")
    for i in $(seq 60); do gz service -l 2>/dev/null | grep -q "^/gui/move_to/pose$" && break; sleep 1; done
    sleep 2
    gz service -s /gui/move_to/pose --reqtype gz.msgs.GUICamera --reptype gz.msgs.Boolean --timeout 3000 \
       --req "pose: {position: {x: $CX, y: $CY, z: $CZ}, orientation: {x: $QX, y: $QY, z: $QZ, w: $QW}}" \
       >> "$OUT/gz_gui.log" 2>&1 ) &
fi

# Gazebo window camera: top = follow the drone from 8 m above (walls never hide it), chase = behind it
case "$VIEW" in
  top)   FOLLOW="PX4_GZ_FOLLOW_OFFSET_X=-0.6 PX4_GZ_FOLLOW_OFFSET_Y=0.0 PX4_GZ_FOLLOW_OFFSET_Z=8.0" ;;
  chase) FOLLOW="PX4_GZ_FOLLOW_OFFSET_X=-2.5 PX4_GZ_FOLLOW_OFFSET_Y=-2.5 PX4_GZ_FOLLOW_OFFSET_Z=3.5" ;;
  *)     FOLLOW="PX4_GZ_NO_FOLLOW=1" ;;
esac
# 3. PX4 SITL: airframe 4021 (x500 + optical flow + rangefinder, GPS off) with the NIDAR model
# EKF2_MAG_TYPE=5: magnetometer off, as on the real drone indoors (README section 4).  With PX4's
# default (auto) EKF2 switched heading -> 3D mag fusion in flight and the heading jumped 8 deg
# (Gazebo 15 m run, 2026-12-08): SLAM mis-registered and closed the corridors.  The heading is
# gyro-only; the lidar drift filter corrects it.  Needs a reboot -> set at boot (PX4_PARAM_*).
# EKF2_EV_CTRL=8: external-vision YAW only - explore_node sends PX4's heading corrected by the lidar
# drift filter (gyro-only it drifted 13 deg in 11 min, run 10, and SLAM inserted rotated scans).
( cd "$PX4_DIR/build/px4_sitl_default" && \
  env PX4_SYS_AUTOSTART=4021 PX4_SIM_MODEL=gz_nidar_x500 PX4_GZ_MODELS="$GZ_DIR/models" PX4_GZ_WORLD=$WORLD \
  PX4_GZ_MODEL_POSE="$SX,$SY,0.05,0,0,$SYAW" $FOLLOW PX4_PARAM_EKF2_MAG_TYPE=5 \
  PX4_PARAM_EKF2_EV_CTRL=8 PX4_PARAM_EKF2_EV_NOISE_MD=1 PX4_PARAM_EKF2_EVA_NOISE=0.05 \
  PX4_PARAM_EKF2_RNG_A_HMAX=0.3 "$PX4_DIR/build/px4_sitl_default/bin/px4" -d > "$OUT/px4.log" 2>&1 ) &
PIDS+=($!)
sleep 3
for i in $(seq 90); do
  grep -q "Ready for takeoff\|home set" "$OUT/px4.log" 2>/dev/null && break
  if grep -q "PX4 server already running\|Startup script returned with return value" "$OUT/px4.log" 2>/dev/null || ! pgrep -f "[b]in/px4 -d" >/dev/null; then
    say "PX4 SITL did not start - see $OUT/px4.log"; tail -5 "$OUT/px4.log"; exit 1
  fi
  sleep 1
done
if ! grep -q "Ready for takeoff\|home set" "$OUT/px4.log" 2>/dev/null; then
  say "PX4 SITL not ready after 90 s (Gazebo stuck spawning the model?) - see $OUT/px4.log; run again"
  exit 1
fi
PXP="$PX4_DIR/build/px4_sitl_default/bin/px4-param"
# no RC in the simulation: offboard without an RC link, no RC-loss / datalink failsafe
for kv in "COM_RC_IN_MODE 4" "NAV_RCL_ACT 0" "NAV_DLL_ACT 0" "COM_RCL_EXCEPT 4" "COM_OBL_RC_ACT 1" \
          "COM_ARM_WO_GPS 1" "MPC_XY_VEL_MAX 1.0" "COM_DISARM_PRFLT 60"; do
  $PXP set $kv >> "$OUT/px4_params.log" 2>&1 || true
done
say "PX4 SITL up (log $OUT/px4.log)"

# 4. Gazebo -> ROS topics, static TF of the survivor camera (base_link -> optical frame, 30 deg down)
ros2 run ros_gz_bridge parameter_bridge --ros-args -p config_file:="$GZ_DIR/bridge.yaml" -p use_sim_time:=true \
     > "$OUT/bridge.log" 2>&1 &
PIDS+=($!)
ros2 run tf2_ros static_transform_publisher --x 0.13 --z 0.02 --pitch 0.5236 --frame-id base_link \
     --child-frame-id survivor_cam_link --ros-args -p use_sim_time:=true > /dev/null 2>&1 &
PIDS+=($!)
ros2 run tf2_ros static_transform_publisher --yaw -1.5708 --roll -1.5708 --frame-id survivor_cam_link \
     --child-frame-id camera_color_optical_frame --ros-args -p use_sim_time:=true > /dev/null 2>&1 &
PIDS+=($!)

# 5. NIDAR stack (as scripts/explore.sh on the Orin), every node on the simulator clock
ST=(--ros-args -p use_sim_time:=true)
ros2 run mavros mavros_node --ros-args -r __ns:=/mavros --params-file "$SHARE/mavros_px4.yaml" \
     -p fcu_url:=udp://:14540@127.0.0.1:14580 -p tgt_system:=1 -p tgt_component:=1 -p use_sim_time:=true \
     > "$OUT/mavros.log" 2>&1 &
PIDS+=($!)
ros2 run nidar_nav scan_leveler --ros-args -r __node:=nidar_scan_leveler --params-file "$SHARE/nidar.yaml" \
     -p use_sim_time:=true > "$OUT/leveler.log" 2>&1 &
PIDS+=($!)
ros2 run slam_toolbox async_slam_toolbox_node --ros-args -r __node:=slam_toolbox \
     --params-file "$SHARE/slam_toolbox.yaml" -p use_sim_time:=true > "$OUT/slam.log" 2>&1 &
PIDS+=($!)
ros2 run nidar_nav gcs_server --ros-args -r __node:=nidar_gcs --params-file "$SHARE/nidar.yaml" \
     -p use_sim_time:=true > "$OUT/gcs.log" 2>&1 &
PIDS+=($!)
if [ $YOLO -eq 1 ]; then
  MODEL="$NIDAR_WS/models/NIDAR_survivor_FINAL_stageB.pt"
  if [ -f "$MODEL" ] && python3 -c "import ultralytics" 2>/dev/null; then
    # 4 CPU threads: unlimited, YOLO took 6+ cores and starved Gazebo / SLAM / the controller (load 21 on 16)
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ros2 run nidar_nav yolo_node --ros-args -r __node:=nidar_yolo --params-file "$SHARE/nidar.yaml" \
         -p model_path:="$MODEL" -p device:=cpu -p max_rate_hz:=6.0 -p use_sim_time:=true > "$OUT/yolo.log" 2>&1 &
    PIDS+=($!)
    # floor 0.24 m below PX4's z = 0 (x500 base_link height standing on the ground)
    ros2 run nidar_nav survivor_localizer --ros-args -r __node:=nidar_survivors --params-file "$SHARE/nidar.yaml" \
         -p floor_z:=-0.24 -p debug_csv:="$OUT/survivor_obs.csv" -p use_sim_time:=true > "$OUT/survivors.log" 2>&1 &
    PIDS+=($!)
    say "survivor detector: $(basename "$MODEL") on the CPU"
  else
    say "no survivor detector (model or ultralytics missing) - exploring with lidar + camera coverage only"
  fi
fi
if [ $VIDEO -eq 1 ]; then
  python3 "$GZ_DIR/record_video.py" --out "$OUT" --truth "$OUT/truth.json" "${ST[@]}" > "$OUT/recorder.log" 2>&1 &
  REC_PID=$!
  PIDS+=($REC_PID)
fi
say "GCS (live map, camera, survivors): http://localhost:8080"
sleep 8

# 6. the mission: take off 1 m, explore, look into every room, return, precision-land; auto-armed in sim
say "mission starts (flight limit ${FLIGHT} s simulated time) - logs: $OUT"
mkdir -p "$OUT/plans"                       # every plan's inputs (offline analysis of 'unreachable')
(cd "$OUT" && HOME="$OUT" NIDAR_EXPLORE_DEBUG="$OUT/plans" ros2 run nidar_nav explore --ros-args -p use_sim_time:=true -p auto_arm:=true \
   -p motor_xy:=0.174 -p prop_r:=0.14 \
   -p lidar_yaw:=0.0 -p camera_fov_deg:=73.0 -p camera_vfov_deg:=45.0 -p camera_pitch_deg:=30.0 \
   -p geofence:="$(fl "$SIZE * 1.45")" -p explore_time:="$(fl "$FLIGHT")" -p timeout:="$(fl "$FLIGHT")" \
   2>&1 | tee "$OUT/explore.log" | grep --line-buffered -E -e "-->|SURVIVOR|giving up|abort|ABORT|landed|FLIGHT|explored|candidate") || true
say "mission ended"
if [ $VIDEO -eq 1 ]; then
  kill -INT $REC_PID 2>/dev/null || true
  for i in $(seq 120); do kill -0 $REC_PID 2>/dev/null || break; sleep 1; done
  [ -f "$OUT/nidar_gazebo.mp4" ] && say "video: $OUT/nidar_gazebo.mp4"
fi
grep -h "RESULT\|SURVIVOR #" "$OUT/recorder.log" 2>/dev/null | tail -12 || true
if [ $KEEP -eq 1 ]; then
  say "Gazebo and the GCS stay open - press Ctrl-C to close everything"
  while kill -0 "${PIDS[0]}" 2>/dev/null; do sleep 1; done
fi
