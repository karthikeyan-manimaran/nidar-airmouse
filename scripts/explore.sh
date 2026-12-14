#!/bin/bash
# =============================================================================
#  AUTONOMOUS EXPLORATION (no goal): take off to 1 m, explore every reachable
#  place inside the geofence (lidar frontiers on the live SLAM map + camera
#  coverage: every room is LOOKED INTO for survivors), fly back, line up on the
#  take-off pad with lidar SLAM and land on it (precision landing, ~5 cm).
#  Built for 1.0 m corridors with 1 cm - thick walls.  X500 V2 bubble, SLAM
#  drift correction of the optical flow.  Map, path, survivors: http://<orin-ip>:8080
#
#     ~/nidar/scripts/explore.sh                 explore within 8 m of take-off, max 300 s
#     ~/nidar/scripts/explore.sh --fence 5 --time 180 --speed 0.25 --alt 1.2
#     ~/nidar/scripts/explore.sh --flight 900    WHOLE flight (take-off -> landed) in s: exploring stops in
#                                                time to fly home and land (default 480)
#     ~/nidar/scripts/explore.sh --no-return     land where exploration ends
#     ~/nidar/scripts/explore.sh --no-face       keep the take-off heading (no turning along the path)
#     ~/nidar/scripts/explore.sh --clearance 0.45 hard minimum drone centre -> wall (default 0.42 = prop
#                                                tips + 4 cm; 1.0 m corridors need <= 0.45)
#     ~/nidar/scripts/explore.sh --no-camera     no camera / survivor detection (lidar frontiers only)
#     ~/nidar/scripts/explore.sh --lidar-coverage no camera, but still fly to LOOK at every reachable floor
#                                                patch (coverage from lidar + camera FOV geometry): visits
#                                                spaces the lidar mapped from outside (e.g. between boxes)
#     ~/nidar/scripts/explore.sh --camera d455   camera: auto (default: D455 if on USB, else the IMX219-83
#                                                stereo on CSI) | imx219 | d455
#     ~/nidar/scripts/explore.sh --cam-pitch 30  camera tilted DOWN by this many degrees on its mount
#                                                (default 30; MEASURE it - it sets where the floor is seen)
#     ~/nidar/scripts/explore.sh --cam-range 2.5 how far the camera reliably finds a person (default 3.0 m)
#     ~/nidar/scripts/explore.sh --no-contacts   do not turn to person-sized lidar contacts
#     ~/nidar/scripts/explore.sh --lidar-yaw 0   lidar triangle facing BACKWARDS (default pi = to the nose)
#     ~/nidar/scripts/explore.sh --fcu udp://:14540@192.168.0.3:14540   force Ethernet
#     ~/nidar/scripts/explore.sh --avoid-only    NO autonomy: only lidar -> PX4 collision prevention (+ GCS)
#                                                for RC flight in Position mode.  Runs at power-up as the
#                                                systemd user service nidar-avoid (scripts/install_avoid_service.sh);
#                                                a normal run stops that service and restarts it when it ends
#
#  Runs ONLY MAVROS + RPLidar + SLAM + this mission (stop `nidar` first).  Pilot procedure:
#    1. props on, drone on the floor in the area to explore, RC on, CH6 UP (Position), kill switch ready
#    2. run this script, wait for "READY" (GCS already shows the first frontier goal + path)
#    3. arm in POSITION mode, then flip CH6 DOWN (Offboard)
#       -> climbs, explores, returns home, precision-lands on the take-off pad
#    4. take over any time: CH6 UP (Position)  (PX4 collision prevention still active)
# =============================================================================
set -e
WS="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
ARGS=()
FCU_URL=""
AVOID=1                                     # exploration needs the lidar: always on
AVOID_ONLY=0
CAMERA=1
LIDAR_YAW=3.14159
CAM=auto
CAM_PITCH=30
fl() { awk "BEGIN{printf \"%.3f\", $1}"; }      # ROS 2 double parameters reject "240"
while [ $# -gt 0 ]; do
  case "$1" in
    --auto-arm)  ARGS+=(-p auto_arm:=true); shift ;;
    --fence)     ARGS+=(-p geofence:="$(fl "$2")"); shift 2 ;;
    --time)      ARGS+=(-p explore_time:="$(fl "$2")"); shift 2 ;;
    --flight)    ARGS+=(-p timeout:="$(fl "$2")" -p explore_time:="$(fl "$2")"); shift 2 ;;
    --alt)       ARGS+=(-p alt:="$(fl "$2")"); shift 2 ;;
    --speed)     ARGS+=(-p speed:="$(fl "$2")"); shift 2 ;;
    --no-return) ARGS+=(-p return_home:=false); shift ;;
    --no-face)   ARGS+=(-p face_travel:=false); shift ;;
    --clearance) ARGS+=(-p r_hard:="$(fl "$2")"); shift 2 ;;
    --no-camera) CAMERA=0; ARGS+=(-p coverage:=false); shift ;;
    --lidar-coverage) CAMERA=0; ARGS+=(-p coverage:=true -p contacts:=false); shift ;;
    --cam-range) ARGS+=(-p camera_range:="$(fl "$2")"); shift 2 ;;
    --camera)    CAM="$2"; shift 2 ;;
    --cam-pitch) CAM_PITCH="$2"; shift 2 ;;
    --no-contacts) ARGS+=(-p contacts:=false); shift ;;
    --lidar-yaw) ARGS+=(-p lidar_yaw:="$(fl "$2")"); LIDAR_YAW="$2"; shift 2 ;;
    --fcu)       FCU_URL="$2"; shift 2 ;;
    --avoid-only) AVOID_ONLY=1; CAMERA=0; shift ;;
    -h|--help)   sed -n 2,30p "$0"; exit 0 ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
done

if pgrep -f "bringup.launch.py" >/dev/null; then
  echo "[explore] the nidar stack is running - stop it first (Ctrl-C in its terminal)"; exit 1
fi
if [ $AVOID_ONLY -eq 1 ] && pgrep -f "lib/nidar_nav/(explore|square_test)" >/dev/null; then
  echo "[explore] an explore / square test run owns the drone - avoid-only not started"; exit 1
fi
# power-up obstacle avoidance (systemd user service nidar-avoid) holds the Pixhawk serial port and the
# lidar: hand them over to this run (which brings its own obstacle bridge) and give them back at the end
SVC=0
give_back() { [ $SVC -eq 1 ] && systemctl --user start --no-block nidar-avoid 2>/dev/null || true; }
if [ $AVOID_ONLY -eq 0 ] && systemctl --user is-enabled --quiet nidar-avoid 2>/dev/null; then
  SVC=1
  trap give_back EXIT
  if systemctl --user is-active --quiet nidar-avoid; then
    echo "[explore] stopping the power-up obstacle avoidance (nidar-avoid) - this run brings its own"
    systemctl --user stop nidar-avoid
  fi
fi
export ROS_LOG_DIR=/dev/shm/roslog          # logs in RAM: spare the SSD
set +u; source /opt/ros/foxy/setup.bash; source "$WS/install/setup.bash"

# MAVLink bytes arriving on a serial port?  (PX4 TELEM2 -> Orin ttyTHS0 on JetPack 5)
serial_has_mavlink() {
  [ -e "$1" ] || return 1
  stty -F "$1" 921600 raw -echo -crtscts 2>/dev/null || return 1
  local n
  n=$(timeout 1.5 head -c 2000 "$1" 2>/dev/null | od -An -tx1 | tr -s ' \n' '\n' | grep -cE '^f[de]$') || true
  [ "${n:-0}" -ge 5 ]
}

# Pixhawk link: serial TELEM2 (ttyTHS0) first, Ethernet as fallback
if [ -z "$FCU_URL" ]; then
  for d in /dev/ttyTHS0 /dev/ttyTHS1; do serial_has_mavlink "$d" && { FCU_URL="serial://$d:921600"; break; }; done
  FCU_URL=${FCU_URL:-udp://:14540@192.168.0.3:14540}
fi
case "$FCU_URL" in
  udp*) ip -4 addr show eth0 2>/dev/null | grep -q 192.168.0.10 || sudo ip addr add 192.168.0.10/24 dev eth0 || true
        ping -c 1 -W 2 192.168.0.3 >/dev/null || { echo "[explore] Pixhawk 192.168.0.3 not reachable - is it powered?"; exit 1; } ;;
esac
echo "[explore] Pixhawk link: $FCU_URL"

# the real node processes (killing the `ros2 run` wrappers alone leaves them running).
# Patterns are program paths, so they never match this script or the shell that started it.
NODES=("mavros/mavros_node" "sllidar_ros2/sllidar_node" "slam_toolbox/async_slam_toolbox_node"
       "lib/nidar_nav/scan_leveler" "lib/nidar_nav/square_test" "lib/nidar_nav/obstacle_bridge"
       "lib/nidar_nav/explore" "lib/nidar_nav/yolo_node" "lib/nidar_nav/survivor_localizer"
       "realsense2_camera/realsense2_camera_node" "lib/nidar_nav/stereo_camera")
stop_nodes() { for n in "${NODES[@]}"; do pkill -f "$n" 2>/dev/null || true; done; }
stop_nodes; sleep 2                              # stale nodes from a previous run hold the serial port
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; stop_nodes; wait 2>/dev/null || true; give_back; }
trap cleanup EXIT

ros2 launch nidar_nav mavros.launch.py fcu_url:="$FCU_URL" > /dev/shm/explore_mavros.log 2>&1 &
PIDS+=($!)

# RPLidar (obstacle avoidance): find the port and baud (S2/S3 1000000, A3 256000, A1/A2 115200)
if [ $AVOID -eq 1 ]; then
  LIDAR=/dev/rplidar; [ -e "$LIDAR" ] || LIDAR=$(ls /dev/ttyUSB* 2>/dev/null | head -1)
  [ -n "$LIDAR" ] && [ -e "$LIDAR" ] || { echo "[explore] no RPLidar found - exploration needs it"; exit 1; }
  BAUD=""
  for b in 1000000 256000 115200; do
    stty -F "$LIDAR" "$b" raw -echo -crtscts -hupcl 2>/dev/null || continue
    exec 3<>"$LIDAR"
    printf '\xa5\x25' >&3; sleep 0.2; timeout 0.3 cat <&3 > /dev/null || true
    printf '\xa5\x50' >&3
    r=$(timeout 0.6 head -c 9 <&3 | od -An -tx1 | tr -d ' \n') || true
    exec 3>&-
    if [[ "$r" == a55a14* ]]; then BAUD=$b; break; fi
  done
  BAUD=${BAUD:-1000000}
  echo "[explore] RPLidar: $LIDAR @ $BAUD baud"
  ros2 run sllidar_ros2 sllidar_node --ros-args -p serial_port:="$LIDAR" -p serial_baudrate:="$BAUD" \
       -p frame_id:=laser -p angle_compensate:=true > /dev/shm/explore_lidar.log 2>&1 &
  PIDS+=($!)
  # lidar drift correction: levelled + self-filtered scan -> SLAM (PX4 flow position as odometry)
  SHARE="$WS/install/nidar_nav/share/nidar_nav/config"
  ros2 run nidar_nav scan_leveler --ros-args -r __node:=nidar_scan_leveler --params-file "$SHARE/nidar.yaml" \
       > /dev/shm/explore_leveler.log 2>&1 &
  PIDS+=($!)
  if [ $AVOID_ONLY -eq 0 ]; then
    ros2 run slam_toolbox async_slam_toolbox_node --ros-args -r __node:=slam_toolbox \
         --params-file "$SHARE/slam_toolbox.yaml" > /dev/shm/explore_slam.log 2>&1 &
    PIDS+=($!)
    echo "[explore] SLAM: on (lidar + PX4 flow odometry) - map, drift correction, frontiers"
  fi
  # lidar -> PX4 collision prevention: protects the drone if you take over in Position mode
  ros2 run nidar_nav obstacle_bridge --ros-args -r __node:=nidar_obstacle_bridge > /dev/shm/explore_obstacle.log 2>&1 &
  PIDS+=($!)
fi

# ground station: live SLAM map + drone (X500 bubble) at http://<orin-ip>:8080 (reuse one that runs)
if ! ss -ltn 2>/dev/null | grep -q ":8080 "; then
  ros2 run nidar_nav gcs_server --ros-args -r __node:=nidar_gcs --params-file "$WS/install/nidar_nav/share/nidar_nav/config/nidar.yaml" \
       > /dev/shm/explore_gcs.log 2>&1 &
  PIDS+=($!)
fi
# survivor detection: camera + NIDAR survivor detector (YOLO26s-seg) + localizer -> survivors on the GCS map
if [ $AVOID_ONLY -eq 1 ]; then
  # lidar mount (normally published by the explore node): scan_leveler + obstacle_bridge need it
  ros2 run tf2_ros static_transform_publisher 0 0 0.08 "$LIDAR_YAW" 0 0 base_link laser > /dev/shm/avoid_tf.log 2>&1 &
  PIDS+=($!)
  echo "[explore] AVOID-ONLY: lidar -> PX4 collision prevention ON (fly in Position mode).  No autonomy."
  wait -n || true                           # a node died -> exit; systemd starts everything again
  echo "[explore] a node stopped - restarting the obstacle avoidance"
  exit 1
fi

if [ $CAMERA -eq 1 ]; then
  MODEL="$WS/models/NIDAR_survivor_FINAL_stageB.engine"
  [ -f "$MODEL" ] || MODEL="$WS/models/NIDAR_survivor_FINAL_stageB.pt"
  if [ "$CAM" = auto ]; then
    if lsusb 2>/dev/null | grep -qi "8086:0b5c"; then CAM=d455
    elif [ -e /dev/video0 ] && [ -e /dev/video1 ]; then CAM=imx219
    else CAM=none; fi
  fi
  CAM_PITCH_RAD=$(python3 -c "import math; print(round(math.radians(float('$CAM_PITCH')), 4))")
  case "$CAM" in
    d455)   ARGS+=(-p camera_fov_deg:=87.0 -p camera_vfov_deg:=58.0) ;;
    imx219) ARGS+=(-p camera_fov_deg:=70.0 -p camera_vfov_deg:=50.0)
            [ -f "$WS/config/imx219_stereo.yaml" ] || echo "[explore] IMX219-83: no stereo calibration " \
              "($WS/config/imx219_stereo.yaml) - survivor range from the floor plane + lidar only " \
              "(run scripts/calibrate_stereo.py)" ;;
  esac
  ARGS+=(-p camera_pitch_deg:="$(fl "$CAM_PITCH")")
  if [ "$CAM" = none ]; then
    echo "[explore] no camera found (no D455 on USB, no /dev/video0+1) - exploring without survivor detection"
  else
    echo "[explore] camera: $CAM, tilted down $CAM_PITCH deg"
    ros2 launch nidar_nav sensors.launch.py start_lidar:=false lidar_yaw:="$LIDAR_YAW" camera:="$CAM" \
         cam_pitch:="$CAM_PITCH_RAD" > /dev/shm/explore_camera.log 2>&1 &
    PIDS+=($!)
    if python3 -c "import ultralytics" 2>/dev/null && [ -f "$MODEL" ]; then
      [[ "$MODEL" == *.pt ]] && echo "[explore] WARNING: no TensorRT engine - YOLO on the .pt is slow (run scripts/setup_survivor_model.sh)"
      ros2 run nidar_nav yolo_node --ros-args -r __node:=nidar_yolo --params-file "$SHARE/nidar.yaml" \
           -p model_path:="$MODEL" > /dev/shm/explore_yolo.log 2>&1 &
      PIDS+=($!)
      ros2 run nidar_nav survivor_localizer --ros-args -r __node:=nidar_survivors --params-file "$SHARE/nidar.yaml" \
           > /dev/shm/explore_survivors.log 2>&1 &
      PIDS+=($!)
      echo "[explore] survivor detection: $CAM + $(basename "$MODEL") -> survivors on the GCS map"
    else
      echo "[explore] survivor detector not ready (ultralytics / model missing) - run scripts/setup_survivor_model.sh"
    fi
  fi
fi

IP=$(ip route get 1.1.1.1 2>/dev/null | awk '{for (i = 1; i < NF; i++) if ($i == "src") print $(i + 1)}')
echo "[explore] GCS (SLAM map): http://${IP:-<orin-ip>}:8080"

sleep 6
ros2 run nidar_nav explore --ros-args "${ARGS[@]}"
