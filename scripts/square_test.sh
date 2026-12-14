#!/bin/bash
# =============================================================================
#  1 m square (clockwise: forward, right, back, left) at 1 m height on PX4's
#  optical-flow position, with lidar obstacle avoidance (X500 V2 bubble) and
#  lidar SLAM drift correction of the flow position.  Flight test.
#
#     ~/nidar/scripts/square_test.sh              normal: pilot arms + flips CH6 to Offboard
#     ~/nidar/scripts/square_test.sh --dry-run    bench: OFFBOARD while DISARMED, no flight
#     ~/nidar/scripts/square_test.sh --side 1.5 --alt 1.2 --speed 0.3
#     ~/nidar/scripts/square_test.sh --line       take off 1 m, fly 1 m forward, fly back, land (no turns)
#     ~/nidar/scripts/square_test.sh --no-turn    square without the right turns (always facing forward)
#     ~/nidar/scripts/square_test.sh --no-avoid   square without obstacle avoidance
#     ~/nidar/scripts/square_test.sh --lidar-yaw 0   lidar triangle facing BACKWARDS (default pi = triangle to the nose)
#     ~/nidar/scripts/square_test.sh --fcu udp://:14540@192.168.0.3:14540   force Ethernet
#  Pixhawk link default: serial /dev/ttyTHS0 (TELEM2) if MAVLink is heard there, else Ethernet.
#
#  Runs ONLY MAVROS + RPLidar + the test node (stop `nidar` first).  Pilot procedure:
#    1. props on, drone on the floor, RC on, CH6 UP (Position), kill switch ready
#    2. run this script, wait for "READY"
#    3. arm in POSITION mode, then flip CH6 DOWN (Offboard)
#       -> climbs to 1 m, square forward/right/back/left, back to start, lands
#    4. take over any time: CH6 UP (Position)
# =============================================================================
set -e
WS="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
ARGS=()
FCU_URL=""
AVOID=1
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run)   ARGS+=(-p dry_run:=true); shift ;;
    --auto-arm)  ARGS+=(-p auto_arm:=true); shift ;;
    --side)      ARGS+=(-p side:="$2"); shift 2 ;;
    --line)      ARGS+=(-p shape:=line); shift ;;
    --no-turn)   ARGS+=(-p turn:=false); shift ;;
    --alt)       ARGS+=(-p alt:="$2"); shift 2 ;;
    --speed)     ARGS+=(-p speed:="$2"); shift 2 ;;
    --no-avoid)  ARGS+=(-p avoid:=false); AVOID=0; shift ;;
    --lidar-yaw) ARGS+=(-p lidar_yaw:="$2"); shift 2 ;;
    --fcu)       FCU_URL="$2"; shift 2 ;;
    -h|--help)   sed -n 2,25p "$0"; exit 0 ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
done

# the power-up obstacle avoidance (nidar-avoid) holds the Pixhawk serial port + lidar: free them
systemctl --user stop nidar-avoid 2>/dev/null || true
give_back() { systemctl --user is-enabled --quiet nidar-avoid 2>/dev/null && systemctl --user start --no-block nidar-avoid 2>/dev/null || true; }
trap give_back EXIT
if pgrep -f "bringup.launch.py" >/dev/null; then
  echo "[square] the nidar stack is running - stop it first (Ctrl-C in its terminal)"; exit 1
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
        ping -c 1 -W 2 192.168.0.3 >/dev/null || { echo "[square] Pixhawk 192.168.0.3 not reachable - is it powered?"; exit 1; } ;;
esac
echo "[square] Pixhawk link: $FCU_URL"

# the real node processes (killing the `ros2 run` wrappers alone leaves them running).
# Patterns are program paths, so they never match this script or the shell that started it.
NODES=("mavros/mavros_node" "sllidar_ros2/sllidar_node" "slam_toolbox/async_slam_toolbox_node"
       "lib/nidar_nav/scan_leveler" "lib/nidar_nav/square_test" "lib/nidar_nav/obstacle_bridge"
       "lib/nidar_nav/explore")
stop_nodes() { for n in "${NODES[@]}"; do pkill -f "$n" 2>/dev/null || true; done; }
stop_nodes; sleep 2                              # stale nodes from a previous run hold the serial port
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done; stop_nodes; wait 2>/dev/null || true; give_back; }
trap cleanup EXIT

ros2 launch nidar_nav mavros.launch.py fcu_url:="$FCU_URL" > /dev/shm/square_mavros.log 2>&1 &
PIDS+=($!)

# RPLidar (obstacle avoidance): find the port and baud (S2/S3 1000000, A3 256000, A1/A2 115200)
if [ $AVOID -eq 1 ]; then
  LIDAR=/dev/rplidar; [ -e "$LIDAR" ] || LIDAR=$(ls /dev/ttyUSB* 2>/dev/null | head -1)
  [ -n "$LIDAR" ] && [ -e "$LIDAR" ] || { echo "[square] no RPLidar found - plug it in or use --no-avoid"; exit 1; }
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
  echo "[square] RPLidar: $LIDAR @ $BAUD baud"
  ros2 run sllidar_ros2 sllidar_node --ros-args -p serial_port:="$LIDAR" -p serial_baudrate:="$BAUD" \
       -p frame_id:=laser -p angle_compensate:=true > /dev/shm/square_lidar.log 2>&1 &
  PIDS+=($!)
  # lidar drift correction: levelled + self-filtered scan -> SLAM (PX4 flow position as odometry)
  SHARE="$WS/install/nidar_nav/share/nidar_nav/config"
  ros2 run nidar_nav scan_leveler --ros-args -r __node:=nidar_scan_leveler --params-file "$SHARE/nidar.yaml" \
       > /dev/shm/square_leveler.log 2>&1 &
  PIDS+=($!)
  ros2 run slam_toolbox async_slam_toolbox_node --ros-args -r __node:=slam_toolbox \
       --params-file "$SHARE/slam_toolbox.yaml" > /dev/shm/square_slam.log 2>&1 &
  PIDS+=($!)
  echo "[square] SLAM drift correction: on (lidar + PX4 flow odometry)"
  # lidar -> PX4 collision prevention: protects the drone if you take over in Position mode
  ros2 run nidar_nav obstacle_bridge --ros-args -r __node:=nidar_obstacle_bridge > /dev/shm/square_obstacle.log 2>&1 &
  PIDS+=($!)
fi

# ground station: live SLAM map + drone (X500 bubble) at http://<orin-ip>:8080 (reuse one that runs)
if ! ss -ltn 2>/dev/null | grep -q ":8080 "; then
  ros2 run nidar_nav gcs_server --ros-args -r __node:=nidar_gcs --params-file "$WS/install/nidar_nav/share/nidar_nav/config/nidar.yaml" \
       > /dev/shm/square_gcs.log 2>&1 &
  PIDS+=($!)
fi
IP=$(ip route get 1.1.1.1 2>/dev/null | awk '{for (i = 1; i < NF; i++) if ($i == "src") print $(i + 1)}')
echo "[square] GCS (SLAM map): http://${IP:-<orin-ip>}:8080"

sleep 6
ros2 run nidar_nav square_test --ros-args "${ARGS[@]}"
