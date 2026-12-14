#!/bin/bash
# =============================================================================
#  NIDAR AirMouse - start EVERYTHING with one command:
#
#       nidar                      (after scripts/setup_jetson.sh)
#       ~/nidar/scripts/nidar.sh   (same thing)
#
#  options:  --yolo /path/model.engine   run the bundled YOLO adapter with your model
#            --build                     rebuild the workspace first
#            --lidar-baud N              RPLidar baud (default: auto-detect; S2/S3 1000000, A3 256000, A1/A2 115200)
#            --lidar-only                SLAM without odometry (auto when the D455 is not connected)
#            --fcu  URL                  Pixhawk link.  Default = auto:
#                     1. Serial  serial:///dev/ttyTHS0:921600  = Pixhawk TELEM2 (internal on the
#                        Holybro baseboard; JetPack 5 name - Holybro's JetPack 6 docs call it ttyTHS1).
#                        PX4: MAV_1_CONFIG=0 + /fs/microsd/etc/extras.txt starts TELEM2 MAVLink
#                        with flow control OFF (see docs/px4_params.txt)
#                     2. else Ethernet  udp://:14540@192.168.0.3:14540
#
#  Serial access: the Pixhawk UART normally needs root.  setup_jetson.sh installs a
#  udev rule so it doesn't; if the rule is missing this script fixes the
#  permission with sudo (asks once) and still runs ROS as YOUR user.
#  `sudo nidar` also works: it fixes permissions, then drops back to your user.
# =============================================================================
set -e
SELF="$(readlink -f "${BASH_SOURCE[0]}")"
WS="$(cd "$(dirname "$SELF")/.." && pwd)"
FCU_URL=""          # empty = auto-detect (below)
FCU_DEV=""
PX4_IP=192.168.0.3  # Pixhawk Ethernet (PX4 netman static)
ORIN_ETH_IP=192.168.0.10/24
YOLO=""
BUILD=0
LIDAR_BAUD=""
SLAM_MODE=""

while [ $# -gt 0 ]; do
  case "$1" in
    --yolo)  YOLO="$2"; shift 2 ;;
    --build) BUILD=1; shift ;;
    --lidar-baud) LIDAR_BAUD="$2"; shift 2 ;;
    --lidar-only) SLAM_MODE=lidar_only; shift ;;
    --fcu)   FCU_URL="$2"; FCU_DEV="$(echo "$2" | sed -E 's#serial://([^:]+).*#\1#')"; shift 2 ;;
    -h|--help) sed -n 2,19p "$SELF"; exit 0 ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
done

# MAVLink bytes arriving on a serial port?  (PX4 TELEM2 -> Orin ttyTHS0 on JetPack 5)
serial_has_mavlink() {
  [ -e "$1" ] || return 1
  stty -F "$1" 921600 raw -echo -crtscts 2>/dev/null || return 1
  local n
  n=$(timeout 1.5 head -c 2000 "$1" 2>/dev/null | od -An -tx1 | tr -s ' \n' '\n' | grep -cE '^f[de]$') || true
  [ "${n:-0}" -ge 5 ]
}

fix_perm() {   # $1 = device
  [ -e "$1" ] || return 0
  if [ ! -r "$1" ] || [ ! -w "$1" ]; then
    echo "[nidar] $1 is not accessible -> sudo chmod 666 $1"
    if [ "$EUID" -eq 0 ]; then chmod 666 "$1"; else sudo chmod 666 "$1"; fi
  fi
}

# ---- started with sudo: fix devices as root, then run ROS as the real user
if [ "$EUID" -eq 0 ] && [ -n "$SUDO_USER" ] && [ "$SUDO_USER" != "root" ]; then
  [ -n "$FCU_DEV" ] && chmod 666 "$FCU_DEV" 2>/dev/null || true
  for d in /dev/ttyTHS0 /dev/ttyTHS1 /dev/rplidar /dev/ttyUSB*; do [ -e "$d" ] && chmod 666 "$d"; done
  ip -4 addr show eth0 2>/dev/null | grep -q "${ORIN_ETH_IP%/*}" || ip addr add "$ORIN_ETH_IP" dev eth0 2>/dev/null || true
  ARGS=(); [ -n "$FCU_URL" ] && ARGS+=(--fcu "$FCU_URL"); [ -n "$SLAM_MODE" ] && ARGS+=(--lidar-only); [ -n "$LIDAR_BAUD" ] && ARGS+=(--lidar-baud "$LIDAR_BAUD"); [ -n "$YOLO" ] && ARGS+=(--yolo "$YOLO"); [ $BUILD -eq 1 ] && ARGS+=(--build)
  exec sudo -u "$SUDO_USER" -H bash "$SELF" "${ARGS[@]}"
fi

# ---- ROS environment
DISTRO=""
for d in foxy humble; do [ -f /opt/ros/$d/setup.bash ] && { DISTRO=$d; break; }; done
[ -n "$DISTRO" ] || { echo "[nidar] no ROS 2 install found in /opt/ros"; exit 1; }
set +u
source /opt/ros/$DISTRO/setup.bash
STAMP="$WS/install/.nidar_built"
if [ $BUILD -eq 1 ] || [ ! -f "$WS/install/setup.bash" ] || [ ! -f "$STAMP" ] || \
   [ -n "$(find "$WS/src" -newer "$STAMP" -type f -print -quit 2>/dev/null)" ]; then
  echo "[nidar] source changed -> building workspace ($DISTRO)..."
  if ! (cd "$WS" && colcon build); then
    # typical cause: an old build made with different options. Wipe ONLY our packages' build output, retry once.
    echo "[nidar] build failed - cleaning nidar_* build output and retrying"
    rm -rf "$WS"/build/nidar_msgs "$WS"/build/nidar_nav "$WS"/install/nidar_msgs "$WS"/install/nidar_nav
    (cd "$WS" && colcon build) || { echo "[nidar] build failed - fix the error above"; exit 1; }
  fi
  touch "$STAMP"
fi
source "$WS/install/setup.bash"

# ---- devices
echo "[nidar] checking devices"
if [ -z "$FCU_URL" ]; then
  for d in /dev/ttyTHS0 /dev/ttyTHS1; do
    [ -e "$d" ] && fix_perm "$d"
    if serial_has_mavlink "$d"; then FCU_URL="serial://$d:921600"; break; fi
  done
fi
if [ -z "$FCU_URL" ]; then
  # Ethernet: give eth0 the companion address if it has none (not persistent; see README)
  if ip link show eth0 >/dev/null 2>&1 && ! ip -4 addr show eth0 | grep -q "${ORIN_ETH_IP%/*}"; then
    echo "[nidar] eth0 has no ${ORIN_ETH_IP%/*} -> sudo ip addr add $ORIN_ETH_IP dev eth0"
    if [ "$EUID" -eq 0 ]; then ip addr add "$ORIN_ETH_IP" dev eth0; else sudo ip addr add "$ORIN_ETH_IP" dev eth0; fi || true
  fi
  if ping -c 1 -W 1 "$PX4_IP" >/dev/null 2>&1; then
    FCU_URL="udp://:14540@$PX4_IP:14540"
  else
    FCU_URL="serial:///dev/ttyTHS0:921600"      # nothing heard anywhere: default, MAVROS keeps trying
  fi
fi
case "$FCU_URL" in
  serial*) FCU_DEV="$(echo "$FCU_URL" | sed -E 's#serial(-hwfc)?://([^:]+).*#\2#')"
           if [ -e "$FCU_DEV" ]; then fix_perm "$FCU_DEV"; echo "   Pixhawk   : $FCU_URL"; else echo "   !! Pixhawk serial $FCU_DEV missing"; fi ;;
  *)       echo "   Pixhawk   : $FCU_URL (Ethernet)" ;;
esac
LIDAR=/dev/rplidar
if [ ! -e "$LIDAR" ]; then LIDAR=$(ls /dev/ttyUSB* 2>/dev/null | head -1); fi
if [ -n "$LIDAR" ] && [ -e "$LIDAR" ]; then
  fix_perm "$LIDAR"
  if [ -z "$LIDAR_BAUD" ]; then
    # ask the lidar for its info (0xA5 0x50) at each speed; the one that answers is right
    for b in 1000000 256000 115200; do
      stty -F "$LIDAR" "$b" raw -echo -crtscts -hupcl 2>/dev/null || continue
      exec 3<>"$LIDAR"
      printf '\xa5\x25' >&3; sleep 0.2; timeout 0.3 cat <&3 > /dev/null || true
      printf '\xa5\x50' >&3
      r=$(timeout 0.6 head -c 9 <&3 | od -An -tx1 | tr -d ' \n') || true
      exec 3>&-
      if [[ "$r" == a55a14* ]]; then LIDAR_BAUD=$b; LIDAR_MODEL="model 0x${r:14:2}"; break; fi
    done
  fi
  LIDAR_BAUD=${LIDAR_BAUD:-1000000}
  echo "   RPLidar   : $LIDAR @ $LIDAR_BAUD baud ${LIDAR_MODEL:-}"
else LIDAR=/dev/ttyUSB0; LIDAR_BAUD=${LIDAR_BAUD:-1000000}; echo "   !! RPLidar not found (USB)"; fi
if command -v lsusb >/dev/null && lsusb | grep -qi "8086:0b5c"; then echo "   D455      : connected"
else echo "   !! RealSense D455 not detected on USB -> SLAM in lidar-only mode (no visual odometry)"; SLAM_MODE=${SLAM_MODE:-lidar_only}; fi
echo "   SLAM      : ${SLAM_MODE:-odom}"

# ---- ground station address
# address of the interface with the default route (WiFi), not the Pixhawk Ethernet link
IP=$(ip route get 1.1.1.1 2>/dev/null | awk '{for (i = 1; i < NF; i++) if ($i == "src") print $(i + 1)}')
[ -n "$IP" ] || IP=$(hostname -I 2>/dev/null | awk '{print $1}')
PORT=$(grep -E '^\s+port:' "$WS/src/nidar_nav/config/nidar.yaml" | head -1 | awk '{print $2}')
echo
echo "   ============================================================"
echo "     Ground station:  http://${IP:-<jetson-ip>}:${PORT:-8080}"
echo "   ============================================================"
echo

LAUNCH_ARGS=(fcu_url:="$FCU_URL" lidar_port:="$LIDAR" lidar_baud:="$LIDAR_BAUD" slam_mode:="${SLAM_MODE:-odom}")
[ -n "$YOLO" ] && LAUNCH_ARGS+=(start_yolo:=true yolo_model:="$YOLO")
# the power-up obstacle avoidance (nidar-avoid) holds the Pixhawk serial port + lidar: free them
systemctl --user stop nidar-avoid 2>/dev/null || true
exec ros2 launch nidar_nav bringup.launch.py "${LAUNCH_ARGS[@]}"
