#!/bin/bash
# =============================================================================
#  NIDAR AirMouse - start EVERYTHING with one command:
#
#       nidar                      (after scripts/setup_jetson.sh)
#       ~/nidar/scripts/nidar.sh   (same thing)
#
#  options:  --yolo /path/model.engine   run the bundled YOLO adapter with your model
#            --build                     rebuild the workspace first
#            --fcu  serial:///dev/ttyTHS1:921600   (default)
#
#  Serial access: /dev/ttyTHS1 normally needs root.  setup_jetson.sh installs a
#  udev rule so it doesn't; if the rule is missing this script fixes the
#  permission with sudo (asks once) and still runs ROS as YOUR user.
#  `sudo nidar` also works: it fixes permissions, then drops back to your user.
# =============================================================================
set -e
SELF="$(readlink -f "${BASH_SOURCE[0]}")"
WS="$(cd "$(dirname "$SELF")/.." && pwd)"
FCU_DEV=/dev/ttyTHS1
FCU_URL="serial://$FCU_DEV:921600"
YOLO=""
BUILD=0

while [ $# -gt 0 ]; do
  case "$1" in
    --yolo)  YOLO="$2"; shift 2 ;;
    --build) BUILD=1; shift ;;
    --fcu)   FCU_URL="$2"; FCU_DEV="$(echo "$2" | sed -E 's#serial://([^:]+).*#\1#')"; shift 2 ;;
    -h|--help) sed -n 2,17p "$SELF"; exit 0 ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
done

fix_perm() {   # $1 = device
  [ -e "$1" ] || return 0
  if [ ! -r "$1" ] || [ ! -w "$1" ]; then
    echo "[nidar] $1 is not accessible -> sudo chmod 666 $1"
    if [ "$EUID" -eq 0 ]; then chmod 666 "$1"; else sudo chmod 666 "$1"; fi
  fi
}

# ---- started with sudo: fix devices as root, then run ROS as the real user
if [ "$EUID" -eq 0 ] && [ -n "$SUDO_USER" ] && [ "$SUDO_USER" != "root" ]; then
  chmod 666 "$FCU_DEV" 2>/dev/null || true
  for d in /dev/rplidar /dev/ttyUSB*; do [ -e "$d" ] && chmod 666 "$d"; done
  ARGS=(--fcu "$FCU_URL"); [ -n "$YOLO" ] && ARGS+=(--yolo "$YOLO"); [ $BUILD -eq 1 ] && ARGS+=(--build)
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
if [ -e "$FCU_DEV" ]; then fix_perm "$FCU_DEV"; echo "   Pixhawk   : $FCU_DEV"; else echo "   !! Pixhawk serial $FCU_DEV missing"; fi
LIDAR=/dev/rplidar
if [ ! -e "$LIDAR" ]; then LIDAR=$(ls /dev/ttyUSB* 2>/dev/null | head -1); fi
if [ -n "$LIDAR" ] && [ -e "$LIDAR" ]; then fix_perm "$LIDAR"; echo "   RPLidar   : $LIDAR"; else LIDAR=/dev/ttyUSB0; echo "   !! RPLidar not found (USB)"; fi
if command -v lsusb >/dev/null && lsusb | grep -qi "8086:0b5c"; then echo "   D455      : connected"; else echo "   !! RealSense D455 not detected on USB"; fi

# ---- ground station address
IP=$(hostname -I 2>/dev/null | awk '{print $1}')
PORT=$(grep -E '^\s+port:' "$WS/src/nidar_nav/config/nidar.yaml" | head -1 | awk '{print $2}')
echo
echo "   ============================================================"
echo "     Ground station:  http://${IP:-<jetson-ip>}:${PORT:-8080}"
echo "   ============================================================"
echo

LAUNCH_ARGS=(fcu_url:="$FCU_URL" lidar_port:="$LIDAR")
[ -n "$YOLO" ] && LAUNCH_ARGS+=(start_yolo:=true yolo_model:="$YOLO")
exec ros2 launch nidar_nav bringup.launch.py "${LAUNCH_ARGS[@]}"
