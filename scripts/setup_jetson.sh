#!/bin/bash
# One-time setup on the Jetson Orin NX (Ubuntu 20.04 / JetPack 5 / ROS 2 Foxy).
#   cd ~/nidar && ./scripts/setup_jetson.sh
# Needs sudo (asks for your password once).  Safe to re-run.
set -e
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DISTRO="${ROS_DISTRO:-foxy}"
[ -d "/opt/ros/$DISTRO" ] || { echo "ROS 2 $DISTRO not found in /opt/ros"; exit 1; }

echo "== 1/5 ROS packages (MAVROS, slam_toolbox, rtabmap, RealSense)"
sudo apt-get update
sudo apt-get install -y \
  ros-$DISTRO-mavros ros-$DISTRO-mavros-extras ros-$DISTRO-slam-toolbox \
  ros-$DISTRO-tf2-ros python3-numpy python3-opencv python3-pytest python3-colcon-common-extensions
# rtabmap visual odometry: package name differs between distros
sudo apt-get install -y ros-$DISTRO-rtabmap-ros || sudo apt-get install -y ros-$DISTRO-rtabmap-odom || \
  echo "!! rtabmap not available from apt - build it from source (see docs/SETUP.md)"
# RealSense wrapper (needs librealsense; on Jetson it is often built from source)
sudo apt-get install -y ros-$DISTRO-realsense2-camera || \
  echo "!! realsense2_camera not available from apt - build librealsense + wrapper (see docs/SETUP.md)"

echo "== 2/5 MAVROS geographic datasets"
GEO=/opt/ros/$DISTRO/lib/mavros/install_geographiclib_datasets.sh
[ -x "$GEO" ] && sudo "$GEO" || echo "   (skipped: $GEO not found)"

echo "== 3/5 Serial port + lidar permissions (no more sudo for /dev/ttyTHS1)"
sudo cp "$WS/scripts/99-nidar.rules" /etc/udev/rules.d/99-nidar.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
sudo usermod -aG dialout "$USER"
# the serial console getty must not grab the Pixhawk UART
if systemctl list-unit-files | grep -q nvgetty; then sudo systemctl disable --now nvgetty || true; fi

echo "== 3b Pixhawk Ethernet link: static 192.168.0.10 on eth0 (Pixhawk = 192.168.0.3)"
if nmcli -t -f NAME,DEVICE con show 2>/dev/null | grep -q ":eth0$"; then
  CON=$(nmcli -t -f NAME,DEVICE con show | grep ":eth0$" | cut -d: -f1)
  sudo nmcli connection modify "$CON" ipv4.method manual ipv4.addresses 192.168.0.10/24 \
       ipv4.gateway "" ipv4.never-default yes ipv6.method ignore && sudo nmcli connection up "$CON" || true
else
  echo "   (no NetworkManager profile on eth0 - nidar adds the address at start-up instead)"
fi

echo "== 4/5 Sensor drivers that are built from source (RPLidar S3)"
if [ ! -d "$WS/src/sllidar_ros2" ]; then
  git clone --depth 1 https://github.com/Slamtec/sllidar_ros2.git "$WS/src/sllidar_ros2" || \
    echo "!! could not clone sllidar_ros2 (no internet?) - copy it into $WS/src manually"
fi

echo "== 5/5 Build the workspace"
source /opt/ros/$DISTRO/setup.bash
cd "$WS"
colcon build || { rm -rf build/nidar_msgs build/nidar_nav install/nidar_msgs install/nidar_nav; colcon build; }
touch "$WS/install/.nidar_built"
sudo ln -sf "$WS/scripts/nidar.sh" /usr/local/bin/nidar

echo
echo "Done.  Log out and back in once (dialout group), then start everything with:   nidar"
