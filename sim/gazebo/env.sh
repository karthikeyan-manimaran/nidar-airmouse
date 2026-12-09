# Environment for the NIDAR Gazebo simulation - sourced by sim/gazebo/run_gazebo_sim.sh (see docs/GAZEBO_SIM.md)
GZ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NIDAR_WS="$(cd "$GZ_DIR/../.." && pwd)"
PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"
DEPS="${NIDAR_SIM_DEPS:-$HOME/nidar_sim_deps}"
set +u
source /opt/ros/humble/setup.bash
source "$NIDAR_WS/install/setup.bash"
# PX4's Gazebo setup (models, plugins incl. the optical-flow sensor, server config)
source "$PX4_DIR/build/px4_sitl_default/rootfs/gz_env.sh"
export GZ_SIM_RESOURCE_PATH="$GZ_DIR/models:$GZ_DIR/generated/models:$GZ_DIR/generated:$GZ_SIM_RESOURCE_PATH:$HOME/.gz/fuel/fuel.gazebosim.org/openrobotics/models"
# slam_toolbox: system package if installed, else the copy unpacked without root (docs/GAZEBO_SIM.md)
if ! ros2 pkg prefix slam_toolbox >/dev/null 2>&1 && [ -d "$DEPS/root/opt/ros/humble" ]; then
  export LD_LIBRARY_PATH="$DEPS/root/usr/lib:$DEPS/root/usr/lib/x86_64-linux-gnu:$DEPS/root/opt/ros/humble/lib:$LD_LIBRARY_PATH"
  export AMENT_PREFIX_PATH="$DEPS/root/opt/ros/humble:$AMENT_PREFIX_PATH"
fi
# ultralytics (YOLO): pip install, or the copy in $DEPS/pylib
python3 -c "import ultralytics" 2>/dev/null || export PYTHONPATH="$DEPS/pylib:$PYTHONPATH"
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-42}
