"""Everything: MAVROS + sensors + visual odometry + SLAM + fusion + autonomy + GCS.
   Normally started by scripts/nidar.sh (one command)."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration as LC


def generate_launch_description():
    share = get_package_share_directory("nidar_nav")

    def inc(name, **args):
        return IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(share, "launch", name)),
            launch_arguments={k: v for k, v in args.items()}.items())

    return LaunchDescription([
        DeclareLaunchArgument("fcu_url", default_value="serial:///dev/ttyTHS1:921600"),
        DeclareLaunchArgument("lidar_port", default_value="/dev/rplidar"),
        DeclareLaunchArgument("start_yolo", default_value="false"),
        DeclareLaunchArgument("yolo_model", default_value="/home/nvidia/models/survivor.engine"),
        inc("mavros.launch.py", fcu_url=LC("fcu_url")),
        inc("sensors.launch.py", lidar_port=LC("lidar_port")),
        inc("vo.launch.py"),
        inc("autonomy.launch.py", start_yolo=LC("start_yolo"), yolo_model=LC("yolo_model")),
    ])
