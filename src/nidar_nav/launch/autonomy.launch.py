"""SLAM + the NIDAR autonomy nodes (everything except sensor drivers and MAVROS)."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration as LC
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory("nidar_nav")
    cfg = os.path.join(share, "config", "nidar.yaml")
    slam_cfg = os.path.join(share, "config", "slam_toolbox.yaml")

    def n(exe, name, **kw):
        return Node(package="nidar_nav", executable=exe, name=name, output="screen", parameters=[cfg], **kw)

    return LaunchDescription([
        DeclareLaunchArgument("start_yolo", default_value="false",
                              description="run the bundled ultralytics YOLO adapter"),
        DeclareLaunchArgument("yolo_model", default_value="/home/nvidia/models/survivor.engine"),

        Node(package="slam_toolbox", executable="async_slam_toolbox_node", name="slam_toolbox",
             output="screen", parameters=[slam_cfg]),

        n("scan_leveler", "nidar_scan_leveler"),
        n("fusion", "nidar_fusion"),
        n("flight_interface", "nidar_flight"),
        n("depth_safety", "nidar_depth_safety"),
        n("navigator", "nidar_navigator"),
        n("mission_manager", "nidar_mission"),
        n("survivor_localizer", "nidar_survivors"),
        n("gcs_server", "nidar_gcs"),
        Node(package="nidar_nav", executable="yolo_node", name="nidar_yolo", output="screen",
             condition=IfCondition(LC("start_yolo")),
             parameters=[cfg, {"model_path": LC("yolo_model")}]),
    ])
