"""MAVROS for PX4 (Pixhawk 6X Pro) over a serial link to the Orin NX."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # our own ROS 2 params file: the ones shipped with ros-foxy-mavros are ROS 1 format
    cfg = os.path.join(get_package_share_directory("nidar_nav"), "config", "mavros_px4.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("fcu_url", default_value="serial:///dev/ttyTHS0:921600",
                              description="Pixhawk link: serial:///dev/ttyTHS0:921600 = TELEM2 (default) or Ethernet udp://:14540@192.168.0.3:14540"),
        DeclareLaunchArgument("gcs_url", default_value="",
                              description="optional MAVLink GCS (e.g. udp://@192.168.1.50 for Mission Planner)"),
        Node(
            package="mavros", executable="mavros_node", namespace="mavros", output="screen",
            parameters=[
                cfg,
                {"fcu_url": LaunchConfiguration("fcu_url"),
                 "gcs_url": LaunchConfiguration("gcs_url"),
                 "tgt_system": 1, "tgt_component": 1,
                 "system_id": 255, "component_id": 240,
                 "fcu_protocol": "v2.0"},
            ],
        ),
    ])
