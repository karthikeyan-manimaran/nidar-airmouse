"""MAVROS for PX4 (Pixhawk 6X Pro) over a serial link to the Orin NX."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory("mavros")
    return LaunchDescription([
        DeclareLaunchArgument("fcu_url", default_value="serial:///dev/ttyTHS1:921600",
                              description="Pixhawk TELEM2 <-> Orin UART (PX4 MAV_1_CONFIG=TELEM2, 921600)"),
        DeclareLaunchArgument("gcs_url", default_value="",
                              description="optional MAVLink GCS (e.g. udp://@192.168.1.50 for Mission Planner)"),
        Node(
            package="mavros", executable="mavros_node", namespace="mavros", output="screen",
            parameters=[
                os.path.join(share, "launch", "px4_pluginlists.yaml"),
                os.path.join(share, "launch", "px4_config.yaml"),
                {"fcu_url": LaunchConfiguration("fcu_url"),
                 "gcs_url": LaunchConfiguration("gcs_url"),
                 "tgt_system": 1, "tgt_component": 1,
                 "system_id": 255, "component_id": 240,
                 "fcu_protocol": "v2.0"},
            ],
        ),
    ])
