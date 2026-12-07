"""RPLidar S3 + RealSense D455 + static TFs.

!! Measure your airframe and edit the mount offsets below (metres, relative to
   base_link = flight-controller centre, x forward, y left, z up).
!! Driver package/argument names differ between releases - verify against the
   versions you installed (see docs/SETUP.md).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration as LC
from launch_ros.actions import Node


def static_tf(parent, child, x, y, z, yaw="0", pitch="0", roll="0"):
    # ROS 2 Foxy positional syntax: x y z yaw pitch roll parent child
    return Node(package="tf2_ros", executable="static_transform_publisher",
                arguments=[x, y, z, yaw, pitch, roll, parent, child])


def generate_launch_description():
    args = [
        DeclareLaunchArgument("lidar_port", default_value="/dev/rplidar"),   # udev symlink, see scripts/99-nidar.rules
        DeclareLaunchArgument("lidar_baud", default_value="1000000"),   # S2/S3 1000000, A3 256000, A1/A2 115200
        DeclareLaunchArgument("lidar_x", default_value="0.0"),
        DeclareLaunchArgument("lidar_y", default_value="0.0"),
        DeclareLaunchArgument("lidar_z", default_value="0.08"),
        # sllidar's laser-frame +x is the side OPPOSITE the triangle mark on the S3's top cover
        # (measured: device 0 deg comes out at 180 deg in /scan).  Our S3 is mounted with its
        # triangle facing the drone's nose (same as the Pixhawk arrow) -> yaw = pi.
        DeclareLaunchArgument("lidar_yaw", default_value="3.14159"),
        DeclareLaunchArgument("cam_x", default_value="0.15"),
        DeclareLaunchArgument("cam_y", default_value="0.0"),
        DeclareLaunchArgument("cam_z", default_value="0.05"),
        DeclareLaunchArgument("start_lidar", default_value="true"),
        DeclareLaunchArgument("start_camera", default_value="true"),
    ]

    from launch.conditions import IfCondition
    lidar = Node(package="sllidar_ros2", executable="sllidar_node", name="sllidar_node", output="screen",
                 condition=IfCondition(LC("start_lidar")),
                 parameters=[{"channel_type": "serial", "serial_port": LC("lidar_port"),
                              "serial_baudrate": LC("lidar_baud"), "frame_id": "laser",
                              "inverted": False, "angle_compensate": True}])

    rs_launch = os.path.join(get_package_share_directory("realsense2_camera"), "launch", "rs_launch.py")
    camera = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(rs_launch),
        condition=IfCondition(LC("start_camera")),
        launch_arguments={
            # both spellings: wrapper releases differ, unknown ones are ignored
            "align_depth": "true", "align_depth.enable": "true",
            "enable_gyro": "false", "enable_accel": "false",
            "enable_infra1": "false", "enable_infra2": "false",
            "pointcloud.enable": "false",
            # hardware-synced framesets: colour and aligned depth get the SAME timestamp
            # (without it rtabmap pairs frames one period = 33 ms apart -> worse VO)
            "enable_sync": "true",
            # 15 fps: halves driver + depth-alignment CPU and every image subscriber; VO tracks fine at 0.5 m/s
            "rgb_camera.profile": "640x360x15", "depth_module.profile": "640x360x15",
            "color_width": "640", "color_height": "360", "color_fps": "15",
            "depth_width": "640", "depth_height": "360", "depth_fps": "15",
        }.items())

    return LaunchDescription(args + [
        static_tf("base_link", "laser", LC("lidar_x"), LC("lidar_y"), LC("lidar_z"), LC("lidar_yaw")),
        static_tf("base_link", "camera_link", LC("cam_x"), LC("cam_y"), LC("cam_z")),
        lidar,
        camera,
    ])
