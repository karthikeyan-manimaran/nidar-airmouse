"""RPLidar S3 + camera (Waveshare IMX219-83 stereo on CSI, or RealSense D455) + static TFs.

camera:=imx219 (default)  stereo_camera_node: left image + stereo depth on the RealSense topic names
camera:=d455              realsense2_camera
cam_pitch: camera tilted DOWN by this (rad, default 0.524 = 30 deg) - a level camera at 1 m only sees
           the floor from ~2.6 m, so a survivor sitting nearer is cut off at the image bottom.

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
from launch.substitutions import PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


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
        DeclareLaunchArgument("cam_pitch", default_value="0.524"),     # rad, + = tilted down (30 deg)
        DeclareLaunchArgument("camera", default_value="imx219"),       # imx219 | d455
        DeclareLaunchArgument("stereo_calib", default_value=os.path.expanduser("~/nidar/config/imx219_stereo.yaml")),
        DeclareLaunchArgument("start_lidar", default_value="true"),
        DeclareLaunchArgument("start_camera", default_value="true"),
    ]

    from launch.conditions import IfCondition
    lidar = Node(package="sllidar_ros2", executable="sllidar_node", name="sllidar_node", output="screen",
                 condition=IfCondition(LC("start_lidar")),
                 parameters=[{"channel_type": "serial", "serial_port": LC("lidar_port"),
                              "serial_baudrate": LC("lidar_baud"), "frame_id": "laser",
                              "inverted": False, "angle_compensate": True}])

    try:                                   # realsense2_camera is only needed for camera:=d455
        rs_launch = os.path.join(get_package_share_directory("realsense2_camera"), "launch", "rs_launch.py")
    except Exception:
        rs_launch = None
    def cam_is(name):
        return IfCondition(PythonExpression(["'", LC("start_camera"), "' == 'true' and '", LC("camera"),
                                             f"' == '{name}'"]))

    stereo = Node(package="nidar_nav", executable="stereo_camera", name="nidar_stereo", output="screen",
                  condition=cam_is("imx219"),
                  parameters=[{"calib_file": LC("stereo_calib"),
                               "cam_pitch": ParameterValue(LC("cam_pitch"), value_type=float)}])
    camera = None if rs_launch is None else IncludeLaunchDescription(
        PythonLaunchDescriptionSource(rs_launch),
        condition=cam_is("d455"),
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

    return LaunchDescription(args + [x for x in (
        static_tf("base_link", "laser", LC("lidar_x"), LC("lidar_y"), LC("lidar_z"), LC("lidar_yaw")),
        static_tf("base_link", "camera_link", LC("cam_x"), LC("cam_y"), LC("cam_z"), "0", LC("cam_pitch")),
        lidar,
        stereo,
        camera,
    ) if x is not None])
