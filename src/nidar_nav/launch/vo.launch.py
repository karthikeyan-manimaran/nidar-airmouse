"""D455 RGB-D visual odometry (rtabmap) -> /vo/odom.

This replaces the T265 tracking camera used by nickrehm/AutoQuad: the D455 has
no on-board odometry, so frame-to-map RGB-D odometry runs on the Orin.
rtabmap does NOT publish TF here - nidar_fusion owns odom->base_link.
"""
from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def _rtabmap_pkg():
    # Foxy: rtabmap_ros ; Humble and newer: rtabmap_odom
    for pkg in ("rtabmap_odom", "rtabmap_ros"):
        try:
            get_package_share_directory(pkg)
            return pkg
        except PackageNotFoundError:
            continue
    raise RuntimeError("rtabmap not installed: sudo apt install ros-foxy-rtabmap-ros")


def generate_launch_description():
    params = {
        "frame_id": "base_link",
        "odom_frame_id": "vo_odom",
        "publish_tf": False,
        "approx_sync": True,
        "queue_size": 10,
        "wait_for_transform": 0.2,
        # rtabmap parameters are strings
        "Odom/Strategy": "0",              # frame-to-map
        "Odom/ResetCountdown": "1",        # auto-restart after being lost (fusion handles the frame change)
        "Odom/GuessMotion": "true",
        "Vis/FeatureType": "8",            # GFTT/ORB: fast on ARM
        "Vis/MaxFeatures": "600",
        "Vis/MinInliers": "15",
        "Vis/MaxDepth": "6.0",             # D455 depth is poor beyond ~6 m
        "Vis/CorNNDR": "0.8",
        "Reg/Force3DoF": "false",
        "OdomF2M/MaxSize": "1500",
    }
    return LaunchDescription([
        Node(package=_rtabmap_pkg(), executable="rgbd_odometry", name="vo", output="screen",
             parameters=[params],
             remappings=[("rgb/image", "/camera/color/image_raw"),
                         ("depth/image", "/camera/aligned_depth_to_color/image_raw"),
                         ("rgb/camera_info", "/camera/color/camera_info"),
                         ("odom", "/vo/odom")]),
    ])
