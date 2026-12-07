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
        # frame-to-frame + KLT optical flow: ~3-4x cheaper than frame-to-map feature matching.
        # nidar_fusion only uses VO *increments* (SLAM removes drift), so F2F accuracy is enough.
        "Odom/Strategy": "1",              # frame-to-frame
        "Vis/CorType": "1",                # optical-flow correspondences (KLT) instead of descriptor matching
        "Odom/ResetCountdown": "1",        # auto-restart after being lost (fusion handles the frame change)
        "Odom/GuessMotion": "true",
        "Vis/FeatureType": "8",            # GFTT/ORB: fast on ARM
        "Vis/MaxFeatures": "400",
        "Vis/MinInliers": "15",
        "Vis/MaxDepth": "6.0",             # D455 depth is poor beyond ~6 m
        "Vis/CorNNDR": "0.8",
        "Reg/Force3DoF": "false",
        "OdomF2M/MaxSize": "1000",
    }
    return LaunchDescription([
        Node(package=_rtabmap_pkg(), executable="rgbd_odometry", name="vo", output="screen",
             parameters=[params],
             remappings=[("rgb/image", "/camera/color/image_raw"),
                         ("depth/image", "/camera/aligned_depth_to_color/image_raw"),
                         ("rgb/camera_info", "/camera/color/camera_info"),
                         ("odom", "/vo/odom")]),
    ])
