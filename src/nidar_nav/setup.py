import os
from glob import glob

from setuptools import setup

package_name = "nidar_nav"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="nidar",
    maintainer_email="user@example.com",
    description="NIDAR AirMouse autonomy",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "flight_interface = nidar_nav.flight_interface_node:main",
            "fusion = nidar_nav.fusion_node:main",
            "scan_leveler = nidar_nav.scan_leveler_node:main",
            "navigator = nidar_nav.navigator_node:main",
            "mission_manager = nidar_nav.mission_manager_node:main",
            "survivor_localizer = nidar_nav.survivor_localizer_node:main",
            "depth_safety = nidar_nav.depth_safety_node:main",
            "gcs_server = nidar_nav.gcs_server_node:main",
            "yolo_node = nidar_nav.yolo_node:main",
            "square_test = nidar_nav.square_test_node:main",
            "explore = nidar_nav.explore_node:main",
            "obstacle_bridge = nidar_nav.obstacle_bridge_node:main",
            "stereo_camera = nidar_nav.stereo_camera_node:main",
        ],
    },
)
