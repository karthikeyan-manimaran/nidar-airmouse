"""Small ROS helpers shared by the nodes (no cv_bridge dependency)."""
import math

import numpy as np
from rclpy.qos import (QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile,
                       QoSReliabilityPolicy)

# Best-effort/volatile subscriber: compatible with BOTH reliable and best-effort
# publishers (mavros, realsense, sllidar all differ).
QOS_SENSOR = QoSProfile(history=QoSHistoryPolicy.KEEP_LAST, depth=5,
                        reliability=QoSReliabilityPolicy.BEST_EFFORT,
                        durability=QoSDurabilityPolicy.VOLATILE)
QOS_RELIABLE = QoSProfile(history=QoSHistoryPolicy.KEEP_LAST, depth=10,
                          reliability=QoSReliabilityPolicy.RELIABLE,
                          durability=QoSDurabilityPolicy.VOLATILE)
# latched topic (late subscribers get the last value)
QOS_LATCHED = QoSProfile(history=QoSHistoryPolicy.KEEP_LAST, depth=1,
                         reliability=QoSReliabilityPolicy.RELIABLE,
                         durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)


def yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def quat_from_yaw(yaw: float):
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


def quat_to_matrix(q) -> np.ndarray:
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def transform_to_matrix(tf) -> np.ndarray:
    """geometry_msgs/TransformStamped -> 4x4."""
    m = np.eye(4)
    m[:3, :3] = quat_to_matrix(tf.transform.rotation)
    t = tf.transform.translation
    m[:3, 3] = (t.x, t.y, t.z)
    return m


def image_to_numpy(msg) -> np.ndarray:
    """sensor_msgs/Image -> HxWxC (or HxW) ndarray. Supports rgb8/bgr8/mono8/16UC1/32FC1."""
    enc = msg.encoding
    h, w = msg.height, msg.width
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if enc in ("rgb8", "bgr8"):
        return buf.reshape(h, msg.step)[:, :w * 3].reshape(h, w, 3)
    if enc == "mono8":
        return buf.reshape(h, msg.step)[:, :w]
    if enc in ("16UC1", "mono16"):
        return buf.view(np.uint16).reshape(h, msg.step // 2)[:, :w]
    if enc == "32FC1":
        return buf.view(np.float32).reshape(h, msg.step // 4)[:, :w]
    raise ValueError(f"unsupported image encoding {enc}")


def depth_to_metres(depth: np.ndarray, encoding: str) -> np.ndarray:
    if encoding in ("16UC1", "mono16"):
        return depth.astype(np.float32) * 0.001
    return depth.astype(np.float32)


def stamp_to_sec(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def numpy_to_image(arr: np.ndarray, encoding: str, stamp=None, frame_id: str = ""):
    """HxW(xC) ndarray -> sensor_msgs/Image (bgr8 / rgb8 / mono8 / 16UC1 / 32FC1), no cv_bridge."""
    from sensor_msgs.msg import Image
    a = np.ascontiguousarray(arr)
    m = Image()
    if stamp is not None:
        m.header.stamp = stamp
    m.header.frame_id = frame_id
    m.height, m.width = int(a.shape[0]), int(a.shape[1])
    m.encoding = encoding
    m.is_bigendian = 0
    m.step = int(a.strides[0])
    m.data = a.tobytes()
    return m
