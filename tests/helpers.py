import numpy as np

from movesense.types import PoseFrame


def standing_pose() -> PoseFrame:
    points = np.zeros((33, 4), dtype=np.float32)
    points[:, 3] = 1.0
    points[11, :3], points[12, :3] = [0.42, 0.25, 0], [0.58, 0.25, 0]
    points[13, :3], points[14, :3] = [0.40, 0.43, 0], [0.60, 0.43, 0]
    points[15, :3], points[16, :3] = [0.40, 0.58, 0], [0.60, 0.58, 0]
    points[23, :3], points[24, :3] = [0.45, 0.50, 0], [0.55, 0.50, 0]
    points[25, :3], points[26, :3] = [0.45, 0.70, 0], [0.55, 0.70, 0]
    points[27, :3], points[28, :3] = [0.45, 0.90, 0], [0.55, 0.90, 0]
    return PoseFrame(points)


def squat_pose() -> PoseFrame:
    points = standing_pose().landmarks.copy()
    points[23, :3], points[24, :3] = [0.40, 0.62, 0], [0.60, 0.62, 0]
    points[25, :3], points[26, :3] = [0.40, 0.75, 0], [0.60, 0.75, 0]
    points[27, :3], points[28, :3] = [0.58, 0.75, 0], [0.42, 0.75, 0]
    return PoseFrame(points)


def lunge_pose() -> PoseFrame:
    points = standing_pose().landmarks.copy()
    points[23, :3] = [0.42, 0.55, 0]
    points[25, :3] = [0.42, 0.72, 0]
    points[27, :3] = [0.62, 0.72, 0]
    points[24, :3], points[26, :3], points[28, :3] = [0.55, 0.50, 0], [0.62, 0.68, 0], [0.76, 0.86, 0]
    return PoseFrame(points)


def jumping_jack_open_pose() -> PoseFrame:
    points = standing_pose().landmarks.copy()
    points[15, :3], points[16, :3] = [0.28, 0.08, 0], [0.72, 0.08, 0]
    points[27, :3], points[28, :3] = [0.28, 0.90, 0], [0.72, 0.90, 0]
    return PoseFrame(points)


def front_view_squat_pose() -> PoseFrame:
    """A front-facing squat where projected knee angles remain nearly straight."""
    points = standing_pose().landmarks.copy()
    points[23, 1], points[24, 1] = 0.68, 0.68
    points[25, 1], points[26, 1] = 0.72, 0.72
    return PoseFrame(points)


def bowed_torso_pose() -> PoseFrame:
    """Head/shoulders bow down while hips and legs remain standing."""
    points = standing_pose().landmarks.copy()
    points[11, 1], points[12, 1] = 0.43, 0.43
    points[13, 1], points[14, 1] = 0.52, 0.52
    points[15, 1], points[16, 1] = 0.64, 0.64
    return PoseFrame(points)
