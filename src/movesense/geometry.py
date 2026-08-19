from __future__ import annotations

import numpy as np


LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_KNEE, RIGHT_KNEE = 25, 26
LEFT_ANKLE, RIGHT_ANKLE = 27, 28


def midpoint(points: np.ndarray, left: int, right: int) -> np.ndarray:
    return (points[left, :3] + points[right, :3]) / 2.0


def distance(points: np.ndarray, a: int, b: int) -> float:
    return float(np.linalg.norm(points[a, :3] - points[b, :3]))


def angle(points: np.ndarray, a: int, b: int, c: int) -> float:
    """Angle ABC in degrees, robust to zero-length vectors."""
    ba = points[a, :3] - points[b, :3]
    bc = points[c, :3] - points[b, :3]
    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if denom < 1e-8:
        return 0.0
    cosine = float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def torso_lean_degrees(points: np.ndarray) -> float:
    shoulder = midpoint(points, LEFT_SHOULDER, RIGHT_SHOULDER)
    hip = midpoint(points, LEFT_HIP, RIGHT_HIP)
    vector = shoulder[:2] - hip[:2]
    vertical = np.array([0.0, -1.0], dtype=np.float32)
    denom = float(np.linalg.norm(vector))
    if denom < 1e-8:
        return 0.0
    cosine = float(np.clip(np.dot(vector, vertical) / denom, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def normalized_landmarks(frame: np.ndarray, min_visibility: float = 0.25) -> np.ndarray:
    """Hip-center and torso-scale pose while preserving visibility as feature four."""
    points = np.asarray(frame, dtype=np.float32).copy()
    if points.shape != (33, 4):
        raise ValueError("Landmarks must have shape (33, 4)")
    hip = midpoint(points, LEFT_HIP, RIGHT_HIP)
    shoulder = midpoint(points, LEFT_SHOULDER, RIGHT_SHOULDER)
    scale = float(np.linalg.norm(shoulder - hip))
    if scale < 1e-5:
        scale = max(distance(points, LEFT_SHOULDER, RIGHT_SHOULDER), 1e-5)
    points[:, :3] = (points[:, :3] - hip) / scale
    invisible = points[:, 3] < min_visibility
    points[invisible, :3] = 0.0
    return points


def key_angles(points: np.ndarray) -> dict[str, float]:
    return {
        "left_knee": angle(points, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
        "right_knee": angle(points, RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
        "left_hip": angle(points, LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE),
        "right_hip": angle(points, RIGHT_SHOULDER, RIGHT_HIP, RIGHT_KNEE),
        "left_elbow": angle(points, LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
        "right_elbow": angle(points, RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
        "torso_lean": torso_lean_degrees(points),
    }
