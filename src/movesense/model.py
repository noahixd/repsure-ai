from __future__ import annotations

import numpy as np

from .geometry import (
    LEFT_ANKLE,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ANKLE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    angle,
)
from .types import Exercise

class PoseClassifier:
    def predict(self, sequence: np.ndarray) -> tuple[Exercise, float]:
        return self._heuristic(sequence[-1])

    @staticmethod
    def _heuristic(points: np.ndarray) -> tuple[Exercise, float]:
        lk = angle(points, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE)
        rk = angle(points, RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE)
        wrist_up = points[LEFT_WRIST, 1] < points[LEFT_SHOULDER, 1] and points[RIGHT_WRIST, 1] < points[RIGHT_SHOULDER, 1]
        ankle_gap = abs(float(points[LEFT_ANKLE, 0] - points[RIGHT_ANKLE, 0]))
        shoulder_gap = abs(float(points[LEFT_SHOULDER, 0] - points[RIGHT_SHOULDER, 0])) + 1e-6
        if wrist_up and ankle_gap / shoulder_gap > 1.25:
            return Exercise.JUMPING_JACK, 0.82
        if abs(lk - rk) > 28 and min(lk, rk) < 125:
            return Exercise.LUNGE, 0.76
        if (lk + rk) / 2 < 145:
            return Exercise.SQUAT, 0.72
        return Exercise.NEUTRAL, 0.65
