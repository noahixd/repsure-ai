from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class Exercise(str, Enum):
    AUTO = "auto"
    SQUAT = "squat"
    LUNGE = "lunge"
    JUMPING_JACK = "jumping_jack"
    NEUTRAL = "neutral"


@dataclass(slots=True)
class PoseFrame:
    """MediaPipe-compatible landmarks shaped (33, 4): x, y, z, visibility."""

    landmarks: np.ndarray
    timestamp: float = 0.0

    def __post_init__(self) -> None:
        self.landmarks = np.asarray(self.landmarks, dtype=np.float32)
        if self.landmarks.shape != (33, 4):
            raise ValueError(f"Expected landmarks shaped (33, 4), got {self.landmarks.shape}")

    @property
    def mean_visibility(self) -> float:
        return float(np.mean(self.landmarks[:, 3]))


@dataclass(slots=True)
class AnalysisResult:
    exercise: Exercise = Exercise.NEUTRAL
    confidence: float = 0.0
    reps: dict[str, int] = field(default_factory=dict)
    feedback: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    fps: float = 0.0
    pose_detected: bool = False
    phase: str = "unknown"
    measurements: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "exercise": self.exercise.value,
            "confidence": round(self.confidence, 3),
            "reps": self.reps,
            "feedback": self.feedback,
            "latency_ms": round(self.latency_ms, 2),
            "fps": round(self.fps, 2),
            "pose_detected": self.pose_detected,
            "phase": self.phase,
            "measurements": {key: round(value, 3) for key, value in self.measurements.items()},
        }
