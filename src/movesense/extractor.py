from __future__ import annotations

import time

import cv2
import numpy as np

from .types import PoseFrame


class MediaPipeExtractor:
    def __init__(self, model_complexity: int = 1) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError("Install mediapipe to process images: pip install -r requirements.txt") from exc
        self.mp = mp
        self.pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=model_complexity,
            smooth_landmarks=True,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.55,
        )

    def process(self, image_bgr: np.ndarray) -> tuple[PoseFrame | None, np.ndarray]:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb)
        output = image_bgr.copy()
        if not result.pose_landmarks:
            return None, output
        landmarks = np.array(
            [[p.x, p.y, p.z, p.visibility] for p in result.pose_landmarks.landmark],
            dtype=np.float32,
        )
        self.mp.solutions.drawing_utils.draw_landmarks(
            output,
            result.pose_landmarks,
            self.mp.solutions.pose.POSE_CONNECTIONS,
        )
        return PoseFrame(landmarks, time.monotonic()), output

    def close(self) -> None:
        self.pose.close()
