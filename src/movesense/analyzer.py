from __future__ import annotations

import time
from collections import deque

import cv2
import numpy as np

from .counters import RepCounters
from .feedback import form_feedback
from .geometry import normalized_landmarks
from .model import PoseClassifier
from .types import AnalysisResult, Exercise, PoseFrame


class MoveSenseAnalyzer:
    def __init__(self, sequence_length: int = 30) -> None:
        self.classifier = PoseClassifier()
        self.sequence: deque[np.ndarray] = deque(maxlen=sequence_length)
        self.counters = RepCounters()
        self.latencies: deque[float] = deque(maxlen=60)

    def reset(self) -> None:
        self.sequence.clear()
        self.counters.reset()
        self.latencies.clear()

    def analyze_pose(self, frame: PoseFrame, exercise_mode: str | Exercise = Exercise.AUTO) -> AnalysisResult:
        started = time.perf_counter()
        normalized = normalized_landmarks(frame.landmarks)
        self.sequence.append(normalized)
        predicted, confidence = self.classifier.predict(np.asarray(self.sequence))
        selected = Exercise(exercise_mode)
        exercise = predicted if selected == Exercise.AUTO else selected
        state = self.counters.update(exercise, frame)
        feedback = form_feedback(exercise, frame, state.phase)
        latency_ms = (time.perf_counter() - started) * 1000
        self.latencies.append(latency_ms)
        return AnalysisResult(
            exercise=exercise,
            confidence=confidence if selected == Exercise.AUTO else 1.0,
            reps=self.counters.counts(),
            feedback=feedback,
            latency_ms=latency_ms,
            fps=1000.0 / max(float(np.mean(self.latencies)), 1e-5),
            pose_detected=True,
            phase=state.phase,
            measurements=state.measurements.copy(),
        )

    @staticmethod
    def annotate(image: np.ndarray, result: AnalysisResult) -> np.ndarray:
        output = image.copy()
        overlay = output.copy()
        cv2.rectangle(overlay, (8, 8), (430, 150), (10, 16, 26), -1)
        cv2.addWeighted(overlay, 0.78, output, 0.22, 0, output)
        accent = (80, 220, 170)
        cv2.putText(output, f"{result.exercise.value.replace('_', ' ').upper()}  |  {result.phase}", (24, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.72, accent, 2)
        reps = result.reps.get(result.exercise.value, 0)
        cv2.putText(output, f"REPS {reps}   FPS {result.fps:.1f}   {result.confidence:.0%}", (24, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.57, (235, 240, 248), 1)
        cv2.putText(output, f"PHASE {result.phase.upper()}", (24, 101), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 190, 255), 1)
        message = result.feedback[0] if result.feedback else "Form looks good"
        cv2.putText(output, message, (24, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (100, 235, 190), 1)
        return output
