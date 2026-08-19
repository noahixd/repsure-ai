from __future__ import annotations

from dataclasses import dataclass, field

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
from .types import Exercise, PoseFrame


@dataclass
class CounterState:
    reps: int = 0
    phase: str = "up"
    candidate: str = ""
    candidate_frames: int = 0
    baseline_hip_y: float | None = None
    baseline_leg_scale: float | None = None
    measurements: dict[str, float] = field(default_factory=dict)


class RepCounters:
    def __init__(self) -> None:
        self.states = {exercise: CounterState() for exercise in (Exercise.SQUAT, Exercise.LUNGE, Exercise.JUMPING_JACK)}

    def reset(self) -> None:
        for state in self.states.values():
            state.reps = 0
            state.phase = "up"
            state.candidate = ""
            state.candidate_frames = 0
            state.baseline_hip_y = None
            state.baseline_leg_scale = None
            state.measurements.clear()

    def update(self, exercise: Exercise, frame: PoseFrame) -> CounterState:
        if exercise not in self.states:
            return CounterState()
        state = self.states[exercise]
        points = frame.landmarks
        if exercise == Exercise.SQUAT:
            knee = (angle(points, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE) + angle(points, RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE)) / 2
            shoulder_y = float(np.mean(points[[LEFT_SHOULDER, RIGHT_SHOULDER], 1]))
            hip_y = float(np.mean(points[[LEFT_HIP, RIGHT_HIP], 1]))
            ankle_y = float(np.mean(points[[LEFT_ANKLE, RIGHT_ANKLE], 1]))
            if state.baseline_hip_y is None or state.baseline_leg_scale is None:
                state.baseline_hip_y = hip_y
                state.baseline_leg_scale = max(ankle_y - hip_y, 1e-5)
            hip_drop = (hip_y - state.baseline_hip_y) / state.baseline_leg_scale
            if state.phase == "up" and knee > 155 and abs(hip_drop) < 0.10:
                state.baseline_hip_y = state.baseline_hip_y * 0.97 + hip_y * 0.03
                current_scale = max(ankle_y - hip_y, 1e-5)
                state.baseline_leg_scale = state.baseline_leg_scale * 0.97 + current_scale * 0.03
            state.measurements = {
                "knee_angle": knee,
                "hip_drop": hip_drop,
                "torso_span": max(hip_y - shoulder_y, 0.0),
            }

            # A bowed head/torso does not move the hip landmark, so it cannot
            # satisfy hip_drop. A real squat must bend the knees or lower hips.
            # MediaPipe's projected knee angle can remain fairly open in a
            # front-facing squat, so combine knee bend with hip displacement.
            # Strong poses transition immediately; borderline poses still need
            # two frames to reject landmark jitter.
            down = knee < 138 or hip_drop > 0.14
            strong_down = knee < 120 or hip_drop > 0.25
            up = knee > 150 and hip_drop < 0.10
            strong_up = knee > 165 and hip_drop < 0.06
            target = "down" if state.phase == "up" and down else "up" if state.phase == "down" and up else ""
            if target:
                if state.candidate == target:
                    state.candidate_frames += 1
                else:
                    state.candidate, state.candidate_frames = target, 1
                confirmation_frames = 1 if (target == "down" and strong_down) or (target == "up" and strong_up) else 2
                if state.candidate_frames >= confirmation_frames:
                    if target == "up":
                        state.reps += 1
                    state.phase = target
                    state.candidate, state.candidate_frames = "", 0
            else:
                state.candidate, state.candidate_frames = "", 0
        elif exercise == Exercise.LUNGE:
            knee = min(angle(points, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE), angle(points, RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE))
            if knee < 105:
                state.phase = "down"
            elif knee > 155 and state.phase == "down":
                state.reps += 1
                state.phase = "up"
        else:
            wrists_up = points[LEFT_WRIST, 1] < points[LEFT_SHOULDER, 1] and points[RIGHT_WRIST, 1] < points[RIGHT_SHOULDER, 1]
            ankle_gap = abs(float(points[LEFT_ANKLE, 0] - points[RIGHT_ANKLE, 0]))
            shoulder_gap = abs(float(points[LEFT_SHOULDER, 0] - points[RIGHT_SHOULDER, 0])) + 1e-6
            open_pose = wrists_up and ankle_gap / shoulder_gap > 1.25
            closed_pose = not wrists_up and ankle_gap / shoulder_gap < 0.85
            if open_pose:
                state.phase = "open"
            elif closed_pose and state.phase == "open":
                state.reps += 1
                state.phase = "closed"
        return state

    def counts(self) -> dict[str, int]:
        return {exercise.value: state.reps for exercise, state in self.states.items()}
