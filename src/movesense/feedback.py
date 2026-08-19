from __future__ import annotations

from .geometry import (
    LEFT_ANKLE,
    LEFT_HIP,
    LEFT_KNEE,
    RIGHT_ANKLE,
    RIGHT_HIP,
    RIGHT_KNEE,
    angle,
    torso_lean_degrees,
)
from .types import Exercise, PoseFrame


def form_feedback(exercise: Exercise, frame: PoseFrame, phase: str) -> list[str]:
    points = frame.landmarks
    feedback: list[str] = []
    lk = angle(points, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE)
    rk = angle(points, RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE)

    if exercise == Exercise.SQUAT:
        ankle_gap = abs(float(points[LEFT_ANKLE, 0] - points[RIGHT_ANKLE, 0]))
        knee_gap = abs(float(points[LEFT_KNEE, 0] - points[RIGHT_KNEE, 0]))
        if ankle_gap > 0.03 and knee_gap < ankle_gap * 0.62:
            feedback.append("Push your knees outward")
        if phase == "down" and (lk + rk) / 2 > 108:
            feedback.append("Lower your hips a little more")
        if torso_lean_degrees(points) > 42:
            feedback.append("Keep your chest more upright")
    elif exercise == Exercise.LUNGE:
        if min(lk, rk) > 112 and phase == "down":
            feedback.append("Lower the back knee further")
        front = (LEFT_KNEE, LEFT_ANKLE) if lk < rk else (RIGHT_KNEE, RIGHT_ANKLE)
        if abs(float(points[front[0], 0] - points[front[1], 0])) > 0.12:
            feedback.append("Keep the front knee over the ankle")
        if torso_lean_degrees(points) > 38:
            feedback.append("Keep your torso upright")
    elif exercise == Exercise.JUMPING_JACK:
        wrists_high = min(points[15, 1], points[16, 1]) < min(points[11, 1], points[12, 1])
        if phase == "open" and not wrists_high:
            feedback.append("Raise both hands above shoulder level")
    return feedback[:2]
