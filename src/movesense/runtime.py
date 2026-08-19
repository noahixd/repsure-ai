from __future__ import annotations

import threading
import time
import uuid
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .analyzer import MoveSenseAnalyzer
from .extractor import MediaPipeExtractor
from .storage import SessionStore
@dataclass
class LiveSession:
    analyzer: MoveSenseAnalyzer = field(default_factory=MoveSenseAnalyzer)
    extractor: MediaPipeExtractor = field(default_factory=MediaPipeExtractor)
    started_at: float = field(default_factory=time.monotonic)
    confidence: deque[float] = field(default_factory=lambda: deque(maxlen=600))
    latency: deque[float] = field(default_factory=lambda: deque(maxlen=600))
    feedback: Counter[str] = field(default_factory=Counter)
    lock: threading.Lock = field(default_factory=threading.Lock)
    last_seen: float = field(default_factory=time.monotonic)

    def reset(self) -> None:
        with self.lock:
            self.analyzer.reset()
            self.started_at = time.monotonic()
            self.confidence.clear()
            self.latency.clear()
            self.feedback.clear()
            self.last_seen = time.monotonic()

    def summary(self) -> dict[str, object]:
        return {
            "duration_s": round(time.monotonic() - self.started_at, 1),
            "reps": self.analyzer.counters.counts(),
            "feedback": dict(self.feedback),
            "mean_confidence": round(float(np.mean(self.confidence)) if self.confidence else 0.0, 3),
            "mean_latency_ms": round(float(np.mean(self.latency)) if self.latency else 0.0, 2),
        }

    def close(self) -> None:
        with self.lock:
            self.extractor.close()


class LiveSessionManager:
    def __init__(self, database: str | Path, ttl_seconds: int = 1800, max_sessions: int = 8) -> None:
        self.store = SessionStore(database)
        self.sessions: dict[str, LiveSession] = {}
        self.lock = threading.Lock()
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions

    def _cleanup_locked(self) -> None:
        now = time.monotonic()
        expired = [key for key, value in self.sessions.items() if now - value.last_seen > self.ttl_seconds]
        for key in expired:
            self.sessions.pop(key).close()
        while len(self.sessions) >= self.max_sessions:
            oldest = min(self.sessions, key=lambda key: self.sessions[key].last_seen)
            self.sessions.pop(oldest).close()

    def create(self) -> str:
        session_id = uuid.uuid4().hex
        session = LiveSession()
        with self.lock:
            self._cleanup_locked()
            self.sessions[session_id] = session
        return session_id

    def get(self, session_id: str) -> LiveSession:
        with self.lock:
            session = self.sessions[session_id]
            session.last_seen = time.monotonic()
            return session

    def analyze(self, session_id: str, image, exercise: str) -> dict[str, object]:
        session = self.get(session_id)
        with session.lock:
            started = time.perf_counter()
            frame, _ = session.extractor.process(image)
            if frame is None:
                return {"pose_detected": False, "message": "Move back so your full body is visible"}
            core = (11, 12, 23, 24, 25, 26)
            ankles = (27, 28)
            core_visibility = frame.landmarks[list(core), 3]
            ankle_visibility = frame.landmarks[list(ankles), 3]
            if float(np.min(core_visibility)) < 0.40 or float(np.mean(ankle_visibility)) < 0.25:
                return {"pose_detected": False, "message": "Keep shoulders, hips, knees, and ankles visible"}
            result = session.analyzer.analyze_pose(frame, exercise)
            result.latency_ms = (time.perf_counter() - started) * 1000
            session.confidence.append(result.confidence)
            session.latency.append(result.latency_ms)
            session.feedback.update(result.feedback)
            return result.as_dict()

    def reset(self, session_id: str) -> None:
        self.get(session_id).reset()

    def save(self, session_id: str) -> dict[str, object]:
        session = self.get(session_id)
        with session.lock:
            summary = session.summary()
            record_id = self.store.save(summary)
        return {"session_id": record_id, **summary}

    def remove(self, session_id: str) -> None:
        with self.lock:
            session = self.sessions.pop(session_id, None)
        if session is not None:
            session.close()

    def close_all(self) -> None:
        with self.lock:
            sessions = list(self.sessions.values())
            self.sessions.clear()
        for session in sessions:
            session.close()
