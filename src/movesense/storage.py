from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


class SessionStore:
    def __init__(self, path: str | Path = "movesense.db") -> None:
        self.path = str(path)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with closing(self._connect()) as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    duration_s REAL NOT NULL,
                    reps_json TEXT NOT NULL,
                    feedback_json TEXT NOT NULL,
                    mean_confidence REAL NOT NULL,
                    mean_latency_ms REAL NOT NULL
                )"""
            )
            connection.commit()

    def save(self, summary: dict[str, object]) -> int:
        with closing(self._connect()) as connection:
            cursor = connection.execute(
                "INSERT INTO sessions(created_at, duration_s, reps_json, feedback_json, mean_confidence, mean_latency_ms) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    datetime.now(timezone.utc).isoformat(),
                    float(summary.get("duration_s", 0)),
                    json.dumps(summary.get("reps", {})),
                    json.dumps(summary.get("feedback", {})),
                    float(summary.get("mean_confidence", 0)),
                    float(summary.get("mean_latency_ms", 0)),
                ),
            )
            connection.commit()
            return int(cursor.lastrowid)

    def recent(self, limit: int = 20) -> list[dict[str, object]]:
        with closing(self._connect()) as connection:
            rows = connection.execute("SELECT * FROM sessions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(row) for row in rows]
