import unittest
from pathlib import Path

from movesense.storage import SessionStore


class StorageTests(unittest.TestCase):
    def test_session_round_trip(self):
        path = Path(".test-movesense.db").resolve()
        path.unlink(missing_ok=True)
        self.addCleanup(path.unlink, missing_ok=True)
        store = SessionStore(path)
        session_id = store.save(
            {
                "duration_s": 12.5,
                "reps": {"squat": 3},
                "feedback": {"Keep your chest more upright": 1},
                "mean_confidence": 0.91,
                "mean_latency_ms": 13.2,
            }
        )
        rows = store.recent()
        self.assertEqual(rows[0]["id"], session_id)
        self.assertEqual(rows[0]["duration_s"], 12.5)
