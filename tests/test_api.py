import unittest

import cv2
import numpy as np
from fastapi.testclient import TestClient

from movesense.api import app


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_health_and_product_page(self):
        self.assertEqual(self.client.get("/health").json()["status"], "ok")
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("RepSure AI", page.text)
        self.assertNotIn("MoveSense AI", page.text)
        self.assertNotIn("Motion Run", page.text)

    def test_blank_frame_returns_no_pose(self):
        session_id = self.client.post("/api/session").json()["session_id"]
        ok, encoded = cv2.imencode(".jpg", np.zeros((360, 480, 3), dtype=np.uint8))
        self.assertTrue(ok)
        response = self.client.post(
            "/api/analyze",
            data={"session_id": session_id, "exercise": "squat"},
            files={"frame": ("frame.jpg", encoded.tobytes(), "image/jpeg")},
        )
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["pose_detected"])
        self.assertEqual(
            self.client.post("/api/session/stop", json={"session_id": session_id}).status_code,
            200,
        )
        expired = self.client.post(
            "/api/analyze",
            data={"session_id": session_id, "exercise": "squat"},
            files={"frame": ("frame.jpg", encoded.tobytes(), "image/jpeg")},
        )
        self.assertEqual(expired.status_code, 404)

    def test_rejects_invalid_and_oversized_frames(self):
        session_id = self.client.post("/api/session").json()["session_id"]
        invalid = self.client.post(
            "/api/analyze",
            data={"session_id": session_id, "exercise": "squat"},
            files={"frame": ("frame.jpg", b"not-an-image", "image/jpeg")},
        )
        self.assertEqual(invalid.status_code, 400)
        oversized = self.client.post(
            "/api/analyze",
            data={"session_id": session_id, "exercise": "squat"},
            files={"frame": ("frame.jpg", b"0" * 1_500_001, "image/jpeg")},
        )
        self.assertEqual(oversized.status_code, 413)
        self.client.post("/api/session/stop", json={"session_id": session_id})
