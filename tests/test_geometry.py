import numpy as np
import unittest

from movesense.geometry import angle, normalized_landmarks
from helpers import standing_pose


class GeometryTests(unittest.TestCase):
    def test_angle_is_ninety_degrees(self):
        points = np.zeros((33, 4), dtype=np.float32)
        points[0, :3], points[1, :3], points[2, :3] = [0, 1, 0], [0, 0, 0], [1, 0, 0]
        self.assertEqual(angle(points, 0, 1, 2), 90.0)

    def test_normalization_centers_hips_and_preserves_visibility(self):
        result = normalized_landmarks(standing_pose().landmarks)
        hip_center = (result[23, :3] + result[24, :3]) / 2
        self.assertTrue(np.allclose(hip_center, 0, atol=1e-6))
        self.assertTrue(np.allclose(result[:, 3], 1.0))

    def test_invisible_landmarks_are_masked(self):
        standing = standing_pose()
        standing.landmarks[0, :3] = [0.2, 0.3, 0.4]
        standing.landmarks[0, 3] = 0.1
        result = normalized_landmarks(standing.landmarks)
        self.assertTrue(np.allclose(result[0, :3], 0))
