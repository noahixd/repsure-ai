import unittest

from movesense.counters import RepCounters
from movesense.types import Exercise
from helpers import bowed_torso_pose, front_view_squat_pose, jumping_jack_open_pose, lunge_pose, squat_pose, standing_pose


class CounterTests(unittest.TestCase):
    def test_squat_counts_only_after_full_down_up_cycle(self):
        counters = RepCounters()
        standing, squat = standing_pose(), squat_pose()
        counters.update(Exercise.SQUAT, standing)
        counters.update(Exercise.SQUAT, squat)
        counters.update(Exercise.SQUAT, squat)
        self.assertEqual(counters.counts()["squat"], 0)
        counters.update(Exercise.SQUAT, standing)
        counters.update(Exercise.SQUAT, standing)
        self.assertEqual(counters.counts()["squat"], 1)
        counters.update(Exercise.SQUAT, standing)
        self.assertEqual(counters.counts()["squat"], 1)

    def test_reset_clears_every_exercise(self):
        counters = RepCounters()
        counters.update(Exercise.SQUAT, squat_pose())
        counters.update(Exercise.SQUAT, standing_pose())
        counters.update(Exercise.SQUAT, standing_pose())
        counters.reset()
        self.assertEqual(counters.counts(), {"squat": 0, "lunge": 0, "jumping_jack": 0})

    def test_front_view_squat_uses_hip_depth_when_knees_look_straight(self):
        counters = RepCounters()
        counters.update(Exercise.SQUAT, standing_pose())
        counters.update(Exercise.SQUAT, front_view_squat_pose())
        counters.update(Exercise.SQUAT, front_view_squat_pose())
        counters.update(Exercise.SQUAT, standing_pose())
        counters.update(Exercise.SQUAT, standing_pose())
        self.assertEqual(counters.counts()["squat"], 1)

    def test_clear_squat_is_not_missed_between_camera_samples(self):
        counters = RepCounters()
        counters.update(Exercise.SQUAT, standing_pose())
        counters.update(Exercise.SQUAT, squat_pose())
        counters.update(Exercise.SQUAT, standing_pose())
        self.assertEqual(counters.counts()["squat"], 1)

    def test_bowing_head_and_torso_does_not_count_as_squat(self):
        counters = RepCounters()
        counters.update(Exercise.SQUAT, standing_pose())
        for _ in range(4):
            counters.update(Exercise.SQUAT, bowed_torso_pose())
        counters.update(Exercise.SQUAT, standing_pose())
        counters.update(Exercise.SQUAT, standing_pose())
        self.assertEqual(counters.counts()["squat"], 0)

    def test_lunge_counts_after_returning_to_standing(self):
        counters = RepCounters()
        counters.update(Exercise.LUNGE, lunge_pose())
        counters.update(Exercise.LUNGE, standing_pose())
        self.assertEqual(counters.counts()["lunge"], 1)

    def test_jumping_jack_counts_open_close_cycle(self):
        counters = RepCounters()
        counters.update(Exercise.JUMPING_JACK, jumping_jack_open_pose())
        counters.update(Exercise.JUMPING_JACK, standing_pose())
        self.assertEqual(counters.counts()["jumping_jack"], 1)
