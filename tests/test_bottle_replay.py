import unittest

import numpy as np

from evals.bottle_replay import repair, match


class BottleReplayTests(unittest.TestCase):
    def replay(self, middle, extra=None, mask=False):
        frame = np.random.default_rng(2).integers(0, 255, (180, 130), dtype="uint8")
        item = [7, 60, 80, 120, 200, 0.8]
        rows = [
            dict(frame=n, time=n / 20, objects=[item] if n in (0, 2) else (extra or []))
            for n in range(3)
        ]
        proposals = [[], [[25, 33, 50, 83, 0.9, "png"]] if mask else [], []]
        return repair(
            rows, [frame, frame if middle else np.zeros_like(frame), frame], proposals
        )

    def test_one_frame_motion_estimate(self):
        replay, stats = self.replay(True)
        self.assertEqual(replay[1]["objects"][0]["origin"], "motion")
        self.assertEqual(stats["observed"], 2)
        self.assertEqual(stats["unresolved"], 0)

    def test_mask_support(self):
        replay, stats = self.replay(True, mask=True)
        self.assertEqual(replay[1]["objects"][0]["origin"], "motion+mask")
        self.assertEqual(stats["masks"], 1)

    def test_scene_loss_and_conflicting_id(self):
        missing, stats = self.replay(False)
        self.assertFalse(missing[1]["objects"])
        occupied, stats = self.replay(True, [[8, 60, 80, 120, 200, 0.9]])
        self.assertEqual([item["id"] for item in occupied[1]["objects"]], [8])
        self.assertEqual(stats["unresolved"], 1)

    def test_mask_is_not_shared(self):
        boxes = {1: [10, 10, 40, 80], 2: [15, 10, 40, 80]}
        self.assertEqual(match(boxes, [[10, 10, 40, 80, 0.99, "png"]]), {1: 0})
