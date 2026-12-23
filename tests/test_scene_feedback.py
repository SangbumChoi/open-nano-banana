import base64
import unittest
from unittest.mock import Mock
import cv2
import numpy as np
from evals.feedback import refine, restore
from evals.feedback_field import outages, select
from evals.geometry_pipeline import stages
from evals.scene_memory import decode

IM = np.zeros((100, 100, 3), np.uint8)


def item(x=10, score=0.9):
    tile = np.zeros((12, 20), np.uint8)
    tile[:, :14] = 255
    tile[0, -1] = 255
    return dict(
        label="wire",
        id=1,
        box=[x, 5, 20, 12],
        area=169,
        score=score,
        mask=base64.b64encode(cv2.imencode(".png", tile)[1]).decode(),
    )


class Feedback(unittest.TestCase):
    def call(self, base, trial, neighbors=()):
        self.model = Mock()
        self.model.step.return_value = trial
        output, event = refine(
            self.model, IM, [100, 100], ["wire"], dict(frame=24, items=base), neighbors
        )
        self.assertLessEqual(self.model.step.call_count, 1)
        return output["items"], event

    def test_no_extra_call(self):
        out, trace = self.call([item()], [])
        self.model.step.assert_not_called()
        self.assertEqual(trace["action"], "pass")
        self.assertEqual(out, [item()])

    def test_weak_mask_gets_registered_retry(self):
        old = item(score=0.52)
        out, trace = self.call([old], [dict(restore(item(), 100), id=123)])
        self.assertEqual(trace["action"], "mirror")
        self.assertEqual(out[0]["id"], old["id"])
        self.assertEqual(out[0]["box"], old["box"])
        np.testing.assert_array_equal(decode(out[0]), decode(old))

    def test_keep_on_tie_or_misalignment(self):
        old = item(score=0.54)
        for candidate in [item(70, 0.54), item(10, 0.99)]:
            out, event = self.call([old], [candidate])
            self.assertEqual(out, [old])
            self.assertEqual(event["decisions"][0]["decision"], "keep")

    def test_unsupported_missing(self):
        out, trace = self.call([], [dict(item(score=0.7), label="thin solder wire")])
        self.assertFalse(out)
        self.assertEqual(trace["action"], "contrast")
        self.model.start.assert_called_once_with(["thin solder wire"])

    def test_supported_missing(self):
        out, _ = self.call(
            [],
            [dict(item(score=0.7), label="thin solder wire")],
            [dict(items=[item()])],
        )
        self.assertEqual(out[0]["label"], "wire")
        self.assertEqual(out[0]["id"], "retry-24-1")

    def test_no_duplicates(self):
        candidate = dict(item(), label="thin solder wire")
        out, _ = self.call([], [candidate, dict(candidate, id=2)])
        self.assertEqual(len(out), 1)

    def test_no_cross_cut(self):
        frames = [
            dict(frame=n, objects=[] if n == 1 else [[1, 1, 2, 30, 15, 0.9]])
            for n in range(3)
        ]
        self.assertEqual(list(outages(frames, set())), [1])
        self.assertFalse(outages(frames, {1}))

    def test_mirrored_detector(self):
        predictions = [[60, 20, 30, 15, 0.7]]
        box = [10, 20, 30, 15]
        self.assertEqual(select("d0", 100, predictions, [box], []), [box + [0.7]])
        self.assertEqual(select("d0", 100, predictions, [box], [box]), [])

    def test_pipeline(self):
        default = list(stages(True))
        self.assertFalse(any("feedback" in step for step in default))
        full = list(stages(True, feedback=True))
        self.assertLess(
            full.index("scene_cases"), full.index("feedback m1 solder suite")
        )
        self.assertEqual(
            full[-2:], ["feedback_audit --all-ci", "feedback_demo --all-ci"]
        )


class PointFeedback(unittest.TestCase):
    def test_only_bracketed_positive_segments(self):
        from evals.feedback_points import requests

        observed = dict(kind="observed", segment=7, box=[10, 5, 20, 50], semantic=0.01)
        rows = [dict(objects=items) for items in [[], [observed], [], [observed], []]]
        self.assertEqual(list(requests(rows)), [2])
        observed["semantic"] = -0.01
        self.assertFalse(requests(rows))

    def test_point_cannot_duplicate_a_track(self):
        from evals.feedback_points import restore

        timeline = [dict(objects=[])]
        proposals = [
            [
                dict(id=1, box=[10, 5, 20, 50], score=0.96),
                dict(id=2, box=[10, 5, 20, 50], score=0.92),
            ]
        ]
        self.assertEqual(restore(timeline, proposals), 1)
        self.assertEqual(restore(timeline, proposals), 0)
        self.assertEqual(timeline[0]["objects"][0]["kind"], "sam_point")

    def test_scene_video_cli_fresh_pass_and_output(self):
        from evals.feedback import infer_scene
        import tempfile
        from unittest.mock import patch
        from pathlib import Path
        import json

        with (
            tempfile.TemporaryDirectory() as root,
            patch("evals.feedback.Video") as model,
        ):
            path = Path(root) / "clip.avi"
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (100, 100)
            )
            for _ in range(4):
                writer.write(IM)
            writer.release()
            model.return_value.step.return_value = []
            report = infer_scene(path, ["wire"], root, stride=2)
            self.assertEqual(
                (report["frames"], report["anchors"], report["retries"]), (4, 3, 3)
            )
            self.assertEqual(model.return_value.step.call_count, 6)
            records = list(
                map(json.loads, (Path(root) / "scene.jsonl").read_text().splitlines())
            )
            self.assertEqual([x["frame"] for x in records], list(range(4)))
