import unittest
import numpy as np
from evals.temporal_memory import Memory, trials
from evals.memory_audit import repair


def sample(x, label="wire"):
    return dict(
        box=[x, 0, 10, 12],
        embedding=np.array([1.0, 0.0]),
        pattern=np.ones(1),
        label=label,
    )


class TemporalTest(unittest.TestCase):
    def test_gap_and_class(self):
        bank = Memory()
        a, b = sample(0), sample(20)
        bank.update(0, [a, b])
        bank.update(1, [])
        left, right, hand = sample(1), sample(21), sample(0, "finger")
        bank.update(51, [right, hand, left])
        self.assertEqual([left["memory"], right["memory"], hand["memory"]], [1, 2, 3])
        late = sample(0)
        bank.update(142, [late])
        self.assertEqual(late["memory"], 4)

    def test_no_double_assignment(self):
        bank = Memory()
        bank.update(0, [sample(0)])
        items = [sample(1), sample(2)]
        bank.update(1, items)
        self.assertEqual({x["memory"] for x in items}, {1, 2})

    def test_hidden_window(self):
        tracks = {i: {n: sample(i * 20) for n in [10, 31, 32]} for i in (101, 5)}
        before = trials(tracks)
        tracks[5][20] = sample(2020)
        self.assertEqual(before, trials(tracks))
        self.assertEqual(before[20]["correct"], 2)

    def test_repairs_require_evidence(self):
        anchors = {1: {0: sample(0), 2: sample(0)}}
        rows = [dict(objects=[]) for _ in range(3)]
        scene = [dict(frame=n, items=[]) for n in range(3)]

        def run():
            return repair(rows, anchors, [[]] * 3, [[]] * 3, None, None, scene)

        self.assertEqual(run(), {})
        scene[1]["items"] = [
            dict(label="glass bottle", box=[0, 0, 10, 12], score=0.9, kind="sam")
        ]
        self.assertEqual(run(), {"sam_anchor": 1})
        self.assertEqual(run(), {})

    def test_session_scoped_native_id(self):
        bank = Memory()
        a = sample(0)
        a["native"] = (0, 3)
        bank.update(0, [a])
        b = sample(18)
        b["native"] = (0, 3)
        bank.update(12, [b])
        self.assertEqual(a["memory"], b["memory"])
        c = sample(200)
        c["native"] = (1, 3)
        bank.update(24, [c])
        self.assertNotEqual(c["memory"], a["memory"])

    def test_registration_uses_visible_endpoints(self):
        pairs = []

        def registration(a, b):
            pairs.append((a, b))
            return np.eye(2, 3)

        tracks = {4: {10: sample(0), 31: sample(0), 32: sample(0)}}
        self.assertEqual(trials(tracks, register=registration)[20]["correct"], 1)
        self.assertEqual(pairs, [(10, 31)])

    def test_no_extrapolation_without_second_mask(self):
        from evals.scene_memory import dense
        import base64
        import cv2

        class Clip:
            def __init__(self):
                self.n = 0

            def read(self):
                self.n += 1
                return self.n <= 3, np.zeros((64, 64, 3), np.uint8)

        png = cv2.imencode(".png", np.full((12, 10), 255, np.uint8))[1]
        item = dict(
            label="wire",
            score=0.9,
            id=1,
            area=120,
            box=[0, 0, 10, 12],
            mask=base64.b64encode(png).decode(),
        )
        anchors = [
            dict(frame=0, session=0, items=[item]),
            dict(frame=2, session=0, items=[]),
        ]
        self.assertEqual(
            [len(x["items"]) for x in dense(Clip(), anchors, [64, 64])], [1, 0, 0]
        )
