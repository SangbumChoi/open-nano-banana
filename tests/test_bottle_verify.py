import unittest

import numpy as np

from evals.bottle_verify import associate, verify, retrieve


def item(key=1, feature=0, margin=0.04, kind="observed", x=10):
    return dict(
        id=key, feature=feature, semantic=margin, box=[x, 20, 30, 80], kind=kind
    )


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.vectors = np.eye(2)

    def test_semantic_majority_rejects_machine(self):
        rows, stats = verify(
            [[item(margin=m)] for m in (-0.03, 0.02, -0.04)], self.vectors, [[]] * 3
        )
        self.assertEqual(stats["counts"], {"excluded": 3})
        self.assertEqual(rows[1]["objects"][0]["kind"], "excluded")

    def test_gap_is_never_counted_as_detection(self):
        rows, stats = verify(
            [[item()], [item(kind="search")], [item()]],
            self.vectors,
            [[], [[10, 20, 30, 80]], []],
        )
        self.assertEqual(stats["counts"]["observed"], 2)
        self.assertEqual(stats["closed"], 1)
        self.assertEqual(rows[1]["objects"][0]["mask"], 0)

    def test_motion_cannot_override_appearance(self):
        for x in (item(feature=1, kind="flow"), item(margin=-0.01, kind="flow")):
            _, stats = verify([[item()], [x], [item()]], self.vectors, [[]] * 3)
            self.assertEqual(stats["estimated"], 0)

    def test_overlapping_detection_wins(self):
        _, stats = verify(
            [[item()], [item(2), item(kind="search")], [item()]], self.vectors, [[]] * 3
        )
        self.assertEqual(stats["estimated"], 0)

    def test_ambiguous_or_distant_identity(self):
        anchors = (item(), item())
        for pairs in ({1: anchors, 2: anchors}, {1: (item(x=85), item(x=85))}):
            self.assertIsNone(retrieve(item(), pairs, self.vectors)[0])

    def test_only_mutual_matches_join(self):
        first = {1: {1: item()}}
        self.assertEqual(associate({**first, 2: {4: item(2)}}, self.vectors)[2], 1)
        for n, record in (
            (1, item(2)),
            (16, item(2)),
            (4, item(2, 1)),
            (4, item(2, x=100)),
        ):
            self.assertEqual(associate({**first, 2: {n: record}}, self.vectors)[2], 2)
        ambiguous = {**first, 2: {4: item(2)}, 3: {4: item(3)}}
        self.assertEqual(associate(ambiguous, self.vectors), {1: 1, 2: 2, 3: 3})
