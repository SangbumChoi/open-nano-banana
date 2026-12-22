import unittest
import numpy as np
from evals.geometry_reid import describe, distance, unit_depth
from evals.geometry_audit import correspondence
from evals.bottle_verify import retrieve, associate
from evals.geometry_pipeline import stages


class GeometryTests(unittest.TestCase):
    def test_depth_and_independent_direction(self):
        field = np.zeros((20, 20, 4), dtype=np.float32)
        field[:, :, 0] = np.arange(20)
        field[:, :, 3] = 1
        z = unit_depth(field)
        first = describe(field, z, [1, 1, 8, 10], (20, 20))
        field[:, :, 3] = -1
        second = describe(field, z, [1, 1, 8, 10], (20, 20))
        self.assertAlmostEqual(first[0], second[0])
        self.assertAlmostEqual(distance(first, second), 1.0)
        self.assertIsNone(describe(field, z, [0, 0, 1, 1], (20, 20)))
        self.assertIsNone(distance(first, None))
        with self.assertRaises(ValueError):
            unit_depth(np.zeros_like(field))

    def test_appearance_tie_break_and_fallback(self):
        a = dict(box=[10, 20, 20, 80], feature=0)
        vectors = np.ones((1, 1))
        p = dict(a, geometry=[0.2, 0, 0, 0, 1, 1])
        q = dict(a, geometry=[0.95, 0, 0, 0, 1, 1])
        self.assertEqual(retrieve(p, {1: (p, p), 2: (q, q)}, vectors)[0], 1)
        self.assertIsNone(retrieve(a, {1: (p, p), 2: (q, q)}, vectors)[0])
        self.assertEqual(retrieve(a, {1: (p, p)}, vectors)[0], 1)
        self.assertEqual(associate({1: {0: p}, 2: {4: q}}, vectors)[2], 2)

    def test_correspondence_uses_no_ids_to_match(self):
        box = [0, 0, 10, 10]
        a = [0.2, 0, 0, 0, 1, 1]
        b = [0.7, 0, 0, 0, 1, 1]
        stats = correspondence([(1, box, a), (2, box, b)], [(2, box, b), (1, box, a)])
        self.assertEqual(stats["iou_wrong"], 2)
        self.assertEqual(stats["geometry_correct"], 2)

    def test_full_pipeline_includes_every_source(self):
        jobs = list(stages(True))
        for stage in (
            "compare",
            "video_e2e",
            "full_loop p0",
            "full_loop d0",
            "geometry photos windows m1 p0 d0",
            "geometry_audit",
        ):
            self.assertIn(stage, jobs)

    def test_long_occlusion_needs_native_footprint(self):
        # Even indistinguishable descriptors cannot identify a distant speck.
        for size, expected in ((8, 2), (150, 1)):

            def item():
                return dict(
                    box=[40, 50, size, size], feature=0, geometry=[0.2, 0, 0, 0, 1, 1]
                )

            tracks = {
                1: {n: item() for n in range(6)},
                2: {n: item() for n in range(47, 53)},
            }
            self.assertEqual(associate(tracks, np.ones((1, 1)))[2], expected)

    def test_geometry_evidence_can_support_a_gap(self):
        from evals.bottle_verify import verify

        def scene(with_maps):
            record = dict(
                id=1, box=[30, 30, 60, 200], feature=0, semantic=0.03, kind="observed"
            )
            if with_maps:
                record["geometry"] = [0.4, 0, 0, 0, 1, 1]
            middle = dict(
                record, kind="search", anchors=[0, 2], feature=1, correlation=0.4
            )
            frames = [[record], [middle], [record]]
            return verify(frames, np.array([[1, 0], [0.92, 0.392]]), [[]] * 3)[1]

        self.assertEqual(scene(False)["estimated"], 0)
        stats = scene(True)
        self.assertEqual(stats["estimated"], 1)
        self.assertEqual(stats["counts"]["observed"], 2)


class PublishedGeometryTests(unittest.TestCase):
    def test_frame_alignment_and_metrics(self):
        import json
        from pathlib import Path

        root = Path(__file__).resolve().parents[1] / "docs/geometry"
        timeline = json.loads((root / "timeline.json").read_text())
        report = json.loads((root / "large.json").read_text())
        reference = json.loads((root / "small.json").read_text())
        self.assertEqual(report["appearance"], reference["appearance"])
        rows = timeline["frames"]
        self.assertEqual(len(rows), 1310)
        self.assertEqual(len(rows), report["geometry"]["frames"])
        self.assertEqual(
            sum(row["prior"] for row in rows), report["appearance"]["estimated"]
        )
        total = estimated = 0
        for n, row in enumerate(rows):
            self.assertAlmostEqual(row["time"], n / timeline["fps"], places=4)
            ids = set()
            observed = 0
            for item in row["items"]:
                self.assertNotIn(item["id"], ids)
                ids.add(item["id"])
                observed += item["kind"] == "observed"
                if item["geometry"] is not None:
                    z, _, nx, ny, nz, _ = item["geometry"]
                    self.assertTrue(0 <= z <= 1)
                    self.assertAlmostEqual(nx * nx + ny * ny + nz * nz, 1.0, places=4)
            self.assertEqual(observed, row["observed"])
            total += observed
            estimated += len(ids) - observed
        self.assertEqual(total, report["geometry"]["count_audit"]["observations"])
        self.assertEqual(estimated, report["geometry"]["estimated"])

    def test_all_ci_sources(self):
        import json
        from pathlib import Path

        root = Path(__file__).resolve().parents[1] / "docs/geometry"
        ci = json.loads((root / "ci-geometry.json").read_text())
        gallery = json.loads((root / "gallery.json").read_text())
        self.assertEqual(len(gallery), 17)
        for profile in ("small", "large"):
            self.assertEqual(set(ci[profile]), {r["key"] for r in gallery})
            self.assertEqual(sum(x["frames"] for x in ci[profile].values()), 11213)
        for r in gallery:
            self.assertTrue((root / (r["key"] + ".webp")).is_file())
