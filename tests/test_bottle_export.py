"""Check the published comparison without running the models in CI."""

from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import unittest
from evals.bottle_verify import check_counts


class BottleExportTests(unittest.TestCase):
    def test_full_sequence(self):
        root = Path(__file__).resolve().parents[1] / "docs/verified"
        stats = json.loads((root / "metrics.json").read_text())
        with gzip.open(root / "verified.jsonl.gz", "rt") as data:
            rows = list(map(json.loads, data))
        self.assertEqual(len(rows), 1310)
        self.assertEqual(check_counts(rows), stats["count_audit"])
        self.assertEqual(stats["frames"], len(rows))
        counts = Counter()
        observed = defaultdict(list)
        estimates = set()
        with (root / "verified.csv").open() as table:
            for n, (row, line) in enumerate(
                zip(rows, csv.DictReader(table), strict=True)
            ):
                self.assertEqual(n, row["frame"])
                self.assertEqual(n, int(line["frame"]))
                self.assertEqual(row["time"], float(line["seconds"]))
                masks = set()
                ids = set()
                groups = defaultdict(list)
                for x in row["objects"]:
                    i = x["id"]
                    self.assertNotIn(i, ids)
                    ids.add(i)
                    if x["mask"] is not None:
                        self.assertNotIn(x["mask"], masks)
                        masks.add(x["mask"])
                    kind = x["kind"]
                    counts[kind] += 1
                    if kind == "observed":
                        observed[x["segment"]].append(n)
                    elif kind != "excluded":
                        self.assertIn(kind, ("flow", "template", "search", "path"))
                        a, b = x["anchors"]
                        self.assertLess(a, n)
                        self.assertLess(n, b)
                        for k in (a, b):
                            self.assertTrue(
                                any(
                                    o["id"] == i and o["kind"] == "observed"
                                    for o in rows[k]["objects"]
                                )
                            )
                        estimates.add((x["segment"], n))
                        kind = "estimated"
                    groups[kind].append(i)
                self.assertEqual(len(groups["observed"]), int(line["observed_count"]))
                for name in ("observed", "excluded", "estimated"):
                    self.assertEqual(
                        groups[name], list(map(int, line[name + "_ids"].split()))
                    )
        for kind, total in counts.items():
            self.assertEqual(stats["counts"][kind], total)
        self.assertEqual(len(estimates), stats["estimated"])
        gaps = [
            {(i, n) for n in range(a + 1, b)}
            for i, t in observed.items()
            for a, b in zip(t, t[1:])
            if b > a + 1
        ]
        self.assertEqual(len(gaps), stats["gaps"])
        self.assertEqual(sum(map(len, gaps)), stats["missing"])
        self.assertEqual(sum(g <= estimates for g in gaps), stats["closed"])

    def test_recovery_comparison(self):
        root = Path(__file__).resolve().parents[1] / "docs/verified"
        stats = json.loads((root / "metrics.json").read_text())
        with gzip.open(root / "verified.jsonl.gz", "rt") as data:
            rows = list(map(json.loads, data))
        before = {(r["frame"], x["id"]) for r in rows for x in r["short_window"]}
        after = {
            (r["frame"], x["segment"])
            for r in rows
            for x in r["objects"]
            if x["kind"] not in ("observed", "excluded")
        }
        self.assertEqual(len(before), stats["short_window"]["estimated"])
        self.assertEqual(len(after - before), stats["added"])
        self.assertEqual(len(before - after), stats["lost"])
        self.assertGreater(len(after), len(before))
        for key in ("occlusion", "shifted_occlusion"):
            for length, trial in stats[key].items():
                hits = 0
                seen = set()
                for start, stop, left, right in trial["links"]:
                    self.assertEqual(stop - start - 1, int(length))
                    hits += left == right
                    for n, segment in ((start, left), (stop, right)):
                        self.assertNotIn((start, n, segment), seen)
                        seen.add((start, n, segment))
                        self.assertTrue(
                            any(
                                o["segment"] == segment and o["kind"] == "observed"
                                for o in rows[n]["objects"]
                            )
                        )
                self.assertEqual(hits, trial["correct"])
                self.assertEqual(len(trial["links"]) - hits, trial["wrong"])
