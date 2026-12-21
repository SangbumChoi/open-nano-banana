"""Measure correspondence with existing track IDs, without feeding IDs to the matcher."""

from collections import Counter
import json
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from evals.full_video import ROOT, OUT
from evals.geometry_reid import describe, unit_depth


def correspondence(a, b):
    """Pair boxes by IoU and compare an assignment with a geometry penalty."""
    trials = len({o[0] for o in a} & {o[0] for o in b})
    stats = Counter(pairs=trials)
    if not trials:
        return stats

    def unpack(items):
        boxes = np.array([o[1] for o in items], dtype=float)
        g = np.array([o[2] if o[2] else [np.nan] * 6 for o in items])
        return boxes[:, :2], boxes[:, :2] + boxes[:, 2:], boxes[:, 2] * boxes[:, 3], g

    left, r, area, ga = unpack(a)
    x, y, size, gb = unpack(b)
    intersect = np.maximum(
        0, np.minimum(r[:, None], y) - np.maximum(left[:, None], x)
    ).prod(axis=2)
    iou = intersect / np.maximum(area[:, None] + size - intersect, 1)
    angle = np.arccos(np.clip(ga[:, 2:5] @ gb[:, 2:5].T, -1, 1)) / np.pi
    diff = (
        np.abs(ga[:, None, 0] - gb[:, 0])
        + angle
        + 0.5 * np.abs(ga[:, None, 1] - gb[:, 1])
    )
    penalty = np.nan_to_num(diff, nan=0.0)
    for key, scores in (("iou", iou), ("geometry", iou - 0.16 * penalty)):
        rows, cols = linear_sum_assignment(np.maximum(scores, 0), maximize=True)
        for i, j in zip(rows, cols):
            if scores[i, j] > 0:
                stats[key + "_correct" if a[i][0] == b[j][0] else key + "_wrong"] += 1
    return stats


def probe(key, items, size, cuts=(), suffix=""):
    stats = Counter()
    prev = []
    data = np.load(OUT / (key + suffix + ".geometry.npy"), mmap_mode="r")
    for n, (frame, row) in enumerate(zip(data, items, strict=True)):
        if not np.isfinite(frame).all():
            raise ValueError((key, n))
        stats["frames"] += 1
        norms = np.linalg.norm(frame[:, :, 1:].astype(np.float32), axis=-1)
        if not np.allclose(norms, 1, atol=0.002):
            raise ValueError("Invalid normal length")
        if np.ptp(frame[:, :, 0].astype(float)) < 1e-6:
            stats["flat_depth"] += 1
            z = None
        else:
            z = unit_depth(frame)
        obs = [
            (i, box, describe(frame, z, box, size) if z is not None else None)
            for i, box in row
        ]
        stats["boxes"] += len(obs)
        stats["supported"] += sum(o[2] is not None for o in obs)
        if n not in cuts:
            stats.update(correspondence(prev, obs))
        prev = obs
    return dict(stats)


def audit(suffix):
    ci = Path(os.getenv("BANANA_CI_DIR", ROOT.parent))
    report = {}
    images = json.loads((ci / "comparisons/domain-audit.json").read_text())
    for case in json.loads(
        Path(__file__).with_name("domain_examples.json").read_text()
    )["cases"]:
        key = case["id"]
        data = np.load(OUT / (key + suffix + ".geometry.npy"))
        if len(data) != 1:
            raise ValueError(key)
        stats = probe(key, [[]], (1, 1), suffix=suffix)
        report[key] = dict(
            stats,
            depth_span=round(float(np.ptp(data[0, :, :, 0].astype(float))), 5),
            spots=images[key]["spots"],
            errors=images[key]["errors"],
        )
    for key in ("top", "matcha", "pick"):
        scene = json.loads(
            (ci / "outputs/tracking" / (key + ".studio.json")).read_text()
        )
        items = (
            [(x["id"], x["box"]) for x in row["items"] if x["box"]]
            for row in scene["frames"]
        )
        report[key] = probe(
            key, items, (scene["width"], scene["height"]), suffix=suffix
        )
    for key in ("m1", "d0", "p0"):
        spec = json.loads(Path(__file__).with_name("full_sources.json").read_text())[
            key
        ]
        cap = cv2.VideoCapture(str(ROOT / "field" / (key + ".webm")))
        size = (int(cap.get(3)), int(cap.get(4)))
        cap.release()
        with (OUT / (key + ".tracks")).open() as f:

            def items():
                for n, line in enumerate(f):
                    raw = json.loads(line)
                    if raw["frame"] != n:
                        raise ValueError(key)
                    yield [(o[0], o[1:5]) for o in raw["objects"]]

            report[key] = probe(key, items(), size, spec["cuts"], suffix)
        if report[key]["frames"] != spec["frames"]:
            raise ValueError(key)
        print(key, report[key])
    return report


def main():
    report = {
        key: audit(suffix) for key, suffix in (("small", ""), ("large", ".large"))
    }
    (OUT / "ci-geometry.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
