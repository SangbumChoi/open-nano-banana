"""Relative scene geometry for offline association. No source labels are used."""

import gzip
import argparse
import base64
import cv2
import json

import numpy as np

from evals.full_video import OUT


def unit_depth(frame):
    z = frame[:, :, 0].astype(np.float32)
    lo, hi = np.percentile(z, (5, 95))
    if not np.isfinite(frame).all() or hi - lo < 1e-6:
        raise ValueError("Invalid geometry map")
    return np.clip((z - lo) / (hi - lo), 0, 1)


def describe(frame, z, box, size):
    """Use the inner part of the bounding box to reduce background contamination."""
    x, y, w, h = np.array(box) * np.tile(np.array(z.shape[::-1]) / size, 2)
    if min(w, h) < 2:
        return None

    def crop(a, b):
        return np.s_[
            max(0, int(y + h * a)) : int(np.ceil(y + h * b)),
            max(0, int(x + w * 0.2)) : int(np.ceil(x + w * 0.8)),
        ]

    region = crop(0.12, 0.88)
    if z[region].size < 4:
        return None
    normal = frame[region][:, :, 1:].astype(np.float32).mean(axis=(0, 1))
    concentration = float(np.linalg.norm(normal))
    if concentration < 0.35:
        return None
    trend = float(np.median(z[crop(0.12, 0.45)]) - np.median(z[crop(0.55, 0.88)]))
    return np.round(
        np.r_[
            np.median(z[region]), trend, normal / concentration, concentration
        ].astype(float),
        5,
    ).tolist()


def distance(a, b):
    """Combine relative depth, vertical depth gradient and angular mismatch."""
    if a is None or b is None:
        return None
    angular = np.arccos(np.clip(np.dot(a[2:5], b[2:5]), -1, 1)) / np.pi
    return float(
        abs(a[0] - b[0]) + 0.5 * abs(a[1] - b[1]) + angular + 0.25 * abs(a[5] - b[5])
    )


def mismatch(item, anchors):
    values = [distance(item.get("geometry"), x.get("geometry")) for x in anchors]
    return None if None in values else max(values)


def annotate(maps, *groups):
    for frame, *rows in zip(maps, *groups, strict=True):
        if not any(rows):
            continue
        z = unit_depth(frame)
        for items in rows:
            for x in items:
                x["geometry"] = describe(frame, z, x["box"], (448, 800))


def edge_support(maps, rows, masks):
    """Overlap of observed FastSAM contours with strong depth changes at 112 px."""
    scores = []
    for frame, row, proposals in zip(maps, rows, masks, strict=True):
        matched = [
            x["mask"]
            for x in row["objects"]
            if x["kind"] == "observed" and x["mask"] is not None
        ]
        if not matched:
            continue
        z = unit_depth(frame)
        dy, dx = np.gradient(z)
        strength = np.hypot(dy, dx)
        strong = cv2.dilate(
            (strength > np.percentile(strength, 90)).astype(np.uint8),
            np.ones((3, 3), np.uint8),
        )
        for idx in matched:
            x, y, w, h, _, data = proposals[idx]
            canvas = np.zeros((800, 448), np.uint8)
            canvas[y : y + h, x : x + w] = cv2.imdecode(
                np.frombuffer(base64.b64decode(data), np.uint8), 0
            )
            binary = cv2.resize(canvas, z.shape[::-1], interpolation=cv2.INTER_NEAREST)
            outline = binary > cv2.erode(binary, np.ones((3, 3), np.uint8))
            if outline.any():
                scores.append(float(strong[outline].mean()))
    return dict(
        masks=len(scores), fraction=round(float(np.mean(scores)), 5) if scores else None
    )


def run(large=False):
    from evals.bottle_verify import verify, check_counts, dropout_audit, audit

    candidates = json.loads((OUT / "bottle-candidates.json").read_text())
    hidden = json.loads((OUT / "bottle-dropout.json").read_text())
    vectors = np.load(OUT / "bottle-vectors.npy")
    patterns = np.load(OUT / "bottle-patterns.npy")
    masks = []
    with (OUT / "m1.masks").open() as f:
        for n, line in enumerate(f):
            idx, props = json.loads(line)
            if idx != n:
                raise ValueError("Mask alignment")
            masks.append(props)
    before, old = verify(candidates, vectors, masks, patterns=patterns)
    old["dropout"] = dropout_audit(candidates, hidden, vectors, masks)
    old["count_audit"] = check_counts(before)
    prefix = "large" if large else "small"
    maps = np.load(
        OUT / ("m1.large.geometry.npy" if large else "m1.geometry.npy"), mmap_mode="r"
    )
    annotate(maps, candidates, hidden)
    after, new = verify(candidates, vectors, masks, patterns=patterns)
    new["dropout"] = dropout_audit(candidates, hidden, vectors, masks)
    new["count_audit"] = check_counts(after)
    new["review"] = audit(after)
    new["edge_support"] = edge_support(maps, before, masks)

    def estimates(rows):
        return {
            (r["frame"], x["segment"])
            for r in rows
            for x in r["objects"]
            if x["kind"] not in ("observed", "excluded")
        }

    gained = estimates(after) - estimates(before)
    lost = estimates(before) - estimates(after)
    report = dict(
        depth=prefix, appearance=old, geometry=new, added=len(gained), lost=len(lost)
    )
    with gzip.open(OUT / (prefix + ".jsonl.gz"), "wt") as f:
        for row, original, line in zip(
            after, before, (OUT / "m1.tracks").read_text().splitlines(), strict=True
        ):
            raw = json.loads(line)
            if raw["frame"] != row["frame"]:
                raise ValueError("Frame alignment")
            row["time"] = raw["time"]
            row["appearance"] = [
                dict(id=x["id"], box=x["box"], kind=x["kind"])
                for x in original["objects"]
                if x["kind"] != "excluded"
            ]
            print(json.dumps(row, separators=(",", ":")), file=f)
    (OUT / (prefix + ".json")).write_text(json.dumps(report, indent=2) + "\n")
    print("Added", len(gained), "lost", len(lost), "withheld", new["dropout"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--large", action="store_true")
    run(parser.parse_args().large)
