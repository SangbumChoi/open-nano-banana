"""Audit missing bottle observations against current-frame masks and motion."""

from collections import defaultdict, Counter
import gzip
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from evals.bottle_masks import SIZE
from evals.full_video import OUT, ROOT, digest

SCALE = np.array([SIZE[0] / 1080, SIZE[1] / 1920] * 2)


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    area = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(
        0, min(ay + ah, by + bh) - max(ay, by)
    )
    return area / max(1, aw * ah + bw * bh - area)


def match(boxes, proposals):
    if not boxes or not proposals:
        return {}
    keys = list(boxes)
    scores = np.array([[iou(boxes[i], p[:4]) for p in proposals] for i in keys])
    rows, cols = linear_sum_assignment(
        np.where(scores >= 0.42, scores, 0), maximize=True
    )
    return {keys[r]: int(c) for r, c in zip(rows, cols) if scores[r, c] >= 0.42}


def project(src, dst, box):
    x, y, w, h = np.rint(box).astype(int)
    crop = src[y : y + h, x : x + w]
    if min(crop.shape) < 8:
        return None
    points = cv2.goodFeaturesToTrack(crop, 60, 0.01, 4)
    if points is None or len(points) < 5:
        return None
    points += np.array([x, y], np.float32)
    fwd, status, _ = cv2.calcOpticalFlowPyrLK(src, dst, points, None)
    back, ok, _ = cv2.calcOpticalFlowPyrLK(dst, src, fwd, None)
    good = (status & ok).ravel().astype(bool) & (
        np.linalg.norm(back - points, axis=2).ravel() < 1.5
    )
    offsets = (fwd - points)[good, 0]
    if len(offsets) < 5:
        return None
    delta = np.median(offsets, axis=0)
    if np.mean(np.linalg.norm(offsets - delta, axis=1) < 5) < 0.55:
        return None
    return box + np.r_[delta, 0, 0]


def patch(gray, box):
    x, y, w, h = np.rint(box).astype(int)
    tile = gray[max(y, 0) : max(y + h, 0), max(x, 0) : max(x + w, 0)]
    if min(tile.shape) < 6:
        return None
    return cv2.resize(tile, (28, 48), interpolation=cv2.INTER_AREA)


def template_bridge(gray, left, right, n, a, b):
    """Match both anchors locally, without trusting a uniform or ambiguous patch."""
    if iou(a, b) < 0.43:
        return None
    expected = a + (b - a) * ((n - left) / (right - left))
    x, y, w, h = np.rint(expected).astype(int)
    dx, dy = max(4, w // 4), max(4, h // 6)
    x0, y0 = max(0, x - dx), max(0, y - dy)
    search = gray[n][y0 : y + h + dy, x0 : x + w + dx]
    if min(w, h) < 8 or search.shape[0] < h or search.shape[1] < w:
        return None
    estimates = []
    for t, anchor in ((left, a), (right, b)):
        ax, ay, aw, ah = np.rint(anchor).astype(int)
        ref = cv2.resize(gray[t][ay : ay + ah, ax : ax + aw], (w, h))
        if ref.std() < 10:
            return None
        scores = cv2.matchTemplate(search, ref, cv2.TM_CCOEFF_NORMED)
        _, score, _, (u, v) = cv2.minMaxLoc(scores)
        if score < 0.76:
            return None
        estimates.append(np.array([x0 + u, y0 + v, w, h]))
    if iou(*estimates) < 0.78:
        return None
    return np.rint(np.mean(estimates, axis=0)).astype(int)


def bridge(gray, left, right, n, a, b):
    if iou(a, b) < 0.25:
        return None
    pa = project(gray[left], gray[n], a)
    pb = project(gray[right], gray[n], b)
    if pa is None or pb is None or iou(pa, pb) < 0.55:
        return None
    candidate = pa + (pb - pa) * ((n - left) / (right - left))
    current = patch(gray[n], candidate)
    if current is None or current.std() < 8:
        return None
    for pos, box in ((left, a), (right, b)):
        ref = patch(gray[pos], box)
        if ref is None or ref.std() < 8:
            return None
        if cv2.matchTemplate(current, ref, cv2.TM_CCOEFF_NORMED)[0, 0] < 0.6:
            return None
    x, y, w, h = np.rint(candidate).astype(int)
    x0, y0 = max(0, x), max(0, y)
    return np.array([x0, y0, min(SIZE[0], x + w) - x0, min(SIZE[1], y + h) - y0])


def conflicts(box, others):
    x, y, w, h = box
    for rect in others:
        a, b, c, d = rect
        if iou(box, rect) > 0.28 or (
            abs(x + w / 2 - a - c / 2) < 0.31 * max(w, c)
            and min(y + h, b + d) - max(y, b) > 0.55 * min(h, d)
        ):
            return True
    return False


def repair(rows, gray, proposals):
    raw = [{o[0]: np.array(o[1:5]) * SCALE for o in row["objects"]} for row in rows]
    times = defaultdict(list)
    for n, frame in enumerate(raw):
        for key in frame:
            times[key].append(n)
    proposed = defaultdict(dict)
    missing = 0
    for key, indices in times.items():
        for start, end in zip(indices, indices[1:]):
            missing += end - start - 1
            if end - start > 7:
                continue
            for n in range(start + 1, end):
                box = bridge(gray, start, end, n, raw[start][key], raw[end][key])
                method = "optical_flow"
                if box is None:
                    box = template_bridge(
                        gray, start, end, n, raw[start][key], raw[end][key]
                    )
                    method = "template"
                if box is not None and not conflicts(box, raw[n].values()):
                    proposed[n][key] = (box, method)
    result = []
    counts = Counter()
    for n, frame in enumerate(raw):
        masks = match(frame, proposals[n])
        used = set(masks.values())
        occupied = list(frame.values())
        objects = []
        for key, box in frame.items():
            objects.append(
                dict(
                    id=key,
                    box=np.rint(box).astype(int).tolist(),
                    origin="observed",
                    mask=masks.get(key),
                )
            )
        for key, (box, method) in proposed[n].items():
            if conflicts(box, occupied):
                continue
            choices = [
                (iou(box, p[:4]), i)
                for i, p in enumerate(proposals[n])
                if i not in used and p[4] >= 0.35
            ]
            score, idx = max(choices, default=(0, None))
            if score < 0.5:
                idx = None
            if idx is not None:
                used.add(idx)
            occupied.append(box)
            objects.append(
                dict(
                    id=key,
                    box=box.tolist(),
                    origin="motion+mask" if idx is not None else "motion",
                    method=method,
                    mask=idx,
                )
            )
        for item in objects:
            counts[item["origin"]] += 1
            if "method" in item:
                counts[item["method"]] += 1
            if item["mask"] is not None:
                counts["masks"] += 1
        result.append(dict(frame=n, time=rows[n]["time"], objects=objects))
    return result, dict(
        counts,
        missing=missing,
        unresolved=missing - counts["motion"] - counts["motion+mask"],
    )


def load():
    with gzip.open(ROOT.parent / "docs/full/m1.jsonl.gz", "rt") as f:
        rows = list(map(json.loads, f))
    masks = []
    with (OUT / "m1.masks").open() as f:
        for n, line in enumerate(f):
            i, proposals = json.loads(line)
            if i != n:
                raise ValueError("Nonconsecutive mask data")
            masks.append(proposals)
    if len(masks) != len(rows):
        raise ValueError("Frame count mismatch")
    return rows, masks


def run():
    cv2.setNumThreads(2)
    rows, masks = load()
    path = ROOT / "field/m1.webm"
    spec = json.loads((Path(__file__).with_name("full_sources.json")).read_text())["m1"]
    if digest(path) != spec["sha256"]:
        raise ValueError("Unexpected source")
    cap = cv2.VideoCapture(str(path))
    gray = []
    for n in range(len(rows)):
        ok, image = cap.read()
        if not ok:
            raise ValueError(n)
        gray.append(
            cv2.cvtColor(
                cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2GRAY,
            )
        )
    cap.release()
    result, stats = repair(rows, gray, masks)
    # Remove whole interior frames to measure agreement with unseen detector boxes.
    trials = {}
    held = []
    for n, row in enumerate(rows):
        if n % 5 == 2 and n + 1 < len(rows):
            common = {o[0] for o in rows[n - 1]["objects"]} & {
                o[0] for o in rows[n + 1]["objects"]
            }
            trials[n] = {
                o[0]: np.array(o[1:5]) * SCALE for o in row["objects"] if o[0] in common
            }
            held.append(dict(row, objects=[]))
        else:
            held.append(row)
    replay, _ = repair(held, gray, masks)
    scores = [
        iou(trials[n][item["id"]], item["box"])
        for n in trials
        for item in replay[n]["objects"]
        if item["id"] in trials[n]
    ]
    stats["holdout"] = dict(
        eligible=sum(map(len, trials.values())),
        returned=len(scores),
        iou50=sum(int(x >= 0.5) for x in scores),
        median_iou=round(float(np.median(scores)), 3) if scores else None,
    )
    (OUT / "m1.replay.json").write_text(json.dumps(result))
    (OUT / "m1.replay.stats.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    run()
