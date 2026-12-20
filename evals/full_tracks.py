"""Offline motion association on every detector output, with a reverse audit."""

import argparse
import json
from collections import defaultdict
from bisect import bisect_right

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from evals.full_video import OUT, ROOT, CONFIG, digest

# Min single detection confidence, confirmation confidence, hits, max missed frames.
RULES = {"m1": (0.19, 0.28, 6, 9), "d0": (0.13, 0.45, 6, 10), "p0": (0.18, 0.40, 7, 14)}


def clean(key, rows):
    low = RULES[key][0]
    valid = []
    for x, y, w, h, s in rows:
        if min(w, h) < 4 or s < low:
            continue
        if key == "d0" and not (18 <= w <= 340 and 1.32 <= w / h <= 4.2):
            continue
        if key == "m1" and not (
            w >= 22 and 1.4 < h / w < (17 if x == 0 or x + w == 1080 else 9) and w < 460
        ):
            continue
        if key == "p0" and not (0.2 <= w / h <= 5 and max(w, h) < 210):
            continue
        valid.append([x, y, w, h, s])
    if key == "m1":
        # Vertical tile edges can split one bottle into a neck and body.
        # Prefer a taller detection on the same axis spanning that edge.
        def fragment(box):
            x, y, w, h, _ = box
            seam = abs(y + h - 1008) < 18 or abs(y - 912) < 18
            if not seam and x > 2 and x + w < 1078:
                return False
            for a, b, c, d, _ in valid:
                if (
                    d > 1.22 * h
                    and abs(x + w / 2 - a - c / 2) < 0.31 * max(c, w)
                    and min(y + h, b + d) - max(y, b) > 0.55 * h
                ):
                    return True
            return False

        valid = [box for box in valid if not fragment(box)]
    if not valid:
        return np.empty((0, 5))
    # Suppress duplicate boxes across tiles and between the two bottle detectors.
    idx = cv2.dnn.NMSBoxes([r[:4] for r in valid], [r[4] for r in valid], 0, 0.36)
    a = np.array([valid[i] for i in idx], float)
    a[:, :2] += a[:, 2:4] / 2
    # Tile boundaries can yield a second, clipped box inside a larger one.
    if len(a) > 1:
        dist = np.abs(a[:, None, :2] - a[None, :, :2])
        sizes = a[:, None, 2:4] + a[None, :, 2:4]
        near = (dist / sizes).max(axis=2) < 0.17
        a = a[~np.triu(near, 1).any(axis=0)]
    return a


def associate(frames, key, cuts=(), reverse=False):
    """One-to-one links, with no predicted boxes counted in unmatched frames."""
    _, minimum, hits, gap = RULES[key]
    active = {}
    history = defaultdict(list)
    next_id = 0
    for n in reversed(range(len(frames))) if reverse else range(len(frames)):
        if n + int(reverse) in cuts:
            active.clear()
        rows = frames[n]
        ids = [i for i, (_, _, t) in active.items() if abs(n - t) <= gap + 1]
        active = {i: active[i] for i in ids}
        links = {}
        if ids and len(rows):
            prior = np.array([active[i][0] for i in ids])
            dt = np.array([abs(n - active[i][2]) for i in ids])[:, None]
            velocity = np.array([active[i][1] for i in ids])
            predicted = prior[:, :2] + velocity * dt
            size = np.maximum(1, (prior[:, None, 2:4] + rows[None, :, 2:4]) / 2)
            delta = np.abs(predicted[:, None, :] - rows[None, :, :2])
            shift = np.linalg.norm(delta / (size + 3), axis=2)
            change = np.abs(np.log(prior[:, None, 2:4] / rows[None, :, 2:4])).sum(
                axis=2
            )
            if key == "m1":
                # The width of a bottle entering through a side edge changes rapidly.
                def edge(a):
                    return np.where(
                        a[:, 0] - a[:, 2] / 2 <= 2,
                        -1,
                        np.where(a[:, 0] + a[:, 2] / 2 >= 1078, 1, 0),
                    )

                clipped = edge(prior)[:, None] * edge(rows)[None, :] == 1
                change[clipped] *= 0.55
            cost = shift + 0.29 * change + 0.044 * (dt - 1) - 0.08 * rows[None, :, 4]
            cost[(change > 1.45) | (shift > 0.82 + 0.13 * (dt - 1))] = 1e4
            a, b = linear_sum_assignment(cost)
            links = {j: ids[i] for i, j in zip(a, b) if cost[i, j] < 1.55}
        for j, row in enumerate(rows):
            if j in links:
                i = links[j]
                last, velocity, t = active[i]
                velocity = 0.52 * velocity + 0.48 * (row[:2] - last[:2]) / abs(t - n)
            else:
                next_id += 1
                i = next_id
                velocity = np.zeros(2)
            active[i] = (row, velocity, n)
            history[i].append((n, j))
    kept = {}
    for i, obs in history.items():
        if len(obs) < hits or max(frames[n][j, 4] for n, j in obs) < minimum:
            continue
        if len(obs) < 0.32 * (1 + abs(obs[-1][0] - obs[0][0])):
            continue
        # A stage light or a face can persist without repeated neural support.
        if key == "d0" and sum(frames[n][j, 4] >= minimum for n, j in obs) * 3 < len(
            obs
        ):
            continue
        kept[i] = sorted(obs)
    return kept


def combine_drone(rows, markers):
    # Lamp-only candidates may bridge a missed YOLO detection, but cannot
    # confirm a track alone. Overlapping marker and YOLO evidence is fused.
    merged = []
    used = set()
    for x, y, w, h, score in sorted(rows, key=lambda r: -r[4]):
        if not (18 <= w <= 340 and 1.15 <= w / max(h, 1) <= 4.2):
            continue
        cx, cy = x + w / 2, y + h / 2
        distances = []
        for j, (a, b, c, d, _) in enumerate(markers):
            if 0.42 <= w / c <= 2.1:
                distances.append(
                    (np.hypot((cx - a - c / 2) / c, (cy - b - d / 2) / d), j)
                )
        if distances and min(distances)[0] < 0.52:
            j = min(distances)[1]
            if j not in used:
                merged.append([*markers[j][:4], max(0.46, score)])
                used.add(j)
        elif w / h > 1.5 and score >= 0.21:
            merged.append([x, y, w, h, score])
    for j, mark in enumerate(markers):
        if j not in used:
            merged.append([*mark[:4], 0.2])
    return merged


def read(key):
    def records(name):
        with (OUT / (name + ".jsonl")).open() as f:
            return [json.loads(line) for line in f]

    data = records(key)
    if key == "d0":
        for frame, markers in zip(data, records("markers"), strict=True):
            frame[2] = combine_drone(frame[2], markers)
    if key == "m1":
        for left, right in zip(data, records("bottles"), strict=True):
            if left[:2] != right[:2]:
                raise ValueError("Misaligned detector outputs")
            left[2].extend(right[2])
    if any(
        row[0] != n or (n and data[n - 1][1] >= row[1]) for n, row in enumerate(data)
    ):
        raise ValueError("Frame sequence or timestamps invalid")
    return data


def stitch(tracks, frames, cuts, max_gap):
    """Join disjoint fragments only if endpoints agree in both directions."""
    keys = sorted(tracks, key=lambda i: tracks[i][0])
    if not keys:
        return {}, 0
    starts = np.array([tracks[i][0][0] for i in keys])
    costs = np.full((len(keys), len(keys)), 1e4)

    def endpoint(obs, at_start):
        points = obs[:8] if at_start else obs[-8:]
        t = np.array([n for n, j in points], float)
        a = np.array([frames[n][j] for n, j in points])
        t -= t.mean()
        velocity = (t @ a[:, :2]) / max(t @ t, 1)
        return a[0 if at_start else -1], velocity

    first = [endpoint(tracks[i], True) for i in keys]
    boundaries = sorted(cuts)
    for i, k in enumerate(keys):
        end = tracks[k][-1][0]
        last, v = endpoint(tracks[k], False)
        for j in range(bisect_right(starts, end), bisect_right(starts, end + max_gap)):
            if bisect_right(boundaries, end) != bisect_right(boundaries, starts[j]):
                continue
            other, w = first[j]
            dt = starts[j] - end
            unit = (last[2:4] + other[2:4]) * 0.5
            change = np.abs(np.log(other[2:4] / last[2:4])).sum()
            shift = other[:2] - last[:2]
            errors = np.linalg.norm((shift - np.stack([v, w]) * dt) / unit, axis=1)
            if change < 0.8 and max(errors) < 1.35 and np.linalg.norm(shift / unit) < 4:
                costs[i, j] = np.mean(errors) + 0.4 * change + 0.008 * dt
    rows, cols = linear_sum_assignment(costs)
    nxt = {keys[i]: keys[j] for i, j in zip(rows, cols) if costs[i, j] < 1.2}
    joined = {}
    for i in set(keys) - set(nxt.values()):
        chain = list(tracks[i])
        k = i
        while k in nxt:
            k = nxt[k]
            chain.extend(tracks[k])
        joined[i] = chain
    return dict(sorted(joined.items(), key=lambda item: item[1][0])), len(nxt)


def links(tracks):
    return {
        (a, b)
        for observations in tracks.values()
        for a, b in zip(observations, observations[1:])
    }


def audit(key):
    data = read(key)
    spec = json.loads((ROOT.parent / "evals/full_sources.json").read_text())[key]
    if (
        len(data) != spec["frames"]
        or digest(ROOT / "field" / (key + ".webm")) != spec["sha256"]
    ):
        raise ValueError("Source mismatch")
    frames = [clean(key, r[2]) for r in data]
    cuts = set(spec["cuts"])
    forward = associate(frames, key, cuts)
    backward = associate(frames, key, cuts, True)
    window = {"p0": 45, "d0": 21, "m1": 16}[key]
    forward, joined = stitch(forward, frames, cuts, window)
    backward, _ = stitch(backward, frames, cuts, window)
    edges = links(forward)
    agree = edges & links(backward)
    timeline = [dict(frame=n, time=t, objects=[]) for n, t, _ in data]
    for i, obs in enumerate(forward.values(), 1):
        for n, j in obs:
            x, y, w, h, s = frames[n][j]
            timeline[n]["objects"].append(
                [i, int(x - w / 2), int(y - h / 2), int(w), int(h), s]
            )
    counts = []
    for frame in timeline:
        items = frame["objects"]
        if len({obj[0] for obj in items}) != len(items):
            raise ValueError("ID reused in the same frame")
        counts.append(len(items))
    stats = dict(
        frames=len(data),
        joined=joined,
        frames_with_tracks=sum(c > 0 for c in counts),
        peak=max(counts),
        observations=sum(counts),
        track_segments=len(forward),
        links=len(edges),
        reversible=len(agree),
        gap_links=sum(b[0] > a[0] + 1 for a, b in edges),
        detections=sum(len(row[2]) for row in data),
        cuts=sorted(cuts),
    )
    with (OUT / (key + ".tracks")).open("w") as f:
        for frame in timeline:
            print(json.dumps(frame, separators=(",", ":")), file=f)
    (OUT / (key + ".stats.json")).write_text(json.dumps(stats, indent=2) + "\n")
    print(key, stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=CONFIG)
    audit(parser.parse_args().case)
