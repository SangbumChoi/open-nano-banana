"""Class-specific one-to-one matching with bounded motion and appearance memory."""

from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from evals.geometry_reid import distance


def endpoint(history):
    # Nearest observation first, independent of temporal direction.
    times, items = zip(*history[:12])
    boxes = np.array([x["box"] for x in items], float)
    centers = boxes[:, :2] + boxes[:, 2:] / 2
    velocity = np.zeros(2)
    if len(times) > 2:
        velocity = np.median(
            (centers[2:] - centers[0]) / (np.array(times[2:]) - times[0])[:, None],
            axis=0,
        )
    return (
        times[0],
        centers[0],
        velocity,
        np.maximum(2, np.median(boxes[:5, 2:], axis=0)),
        np.stack([x["embedding"] for x in items]),
        np.stack([x["pattern"] for x in items]),
        items[0].get("geometry"),
        items[0].get("native"),
        items[0]["label"],
    )


def cost(a, b):
    t, p, v, s, g, h, z, i, label = a
    u, q, w, r, k, pattern_bank, y, j, target = b
    dt = u - t
    if label != target or not 0 < dt <= 90:
        return 100.0
    scale = (s + r) / 2
    delta = q - p
    # Session-scoped SAM IDs are authoritative while still active.
    if i is not None and i == j:
        return -1.0
    travel = np.linalg.norm(delta / scale)
    drift = np.linalg.norm((delta - (v + w) * dt * 0.5) / scale)
    size = np.mean(abs(np.log(s / r)))
    if travel > 2 + dt * 0.22 or size > 1.15:
        return 100.0
    sim = np.quantile(g @ k.T, 0.7)
    pattern = np.median(h[:5] @ pattern_bank[:5].T)
    return (
        min(travel, drift + 0.12) * 0.36
        + travel * 0.09
        + size * 0.65
        + (1 - sim) * 2
        + (1 - pattern) * 0.23
        + 0.38 * (distance(z, y) or 0)
    )


def assign(left, right, limit=1.05):
    if not left or not right:
        return []
    matrix = np.array([[cost(a, b) for b in right] for a in left])
    rows, cols = linear_sum_assignment(
        np.pad(matrix, ((0, 0), (0, len(left))), constant_values=limit)
    )
    return [
        (int(i), int(j))
        for i, j in zip(rows, cols)
        if j < len(right) and matrix[i, j] < limit
    ]


def trials(tracks, offset=0, register=None):
    rng = np.random.default_rng(138 + offset)
    results = {}
    for length in (20, 30, 40, 50):
        scores = Counter(correct=0, wrong=0, pairs=0)
        links = []
        for cut in range(
            10 + offset, max((max(t) for t in tracks.values()), default=0) - length, 10
        ):
            stop = cut + length + 1

            def side(n, d):
                keys = [k for k, t in tracks.items() if n in t]
                rng.shuffle(keys)
                return keys, [
                    endpoint(
                        [
                            (f, tracks[k][f])
                            for f in sorted(tracks[k], reverse=d < 0)
                            if 0 <= (f - n) * d <= 30
                        ]
                    )
                    for k in keys
                ]

            a, left = side(cut, -1)
            b, right = side(stop, 1)
            scores["pairs"] += len(set(a) & set(b))
            for i, j in reconnect(left, right, register):
                scores["correct" if a[i] == b[j] else "wrong"] += 1
                links.append([cut, stop, a[i], b[j]])
        results[length] = dict(scores, links=links)
    return results


class Memory:
    def __init__(self):
        self.history = {}
        self.count = 0

    def update(self, n, items):
        self.history = {k: v for k, v in self.history.items() if n - v[0][0] <= 90}
        keys = list(self.history)
        matches = assign(
            [endpoint(self.history[k]) for k in keys],
            [endpoint([(n, x)]) for x in items],
            0.88,
        )
        ids = {j: keys[i] for i, j in matches}
        for j, x in enumerate(items):
            if j not in ids:
                self.count += 1
                ids[j] = self.count
            key = ids[j]
            self.history[key] = [(n, x)] + self.history.get(key, [])[:11]
            x["memory"] = key


def reconnect(left, right, register=None):
    if not left or not right:
        return []
    matrix = register(left[0][0], right[0][0]) if register else None
    if matrix is None:
        return assign(left, right, 0.34)
    costs = np.full((len(left), len(right)), 100.0)
    for i, a in enumerate(left):
        projected = matrix @ np.r_[a[1], 1]
        for j, b in enumerate(right):
            scale = (a[3] + b[3]) / 2
            error = np.linalg.norm((b[1] - projected) / scale)
            if error > 0.65 or a[-1] != b[-1]:
                continue
            drift = (b[1] - a[1]) / (b[0] - a[0])
            speed = max(np.linalg.norm((v - drift) / scale) for v in (a[2], b[2]))
            if speed > 0.025:
                continue
            similarity = np.quantile(a[4] @ b[4].T, 0.7)
            pattern = np.median(a[5][:5] @ b[5][:5].T)
            size = np.mean(abs(np.log(a[3] / b[3])))
            costs[i, j] = 0.55 * cost(a, b) + 0.45 * (
                error
                + 1.2 * (1 - similarity)
                + 0.11 * (1 - pattern)
                + 0.25 * size
                + 0.25 * (distance(a[6], b[6]) or 0)
            )
    threshold = 0.55
    ii, jj = linear_sum_assignment(
        np.pad(costs, ((0, 0), (0, len(left))), constant_values=threshold)
    )
    return [
        (int(i), int(j))
        for i, j in zip(ii, jj)
        if j < len(right) and costs[i, j] < threshold
    ]
