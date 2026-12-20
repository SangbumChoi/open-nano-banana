"""Offline semantic filtering, conservative track association and dropout audit."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from evals.bottle_replay import SCALE, conflicts, iou, match
from evals.full_video import OUT


def similarity(box, vector, anchors, vectors):
    """Require local overlap and similar appearance on both sides of a gap."""
    overlap = min(iou(box, a["box"]) for a in anchors)
    cosine = min(float(vector @ vectors[a["feature"]]) for a in anchors)
    return cosine, overlap


def retrieve(item, pairs, vectors):
    scores = []
    for key, anchors in pairs.items():
        cosine, overlap = similarity(
            item["box"], vectors[item["feature"]], anchors, vectors
        )
        if overlap >= 0.2 and cosine >= 0.78:
            scores.append((cosine + 0.25 * overlap, key, cosine))
    scores.sort(reverse=True)
    if not scores or (len(scores) > 1 and scores[0][0] - scores[1][0] < 0.035):
        return None, 0
    return scores[0][1], scores[0][2]


def associate(tracks, vectors):
    """Mutual, unambiguous endpoint matches. No overlapping time ranges."""
    forward = defaultdict(list)
    backward = defaultdict(list)
    for i, left in tracks.items():
        end = max(left)
        for j, right in tracks.items():
            start = min(right)
            if not 1 <= start - end <= 14:
                continue
            a, b = left[end], right[start]
            overlap = iou(a["box"], b["box"])
            if overlap < 0.4:
                continue
            va = np.mean(
                [vectors[left[k]["feature"]] for k in sorted(left)[-3:]], axis=0
            )
            vb = np.mean(
                [vectors[right[k]["feature"]] for k in sorted(right)[:3]], axis=0
            )
            cos = float(va @ vb / max(1e-8, np.linalg.norm(va) * np.linalg.norm(vb)))
            if cos < 0.9:
                continue
            score = cos + 0.25 * overlap - 0.005 * (start - end)
            forward[i].append((score, j))
            backward[j].append((score, i))

    def best(options):
        opts = sorted(options, reverse=True)
        if not opts:
            return None
        if len(opts) == 1 or opts[0][0] - opts[1][0] >= 0.04:
            return opts[0][1]

    ids = {i: i for i in tracks}
    for i in sorted(tracks, key=lambda k: min(tracks[k])):
        j = best(forward[i])
        if j is not None and best(backward[j]) == i:
            ids[j] = ids[i]
    return ids


def audit(rows):
    # Development annotations never participate in scoring or association.
    labels = json.loads(
        Path(__file__).with_name("bottle_review_points.json").read_text()
    )
    result = {}
    for label, samples in labels.items():
        kept = matched = 0
        for n, *box in samples:
            choices = [
                (iou(np.array(box) * SCALE, x["box"]), x["kind"])
                for x in rows[n]["objects"]
                if x["kind"] in ("observed", "excluded")
            ]
            score, kind = max(choices, default=(0, None))
            if score >= 0.5:
                matched += 1
                kept += kind == "observed"
        result[label] = dict(points=len(samples), matched=matched, kept=kept)
    return result


def verify(candidates, vectors, masks):
    tracks = defaultdict(dict)
    for n, items in enumerate(candidates):
        for x in items:
            if x["kind"] == "observed":
                tracks[x["id"]][n] = x
    margins = {
        i: float(np.median([x["semantic"] for x in t.values()]))
        for i, t in tracks.items()
    }
    kept = {i: t for i, t in tracks.items() if margins[i] > 0.005}
    ids = associate(kept, vectors)
    gaps = {}
    pending = defaultdict(dict)
    probes = Counter()
    for i, t in kept.items():
        for a, b in zip(sorted(t), sorted(t)[1:]):
            if b > a + 1:
                gaps[i, a, b] = set(range(a + 1, b))
                if b - a <= 14:
                    for n in range(a + 1, b):
                        pending[n][i] = (t[a], t[b])
    restored = set()
    motion = set()
    rows = []
    counts = Counter()
    for n, (items, proposals) in enumerate(zip(candidates, masks, strict=True)):
        objects = []
        occupied = {}
        for x in items:
            i = x["id"]
            if x["kind"] != "observed":
                continue
            if i in kept:
                occupied[i] = x["box"]
                objects.append(dict(x, id=ids[i], segment=i))
            else:
                objects.append(dict(x, kind="excluded", segment=i))
        if n % 5 == 0:
            pairs = {
                i: (t[n - 1], t[n + 1])
                for i, t in kept.items()
                if n - 1 in t and n + 1 in t
            }
            for i in pairs.keys() & occupied.keys():
                # Hide the current ID, retrieve it from adjacent observations.
                found, _ = retrieve(kept[i][n], pairs, vectors)
                probes["trials"] += 1
                probes[
                    "correct"
                    if found == i
                    else "abstained"
                    if found is None
                    else "wrong"
                ] += 1
        original = list(occupied.values())
        motion_boxes = []
        ranked = []
        for x in items:
            i = x["id"]
            if (
                x["kind"] == "observed"
                or i not in kept
                or conflicts(x["box"], original)
            ):
                continue
            if x["kind"] != "search" and not conflicts(x["box"], motion_boxes):
                motion_boxes.append(x["box"])
                motion.add((i, n))
            found, cos = retrieve(x, pending[n], vectors)
            if found != i or x["semantic"] <= 0:
                continue
            if x["kind"] == "search" and cos < 0.9:
                continue
            ranked.append((cos, x))
        assigned = match(occupied, proposals)
        for cos, x in sorted(ranked, key=lambda p: -p[0]):
            i = x["id"]
            if i in occupied or conflicts(x["box"], occupied.values()):
                continue
            free = [j for j in range(len(proposals)) if j not in assigned.values()]
            hits = match({i: x["box"]}, [proposals[j] for j in free])
            if i in hits:
                assigned[i] = free[hits[i]]
            elif x["kind"] == "search" and cos < 0.95:
                continue
            occupied[i] = x["box"]
            restored.add((i, n))
            objects.append(dict(x, id=ids[i], segment=i, cosine=round(cos, 5)))
        if len({ids[i] for i in occupied}) != len(occupied):
            raise ValueError("Duplicate ID")
        for x in objects:
            x.pop("feature")
            x["mask"] = assigned.get(x["segment"])
            counts[x["kind"]] += 1
            if x["kind"] not in ("observed", "excluded") and x["mask"] is not None:
                counts["estimated_with_mask"] += 1
        rows.append(dict(frame=n, objects=objects))

    def closed(repairs):
        return sum(all((i, n) in repairs for n in ns) for (i, a, b), ns in gaps.items())

    stats = dict(
        frames=len(rows),
        raw_segments=len(tracks),
        kept_segments=len(kept),
        joins={i: j for i, j in ids.items() if i != j},
        counts=dict(counts),
        gaps=len(gaps),
        missing=sum(map(len, gaps.values())),
        motion_candidates=len(motion),
        motion_closed=closed(motion),
        estimated=len(restored),
        closed=closed(restored),
        id_probe=dict(probes),
    )
    return rows, stats


def dropout_audit(candidates, hidden, vectors, masks):
    """Measure localization against withheld detector boxes, never human truth."""
    reviewed, _ = verify(hidden, vectors, masks)
    visible = [
        {x["id"] for x in row["objects"] if x["kind"] == "observed"} for row in reviewed
    ]
    counts = Counter()
    for n in range(5, len(hidden) - 1, 5):
        for original in candidates[n]:
            i = original["id"]
            if (
                original["kind"] != "observed"
                or i not in visible[n - 1] & visible[n + 1]
            ):
                continue
            counts["withheld"] += 1
            for method, items in (
                ("motion", [x for x in hidden[n] if x["kind"] in ("flow", "template")]),
                ("verified", reviewed[n]["objects"]),
            ):
                for x in items:
                    if x.get("segment", x["id"]) == i:
                        counts[method + "_proposed"] += 1
                        if iou(x["box"], original["box"]) >= 0.5:
                            counts[method + "_iou50"] += 1
    return dict(counts)


def run():
    candidates = json.loads((OUT / "bottle-candidates.json").read_text())
    vectors = np.load(OUT / "bottle-vectors.npy")
    masks = []
    with (OUT / "m1.masks").open() as f:
        for n, line in enumerate(f):
            index, props = json.loads(line)
            if n != index:
                raise ValueError(n)
            masks.append(props)
    rows, stats = verify(candidates, vectors, masks)
    stats["review"] = audit(rows)
    hidden = json.loads((OUT / "bottle-dropout.json").read_text())
    stats["dropout"] = dropout_audit(candidates, hidden, vectors, masks)
    with gzip.open(OUT / "verified.jsonl.gz", "wt") as out:
        for row, line in zip(
            rows, (OUT / "m1.tracks").read_text().splitlines(), strict=True
        ):
            raw = json.loads(line)
            if raw["frame"] != row["frame"]:
                raise ValueError("Frame mismatch")
            print(
                json.dumps(dict(row, time=raw["time"]), separators=(",", ":")), file=out
            )
    (OUT / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    run()
