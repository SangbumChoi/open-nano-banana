"""Offline semantic filtering, conservative track association and dropout audit."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from evals.bottle_masks import SIZE
from evals.bottle_replay import SCALE, conflicts, iou, match
from evals.full_video import OUT
from evals.check_full_exports import overlaps
from evals.geometry_reid import mismatch, distance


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
        # A localized projected path can travel beyond the endpoint boxes.
        # Evaluate each competing ID against its own expected position.
        if "frame" in item:
            a, b = (np.asarray(z["box"]) for z in anchors)
            start, stop = (z["frame"] for z in anchors)
            expected = a + (b - a) * ((item["frame"] - start) / (stop - start))
            overlap = max(overlap, iou(item["box"], expected))
        if overlap >= 0.2 and cosine >= 0.78:
            error = mismatch(item, anchors)
            # Depth scale changes and specular reflections make high errors
            # unreliable. Reward agreement without vetoing a strong local match.
            bonus = 0 if error is None else 0.08 * max(0.0, 1 - error / 0.5)
            scores.append((cosine + 0.25 * overlap + bonus, key, cosine))
    scores.sort(reverse=True)
    if not scores or (len(scores) > 1 and scores[0][0] - scores[1][0] < 0.035):
        return None, 0
    return scores[0][1], scores[0][2]


def compatible_motion(left, right):
    """Reject likely exits and impossible jumps between partial tracks."""
    if min(len(left), len(right)) < 4:
        return False
    last, first = max(left), min(right)
    a, b = left[last]["box"], right[first]["box"]
    if any(x <= 1 or x + w >= SIZE[0] - 1 for x, y, w, h in (a, b)):
        return False

    def center(box):
        return box[0] + box[2] / 2

    def velocity(track, indices):
        return np.median(
            [
                (center(track[j]["box"]) - center(track[i]["box"])) / (j - i)
                for i, j in zip(indices, indices[1:])
            ]
        )

    prev = velocity(left, sorted(left)[-6:])
    following = velocity(right, sorted(right)[:6])
    width = max(a[2], b[2])
    # A repeated object occupying the same slot on a moving conveyor
    # is weak evidence for identity. Cap extrapolation at eight frames.
    delta = center(b) - center(a)
    return all(
        abs(delta - v * min(8, first - last)) < 0.85 * width for v in (prev, following)
    )


def associate(tracks, vectors, limit=60, patterns=None):
    """Mutual, unambiguous endpoint matches. No overlapping time ranges."""
    forward = defaultdict(list)
    backward = defaultdict(list)
    for i, left in tracks.items():
        end = max(left)
        for j, right in tracks.items():
            start = min(right)
            if not 1 <= start - end <= limit:
                continue
            long = start - end > 14
            if long and not compatible_motion(left, right):
                continue
            a, b = left[end], right[start]
            overlap = iou(a["box"], b["box"])
            error = distance(a.get("geometry"), b.get("geometry"))
            if error is not None and error > 0.65:
                continue
            # The normal head sees 16 x 16 native patches, even though
            # we display a larger map. Do not bridge long occlusions when a
            # footprint covers less than a 3 x 3 patch area.
            if long and "geometry" in a:
                minimum = 9 * SIZE[0] * SIZE[1] / (16 * 16)
                if (
                    error is None
                    or min(o["box"][2] * o["box"][3] for o in (a, b)) < minimum
                ):
                    continue
            consistent = error is not None and error < 0.25
            if overlap < (0.34 if consistent else 0.4):
                continue
            va = np.mean(
                [vectors[left[k]["feature"]] for k in sorted(left)[-3:]], axis=0
            )
            vb = np.mean(
                [vectors[right[k]["feature"]] for k in sorted(right)[:3]], axis=0
            )
            cos = float(va @ vb / max(1e-8, np.linalg.norm(va) * np.linalg.norm(vb)))
            if long:
                gallery = np.array(
                    [vectors[left[k]["feature"]] for k in sorted(left)[-6:]]
                )
                query = np.array(
                    [vectors[right[k]["feature"]] for k in sorted(right)[:6]]
                )
                if patterns is not None:
                    before = patterns[[left[k]["feature"] for k in sorted(left)[-4:]]]
                    after = patterns[[right[k]["feature"] for k in sorted(right)[:4]]]
                    # Reject uniform crops and similar bottles with different
                    # silhouettes. Require consensus across endpoint frames.
                    if np.median(before @ after.T) < 0.40:
                        continue
                if np.quantile(gallery @ query.T, 0.25) < (
                    0.91 if consistent else 0.93
                ) or float(gallery[-1] @ query[0]) < (0.925 if consistent else 0.95):
                    continue
            if cos < 0.9:
                continue
            score = cos + 0.25 * overlap - 0.005 * (start - end) - 0.16 * (error or 0)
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


def occlusion_trials(tracks, vectors, patterns, offset=0):
    """Cut complete time windows out of all tracks, then reconnect anonymous halves."""
    results = {}
    for length in (20, 30, 40, 50):
        scores = Counter(correct=0, wrong=0, pairs=0)
        links = []
        for cut in range(
            10 + offset, max((max(t) for t in tracks.values()), default=0) - length, 10
        ):
            stop = cut + length + 1
            fragments = {}
            for key, t in tracks.items():
                if cut in t:
                    fragments[key] = {k: x for k, x in t.items() if k <= cut}
                if stop in t:
                    fragments[-key] = {k: x for k, x in t.items() if k >= stop}
            ids = associate(fragments, vectors, patterns=patterns)
            for i in fragments:
                if i >= 0:
                    continue
                if -i in fragments:
                    scores["pairs"] += 1
                if ids[i] != i:
                    scores["correct" if ids[i] == -i else "wrong"] += 1
                    links.append([cut, stop, ids[i], -i])
        results[length] = dict(scores, links=links)
    return results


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


def verify(candidates, vectors, masks, *, baseline=False, patterns=None):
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
    ids = associate(kept, vectors, 14 if baseline else 60, patterns)
    gaps = {}
    pending = defaultdict(dict)
    probes = Counter()
    for i, t in kept.items():
        for a, b in zip(sorted(t), sorted(t)[1:]):
            if b > a + 1:
                gaps[i, a, b] = set(range(a + 1, b))
                if b - a <= 14:
                    for n in range(a + 1, b):
                        pending[n][i] = (dict(t[a], frame=a), dict(t[b], frame=b))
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
            if x["kind"] in ("flow", "template") and not conflicts(
                x["box"], motion_boxes
            ):
                motion_boxes.append(x["box"])
                motion.add((i, n))
            found, cos = retrieve(
                x if baseline else dict(x, frame=n),
                pending[n],
                vectors,
            )
            if found != i or x["semantic"] <= 0:
                continue
            corr = x.get("correlation", -1)
            error = mismatch(x, pending[n][i])
            supported = (
                error is not None and error < 0.25 and cos >= 0.87 and corr >= 0.3
            )
            if x["kind"] == "path" and not supported and (cos < 0.85 or corr < 0.38):
                continue
            if (
                x.get("anchor_iou", 1) < 0.2
                and not supported
                and (cos < 0.87 or corr < 0.50)
            ):
                continue
            if x["kind"] == "search" and cos < 0.9 and not supported:
                continue
            if error is not None:
                x = dict(x, geometry_error=round(error, 5))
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
            elif (
                x["kind"] == "search"
                and cos < 0.95
                and (
                    baseline
                    or x.get("correlation", -1)
                    < (0.35 if x.get("geometry_error", 1) < 0.25 else 0.55)
                )
            ):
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
        occlusion=occlusion_trials(kept, vectors, patterns)
        if patterns is not None
        else {},
        shifted_occlusion=occlusion_trials(kept, vectors, patterns, offset=5)
        if patterns is not None
        else {},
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


def check_counts(rows):
    counts = []
    for row in rows:
        objects = [x for x in row["objects"] if x["kind"] != "excluded"]
        observed = [x for x in objects if x["kind"] == "observed"]
        masks = [x["mask"] for x in objects if x["mask"] is not None]
        if len(set(masks)) != len(masks) or len({x["id"] for x in objects}) != len(
            objects
        ):
            raise ValueError(f"Duplicate ID or shared mask in frame {row['frame']}")
        if any(overlaps([[x["id"], *x["box"], 1] for x in objects])):
            raise ValueError(f"Overlapping footprints in frame {row['frame']}")
        counts.append(len(observed))
    return dict(
        frames=len(rows),
        peak=max(counts, default=0),
        observations=sum(counts),
        nonempty=sum(c > 0 for c in counts),
        duplicate_frames=0,
    )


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
    patterns = np.load(OUT / "bottle-patterns.npy")
    rows, stats = verify(candidates, vectors, masks, patterns=patterns)
    earlier = [
        [x for x in frame if x["kind"] != "path" and x.get("anchor_iou", 1) >= 0.2]
        for frame in candidates
    ]
    before, summary = verify(earlier, vectors, masks, baseline=True)
    stats["short_window"] = {k: summary[k] for k in ("estimated", "closed", "missing")}

    def positions(out):
        return {
            (r["frame"], o["segment"])
            for r in out
            for o in r["objects"]
            if o["kind"] not in ("observed", "excluded")
        }

    stats["added"] = len(positions(rows) - positions(before))
    stats["lost"] = len(positions(before) - positions(rows))
    stats["count_audit"] = check_counts(rows)
    for row, old in zip(rows, before, strict=True):
        row["short_window"] = [
            dict(id=x["id"], box=x["box"])
            for x in old["objects"]
            if x["kind"] not in ("excluded", "observed")
        ]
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
