"""Separate blank-window association, visible-frame repair and counting."""

import gzip
import json
from collections import Counter, defaultdict
import numpy as np
from evals.bottle_replay import iou, conflicts
from evals.bottle_verify import check_counts, verify
from evals.full_video import OUT
from evals.geometry_reid import annotate, distance
from evals.temporal_memory import trials


def gallery(rows, candidates, vectors, patterns):
    kept = defaultdict(dict)
    for n, (row, items) in enumerate(zip(rows, candidates, strict=True)):
        valid = {x["segment"] for x in row["objects"] if x["kind"] == "observed"}
        for x in items:
            if x["kind"] == "observed" and x["id"] in valid:
                k = x["feature"]
                kept[x["id"]][n] = dict(
                    box=x["box"],
                    geometry=x.get("geometry"),
                    embedding=vectors[k],
                    pattern=patterns[k],
                    label="bottle",
                )
    return kept


def repair(rows, tracks, candidates, masks, vectors, patterns, scene):
    gaps = defaultdict(dict)
    for key, t in tracks.items():
        for a, b in zip(sorted(t), sorted(t)[1:]):
            if b - a > 61:
                continue
            for n in range(a + 1, b):
                f = (n - a) / (b - a)
                forecast = (1 - f) * np.array(t[a]["box"]) + f * np.array(t[b]["box"])
                gaps[n][key] = (
                    forecast,
                    [t[k] for k in t if a - 4 <= k <= a or b <= k <= b + 4],
                    b - a,
                )
    stats = Counter()
    for n, (row, anchors) in enumerate(zip(rows, scene, strict=True)):
        if n != anchors["frame"]:
            raise ValueError(n)
        visible = [x for x in row["objects"] if x["kind"] != "excluded"]
        used = {x["segment"] for x in visible}
        occupied = [x["box"] for x in visible]
        taken = {x["mask"] for x in visible}
        options = []
        for key, (box, refs, gap) in gaps[n].items():
            if key in used:
                continue
            for o in anchors["items"]:
                if o["label"] != "glass bottle":
                    continue
                score = iou(box, o["box"])
                if score >= 0.54 and o["score"] >= 0.52:
                    options.append(
                        (
                            score + 0.15,
                            key,
                            o["box"],
                            "sam_anchor" if o["kind"] == "sam" else "sam_flow",
                            None,
                        )
                    )
            for x in candidates[n]:
                if x["id"] != key or x["kind"] == "observed":
                    continue
                q = x["feature"]
                cosine = np.median([vectors[q] @ r["embedding"] for r in refs])
                pattern = np.median([patterns[q] @ r["pattern"] for r in refs])
                geom = [distance(x["geometry"], r["geometry"]) for r in refs]
                error = np.median([v for v in geom if v is not None] or [0.3])
                overlap = iou(x["box"], box)
                if (
                    overlap < 0.42
                    or cosine < 0.83
                    or error > 0.55
                    or x["semantic"] <= 0
                    or (x["kind"] == "search" and x.get("correlation", 0) < 0.30)
                ):
                    continue
                if pattern < 0.23 and x.get("correlation", 0) < 0.48:
                    continue
                options.append(
                    (
                        float(cosine + 0.3 * overlap - 0.25 * error),
                        key,
                        x["box"],
                        "gallery",
                        None,
                    )
                )
            for j, m in enumerate(masks[n]):
                score = iou(box, m[:4])
                if j not in taken and score >= 0.59 and gap <= 18 and m[4] >= 0.36:
                    options.append((score, key, m[:4], "mask", j))
        for score, key, rect, kind, idx in sorted(options, key=lambda z: -z[0]):
            if (
                key in used
                or conflicts(rect, occupied)
                or (idx is not None and idx in taken)
            ):
                continue
            used.add(key)
            occupied.append(rect)
            taken.add(idx)
            stats[kind] += 1
            row["objects"].append(
                dict(id=key, segment=key, box=rect, kind=kind, mask=idx)
            )
    return dict(stats)


def main(folder=OUT, points=None):
    def read(name):
        return json.loads((OUT / name).read_text())

    candidates = read("bottle-candidates.json")
    hidden = read("bottle-dropout.json")
    vectors = np.load(OUT / "bottle-vectors.npy")
    patterns = np.load(OUT / "bottle-patterns.npy")
    masks = [
        json.loads(line)[1] for line in (OUT / "m1.masks").read_text().splitlines()
    ]
    annotate(np.load(OUT / "m1.large.geometry.npy", mmap_mode="r"), candidates, hidden)
    rows = list(map(json.loads, gzip.open(OUT / "large.jsonl.gz", "rt")))
    baseline = read("large.json")["geometry"]
    if baseline["joins"]:
        raise ValueError("Use segment-to-ID mapping before repairing joined baselines")
    tracks = gallery(rows, candidates, vectors, patterns)
    scene = list(map(json.loads, (folder / "m1.scene.jsonl").read_text().splitlines()))
    from evals.endpoint_motion import Registration

    register = Registration()
    report = dict(
        occlusion=trials(tracks, register=register),
        shifted_occlusion=trials(tracks, 5, register),
    )
    report["added"] = repair(rows, tracks, candidates, masks, vectors, patterns, scene)
    if points is not None:
        from evals.feedback_points import restore

        if any(row["frame"] != n for n, row in enumerate(points)):
            raise ValueError("Misaligned point-prompt results")
        report["added"]["sam_point"] = restore(rows, (x["main"] for x in points))
        report["point_calls"] = [sum(x["calls"][i] for x in points) for i in (0, 1)]
    report["missing"] = (
        baseline["missing"] - baseline["estimated"] - sum(report["added"].values())
    )
    report["counts"] = check_counts(rows)
    with gzip.open(folder / "memory.jsonl.gz", "wt") as f:
        for row in rows:
            print(json.dumps(row), file=f)
    held, _ = verify(hidden, vectors, masks)
    ht = gallery(held, hidden, vectors, patterns)
    repair(held, ht, hidden, masks, vectors, patterns, scene)
    if points is not None:
        restore(held, (x["hidden"] for x in points))
    check_counts(held)
    audit = Counter()
    for n in range(5, len(rows) - 1, 5):
        for x in candidates[n]:
            i = x["id"]
            if x["kind"] != "observed" or n - 1 not in ht[i] or n + 1 not in ht[i]:
                continue
            audit["withheld"] += 1
            for y in held[n]["objects"]:
                if y["segment"] == i and y["kind"] != "excluded":
                    audit["proposed"] += 1
                    audit["iou50"] += int(iou(x["box"], y["box"]) >= 0.5)
    report["dropout"] = dict(audit)
    (folder / "memory.json").write_text(json.dumps(report, indent=2))
    for name in ("occlusion", "shifted_occlusion"):
        for val in report[name].values():
            del val["links"]
    print(report)


if __name__ == "__main__":
    main()
