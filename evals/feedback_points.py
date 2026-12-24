"""Switch to SAM 3 point prompts only for unresolved, bracketed factory gaps."""

from collections import defaultdict
import gzip
import json
import cv2
import numpy as np
from evals.feedback import DEST, rows
from evals.bottle_verify import verify
from evals.bottle_replay import iou, conflicts
from evals.full_video import ROOT, OUT
from evals.geometry_reid import annotate
from evals.memory_audit import gallery, repair
from evals.track_masks import load_sam, predict, select_mask, encode


def requests(timeline):
    recent = {}
    gaps = defaultdict(dict)
    visible = [
        {o["segment"]: o["box"] for o in row["objects"] if o["kind"] != "excluded"}
        for row in timeline
    ]
    for n, row in enumerate(timeline):
        for o in row["objects"]:
            if o["kind"] != "observed":
                continue
            key = o["segment"]
            if key in recent:
                start, prev = recent[key]
                if 1 < n - start <= 30 and min(prev["semantic"], o["semantic"]) > 0:
                    left = np.array(prev["box"])
                    for t in range(start + 1, n):
                        box = left + (np.array(o["box"]) - left) * (t - start) / (
                            n - start
                        )
                        if key not in visible[t] and not conflicts(
                            box, visible[t].values()
                        ):
                            gaps[t][key] = box.tolist()
            recent[key] = n, o
    return gaps


def infer(image, targets, processor, model):
    points = [
        [round(x + w * 0.5), round(y + h * 0.55)] for x, y, w, h in targets.values()
    ]
    masks, scores = predict(processor, model, image, points)
    proposals = []
    for j, (key, forecast) in enumerate(targets.items()):
        chosen = select_mask(masks[j], scores[j], points[j], forecast[2] * forecast[3])
        if not chosen:
            continue
        _, mask, score = chosen
        x, y, w, h = cv2.boundingRect(mask.astype("uint8"))
        box = [x, y, w, h]
        if score >= 0.85 and iou(forecast, box) >= 0.65 and h > 1.5 * w:
            proposals.append(
                dict(
                    id=key,
                    box=box,
                    score=round(score, 4),
                    mask=encode(mask[y : y + h, x : x + w].astype("uint8") * 255),
                )
            )
    return proposals


def restore(timeline, proposals):
    count = 0
    for row, items in zip(timeline, proposals, strict=True):
        used = {
            o["segment"]: o["box"] for o in row["objects"] if o["kind"] != "excluded"
        }
        for p in sorted(items, key=lambda a: -a["score"]):
            key = p["id"]
            if key in used or conflicts(p["box"], used.values()):
                continue
            row["objects"].append(
                dict(
                    id=key,
                    segment=key,
                    kind="sam_point",
                    box=p["box"],
                    mask=None,
                    score=p["score"],
                )
            )
            used[key] = p["box"]
            count += 1
    return count


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    baseline = list(map(json.loads, gzip.open(OUT / "memory.jsonl.gz", "rt")))
    hidden = json.loads((OUT / "bottle-dropout.json").read_text())
    vectors = np.load(OUT / "bottle-vectors.npy")
    patterns = np.load(OUT / "bottle-patterns.npy")
    masks = [r[1] for r in rows(OUT / "m1.masks")]
    annotate(np.load(OUT / "m1.large.geometry.npy", mmap_mode="r"), hidden)
    held, _ = verify(hidden, vectors, masks)
    ht = gallery(held, hidden, vectors, patterns)
    repair(held, ht, hidden, masks, vectors, patterns, rows(OUT / "m1.scene.jsonl"))
    plans = [requests(t) for t in (baseline, held)]
    print("Frames with eligible gaps", *[len(p) for p in plans], flush=True)
    processor, model = load_sam()
    cap = cv2.VideoCapture(str(ROOT / "field/m1.webm"))
    tmp = DEST / "points.partial"
    with tmp.open("w") as f:
        for n in range(len(baseline)):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(n)
            results = []
            for plan in plans:
                targets = plan.get(n, {})
                if targets:
                    image = cv2.cvtColor(
                        cv2.resize(frame, (448, 800), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2RGB,
                    )
                    results.append(infer(image, targets, processor, model))
                else:
                    results.append([])
            print(
                json.dumps(
                    dict(
                        frame=n,
                        main=results[0],
                        hidden=results[1],
                        calls=[int(n in p) for p in plans],
                    )
                ),
                file=f,
            )
            if n % 100 == 0:
                print(n, flush=True)
    cap.release()
    tmp.replace(DEST / "points.jsonl")


if __name__ == "__main__":
    main()
