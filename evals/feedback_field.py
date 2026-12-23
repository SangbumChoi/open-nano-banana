"""Target brief detector outages with mirrored inference, then audit associations."""

from collections import defaultdict
import json
import os
import shutil
import subprocess
import sys
import cv2
import numpy as np
from evals.full_video import ROOT, OUT, Detector
from evals.full_tracks import RULES, clean
from evals.bottle_replay import iou


def outages(tracks, cuts):
    recent = {}
    requests = defaultdict(list)
    for n, row in enumerate(tracks):
        if row["frame"] != n:
            raise ValueError("Misaligned track")
        if n in cuts:
            recent.clear()
        for obj in row["objects"]:
            key = obj[0]
            box = np.array(obj[1:5])
            if key in recent:
                start, left = recent[key]
                if 1 < n - start <= 5:
                    for frame in range(start + 1, n):
                        guess = left + (box - left) * (frame - start) / (n - start)
                        if all(
                            iou(guess, p[1:5]) < 0.30 for p in tracks[frame]["objects"]
                        ):
                            requests[frame].append(guess)
            recent[key] = n, box
    return requests


def select(key, width, predictions, targets, current):
    accepted = []
    for x, y, w, h, s in sorted(predictions, key=lambda r: -r[4]):
        box = [width - x - w, y, w, h, s]
        if s < max(0.25, RULES[key][0]) or len(clean(key, [box])) == 0:
            continue
        if any(iou(box[:4], o[:4]) > 0.30 for o in current + accepted):
            continue
        matches = [(iou(box[:4], target), i) for i, target in enumerate(targets)]
        score, index = max(matches, default=(0, None))
        if score >= 0.50:
            accepted.append(box)
            targets.pop(index)
    return accepted


def run(key):
    dest = OUT / "adaptive"
    dest.mkdir(exist_ok=True, parents=True)
    spec = json.loads((ROOT.parent / "evals/full_sources.json").read_text())[key]
    tracks = list(map(json.loads, (OUT / f"{key}.tracks").read_text().splitlines()))
    requests = outages(tracks, set(spec["cuts"]))
    # Spend at most 5% of the original frame count on extra detector calls.
    retry = set(
        sorted(requests, key=lambda n: (-len(requests[n]), n))[: len(tracks) // 20]
    )
    detector = Detector(key)
    cap = cv2.VideoCapture(str(ROOT / "field" / f"{key}.webm"))
    calls = {}
    with (OUT / f"{key}.jsonl").open() as f, (dest / f"{key}.jsonl").open("w") as log:
        for n, (line, row) in enumerate(zip(f, tracks, strict=True)):
            ok, image = cap.read()
            if not ok:
                raise ValueError(n)
            data = json.loads(line)
            if n in retry:
                pred = detector(cv2.flip(image, 1))
                current = [r[:4] for r in data[2]] + [o[1:5] for o in row["objects"]]
                added = select(key, image.shape[1], pred, requests[n], current)
                calls[n] = added
                data[2].extend(added)
            print(json.dumps(data), file=log)
    cap.release()
    if key == "d0":
        shutil.copyfile(OUT / "markers.jsonl", dest / "markers.jsonl")
    subprocess.run(
        [sys.executable, "-m", "evals.full_tracks", key],
        env=dict(os.environ, BANANA_EVAL_OUT=str(dest)),
        check=True,
    )
    baseline = json.loads((OUT / f"{key}.stats.json").read_text())
    trial = json.loads((dest / f"{key}.stats.json").read_text())
    keep = (
        trial["gap_links"] < baseline["gap_links"]
        and trial["track_segments"] <= baseline["track_segments"]
        and trial["reversible"] / max(1, trial["links"])
        >= baseline["reversible"] / max(1, baseline["links"])
    )
    if not keep:
        for suffix in ("tracks", "stats.json", "jsonl"):
            shutil.copyfile(OUT / f"{key}.{suffix}", dest / f"{key}.{suffix}")
    report = dict(
        requested=len(requests),
        retried=len(calls),
        boxes=sum(map(len, calls.values())),
        accepted=keep,
        baseline=baseline,
        trial=trial,
        calls=calls,
    )
    (dest / f"{key}.decision.json").write_text(json.dumps(report, indent=2))
    print(key, len(calls), report["boxes"], keep)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run(name)
