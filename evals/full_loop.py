"""A fresh full-length run, including independent decoding and artifact checks."""

import argparse
import csv
import gzip
import json
import subprocess
import sys

from evals.full_video import OUT, ROOT, CONFIG, HASHES, WEIGHTS, digest


def verify(key):
    folder = OUT / "demo"
    stats = json.loads((OUT / (key + ".stats.json")).read_text())
    spec = json.loads((ROOT.parent / "evals/full_sources.json").read_text())[key]
    path = folder / (key + ".mp4")
    decoded = int(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "csv=p=0",
                str(path),
            ],
            text=True,
        )
    )
    if decoded != stats["frames"] or decoded != spec["frames"]:
        raise ValueError("Encoded frame count mismatch")
    seen = set()
    rows = 0
    observations = 0
    with (
        gzip.open(folder / (key + ".jsonl.gz"), "rt") as tracks,
        (folder / (key + ".csv")).open() as csvfile,
        (OUT / (key + ".jsonl")).open() as detections,
    ):
        for n, (line, count, raw) in enumerate(
            zip(tracks, csv.DictReader(csvfile), detections, strict=True)
        ):
            frame = json.loads(line)
            index, pts, _ = json.loads(raw)
            items = frame["objects"]
            ids = {item[0] for item in items}
            if not (
                n == frame["frame"] == int(count["frame"]) == index
                and pts == frame["time"] == float(count["source_seconds"])
                and len(ids) == len(items) == int(count["visible_track_ids"])
                and len(ids - seen) == int(count["new_track_segments"])
            ):
                raise ValueError(f"Counting mismatch at frame {n}")
            seen.update(ids)
            rows += 1
            observations += len(items)
    if (
        rows != decoded
        or len(seen) != stats["track_segments"]
        or observations != stats["observations"]
    ):
        raise ValueError("Summary mismatch")
    name = CONFIG[key][0]
    model = OUT / (name + ".onnx")
    if (
        digest(model) != HASHES[name]
        or digest(ROOT / "field" / (key + ".webm")) != spec["sha256"]
    ):
        raise ValueError("Model or footage checksum mismatch")
    files = [OUT / (key + ".jsonl")] + [
        folder / (key + suffix) for suffix in [".jsonl.gz", ".csv", ".mp4"]
    ]
    if key == "m1":
        files.append(OUT / "bottles.jsonl")
        stats["additional_model"] = (
            "IDEA-Research/grounding-dino-tiny@a2bb814dd30d776dcf7e30523b00659f4f141c71"
        )
    if key == "d0":
        files.append(OUT / "markers.jsonl")
    stats.update(
        source=spec["source"],
        source_sha256=spec["sha256"],
        detector=WEIGHTS[name],
        detector_sha256=HASHES[name],
        sha256={f.name: digest(f) for f in files},
    )
    (folder / (key + ".json")).write_text(json.dumps(stats, indent=2) + "\n")
    print("Verified", key, decoded, "frames,", observations, "track observations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=["all", *CONFIG])
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    for key in CONFIG if args.case == "all" else [args.case]:
        if not args.verify_only:
            stages = [("full_video", key)]
            if key == "d0":
                stages.append(("full_markers",))
            if key == "m1":
                stages.append(("full_bottles",))
            stages.extend([("full_tracks", key), ("full_render", key)])
            for stage, *params in stages:
                print("Running", stage, key, flush=True)
                subprocess.run(
                    [sys.executable, "-u", "-m", "evals." + stage, *params], check=True
                )
        verify(key)
