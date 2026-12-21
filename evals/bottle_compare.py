"""Render original observations beside the reviewed bottle tracks and masks."""

import argparse
import base64
import csv
import gzip
import json
import subprocess
import cv2
import numpy as np
from evals.bottle_masks import SIZE
from evals.bottle_replay import load
from evals.full_video import OUT, ROOT
from evals.full_render import text, DIM, ACCENT, WHITE

GOLD = (65, 189, 255)
BLUE = (255, 208, 86)


def render(verified=False):
    if verified:
        with gzip.open(OUT / "verified.jsonl.gz", "rt") as f:
            frames = list(map(json.loads, f))
        baseline = list(map(json.loads, (OUT / "m1.tracks").read_text().splitlines()))
        masks = []
        with (OUT / "m1.masks").open() as f:
            for n, line in enumerate(f):
                idx, props = json.loads(line)
                if idx != n:
                    raise ValueError(n)
                masks.append(props)
        name = "verified"
        groups = [
            ("observed", "Observed bottles", ACCENT),
            ("excluded", "Filtered out", (96, 103, 255)),
            ("estimate", "Re-ID estimates", BLUE),
        ]
        metrics = json.loads((OUT / "metrics.json").read_text())
        prior = metrics["short_window"]["estimated"]
        trials = metrics["occlusion"]["40"]
        notes = [
            "GAPS  /  FULL VIDEO",
            f"Before      {prior} estimates",
            f"After         {metrics['estimated']} estimates",
            "",
            "Only green IDs count.",
        ]
    else:
        baseline, masks = load()
        frames = json.loads((OUT / "m1.replay.json").read_text())
        name = "bottles-reviewed"
        groups = [
            ("observed", "Detector IDs", ACCENT),
            ("motion+mask", "Motion + mask", BLUE),
            ("motion", "Motion only", GOLD),
        ]
        notes = [
            "Only green IDs enter",
            "the original count.",
            "",
            "Estimates need support",
            "from both sides of a gap.",
        ]
    cap = cv2.VideoCapture(str(ROOT / "field/m1.webm"))
    path = OUT / f"{name}.mp4"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1280x960",
        "-r",
        str(cap.get(5)),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with (
        (OUT / f"{name}.csv").open("w", newline="") as f,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc,
    ):
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "frame",
                "seconds",
                "observed_ids" if verified else "detector_ids",
                "excluded_ids" if verified else "mask_supported_recovery_ids",
                "estimated_ids" if verified else "motion_only_ids",
                *(["observed_count"] if verified else []),
            ]
        )
        screen = np.empty((960, 1280, 3), np.uint8)
        for n, row in enumerate(frames):
            ok, im = cap.read()
            if not ok:
                raise RuntimeError(n)
            image = cv2.resize(im, SIZE, interpolation=cv2.INTER_AREA)
            left = image.copy()
            right = image.copy()
            if verified:
                for prev in row["short_window"]:
                    x, y, w, h = prev["box"]
                    cv2.rectangle(left, (x, y), (x + w - 1, y + h - 1), BLUE, 2)
                    text(
                        left,
                        f"#{prev['id']}",
                        min(x, SIZE[0] - 42),
                        max(y - 4, 17),
                        0.46,
                        BLUE,
                        2,
                    )
            ids = {k: [] for k, _, _ in groups}
            colors = {k: tone for k, _, tone in groups}
            for item in row["objects"]:
                key = item["id"]
                kind = item["kind"] if verified else item["origin"]
                if kind not in ids:
                    kind = "estimate"
                ids[kind].append(key)
                color = colors[kind]
                x, y, w, h = item["box"]
                if item["mask"] is not None:
                    a, b, c, d, _, data = masks[n][item["mask"]]
                    mask = cv2.imdecode(
                        np.frombuffer(base64.b64decode(data), np.uint8), 0
                    )
                    tile = right[b : b + d, a : a + c]
                    tile[mask > 0] = cv2.addWeighted(
                        tile, 0.69, np.full_like(tile, color), 0.31, 0
                    )[mask > 0]
                    cv2.drawContours(
                        tile,
                        cv2.findContours(
                            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                        )[0],
                        -1,
                        color,
                        1,
                    )
                for target in (
                    [left]
                    if kind == "excluded"
                    else [left, right]
                    if kind == "observed"
                    else [right]
                ):
                    key = item["segment"] if verified and target is left else item["id"]
                    cv2.rectangle(target, (x, y), (x + w - 1, y + h - 1), color, 2)
                    tx = min(x, SIZE[0] - 42)
                    ty = max(20, y)
                    cv2.rectangle(target, (tx, ty - 20), (tx + 41, ty), color, -1)
                    text(target, f"#{key}", tx + 3, ty - 5, 0.46, (18, 20, 18))
            screen[:] = (18, 21, 19)
            screen[80:880, 24:472] = left
            screen[80:880, 488:936] = right
            text(
                screen,
                "01   Short-window Re-ID" if verified else "01   Original tracks",
                24,
                49,
                0.8,
                WHITE,
                2,
            )
            text(
                screen,
                "02   Motion + longer Re-ID"
                if verified
                else "02   Mask and motion review",
                488,
                49,
                0.8,
                WHITE,
                2,
            )
            text(screen, "OPEN NANO BANANA", 971, 48, 0.61, ACCENT, 2)
            text(screen, "BOTTLING LINE", 971, 127, 0.6, DIM)
            text(screen, f"{row['time']:05.2f} s", 971, 189, 1.15, WHITE, 2)
            text(screen, f"Frame {n + 1} / {len(frames)}", 971, 226, 0.63, DIM)
            for j, (kind, label, tone) in enumerate(groups):
                if verified:
                    label += f"   {len(ids[kind])}"
                y = 320 + 118 * j
                text(screen, label, 971, y, 0.66, tone, 2)
                text(
                    screen,
                    "  ".join(f"#{i}" for i in ids[kind][:5]) or "-",
                    971,
                    y + 35,
                    0.54,
                )
                text(
                    screen, "  ".join(f"#{i}" for i in ids[kind][5:]), 971, y + 61, 0.54
                )
            detail = notes
            if verified:
                # This sidebar describes a separate ablation. The two camera
                # panels always retain every real observation.
                for start, stop, old, new in trials["links"]:
                    if start - 12 <= n < stop + 32:
                        detail = [
                            "40-FRAME TEST",
                            f"Hide frames {start + 2}-{stop}",
                            f"Before gap     #{old}",
                            f"After gap        #{new}"
                            if n >= stop
                            else "After gap        ...",
                            ("ID matched" if old == new else "Wrong link")
                            if n >= stop
                            else "Simulated dropout",
                        ]
                        break
            for j, line in enumerate(detail):
                text(screen, line, 971, 710 + j * 30, 0.57, DIM)
            text(
                screen,
                "YOLO11n + Grounding DINO   /   FastSAM-S   /   SigLIP 2"
                if verified
                else "FastSAM-S   /   Bidirectional motion checks",
                24,
                925,
                0.63,
            )
            text(screen, "Olivier Lemoine   /   CC BY-SA 4.0", 849, 925, 0.59, DIM)
            screen[-5:, : round(1280 * (n + 1) / len(frames))] = ACCENT
            enc.stdin.write(screen.tobytes())
            writer.writerow(
                [
                    n,
                    row["time"],
                    *[" ".join(map(str, v)) for v in ids.values()],
                    *([len(ids["observed"])] if verified else []),
                ]
            )
        enc.stdin.close()
        if enc.wait() or cap.read()[0]:
            raise RuntimeError("Incomplete video")
    cap.release()
    count = int(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "csv=p=0",
                str(path),
            ],
            text=True,
        )
    )
    if count != len(baseline):
        raise ValueError("Encoded frame count mismatch")
    with (OUT / f"{name}.csv").open() as f:
        for raw, frame, entry in zip(baseline, frames, csv.DictReader(f), strict=True):
            seen = [i["id"] for i in frame["objects"]]
            if len(set(seen)) != len(seen) or raw["frame"] != int(entry["frame"]):
                raise ValueError("Duplicate ID or frame mismatch")
            if verified:
                source = sorted(
                    o["segment"]
                    for o in frame["objects"]
                    if o["kind"] in ("observed", "excluded")
                )
                if source != sorted(o[0] for o in raw["objects"]):
                    raise ValueError("Missing observation")
                continue
            if sorted(map(int, entry["detector_ids"].split())) != sorted(
                o[0] for o in raw["objects"]
            ):
                raise ValueError("Original detector IDs changed")
    print(path, count, "verified frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verified", action="store_true")
    mode.add_argument(
        "--fresh",
        action="store_true",
        help="Run FastSAM-S and motion review against the published detector baseline",
    )
    args = parser.parse_args()
    if args.fresh:
        from evals import bottle_masks, bottle_replay

        bottle_masks.run()
        bottle_replay.run()
    render(args.verified)
