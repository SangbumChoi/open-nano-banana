"""Render every input frame with its own observations and export machine-readable tracks."""

import argparse
from collections import defaultdict, deque
import csv
import gzip
import json
import subprocess

import cv2
import numpy as np

from evals.full_video import OUT, ROOT, CONFIG

LABELS = {
    "p0": (
        "Aerial traffic",
        "Road vehicles",
        "Sea Cow  /  CC BY-SA 4.0",
        "VisDrone YOLO26s",
    ),
    "m1": (
        "Bottling line",
        "Bottles",
        "Olivier Lemoine  /  CC BY-SA 4.0",
        "Grounding DINO + YOLO11n",
    ),
    "d0": (
        "Formation flight",
        "Drones",
        "Marco Tempest  /  CC BY 3.0",
        "YOLO11n + light markers",
    ),
}
PALETTE = [
    (126, 245, 194),
    (255, 222, 85),
    (115, 173, 255),
    (255, 160, 235),
    (165, 247, 255),
]
WHITE = (248, 246, 243)
DIM = (180, 185, 180)
ACCENT = PALETTE[0]


def text(canvas, s, x, y, scale=0.6, color=WHITE, stroke=1):
    cv2.putText(
        canvas,
        str(s),
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        stroke,
        cv2.LINE_AA,
    )


def render(key, dest):
    dest.mkdir(exist_ok=True, parents=True)
    title, label, author, model = LABELS[key]
    stats = json.loads((OUT / (key + ".stats.json")).read_text())
    source = ROOT / "field" / (key + ".webm")
    video = cv2.VideoCapture(str(source))
    fps = video.get(cv2.CAP_PROP_FPS)
    sw, sh = (int(video.get(i)) for i in (3, 4))
    scale = min(1280 / sw, 720 / sh)
    width = round(sw * scale)
    left = (1280 - width) // 2
    trails = defaultdict(lambda: deque(maxlen=18))
    last = {}
    path = dest / (key + ".mp4")
    args = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1280x864",
        "-r",
        str(fps),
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
        "24",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    cv2.setNumThreads(2)
    screen = np.empty((864, 1280, 3), np.uint8)
    with (
        (OUT / (key + ".tracks")).open() as tracks,
        (dest / (key + ".csv")).open("w", newline="") as counts,
        (dest / (key + ".jsonl.gz")).open("wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as boxes,
        subprocess.Popen(args, stdin=subprocess.PIPE) as encoder,
    ):
        writer = csv.writer(counts, lineterminator="\n")
        writer.writerow(
            ["frame", "source_seconds", "visible_track_ids", "new_track_segments"]
        )
        for n, line in enumerate(tracks):
            row = json.loads(line)
            items = row["objects"]
            ok, frame = video.read()
            if not ok or row["frame"] != n:
                raise ValueError("Timeline mismatch")
            boxes.write(line.encode())
            writer.writerow(
                [n, row["time"], len(items), sum(r[0] not in last for r in items)]
            )
            screen[:] = (18, 20, 18)
            screen[72:792, left : left + width] = cv2.resize(frame, (width, 720))
            text(screen, "OPEN NANO BANANA", 26, 43, 0.58, ACCENT, 2)
            text(screen, title, 264, 45, 0.83, WHITE, 2)
            text(screen, model, 600, 44, 0.57, DIM)
            counter = f"{label} in view   {len(items)}"
            extent = cv2.getTextSize(counter, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)[0][0]
            text(screen, counter, 1252 - extent, 46, 0.72, ACCENT, 2)
            if key == "m1":
                text(screen, "BOTTLE TRACKS", 40, 236, 0.65, ACCENT, 2)
                text(screen, "ID", 40, 288, 0.54, DIM)
                text(screen, "CONFIDENCE", 168, 288, 0.54, DIM)
                for j, (i, *_, conf) in enumerate(items[:12]):
                    text(screen, f"#{i}", 40, 322 + 29 * j, 0.58, PALETTE[i % 5])
                    text(screen, f"{conf:.2f}", 168, 322 + 29 * j, 0.58)
                text(screen, "Reading the count", 905, 302, 0.72, WHITE, 2)
                for j, t in enumerate(
                    [
                        "Each box represents one",
                        "confirmed track observed",
                        "in this frame.",
                        "",
                        "Gaps stay empty. Returning",
                        "objects may get a new ID.",
                    ]
                ):
                    text(screen, t, 905, 358 + 30 * j, 0.61, DIM)
            region = screen[72:792, left : left + width]
            for i, x, y, w, h, confidence in items:
                color = PALETTE[i % 5]
                if last.get(i) != n - 1:
                    trails[i].clear()
                last[i] = n
                a, b, c, d = [round(v * scale) for v in (x, y, x + w, y + h)]
                trails[i].append(((a + c) // 2, (b + d) // 2))
                if len(trails[i]) > 1:
                    cv2.polylines(
                        region,
                        [np.array(trails[i], np.int32)],
                        False,
                        color,
                        1,
                        cv2.LINE_AA,
                    )
                cv2.rectangle(
                    region, (a, b), (c, d), (24, 26, 22), 3 if key == "p0" else 4
                )
                cv2.rectangle(region, (a, b), (c, d), color, 1 if key == "p0" else 2)
                # Keep dense traffic readable. Every ID is also present in the JSONL.
                if key != "p0" or (max(w, h) >= 25 and y > 480):
                    size = 0.34 if key == "p0" else 0.47
                    tag = str(i)
                    tw, th = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, size, 1)[0]
                    tx = min(a, width - tw - 5)
                    ty = max(th + 5, b)
                    cv2.rectangle(
                        region, (tx, ty - th - 5), (tx + tw + 4, ty), color, -1
                    )
                    text(region, tag, tx + 2, ty - 2, size, (20, 24, 18))
            text(
                screen,
                f"{row['time']:06.2f} s    /    Frame {n + 1} of {stats['frames']}",
                24,
                833,
                0.61,
            )
            text(screen, "Track IDs are local to a shot", 456, 833, 0.55, DIM)
            text(screen, author, 879, 833, 0.53, DIM)
            screen[-5:, : round(1280 * (n + 1) / stats["frames"])] = ACCENT
            encoder.stdin.write(screen.tobytes())
        encoder.stdin.close()
        if encoder.wait() or video.read()[0] or n + 1 != stats["frames"]:
            raise RuntimeError("Incomplete export")
    video.release()
    result = subprocess.check_output(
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
    if int(result) != stats["frames"]:
        raise ValueError("Encoded frame count mismatch")
    print(path, result.strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=CONFIG)
    render(parser.parse_args().case, OUT / "demo")
