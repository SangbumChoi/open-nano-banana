"""Render frame-aligned English comparisons from the fresh run."""

import gzip
import json
import subprocess
import cv2
import numpy as np
from evals.full_video import OUT, ROOT
from evals.scene_memory import decode

DEST = OUT / "memory-demo"
WHITE = (244, 240, 230)
GREEN = (143, 230, 90)
GOLD = (40, 196, 255)
BLUE = (255, 177, 65)
PINK = (181, 105, 255)


def text(frame, title, x, y, color=WHITE, size=0.54):
    cv2.putText(
        frame,
        title,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        size,
        (18, 14, 10),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame, title, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA
    )


def box(im, o, label, color):
    x, y, w, h = map(round, o["box"])
    cv2.rectangle(im, (x, y), (x + w - 1, y + h - 1), color, 2)
    text(im, label, x, max(14, y - 3), color, 0.44)


def overlay(im, items, native=False):
    for o in items:
        x, y, w, h = o["box"]
        color = {
            "finger": PINK,
            "human hand": PINK,
            "wire": GOLD,
            "electrical cable": GOLD,
            "resistor": GREEN,
            "glass bottle": GREEN,
        }.get(o["label"], BLUE)
        tile = im[y : y + h, x : x + w]
        mask = decode(o) > 0
        tile[mask] = tile[mask] * 0.52 + np.array(color) * 0.48
        label = {
            "human hand": "Hand ",
            "electrical cable": "Cable ",
            "glass bottle": "Bottle ",
            "metal pipe": "Pipe ",
        }.get(o["label"], "") + str(o["native"][1] if native else o["memory"])
        box(im, o, label, color)


def render(key):
    factory = key == "m1"
    width, height = (1440, 940) if factory else (1632, 600)
    shape = (448, 800) if factory else (800, 450)
    cap = cv2.VideoCapture(str(ROOT / "field" / f"{key}.webm"))
    fps = cap.get(5)
    path = DEST / ("factory.mp4" if factory else "solder.mp4")
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-vcodec",
            "libx264",
            "-threads",
            "3",
            "-crf",
            "24",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
    if factory:
        tracks = iter(gzip.open(OUT / "memory.jsonl.gz", "rt"))
    best = -1
    for n, line in enumerate((OUT / f"{key}.scene.jsonl").open()):
        row = json.loads(line)
        ok, src = cap.read()
        if not ok or n != row["frame"]:
            raise ValueError(n)
        frame = np.full((height, width, 3), (28, 22, 17), np.uint8)
        im = cv2.resize(src, shape, interpolation=cv2.INTER_AREA)
        a, b, c = im.copy(), im.copy(), im.copy()
        items = row["items"]
        mode = (
            "SAM 3"
            if items and items[0]["kind"] == "sam"
            else "Flow"
            if items
            else "No mask"
        )
        text(
            frame,
            "FACTORY   /   Temporal recovery"
            if factory
            else "SOLDERING   /   Tracking small parts",
            16,
            32,
            WHITE,
            0.77,
        )
        text(
            frame,
            f"{n / fps:05.2f} s    /    frame {n:04d}    /    {mode}",
            width - 385,
            32,
        )
        if factory:
            objects = json.loads(next(tracks))["objects"]
            seen = added = 0
            for o in objects:
                if o["kind"] == "excluded":
                    continue
                new = o["kind"] in ("sam_anchor", "sam_flow", "gallery", "mask")
                color = GOLD if new else GREEN if o["kind"] == "observed" else BLUE
                seen += o["kind"] == "observed"
                added += new
                if not new:
                    box(a, o, str(o["id"]), color)
                box(b, o, str(o["id"]), color)
            overlay(c, items)
            panels = [
                ("01   Geometry baseline", a),
                (f"02   Memory   /   {seen} observed   +   {added} added", b),
                ("03   Scene masks   /   independent IDs", c),
            ]
            legend = [
                ("Only observations count", GREEN),
                ("Baseline estimate", BLUE),
                ("Additional estimate", GOLD),
                ("Scene IDs are separate", WHITE),
            ]
            rank = (
                (added > 0) * 100
                + seen * 3
                + min(len(items), 10)
                + (mode == "SAM 3") * 4
            )
        else:
            overlay(a, items, True)
            overlay(b, items)
            panels = [
                ("01   Session IDs   /   reset every 12 anchors", a),
                ("02   Temporal IDs   /   across sessions", b),
            ]
            legend = [
                ("Finger", PINK),
                ("Wire", GOLD),
                ("Resistor", GREEN),
                ("Iron undetected", WHITE),
            ]
            rank = len(set(o["label"] for o in items)) * 10 + (mode == "SAM 3")
        for i, (title, panel) in enumerate(panels):
            x = 16 + i * (480 if factory else 806)
            text(frame, title, x, 70, WHITE, 0.5)
            frame[84 : 84 + shape[1], x : x + shape[0]] = panel
        for i, (title, color) in enumerate(legend):
            text(frame, title, 16 + i * width // 4, height - 20, color, 0.58)
        if rank > best:
            best = rank
            cv2.imwrite(str(path.with_suffix(".jpg")), frame)
        if factory and n in (468, 480, 492):
            cv2.imwrite(str(OUT / f"check{n}.jpg"), frame)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    if proc.wait() or cap.read()[0]:
        raise ValueError("Incomplete export")
    cap.release()
    print(path, n + 1, fps)


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    for key in ["m1", "solder"]:
        render(key)
