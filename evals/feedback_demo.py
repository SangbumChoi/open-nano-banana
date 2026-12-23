"""English full-frame review of the paired SAM outputs and policy decisions."""

import subprocess
import cv2
import numpy as np
from evals.feedback import DEST, rows
from evals.full_video import ROOT, OUT
from evals.scene_memory import decode
from evals.sam_memory import SCENES

WHITE = (247, 245, 237)
GRAY = (190, 177, 158)
GOLD = (69, 193, 255)
GREEN = (167, 234, 84)
BLUE = (255, 188, 99)


def text(im, label, xy, size=0.56, color=WHITE):
    cv2.putText(
        im, label, xy, cv2.FONT_HERSHEY_SIMPLEX, size, (18, 15, 12), 3, cv2.LINE_AA
    )
    cv2.putText(im, label, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def panel(image, objects):
    image = image.copy()
    for o in objects:
        x, y, w, h = o["box"]
        tile = image[y : y + h, x : x + w]
        mask = decode(o) > 0
        color = GOLD if o.get("origin") == "retry" else BLUE
        tile[mask] = tile[mask] * 0.43 + np.array(color) * 0.57
        cv2.rectangle(image, (x, y), (x + w - 1, y + h - 1), color, 1)
        label = (
            o["label"]
            .replace("electrical ", "")
            .replace("glass ", "")
            .replace("human ", "")
        )
        text(
            image,
            f"{label} {o['memory']}",
            (min(x, image.shape[1] - 130), max(15, y - 4)),
            0.44,
            color,
        )
    return image


def render(key, folder):
    left, right = [rows(d / f"{key}.scene.jsonl") for d in (OUT, DEST)]
    events = {x["frame"]: x for x in rows(DEST / f"{key}.decisions.jsonl")}
    cap = cv2.VideoCapture(str(ROOT / "field" / f"{key}.webm"))
    fps = cap.get(5)
    h, w = SCENES[key][1]
    factory = key == "m1"
    width, height = (1200, 980) if factory else (1440, 650)
    title = "Bottling line" if factory else "Soldering bench"
    stem = folder / key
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
            "-crf",
            "25",
            "-threads",
            "3",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(stem.with_suffix(".mp4")),
        ],
        stdin=subprocess.PIPE,
    )
    attempts = accepted = 0
    best = -1
    for n, (a, b) in enumerate(zip(left, right, strict=True)):
        ok, image = cap.read()
        if not ok or a["frame"] != n or b["frame"] != n:
            raise ValueError("Unaligned video")
        event = events.get(n)
        if event:
            action = event["action"]
            changes = [d for d in event["decisions"] if d["changes"]]
            attempts += action != "pass"
            accepted += bool(changes)
            trigger = ", ".join(d["label"] for d in changes or event["decisions"])
            label = {
                "mirror": "Mirror input",
                "contrast": "Contrast + targeted prompts",
                "pass": "No retry needed",
            }[action]
            result = (
                "ACCEPT RETRY"
                if changes
                else "KEEP ORIGINAL"
                if action != "pass"
                else "PASS"
            )
            reason = " / ".join([result, trigger]) if trigger else result
            anchor = n
        canvas = np.full((height, width, 3), (29, 22, 16), np.uint8)
        text(canvas, "QUALITY FEEDBACK   /   " + title, (22, 39), 0.84)
        text(
            canvas,
            f"{n / fps:05.2f} s     Frame {n:04d}     "
            + ("SAM anchor" if event else "Flow interval"),
            (width - 466, 37),
            0.58,
            GRAY,
        )
        small = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        scale = min((width // 2 - 32) / w, (height - 230) / h)
        ww, hh = round(w * scale), round(h * scale)
        for i, (row, heading) in enumerate(((a, "First pass"), (b, "Selected result"))):
            x = width // 4 + i * width // 2 - ww // 2
            text(
                canvas,
                f"{heading}   /   Masks  {len(row['items'])}",
                (x, 86),
                0.64,
                BLUE if not i else GREEN,
            )
            canvas[102 : 102 + hh, x : x + ww] = cv2.resize(
                panel(small, row["items"]), (ww, hh)
            )
        y = height - 91
        text(canvas, f"Anchor {anchor}    /    {label}", (22, y), 0.61)
        text(canvas, reason, (22, y + 34), 0.59, GOLD if changes else GRAY)
        text(
            canvas,
            f"Retries  {attempts}    /    Accepted anchors  {accepted}",
            (width - 430, y),
            0.58,
            GREEN,
        )
        text(
            canvas,
            "Gold = accepted retry or its propagated mask",
            (width - 430, y + 34),
            0.51,
            GOLD,
        )
        cv2.line(
            canvas,
            (20, height - 17),
            (20 + int((width - 40) * (n + 1) / len(left)), height - 17),
            GREEN,
            4,
        )
        score = (
            100 * bool(changes)
            + 10 * bool(event)
            + min(len(a["items"]), 4)
            + min(len(b["items"]), 5)
        )
        if score > best:
            best = score
            cv2.imwrite(str(stem.with_suffix(".jpg")), canvas)
        proc.stdin.write(canvas.tobytes())
    proc.stdin.close()
    if proc.wait() or cap.read()[0]:
        raise ValueError("Incomplete demo")
    cap.release()
    print(key, len(left), attempts, accepted)


def robotics(folder):
    import os
    import json
    from pathlib import Path
    from evals import tracking

    tracking.OUT = Path(os.environ.get("BANANA_REFERENCE_DIR", ROOT / "references"))
    ci = Path(os.environ.get("BANANA_CI_DIR", ROOT.parent))
    stem = folder / "robotics"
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
            "1280x720",
            "-r",
            "2",
            "-i",
            "-",
            "-vcodec",
            "libx264",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(stem.with_suffix(".mp4")),
        ],
        stdin=subprocess.PIPE,
    )
    for key, title, target in [
        ("pick", "UCSD pick and place", "gripper"),
        ("top", "Matcha / overhead", "right"),
        ("matcha", "Matcha / wrist", "left"),
    ]:
        _, images = tracking.frames(next(c for c in tracking.CASES if c["id"] == key))
        before, after = [rows(d / f"{key}.scene.jsonl") for d in (OUT, DEST)]
        ref = json.loads((ci / "outputs/tracking" / f"{key}.studio.json").read_text())
        for n, (im, a, b, r) in enumerate(
            zip(images, before, after, ref["frames"], strict=True)
        ):
            canvas = np.full((720, 1280, 3), (29, 22, 16), np.uint8)
            text(canvas, "ROBOTICS   /   " + title, (24, 42), 0.88)
            text(
                canvas,
                f"Source frame {r['index']}    /    {n + 1} of {len(before)}",
                (900, 40),
                0.62,
                GRAY,
            )
            h, w = b["shape"]
            small = cv2.resize(im[:, :, ::-1], (w, h))
            for i, scene in enumerate((a, b)):
                masks = [o for o in scene["items"] if "gripper" in o["label"]]
                view = panel(small, masks)
                for point in r["items"]:
                    if point["id"].split("-")[0] == target:
                        x, y = point["point"]
                        center = (
                            round(x * w / ref["width"]),
                            round(y * h / ref["height"]),
                        )
                        cv2.circle(view, center, 10, (0, 0, 0), 5)
                        cv2.circle(view, center, 10, GREEN, 3)
                scale = min(596 / w, 500 / h)
                ww, hh = round(w * scale), round(h * scale)
                x = 320 + 640 * i - ww // 2
                y = 367 - hh // 2
                canvas[y : y + hh, x : x + ww] = cv2.resize(view, (ww, hh))
                text(
                    canvas,
                    ("First pass" if not i else "Selected result")
                    + f"   /   Gripper masks  {len(masks)}",
                    (x, 94),
                    0.7,
                    BLUE if not i else GOLD,
                )
            text(
                canvas,
                "Gold   /   SAM 3 retry with targeted prompts and contrast",
                (32, 660),
                0.61,
                GOLD,
            )
            text(
                canvas,
                "Green circle   /   Independent Molmo3 point, excluded from selection",
                (32, 695),
                0.59,
                GREEN,
            )
            if key == "top" and n == 0:
                cv2.imwrite(str(stem.with_suffix(".jpg")), canvas)
            for _ in range(2 if key == "top" else 1):
                proc.stdin.write(canvas.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise ValueError("Robotics export failed")


if __name__ == "__main__":
    import sys

    folder = DEST / "demo"
    folder.mkdir(parents=True, exist_ok=True)
    for key in SCENES:
        render(key, folder)
    if "--all-ci" in sys.argv:
        robotics(folder)
