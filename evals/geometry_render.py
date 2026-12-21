"""Frame-locked English geometry comparison used by Studio and the README."""

import gzip
import argparse
import json
import subprocess

import cv2
import numpy as np

from evals.full_video import OUT, ROOT
from evals.full_render import WHITE, DIM, ACCENT, text
from evals.geometry_reid import unit_depth

WIDTH, HEIGHT = 1360, 768
X = [16, 352, 688, 1024]
Y = 100
W, H = 320, 568
CYAN = (255, 206, 83)
INK = (21, 23, 20)


def visualize(frame, size):
    depth = cv2.applyColorMap(
        np.rint(unit_depth(frame) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO
    )
    normal = (
        np.rint(127.5 * (1 + frame[:, :, 1:].astype(np.float32)))
        .clip(0, 255)
        .astype(np.uint8)
    )
    return cv2.resize(depth, size), cv2.resize(normal[:, :, ::-1], size)


def panel(photo, items):
    tile = photo.copy()
    for item in items:
        if item["kind"] == "excluded":
            continue
        color = ACCENT if item["kind"] == "observed" else CYAN
        x, y, w, h = np.rint(
            np.array(item["box"]) * np.tile([W / 448, H / 800], 2)
        ).astype(int)
        cv2.rectangle(tile, (x, y), (x + w - 1, y + h - 1), color, 2)
        x, y = min(x, W - 36), max(18, y)
        cv2.rectangle(tile, (x, y - 18), (x + 35, y), color, -1)
        text(tile, f"#{item['id']}", x + 2, y - 5, 0.44, INK)
    return tile


def render(large=False):
    prefix = "large" if large else "small"
    folder = OUT / "studio"
    folder.mkdir(exist_ok=True)
    video = folder / "geometry.mp4"
    maps = np.load(
        OUT / ("m1.large.geometry.npy" if large else "m1.geometry.npy"), mmap_mode="r"
    )
    source = cv2.VideoCapture(str(ROOT / "field/m1.webm"))
    # Ogg's average rate includes a partial packet. Read the actual
    # constant PTS spacing to keep the last frame aligned with the CSV.
    with (OUT / "m1.tracks").open() as tracks:
        times = np.array([json.loads(line)["time"] for line in tracks])
    fps = (len(times) - 1) / (times[-1] - times[0])
    if not fps > 0 or not np.allclose(
        times, np.arange(len(times)) / fps, atol=1e-5, rtol=0
    ):
        raise ValueError("Invalid input")
    metadata = dict(fps=fps, panes=[dict(x=x, y=Y, w=W, h=H) for x in X], frames=[])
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
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "3",
        "-crf",
        "22",
        "-g",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(video),
    ]
    with (
        gzip.open(OUT / (prefix + ".jsonl.gz"), "rt") as rows,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc,
    ):
        for n, (line, frame) in enumerate(zip(rows, maps, strict=True)):
            row = json.loads(line)
            ok, image = source.read()
            if not ok or row["frame"] != n:
                raise ValueError("Video alignment")
            photo = cv2.resize(image, (W, H), interpolation=cv2.INTER_AREA)
            output = np.full((HEIGHT, WIDTH, 3), INK, np.uint8)
            items = [o for o in row["objects"] if o["kind"] != "excluded"]
            observed = sum(o["kind"] == "observed" for o in items)
            old = sum(o["kind"] != "observed" for o in row["appearance"])
            metadata["frames"].append(
                dict(
                    time=row["time"],
                    observed=observed,
                    prior=old,
                    items=[
                        dict(
                            id=o["id"],
                            box=o["box"],
                            kind=o["kind"],
                            geometry=o["geometry"],
                        )
                        for o in items
                    ],
                )
            )
            text(
                output,
                "OPEN NANO BANANA    /    BOTTLING LINE",
                16,
                34,
                0.65,
                ACCENT,
                2,
            )
            text(
                output,
                f"{row['time']:05.2f} s    /    FRAME {n + 1:04} OF {len(maps)}",
                981,
                34,
                0.58,
                WHITE,
            )
            titles = [
                "Appearance + motion",
                "Geometry-aware Re-ID",
                "Relative depth",
                "Surface normals",
            ]
            layers = [
                panel(photo, row["appearance"]),
                panel(photo, items),
                *visualize(frame, (W, H)),
            ]
            for x, title, tile in zip(X, titles, layers, strict=True):
                text(output, title, x, 81, 0.68, WHITE, 2)
                output[Y : Y + H, x : x + W] = tile
            for x, caption in zip(
                X,
                [
                    f"{old} estimated",
                    f"{len(items) - observed} estimated",
                    "DA3 Large 1.1   /   bright = far"
                    if large
                    else "DA3 Small   /   bright = far",
                    "DINOv2 + VisBench   /   XYZ",
                ],
                strict=True,
            ):
                text(output, caption, x, 701, 0.56, CYAN if x < X[2] else DIM)
            text(
                output,
                f"{observed} observed    /    Blue estimates excluded from counts",
                16,
                746,
                0.58,
                ACCENT,
            )
            text(output, "Olivier Lemoine   /   CC BY-SA 4.0", 1002, 746, 0.55, DIM)
            output[-4:, : round(WIDTH * (n + 1) / len(maps))] = ACCENT
            enc.stdin.write(output.tobytes())
        enc.stdin.close()
        if enc.wait() or source.read()[0]:
            raise ValueError("Incomplete comparison")
    source.release()
    count = int(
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
                str(video),
            ]
        )
    )
    if count != len(maps):
        raise ValueError("Video length mismatch")
    (folder / "timeline.json").write_text(
        json.dumps(metadata, separators=(",", ":")) + "\n"
    )
    print(video, count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--large", action="store_true")
    render(parser.parse_args().large)
