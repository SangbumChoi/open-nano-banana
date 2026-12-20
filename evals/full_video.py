"""Run an ONNX detector over every decoded frame. Track association is separate."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np

from evals.references import digest

ROOT = Path(__file__).resolve().parents[1] / "outputs"
OUT = Path(os.environ.get("BANANA_EVAL_OUT", ROOT / "full"))
HASHES = {
    "traffic32": "5c846463c76216fa2bd3a8e49463ff465750ad72293426cbb943d2d0445752be",
    "drone": "63ec239e004cdb416a8e0f3296af387dc82702b14f0d63f1548c70d96bed72e8",
    "coco": "7d8fd1717d9d5bbab6986cd134afb620649c7a394303d55b1e09fc00804cc5c1",
}
WEIGHTS = {
    "traffic32": "https://huggingface.co/EdgeFirst/visdrone-yolo26-det/resolve/ed4f6e79529666a452b3f89021a403a663e389d1/1280/onnx/visdrone-yolo26s-det-fp32-1280.onnx",
    "drone": "https://huggingface.co/greatkoko/drone-detection-yolo11n/resolve/201c0afc41b7a900809fa462ca5b8483ac945d12/best.onnx",
    "coco": "https://huggingface.co/webnn/yolo11n/resolve/9c5acfdd74aaff2d0f47c51b878506361039a51f/onnx/yolo11n.onnx",
}
# Detector, class IDs, number of columns and rows. Adjacent tiles overlap by 96 pixels.
CONFIG = {
    "d0": ("drone", [0], 3, 2),
    "m1": ("coco", [39], 1, 2),
    "p0": ("traffic32", [3, 4, 5, 8], 2, 1),
}


def checked_download(url, path, expected):
    if not path.exists():
        temp = path.with_suffix(".download")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "2", url, "-o", str(temp)], check=True
        )
        if digest(temp) != expected:
            raise ValueError(f"Unexpected downloaded bytes for {path}")
        temp.replace(path)
    if digest(path) != expected:
        raise ValueError(f"Unexpected local bytes for {path}")


class Detector:
    def __init__(self, key):
        import onnxruntime as ort

        name, self.classes, self.nx, self.ny = CONFIG[key]
        self.path = OUT / (name + ".onnx")
        checked_download(WEIGHTS[name], self.path, HASHES[name])
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 4
        providers = ["CPUExecutionProvider"]
        if (
            key in ("p0", "d0")
            and "CoreMLExecutionProvider" in ort.get_available_providers()
        ):
            providers.insert(
                0,
                (
                    "CoreMLExecutionProvider",
                    dict(
                        ModelFormat="MLProgram",
                        MLComputeUnits="ALL",
                        RequireStaticInputShapes="1",
                        EnableOnSubgraphs="0",
                    ),
                ),
            )
        self.session = ort.InferenceSession(str(self.path), opt, providers=providers)
        self.input = self.session.get_inputs()[0].name
        self.size = self.session.get_inputs()[0].shape[-1]

    def __call__(self, frame):
        h, w = frame.shape[:2]
        rows = []
        for j in range(self.ny):
            for i in range(self.nx):
                x = max(0, i * w // self.nx - 48)
                y = max(0, j * h // self.ny - 48)
                tile = frame[
                    y : (j + 1) * h // self.ny + 48, x : (i + 1) * w // self.nx + 48
                ]
                scale = self.size / max(tile.shape[:2])
                small = cv2.resize(tile, None, fx=scale, fy=scale)
                top, left = [(self.size - d) // 2 for d in small.shape[:2]]
                image = np.full((self.size, self.size, 3), 114, np.uint8)
                image[top : top + small.shape[0], left : left + small.shape[1]] = small
                blob = cv2.dnn.blobFromImage(image, 1 / 255, swapRB=True)
                pred = self.session.run(None, {self.input: blob})[0][0].T
                # EdgeFirst emits normalized coordinates. YOLO11 emits pixel coordinates.
                if self.size == 1280:
                    pred[:, :4] *= self.size
                scores = pred[:, np.array(self.classes) + 4].max(axis=1)
                for idx in np.flatnonzero(scores >= 0.09):
                    cx, cy, bw, bh = pred[idx, :4] / scale
                    cx += x - left / scale
                    cy += y - top / scale
                    if not (0 <= cx < w and 0 <= cy < h):
                        continue
                    x0, y0 = max(0, round(cx - bw / 2)), max(0, round(cy - bh / 2))
                    rows.append(
                        [
                            x0,
                            y0,
                            min(w, round(cx + bw / 2)) - x0,
                            min(h, round(cy + bh / 2)) - y0,
                            round(float(scores[idx]), 4),
                        ]
                    )
        if not rows:
            return []
        keep = cv2.dnn.NMSBoxes(
            [r[:4] for r in rows], [r[4] for r in rows], 0.089, 0.45
        )
        return [rows[i] for i in keep]


def infer(key):
    OUT.mkdir(exist_ok=True, parents=True)
    source = ROOT / "field" / (key + ".webm")
    spec = json.loads(Path(__file__).with_name("full_sources.json").read_text())[key]
    source.parent.mkdir(exist_ok=True)
    checked_download(spec["url"], source, spec["sha256"])
    times = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "csv=p=0",
            str(source),
        ],
        text=True,
    ).splitlines()
    if len(times) != spec["frames"]:
        raise ValueError("Unexpected number of video frames")
    detector = Detector(key)
    video = cv2.VideoCapture(str(source))
    started = time.time()
    tmp = OUT / (key + ".partial")
    with tmp.open("w") as log:
        for n, t in enumerate(times):
            ok, frame = video.read()
            if not ok:
                raise ValueError(f"Decode ended at {n} of {len(times)}")
            result = detector(frame)
            print(json.dumps([n, float(t), result], separators=(",", ":")), file=log)
            if n % 100 == 0:
                log.flush()
                print(
                    key,
                    n,
                    len(times),
                    len(result),
                    round(time.time() - started, 1),
                    flush=True,
                )
        if video.read()[0]:
            raise ValueError("Extra decoded frames")
    video.release()
    tmp.replace(OUT / (key + ".jsonl"))
    print(
        key,
        len(times),
        digest(source),
        digest(detector.path),
        time.time() - started,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=CONFIG)
    infer(parser.parse_args().case)
