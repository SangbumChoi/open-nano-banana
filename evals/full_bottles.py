"""Additional full-frame open-vocabulary pass on the bottling source."""

import json
import time

import cv2
import torch
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

from evals.full_video import ROOT, OUT

MODEL = "IDEA-Research/grounding-dino-tiny"
REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    model = (
        AutoModelForZeroShotObjectDetection.from_pretrained(MODEL, revision=REVISION)
        .eval()
        .to(device)
    )
    cap = cv2.VideoCapture(str(ROOT / "field/m1.webm"))
    started = time.time()
    temp = OUT / "bottles.partial"
    with (OUT / "m1.jsonl").open() as base, temp.open("w") as out:
        for n, line in enumerate(base):
            index, pts, _ = json.loads(line)
            ok, image = cap.read()
            if not ok or index != n:
                raise ValueError("Frame mismatch")
            args = processor(
                images=image[:, :, ::-1].copy(),
                text="glass bottle.",
                size=dict(shortest_edge=432, longest_edge=768),
                return_tensors="pt",
            ).to(device)
            result = processor.post_process_grounded_object_detection(
                model(**args),
                args.input_ids,
                threshold=0.18,
                text_threshold=0.15,
                target_sizes=[image.shape[:2]],
            )[0]
            rows = []
            for (x, y, r, b), score in zip(
                result["boxes"].cpu().round().int().tolist(),
                result["scores"].cpu().tolist(),
                strict=True,
            ):
                x, y = max(0, x), max(0, y)
                rows.append(
                    [
                        x,
                        y,
                        min(image.shape[1], r) - x,
                        min(image.shape[0], b) - y,
                        round(score, 4),
                    ]
                )
            print(json.dumps([n, pts, rows]), file=out)
            if n % 50 == 0:
                out.flush()
                print(n, len(rows), time.time() - started, flush=True)
        if cap.read()[0]:
            raise ValueError("Missing frames")
    cap.release()
    temp.replace(OUT / "bottles.jsonl")


if __name__ == "__main__":
    run()
