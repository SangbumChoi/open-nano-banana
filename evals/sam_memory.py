"""Stream RGB frames through SAM 3 Video with text prompts and persistent object memory."""

import base64
import json
from pathlib import Path
import time
import cv2
import numpy as np
from evals.full_video import OUT, ROOT, checked_download
from evals.track_masks import SAM, SAM_REV

PROMPTS = ["glass bottle", "human hand", "electrical cable", "metal pipe"]


class Video:
    def __init__(self):
        import torch
        from transformers import Sam3VideoModel, Sam3VideoProcessor

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
        self.dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        torch.set_num_threads(2)
        self.processor = Sam3VideoProcessor.from_pretrained(SAM, revision=SAM_REV)
        self.model = (
            Sam3VideoModel.from_pretrained(SAM, revision=SAM_REV, dtype=self.dtype)
            .eval()
            .to(self.device)
        )
        print(SAM, SAM_REV, self.device, flush=True)

    def start(self, prompts):
        self.state = self.processor.init_video_session(
            inference_device=self.device,
            video_storage_device="cpu",
            inference_state_device=self.device,
            dtype=self.dtype,
        )
        self.processor.add_text_prompt(self.state, text=prompts)

    def step(self, n, bgr, shape):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        inp = self.processor(images=rgb, return_tensors="pt")
        out = self.model(
            inference_session=self.state, frame=inp.pixel_values[0], frame_idx=n
        )
        result = self.processor.postprocess_outputs(
            self.state, out, original_sizes=[shape]
        )
        labels = {i: k for k, v in result["prompt_to_obj_ids"].items() for i in v}
        items = []
        for i, mask, score in zip(
            result["object_ids"].tolist(),
            result["masks"].cpu().numpy(),
            result["scores"].tolist(),
            strict=True,
        ):
            tile = mask.astype(np.uint8) * 255
            x, y, w, h = cv2.boundingRect(tile)
            if min(w, h) < 2:
                continue
            valid, png = cv2.imencode(".png", tile[y : y + h, x : x + w])
            if not valid:
                raise ValueError("Encoding failed")
            items.append(
                dict(
                    id=i,
                    label=labels[i],
                    box=[x, y, w, h],
                    score=round(score, 5),
                    area=int(mask.sum()),
                    mask=base64.b64encode(png).decode(),
                )
            )
        # Streaming uses an explicit global index. Retain the tracker state,
        # not the multi-megabyte input tensor for every previous frame.
        self.state.processed_frames[n] = None
        return items


WIRE = dict(
    source="https://commons.wikimedia.org/wiki/File:Soldering_method_on_wires.webm",
    url="https://upload.wikimedia.org/wikipedia/commons/b/b7/Soldering_method_on_wires.webm",
    sha256="ac11b08ce264417dadd5d1b2a9a45d88e9ff2230ad43d5ea529b582647e5c14d",
    frames=809,
)
SCENES = {
    "m1": (PROMPTS, [800, 448]),
    "solder": (["finger", "wire", "soldering iron", "resistor"], [450, 800]),
}


def stream(model, key, stride):
    prompts, shape = SCENES[key]
    spec = (
        WIRE
        if key == "solder"
        else json.loads(Path(__file__).with_name("full_sources.json").read_text())[key]
    )
    source = ROOT / "field" / f"{key}.webm"
    checked_download(spec["url"], source, spec["sha256"])
    cap = cv2.VideoCapture(str(source))
    start = time.monotonic()
    tmp = OUT / f"{key}.sam.partial"
    step = 0
    with tmp.open("w") as f:
        for n in range(spec["frames"]):
            ok, im = cap.read()
            if not ok:
                raise ValueError(n)
            if n % stride and n != spec["frames"] - 1:
                continue
            if step % 12 == 0:
                model.start(prompts)
            items = model.step(step % 12, im, shape)
            print(
                json.dumps(dict(frame=n, session=step // 12, items=items)),
                file=f,
                flush=True,
            )
            print(
                key,
                n,
                [(o["label"], o["id"]) for o in items],
                round(time.monotonic() - start, 1),
                flush=True,
            )
            step += 1
        if cap.read()[0]:
            raise ValueError("Extra frame")
    cap.release()
    tmp.replace(OUT / f"{key}.sam.jsonl")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("clips", nargs="+", choices=SCENES)
    parser.add_argument("--stride", type=int, default=12)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("stride must be positive")
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    model = Video()
    for key in args.clips:
        stream(model, key, args.stride)
