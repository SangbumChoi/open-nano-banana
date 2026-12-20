"""Embed fresh detections and motion candidates. No review labels enter this pass."""

from collections import defaultdict
import json
import os
from pathlib import Path

import cv2
import numpy as np

from evals.full_video import OUT, ROOT, digest
from evals.bottle_masks import SIZE
from evals.bottle_replay import SCALE, bridge, template_bridge, iou

MODEL = "google/siglip2-base-patch16-224"
REV = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
POS = [
    "a photo of a dark glass wine bottle.",
    "a close up of the neck of a beer bottle.",
    "a capped champagne bottle with a foil top.",
    "a dark glass bottle on a conveyor belt.",
]
NEG = [
    "a stainless steel machine part.",
    "a photo of an industrial piston and metal spring.",
    "an industrial tank or a metal cylinder.",
    "a close up of a metal pipe or filling nozzle.",
    "industrial machinery in a factory.",
    "an empty production line without bottles.",
]


class Encoder:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(4)
        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
        path = os.getenv("BANANA_SIGLIP_DIR", MODEL)
        tokenizer = AutoTokenizer.from_pretrained(path, revision=REV)
        self.model = (
            AutoModel.from_pretrained(path, revision=REV).eval().to(self.device)
        )
        tokens = tokenizer(
            POS + NEG,
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt",
        )
        with torch.inference_mode():
            text = self.model.text_model(
                input_ids=tokens.input_ids.to(self.device)
            ).pooler_output
            self.text = torch.nn.functional.normalize(text.float()).cpu().numpy()

    def encode(self, crops):
        import torch

        with torch.inference_mode():
            pixels = (
                torch.from_numpy(np.stack(crops))
                .to(self.device)
                .permute(0, 3, 1, 2)
                .float()
                / 127.5
                - 1
            )
            out = self.model.vision_model(pixel_values=pixels).pooler_output
            vectors = torch.nn.functional.normalize(out.float()).cpu().numpy()
        logits = vectors @ self.text.T
        margins = logits[:, : len(POS)].max(axis=1) - logits[:, len(POS) :].max(axis=1)
        return vectors, margins


def propose(rows, gray):
    """Use motion or local templates before the more expensive appearance check."""
    tracks = defaultdict(list)
    by_frame = [[] for _ in rows]
    for n, row in enumerate(rows):
        for i, x, y, w, h, s in row["objects"]:
            box = np.array([x, y, w, h]) * SCALE
            tracks[i].append((n, box))
            by_frame[n].append(
                dict(
                    id=i,
                    box=box.round().astype(int).tolist(),
                    kind="observed",
                    confidence=s,
                )
            )
    for i, seq in tracks.items():
        for (a, left), (b, right) in zip(seq, seq[1:]):
            if b - a > 14 or iou(left, right) < 0.2:
                continue
            for n in range(a + 1, b):
                box = bridge(gray, a, b, n, left, right)
                kind = "flow"
                if box is None:
                    box = template_bridge(gray, a, b, n, left, right)
                    kind = "template"
                if box is None:
                    # This is only a crop proposal. Both appearance and image
                    # evidence are required before it can become an estimate.
                    box = np.rint(left + (right - left) * ((n - a) / (b - a))).astype(
                        int
                    )
                    kind = "search"
                by_frame[n].append(
                    dict(id=i, box=box.tolist(), kind=kind, anchors=[a, b])
                )
    return by_frame


def frames(path, count):
    cap = cv2.VideoCapture(str(path))
    try:
        for n in range(count):
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"Cannot decode frame {n}")
            yield image
        if cap.read()[0]:
            raise ValueError("Unexpected extra frame")
    finally:
        cap.release()


def crop(image, box):
    x, y, w, h = np.asarray(box) / SCALE
    pad = min(w, h) * 0.08
    tile = image[
        max(0, round(y - pad)) : round(y + h + pad),
        max(0, round(x - pad)) : round(x + w + pad),
    ]
    return cv2.cvtColor(cv2.resize(tile, (224, 224)), cv2.COLOR_BGR2RGB)


def run():
    cv2.setNumThreads(2)
    path = ROOT / "field/m1.webm"
    spec = json.loads(Path(__file__).with_name("full_sources.json").read_text())["m1"]
    rows = list(map(json.loads, (OUT / "m1.tracks").read_text().splitlines()))
    if digest(path) != spec["sha256"] or len(rows) != spec["frames"]:
        raise ValueError("Unexpected input")
    gray = [
        cv2.cvtColor(
            cv2.resize(im, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
        )
        for im in frames(path, len(rows))
    ]
    by_frame = propose(rows, gray)
    # Counterfactual one-frame dropouts. Generate proposals again with
    # observations removed before computing any motion or crop coordinates.
    hidden = propose(
        [r if n % 5 else {"objects": []} for n, r in enumerate(rows)], gray
    )
    del gray
    encoder = Encoder()
    samples = []
    vectors = []
    records = []

    def flush():
        if not samples:
            return
        batch, margins = encoder.encode(samples)
        vectors.extend(batch)
        for item, margin in zip(records, margins, strict=True):
            item["semantic"] = round(float(margin), 6)
        samples.clear()
        records.clear()

    for n, image in enumerate(frames(path, len(rows))):
        # Reuse only identical anchor records from the current inference pass.
        anchors = {x["id"]: x for x in by_frame[n] if x["kind"] == "observed"}
        hidden[n] = [
            anchors[x["id"]] if x["kind"] == "observed" else x for x in hidden[n]
        ]
        for item in by_frame[n] + [x for x in hidden[n] if x["kind"] != "observed"]:
            item["feature"] = len(vectors) + len(samples)
            records.append(item)
            samples.append(crop(image, item["box"]))
            if len(samples) == 24:
                flush()
        if n % 100 == 0:
            print(n, len(vectors), flush=True)
    flush()
    (OUT / "bottle-dropout.json").write_text(json.dumps(hidden))
    np.save(OUT / "bottle-vectors.npy", np.array(vectors))
    (OUT / "bottle-candidates.json").write_text(json.dumps(by_frame))
    print("Embedded", len(vectors), MODEL, REV, flush=True)


if __name__ == "__main__":
    run()
