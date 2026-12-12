"""Offline reranking probe. Run from repository root with python -m evals.jepa_probe."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import IJepaModel

REV = "f157467ea509bc356ff9f61fd3c0d840eec5e04e"
# Fixed, manually selected reference centers followed by detector candidate centers.
CENTERS = [(1185, 387), (123, 532), (1240, 562), (526, 559), (1404, 279), (204, 510)]
NAMES = ["marker", "foreground ball", "distant ball", "white spot"]
# Candidate indices in descending detector confidence at each input size.
ORDERS = {480: [0, 1, 2], 512: [0, 1, 3], 640: [3, 1, 0]}


def margins(features):
    unit = torch.nn.functional.normalize(features.float(), dim=-1)
    return (unit[:, 2:] @ (unit[:, 0] - unit[:, 1]).unsqueeze(-1)).squeeze(-1)


def report(values):
    return [{"scores": dict(zip(NAMES, map(float, row))),
             "top": {size: NAMES[max(ids, key=lambda i: row[i])] for size, ids in ORDERS.items()}}
            for row in values.tolist()]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", help="Directory containing the pinned config and safetensors")
    args = parser.parse_args()
    image = Image.open("evals/domain_images/IMG_2744.webp").convert("RGB")
    assert image.size == (1536, 1152)
    crops = [image.crop((x-24, y-24, x+24, y+24)) for x, y in CENTERS]
    samples = crops + [ImageOps.grayscale(c).convert("RGB") for c in crops]
    pixels = torch.from_numpy(np.stack([np.asarray(c.resize((224,224), Image.Resampling.BILINEAR))
                                        for c in samples])).permute(0,3,1,2).float()/127.5-1
    t = time.perf_counter()
    model = IJepaModel.from_pretrained(args.local or "facebook/ijepa_vith14_1k",
                                       revision=REV, local_files_only=bool(args.local)).eval()
    start = time.perf_counter()
    embeddings = torch.cat([model(batch).last_hidden_state.mean(1) for batch in pixels.split(6)])
    elapsed = time.perf_counter()-start
    results = {"revision": REV, "conditions":["rgb","grayscale"], "load_s":start-t,
               "forward_s":elapsed, "detector":{k:NAMES[v[0]] for k,v in ORDERS.items()},
               "pixel":report(margins(pixels.reshape(2,6,-1))),
               "ijepa":report(margins(embeddings.reshape(2,6,-1)))}
    Path("evals/jepa_results.json").write_text(json.dumps(results, indent=2)+"\n")
    print(json.dumps(results["ijepa"]))


if __name__ == "__main__":
    main()
