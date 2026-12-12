# /// script
# requires-python = ">=3.10"
# dependencies = ["torch>=2.6", "torchvision", "transformers>=5.6,<6", "accelerate", "pillow", "python-dotenv"]
# ///
"""Run uv run evals/sam3_probe.py from the PR checkout. No other specialists required."""
import base64
import io
import json
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.runtime import _call_regions, _load

POINTS = {"ball": (526, 559), "marker": (1240, 562)}


def main():
    source = Image.open(ROOT / "evals/domain_images/IMG_2744.webp").convert("RGB")
    if source.size != (1536, 1152):
        raise ValueError("Point annotations require the original soccer frame")
    started = time.perf_counter()
    model, _ = _load("regions")
    report = {"device": str(model.device), "load_s": time.perf_counter() - started,
              "points": POINTS, "runs": []}
    dest = ROOT / "comparisons" / "sam3"
    dest.mkdir(parents=True, exist_ok=True)
    for target, concept in [("ball", "soccer ball"), ("marker", "training cone")]:
        start = time.perf_counter()
        rows = _call_regions(source, concept, {"concept": concept, "threshold": 0.35})
        run = {"concept": concept, "seconds": time.perf_counter() - start, "instances": []}
        overlay = source.copy()
        for idx, row in enumerate(rows):
            mask = Image.open(io.BytesIO(base64.b64decode(row["mask_png_base64"]))).convert("L")
            if mask.size != source.size:
                raise ValueError("Mask resolution mismatch")
            name = f"{target}-{idx}.png"
            mask.save(dest / name)
            hits = [key for key, xy in POINTS.items() if mask.getpixel(xy) >= 128]
            run["instances"].append(dict(mask=name, score=row["score"], box=row["box"], hits=hits))
            tint = Image.new("RGB", source.size, "lime" if target in hits else "magenta")
            overlay.paste(Image.blend(source, tint, .55), mask=mask)
        overlay.save(dest / f"{target}-overlay.png")
        hits = {h for item in run["instances"] for h in item["hits"]}
        run["point_check"] = hits == {target}
        report["runs"].append(run)
        print(concept, len(rows), "instances, point check", run["point_check"])
        (dest / "report.json").write_text(json.dumps(report, indent=2))
    print(dest)
    return 0 if all(r["point_check"] for r in report["runs"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
