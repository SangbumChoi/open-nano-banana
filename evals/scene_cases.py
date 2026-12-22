"""Scene-wide prompt coverage across the CI stills and robotics windows."""

import json
import os
from pathlib import Path
import cv2
from evals import tracking
from evals.sam_memory import Video, ROOT, OUT
from evals.scene_memory import describe
from evals.temporal_memory import Memory

TARGETS = {
    "car-scratch": ["car", "scratch", "wheel"],
    "food-ingredients": ["bacon", "cheese", "mushroom"],
    "grayscale-city": ["building", "car", "person"],
    "high-contrast-concept-car": ["car", "wheel", "headlight"],
    "jewelry-display": ["necklace", "ring", "earring"],
    "korean-street-food": ["rice cake", "sausage slice", "fish cake"],
    "manufacturing-line": ["green cap", "bottle", "metal pipe", "wire"],
    "soccer-training": ["person", "soccer ball", "cone"],
    "subway-cable-lines": ["cable", "connector", "pipe"],
    "traditional-garment": ["person", "hand", "clothing"],
    "yeonhui-storefront": ["sign", "door", "window"],
    "pick": ["robot gripper", "blue pot", "cable"],
    "top": ["robot gripper", "bowl", "cable"],
    "matcha": ["gripper finger", "cable", "bowl"],
}


def main():
    model = Video()

    def process(key, images):
        model.start(TARGETS[key])
        bank = Memory()
        counts = {label: 0 for label in TARGETS[key]}
        with (OUT / f"{key}.scene.jsonl").open("w") as f:
            for n, im in enumerate(images):
                shape = [round(x * 800 / max(im.shape[:2])) for x in im.shape[:2]]
                items = describe(
                    cv2.resize(im, shape[::-1]),
                    dict(session=0, items=model.step(n, im, shape)),
                )
                bank.update(n, items)
                for x in items:
                    counts[x["label"]] += 1
                print(
                    json.dumps(
                        dict(
                            frame=n,
                            shape=shape,
                            items=[
                                {
                                    k: v
                                    for k, v in x.items()
                                    if k not in ("embedding", "pattern")
                                }
                                for x in items
                            ],
                        )
                    ),
                    file=f,
                )
        print(key, counts)
        return counts

    results = {}
    for case in json.loads(
        Path(__file__).with_name("domain_examples.json").read_text()
    )["cases"]:
        results[case["id"]] = process(
            case["id"], [cv2.imread(str(ROOT.parent / case["image"]))]
        )
    tracking.OUT = Path(os.getenv("BANANA_REFERENCE_DIR", ROOT / "references"))
    for case in tracking.CASES:
        if case["id"] in tracking.WINDOWS:
            _, images = tracking.frames(case)
            results[case["id"]] = process(case["id"], images[:, :, :, ::-1].copy())
    if set(results) != set(TARGETS):
        raise ValueError("Incomplete case set")
    (OUT / "scene-cases.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
