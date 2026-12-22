"""Export labeled aligned previews. Metrics still use every frame."""

import json
import os
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps
from evals.full_video import OUT, ROOT
from evals.geometry_render import visualize
from evals.geometry import SIDE
from evals import tracking


def sources():
    for key, index, credit in [
        ("m1", 510, "Olivier Lemoine · CC BY-SA 4.0"),
        ("p0", 320, "Sea Cow · CC BY-SA 4.0"),
        ("d0", 5000, "Marco Tempest · CC BY 3.0"),
    ]:
        spec = json.loads(Path(__file__).with_name("full_sources.json").read_text())[
            key
        ]
        cap = cv2.VideoCapture(str(ROOT / "field" / (key + ".webm")))
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = cap.read()
        if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != index + 1:
            raise ValueError(key)
        cap.release()
        yield key, index, image, credit, spec["source"], index
    tracking.OUT = Path(os.getenv("BANANA_REFERENCE_DIR", ROOT / "references"))
    for case in tracking.CASES:
        key = case["id"]
        if key in tracking.WINDOWS:
            indices, images = tracking.frames(case)
            n = len(images) // 2
            yield (
                key,
                n,
                images[n][:, :, ::-1],
                case["dataset"] + " · " + case["license"],
                case["source"],
                indices[n],
            )
    for case in json.loads(
        Path(__file__).with_name("domain_examples.json").read_text()
    )["cases"]:
        with Image.open(ROOT.parent / case["image"]) as source:
            im = ImageOps.exif_transpose(source).convert("RGB")
            yield (
                case["id"],
                0,
                np.asarray(im)[:, :, ::-1],
                "Uploaded CI image",
                "/photos/" + Path(case["image"]).name,
                None,
            )


def main():
    folder = OUT / "studio"
    folder.mkdir(exist_ok=True)
    records = []
    for key, n, image, credit, source, index in sources():
        h, w = image.shape[:2]
        size = tuple(round(k * 560 / max(w, h)) for k in (w, h))
        small, large = [
            np.load(OUT / (key + s + ".geometry.npy"), mmap_mode="r")[n]
            for s in ("", ".large")
        ]
        if small.shape != (SIDE, SIDE, 4) or not np.array_equal(
            small[:, :, 1:], large[:, :, 1:]
        ):
            raise ValueError(key)
        a, _ = visualize(small, size)
        b, c = visualize(large, size)
        tile = np.hstack(
            [cv2.resize(image, size, interpolation=cv2.INTER_AREA), a, b, c]
        )
        if not cv2.imwrite(
            str(folder / (key + ".webp")), tile, [cv2.IMWRITE_WEBP_QUALITY, 90]
        ):
            raise ValueError(key)
        records.append(dict(key=key, credit=credit, source=source, frame=index))
    (folder / "gallery.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
