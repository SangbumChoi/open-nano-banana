"""Independent RGB inference for relative depth and camera-space surface directions."""

import argparse
import json
import os
from pathlib import Path
import cv2
import numpy as np

from evals.full_video import ROOT, OUT, checked_download, digest

DEPTH = "depth-anything/DA3-SMALL"
DEPTH_REV = "e08cab65ca0ec38e7826075418411ab90cab4da3"
DINO = "facebook/dinov2-small"
DINO_REV = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
PROBE = "turhancan97/visbench-surface_normal-dinov2_vits14"
PROBE_REV = "02f2469ceaea1aab61d4f62e66332a521893be1a"
PROBE_SHA = "48ae25fb7af37a078c7c5051d293c0d0f2a062aa27cb9bb310ac1b441026752e"
LARGE = "depth-anything/DA3-LARGE-1.1"
LARGE_REV = "0e109ae307c5982f319a67cf6f9f99ccdc0ec97c"
LARGE_SHA = "739905c423cf0d6ccaf9e61a8401d82ba1ac32d7f4d3ee6dca8f92b377633f64"
SIDE = 112


class Geometry:
    def __init__(self):
        import torch
        from transformers import AutoModel
        from depth_anything_3.api import DepthAnything3

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
        torch.set_num_threads(3)
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / "probe.pt"
        checked_download(
            f"https://huggingface.co/{PROBE}/resolve/{PROBE_REV}/probe.pt",
            path,
            PROBE_SHA,
        )
        probe = torch.load(path, weights_only=True, map_location="cpu")
        if probe["meta"]["backbone_key"] != "dinov2/dinov2_vits14/224/7764ea0f912e":
            raise ValueError("Unexpected backbone")
        state = probe["head_state"]
        self.weights = state["proj.weight"].to(self.device)
        self.bias = state["proj.bias"].to(self.device)
        self.encoder = (
            AutoModel.from_pretrained(
                os.getenv("BANANA_DINO_DIR", DINO), revision=DINO_REV
            )
            .eval()
            .to(self.device)
        )
        self.depth = (
            DepthAnything3.from_pretrained(DEPTH, revision=DEPTH_REV)
            .eval()
            .to(self.device)
        )
        print("Loaded", self.device, DEPTH, DINO, PROBE, flush=True)

    def predict(self, images, shape=None):
        import torch
        from torch.nn import functional as F

        # DINOv2's frozen final normalized patch grid feeds the VisBench
        # 1x1 probe. The fourth channel predicts concentration, not direction.
        batch = np.stack(
            [cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA) for im in images]
        )
        with torch.inference_mode():
            rgb = (
                torch.from_numpy(batch).to(self.device).permute(0, 3, 1, 2).float()
                / 255
            )
            x = (
                rgb - rgb.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
            ) / rgb.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
            tokens = self.encoder(pixel_values=x).last_hidden_state[:, 1:]
            grid = tokens.transpose(1, 2).reshape(len(images), 384, 16, 16)
            raw = F.conv2d(grid, self.weights, self.bias)[:, :3]
            normals = F.normalize(
                F.interpolate(
                    raw, size=(SIDE, SIDE), mode="bilinear", align_corners=False
                ),
                dim=1,
            )
            # Each batch element is a separate monocular scene, never multiple
            # views of the same static object. Keep float32 on Metal.
            h, w = shape or images[0].shape[:2]
            dh, dw = [max(56, round(16 * k / max(h, w)) * 14) for k in (h, w)]
            depth_input = F.interpolate(
                x, size=(dh, dw), mode="bilinear", align_corners=False
            )
            z = self.depth.model(
                depth_input[:, None], None, None, [], False, False, "saddle_balanced"
            )["depth"]
            z = F.interpolate(
                z.reshape(len(images), 1, dh, dw),
                size=(SIDE, SIDE),
                mode="bilinear",
                align_corners=False,
            )
            maps = torch.cat((z, normals), 1).permute(0, 2, 3, 1).cpu().numpy()
        if not np.isfinite(maps).all():
            raise ValueError("Non-finite geometry")
        return maps


class LargeDepth:
    """Re-evaluate depth at higher resolution with the same fresh normals."""

    def __init__(self):
        import torch
        from depth_anything_3.api import DepthAnything3

        torch.set_num_threads(3)
        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
        where = os.getenv("BANANA_LARGE_DIR", LARGE)
        if where != LARGE and digest(Path(where) / "model.safetensors") != LARGE_SHA:
            raise ValueError("Unexpected Large checkpoint")
        self.depth = (
            DepthAnything3.from_pretrained(where, revision=LARGE_REV)
            .eval()
            .to(self.device)
        )
        print("Loaded", LARGE, self.device, flush=True)

    def predict(self, images, shape):
        import torch
        from torch.nn import functional as F

        h, w = shape
        dh, dw = [max(56, round(24 * k / max(h, w)) * 14) for k in (h, w)]
        batch = np.stack(
            [cv2.resize(im, (dw, dh), interpolation=cv2.INTER_AREA) for im in images]
        )
        with torch.inference_mode():
            rgb = (
                torch.from_numpy(batch).to(self.device).permute(0, 3, 1, 2).float()
                / 255
            )
            x = (
                rgb - rgb.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
            ) / rgb.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
            z = self.depth.model(
                x[:, None], None, None, [], False, False, "saddle_balanced"
            )["depth"]
            z = F.interpolate(
                z.reshape(len(images), 1, dh, dw),
                size=(SIDE, SIDE),
                mode="bilinear",
                align_corners=False,
            )
            output = z[:, 0].cpu().numpy()
        if not np.isfinite(output).all():
            raise ValueError("Invalid depth")
        return output


def video_frames(key, large):
    specs = json.loads(Path(__file__).with_name("full_sources.json").read_text())
    spec = specs[key]
    source = ROOT / "field" / (key + ".webm")
    if digest(source) != spec["sha256"]:
        raise ValueError("Unexpected video source")
    cap = cv2.VideoCapture(str(source))
    try:
        for n in range(spec["frames"]):
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f"Missing {key} frame {n}")
            if large:
                yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                continue
            yield cv2.cvtColor(
                cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            )
        if cap.read()[0]:
            raise ValueError("Unexpected extra frame")
    finally:
        cap.release()


def save_maps(model, key, images, shape, count):
    large = isinstance(model, LargeDepth)
    suffix = ".large" if large else ""
    tmp = OUT / (key + suffix + ".partial.npy")
    if large:
        original = np.load(OUT / (key + ".geometry.npy"), mmap_mode="r")
        if len(original) != count:
            raise ValueError("Reference length mismatch")
    result = np.lib.format.open_memmap(
        tmp, mode="w+", dtype="float16", shape=(count, SIDE, SIDE, 4)
    )
    batch = []
    written = 0
    for n, image in enumerate(images):
        batch.append(image)
        if len(batch) == (4 if large else 8) or n == count - 1:
            block = slice(written, written + len(batch))
            if large:
                result[block, :, :, 0] = model.predict(batch, shape)
                result[block, :, :, 1:] = original[block, :, :, 1:]
            else:
                result[block] = model.predict(batch, shape)
            written += len(batch)
            batch.clear()
            if written % 200 == 0 or written == count:
                print(key, written, count, flush=True)
    if batch or written != count:
        raise ValueError("Incomplete geometry")
    result.flush()
    del result
    tmp.replace(OUT / (key + suffix + ".geometry.npy"))


def run(keys, large=False):
    from PIL import Image, ImageOps

    cv2.setNumThreads(1)
    model = LargeDepth() if large else Geometry()
    for key in keys:
        if key == "photos":
            for case in json.loads(
                Path(__file__).with_name("domain_examples.json").read_text()
            )["cases"]:
                with Image.open(ROOT.parent / case["image"]) as source:
                    image = np.asarray(ImageOps.exif_transpose(source).convert("RGB"))
                save_maps(model, case["id"], [image], image.shape[:2], 1)
        elif key == "windows":
            from evals import tracking

            root = Path(os.getenv("BANANA_REFERENCE_DIR", ROOT / "references"))
            tracking.OUT = root
            for case in tracking.CASES:
                if case["id"] in tracking.WINDOWS:
                    indices, images = tracking.frames(case)
                    save_maps(
                        model, case["id"], images, images.shape[1:3], len(indices)
                    )
        else:
            specs = json.loads(
                Path(__file__).with_name("full_sources.json").read_text()
            )
            cap = cv2.VideoCapture(str(ROOT / "field" / (key + ".webm")))
            shape = (int(cap.get(4)), int(cap.get(3)))
            cap.release()
            save_maps(model, key, video_frames(key, large), shape, specs[key]["frames"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "cases", nargs="+", choices=["m1", "p0", "d0", "windows", "photos"]
    )
    parser.add_argument("--large", action="store_true")
    args = parser.parse_args()
    run(args.cases, args.large)
