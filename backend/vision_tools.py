"""Local operations for the English comparison loop."""
import base64
import io
from functools import lru_cache

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageOps

if __package__:
    from .runtime import _png_data
else:
    from runtime import _png_data


def decode(data):
    return Image.open(io.BytesIO(base64.b64decode(data))).convert("L")


def normals(depth):
    z = np.asarray(decode(depth["depth_png_base64"]), dtype=np.float32) / 255
    dy, dx = np.gradient(z)
    vectors = np.stack((-dx * z.shape[1], -dy * z.shape[0], np.ones_like(z)), -1)
    vectors /= np.linalg.norm(vectors, axis=-1, keepdims=True)
    rgb = Image.fromarray(np.rint((vectors + 1) * 127.5).astype("uint8"))
    return dict(preview_base64=_png_data(rgb), convention="relative screen-space XYZ, +Z forward",
                variation=float(vectors.std(axis=(0, 1)).max()))


def recolor(image, rows, color, strength):
    masks = [np.asarray(decode(r["mask_png_base64"])) > 127 for r in rows if r["score"] >= .5]
    if not masks:
        raise ValueError("No confident target mask")
    inside = np.logical_or.reduce(masks)
    if not inside.any() or inside.all():
        raise ValueError("Expected a nonempty local mask")
    tint = ImageOps.colorize(ImageOps.grayscale(image), "black", "white", mid=ImageColor.getrgb(color))
    edited = Image.composite(Image.blend(image, tint, strength), image, Image.fromarray(inside))
    delta = np.abs(np.asarray(edited, dtype=float) - np.asarray(image)).max(-1)
    return dict(preview_base64=_png_data(edited), color=color, strength=strength,
                outside_changed=int(np.count_nonzero(delta[~inside])),
                inside_change=float(delta[inside].mean()))


@lru_cache(maxsize=1)
def pose_model():
    from torchvision.models.detection import keypointrcnn_resnet50_fpn, KeypointRCNN_ResNet50_FPN_Weights
    return keypointrcnn_resnet50_fpn(weights=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT).eval()


def pose(image, crops):
    import torch
    from torchvision.transforms.functional import to_tensor
    preview = image.copy()
    draw = ImageDraw.Draw(preview)
    people = []
    with torch.inference_mode():
        for box in crops or [(0, 0, *image.size)]:
            x, y, right, bottom = map(int, box)
            if right <= x or bottom <= y:
                continue
            pred = pose_model()([to_tensor(image.crop((x, y, right, bottom)))])[0]
            for score, joints, logits in zip(pred["scores"], pred["keypoints"], pred["keypoints_scores"]):
                if score < .65:
                    continue
                points = []
                for idx, ((u, v, _), logit) in enumerate(zip(joints.tolist(), logits.tolist())):
                    if logit > 2:
                        points.append([idx, round(x+u), round(y+v)])
                        draw.ellipse((x+u-4, y+v-4, x+u+4, y+v+4), fill="lime", outline="black")
                people.append(dict(score=float(score), coco_index_xy=points))
                if crops:
                    break
    return dict(people=people, preview_base64=_png_data(preview))
