"""Local photo decomposition and language-driven layer edits for the SVG studio."""
from __future__ import annotations

from functools import lru_cache
import json
import logging
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from PIL import Image, ImageChops, ImageOps

from . import discovery, studio_query, studio_text
from .runtime import INFERENCE_LOCK, _png_data
from .vision_tools import decode
from .refinement import snap, texture

router = APIRouter(prefix="/studio")
Profile = Literal["compact", "samtok"]
ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger(__name__)


def read_photo(upload):
    try:
        with Image.open(upload.file) as image:
            if image.width * image.height > 16_777_216 or max(image.size) > 8192:
                raise HTTPException(413, "Use an image up to 16 megapixels and 8192 pixels per side.")
            return ImageOps.exif_transpose(image).convert("RGBA")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, "Choose a valid image file.") from exc


def fill(source: Image.Image, mask: Image.Image, *, letters=False):
    """Fill only covered pixels. Limit CPU cost for large foreground holes."""
    if not mask.getbbox():
        return source.copy()
    import cv2
    scale = min(1, (2048 if letters else 1536) / max(source.size))
    size = tuple(max(1, round(s * scale)) for s in source.size)
    small = source.convert("RGB").resize(size, Image.Resampling.BILINEAR)
    holes = np.array(mask.resize(size, Image.Resampling.BOX))
    holes = cv2.dilate(holes, np.ones((3, 3) if letters else (7, 7), np.uint8))
    if np.all(holes):
        # There is no neighboring content to extrapolate.
        return Image.composite(Image.new("RGBA", source.size), source, mask)
    rgb = (cv2.inpaint(np.asarray(small), holes, 3, cv2.INPAINT_TELEA) if letters
           else texture(np.asarray(small), holes))
    filled = Image.fromarray(rgb).resize(source.size, Image.Resampling.BICUBIC).convert("RGBA")
    # Semi-transparent foreground pixels must not be drawn over themselves.
    filled.putalpha(source.getchannel("A").point(lambda a: 255 if a == 255 else 0))
    return Image.composite(filled, source, mask)


def tile(source, mask, name, kind, **props):
    box = mask.getbbox()
    if box is None:
        raise ValueError("Empty mask")
    image = source.crop(box)
    image.putalpha(ImageChops.multiply(image.getchannel("A"), mask.crop(box)))
    return dict(name=name, kind=kind, box=list(box), png=_png_data(image), **props)


def decompose(source: Image.Image, objects: list, lines: list):
    """Lossless initial stack: recovered glyph pixels → objects → filled background.

    Original glyph cutouts keep the preview exact until typography changes. The
    editor uses real SVG text for edited labels and in the editable SVG export.
    """
    source = source.convert("RGBA")
    visible = source.getchannel("A").point(lambda v: 255 if v else 0)
    layers = []
    for kind, rows in (("text", lines), ("object", objects)):
        taken = Image.new("L", source.size)
        for row in rows:
            mask = decode(row["mask_png_base64"]).point(lambda v: 255 if v > 127 else 0)
            if mask.size != source.size:
                raise ValueError("Mask dimensions differ from photo.")
            if kind == "object":
                mask = snap(source, mask)
            mask = ImageChops.subtract(ImageChops.darker(mask, visible), taken)
            if not mask.getbbox():
                continue
            if kind == "text":
                props = {k: row[k] for k in ("color", "text", "font_weight","grid") if k in row}
                layers.append(tile(source, mask, row["text"], kind, **props))
            else:
                layers.append(tile(source, mask, row["label"], kind))
            taken = ImageChops.lighter(taken, mask)
        source = fill(source, taken, letters=kind == "text")
    layers.append(dict(kind="background", name="Background", box=[0, 0, *source.size],
                       png=_png_data(source)))
    return dict(width=source.width, height=source.height, layers=layers)


def analyze(source, profile):
    warnings = []
    rgb = source.convert("RGB")
    parts = {}
    for key, fn in (("regions", discovery.discover), ("layers", studio_text.extract_text)):
        try:
            with INFERENCE_LOCK:
                result = fn(rgb, profile)
            parts[key] = result[key]
            warnings.extend(result.get("warnings", []))
        except Exception as exc:
            log.exception("Studio %s inference failed", key)
            warnings.append(f"{'Object' if key == 'regions' else 'Text'} detection failed: {str(exc)[:180]}")
    if not parts:
        raise HTTPException(503, " ".join(warnings))
    return dict(**decompose(source, parts.get("regions", []), parts.get("layers", [])),
                profile=profile, warnings=warnings)


@router.post("/import")
def import_scene(image: UploadFile = File(...), profile: Profile = Form("compact")):
    return analyze(read_photo(image), profile)


@router.get("/example")
@lru_cache(maxsize=1)
def example():
    """Only the bundled example uses saved predictions, never user images."""
    data = json.loads((ROOT / "evals/fixtures/citrus.json").read_text())
    with Image.open(ROOT / "frontend/studio/citrus.png") as photo:
        return dict(**decompose(photo, data["regions"], data["layers"]),
                    profile=data["profile"], warnings=[], example=True)


@router.post("/query")
def query_scene(image: UploadFile = File(...), profile: Profile = Form(...),
                query: str = Form(...), layers: str = Form(...), selected: str | None = Form(None)):
    source = read_photo(image)
    try:
        if len(layers) > 100_000:
            raise ValueError("Layer list is too large.")
        catalog = json.loads(layers)
        with INFERENCE_LOCK:
            result = studio_query.route(source.convert("RGB"), profile, query, catalog, selected)
    except (ValueError, RecursionError) as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        log.exception("Query failed")
        raise HTTPException(503, f"Local query failed: {str(exc)[:180]}") from exc
    # A detailed request may expose a part not present in the first caption.
    # Give each new layer its own fill patch, retaining prior layers and edits.
    new_layers = []
    for row in result.pop("regions", [])[:12]:
        mask = decode(row["mask_png_base64"])
        if mask.size != source.size or not mask.getbbox():
            raise HTTPException(422, "Could not align the new layer.")
        mask = snap(source, mask)
        patch = tile(fill(source, mask), mask, "Fill", "patch")
        new_layers.append(tile(source, mask, row["label"], "object", patch=patch["png"]))
    return dict(**result, layers=new_layers, profile=profile)


@router.post('/grid')
def grid_scene(image: UploadFile = File(...), profile: Profile = Form(...),
               rows: int = Form(...), columns: int = Form(...),
               xcuts: str = Form(""), ycuts: str = Form("")):
    from .runtime import _call_ocr
    from .samtok import ocr
    source = read_photo(image)

    def read(crop):
        with INFERENCE_LOCK:
            return (ocr if profile == 'samtok' else _call_ocr)(crop, 'Read', {})['text']
    try:
        result = studio_text.grid_text(source, rows, columns, read, xcuts, ycuts)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return dict(**decompose(source, [], result['layers']), profile=profile,
                cells=result['cells'], warnings=result['warnings'])
