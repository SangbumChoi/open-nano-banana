"""Small local model pool and dependency-aware task execution."""
from __future__ import annotations

import base64
import io
import time
import os
from threading import RLock
from typing import Any, Protocol

from PIL import Image

try:
    from .planning import TaskNode, target_phrase
    from .config import QWEN_VL_ID, SAM3_ID, DEPTH_ID, runtime_device, vlm_backend, MLX_MODEL_ID
except ImportError:  # pragma: no cover - CLI import from backend/ directory
    from planning import TaskNode, target_phrase
    from config import QWEN_VL_ID, SAM3_ID, DEPTH_ID, runtime_device, vlm_backend, MLX_MODEL_ID


class Adapter(Protocol):
    def __call__(self, image: Image.Image, query: str, upstream: dict[str, Any]) -> Any: ...


_loaded: dict[str, Any] = {}
INFERENCE_LOCK = RLock()


def _load(model_key: str) -> Any:
    if model_key in _loaded:
        return _loaded[model_key]
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText
    torch.set_num_threads(int(os.getenv("TORCH_THREADS", "4")))
    device = runtime_device()

    if model_key == "regions":
        from transformers import Sam3Model, Sam3Processor
        from pathlib import Path
        from dotenv import dotenv_values  # provided by uvicorn[standard]

        token = os.getenv("HF_TOKEN")
        env_file = Path.home() / ".env"
        if not token and env_file.is_file():
            token = dotenv_values(env_file, interpolate=False).get("HF_TOKEN")
        model = Sam3Model.from_pretrained(SAM3_ID, token=token or None, dtype=torch.float32).to(device).eval()
        processor = Sam3Processor.from_pretrained(SAM3_ID, token=token or None)
        _loaded[model_key] = (model, processor)
    elif model_key == "qwen_vl":
        if vlm_backend() == "mlx":
            try:
                from .mlx_bridge import MLXVLM
            except ImportError:
                from mlx_bridge import MLXVLM
            model, processor = MLXVLM(MLX_MODEL_ID), None
        else:
            model = AutoModelForImageTextToText.from_pretrained(
                QWEN_VL_ID, dtype=torch.float16 if device != "cpu" else torch.bfloat16,
                attn_implementation="sdpa").to(device).eval()
            processor = AutoProcessor.from_pretrained(QWEN_VL_ID)
        _loaded[model_key] = (model, processor)
    elif model_key == "depth":
        from depth_anything_3.api import DepthAnything3
        device = torch.device(device)
        _loaded[model_key] = DepthAnything3.from_pretrained(DEPTH_ID).to(device=device)
    else:
        raise KeyError(f"unknown model adapter: {model_key}")
    return _loaded[model_key]


def _png_data(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _call_regions(image: Image.Image, query: str, upstream: dict[str, Any]) -> list[dict[str, Any]]:
    import torch
    model, processor = _load("regions")
    text = upstream.get("concept") or target_phrase(query) or query.strip()
    if any("\uac00" <= char <= "\ud7a3" for char in text):
        text = _qwen_answer(image, "Translate the user's visual target into a short English noun phrase "
                            "(1 to 5 words) for object localization. Return only that phrase. "
                            f"User request: {query}")
    inputs = processor(images=image, text=text, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        outputs = model(**inputs)
    post = processor.post_process_instance_segmentation(
        outputs, threshold=upstream.get("threshold", 0.35), mask_threshold=0.5,
        target_sizes=inputs.get("original_sizes").tolist())[0]
    rows = []
    for mask, box, score in zip(post["masks"], post["boxes"], post["scores"]):
        binary = mask.detach().cpu().numpy().astype("uint8") * 255
        mask_image = Image.fromarray(binary, mode="L")
        rows.append({"label": text, "score": float(score), "box": [float(v) for v in box.tolist()],
                     "size": [image.width, image.height], "mask_png_base64": _png_data(mask_image)})
    return rows


def _qwen_answer(image: Image.Image, prompt: str, *, image_size: int | None = None, max_tokens: int = 160) -> str:
    import torch
    model, processor = _load("qwen_vl")
    image = image.copy()
    image.thumbnail((image_size or int(os.getenv("VLM_IMAGE_SIZE", "640")),) * 2)
    if vlm_backend() == "mlx":
        return model.generate(image, prompt, max_tokens=max_tokens)
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt",
                                           enable_thinking=False).to(model.device)
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
    completion = generated[0][inputs["input_ids"].shape[-1]:]
    return processor.decode(completion, skip_special_tokens=True).strip()


def _call_ocr(image: Image.Image, query: str, upstream: dict[str, Any]) -> dict[str, Any]:
    from .grounding import scoped_text_target
    target = scoped_text_target(query, target_phrase(query))
    source = image
    regions = upstream.get("regions_1", [])
    if target and regions:
        x1, y1, x2, y2 = [int(round(v)) for v in regions[0]["box"]]
        source = image.crop((max(0, x1), max(0, y1), min(image.width, x2), min(image.height, y2)))
    prompt = f"Read the visible text from the image region about {target}. Return only the transcription." \
        if target else "Transcribe all clearly visible text in the image. Return only the transcription."
    # Text transcription needs more visual tokens than coarse scene reasoning.
    # Preserve the complete image/crop, upscale proportionally and avoid the
    # general answer path's 640px cap. No expected transcription is supplied.
    side = int(os.getenv("OCR_IMAGE_SIZE", "1280"))
    scale = side / max(source.size)
    if scale > 1:
        source = source.resize((max(1, round(source.width * scale)), max(1, round(source.height * scale))), Image.Resampling.LANCZOS)
    return {"text": _qwen_answer(source, prompt, image_size=side), "region": target}


def _call_caption(image: Image.Image, query: str, upstream: dict[str, Any]) -> dict[str, Any]:
    answer = _qwen_answer(image, query or "Describe the image concisely.")
    return {"answer": answer}


def _call_depth(image: Image.Image, query: str, upstream: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    prediction = _load("depth").inference([image])
    values = np.asarray(prediction.depth[0], dtype="float32")
    if values.shape != (image.height, image.width):
        depth_image = Image.fromarray(values, mode="F").resize(
            (image.width, image.height), Image.Resampling.BILINEAR)
        values = np.asarray(depth_image, dtype="float32")
    low, high = float(values.min()), float(values.max())
    normalized = (values - low) / max(high - low, 1e-8)
    preview = Image.fromarray((normalized * 255).astype("uint8"), mode="L")
    region_depths = []
    for index, region in enumerate(upstream.get("regions_1", [])):
        x1, y1, x2, y2 = [int(round(v)) for v in region["box"]]
        crop = values[max(0, y1):min(values.shape[0], y2), max(0, x1):min(values.shape[1], x2)]
        if crop.size:
            region_depths.append({"instance_index": index, "label": region["label"],
                                  "mean_relative_depth": float(crop.mean())})
    return {"size": [image.width, image.height], "depth_png_base64": _png_data(preview),
            "range": [low, high], "region_depths": region_depths,
            "interpretation": "relative depth; lower values generally indicate nearer regions, not metric distance"}


def _call_synthesis(image: Image.Image, query: str, upstream: dict[str, Any]) -> dict[str, Any]:
    summaries = upstream.get("depth_1", {}).get("region_depths", [])
    candidates = [{"instance": row["instance_index"] + 1,
                   "label": row["label"],
                   "relative_depth": round(row["mean_relative_depth"], 4)}
                  for row in summaries]
    prompt = (f"Answer this visual question concisely: {query}\\n"
              f"Candidate regions: {candidates}.\\n"
              "Depth values are relative depth: lower means closer, not metric distance. "
              "Use the candidate evidence and image; if ambiguous, say so.")
    return {"answer": _qwen_answer(image, prompt), "candidates": candidates}


def _plan_regions(image, query, upstream):
    from .grounding import localize
    return localize(image, query, upstream, _qwen_answer, _call_regions)


ADAPTERS: dict[str, Adapter] = {
    "regions": _plan_regions,
    "depth": _call_depth,
    "ocr": _call_ocr,
    "caption": _call_caption,
    "synthesis": _call_synthesis,
}


def execute_plan(image: Image.Image, query: str, plan: list[TaskNode],
                 adapters: dict[str, Adapter] | None = None) -> dict[str, Any]:
    """Execute plan nodes in order and skip dependents when prerequisites fail."""
    adapter_map = ADAPTERS if adapters is None else adapters
    results: dict[str, Any] = {}
    trace: list[dict[str, Any]] = []
    for node in plan:
        missing = [dep for dep in node.depends_on
                   if dep not in results or results[dep].get("status") != "ok"]
        if missing:
            results[node.id] = {"status": "skipped", "error": f"dependency failed: {', '.join(missing)}"}
            trace.append({"id": node.id, "task": node.task, "status": "skipped", "duration_ms": 0})
            continue
        started = time.perf_counter()
        try:
            upstream = {dep: results[dep]["output"] for dep in node.depends_on}
            output = adapter_map[node.task](image, query, upstream)
            results[node.id] = {"status": "ok", "output": output}
            trace.append({"id": node.id, "task": node.task, "status": "ok",
                          "duration_ms": round((time.perf_counter() - started) * 1000, 2)})
        except Exception as exc:
            results[node.id] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            trace.append({"id": node.id, "task": node.task, "status": "error",
                          "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                          "error": results[node.id]["error"]})
    return {"results": results, "trace": trace}


def loaded_models() -> list[str]:
    return sorted(_loaded)



def generation_metrics():
    handle = _loaded.get('qwen_vl')
    return getattr(handle[0], 'last_metrics', {}) if handle else {}
