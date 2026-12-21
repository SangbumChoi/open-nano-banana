"""HTTP API for local, query-planned perception task graphs."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
try:
    from .config import vlm_backend, MLX_MODEL_ID, runtime_device
except ImportError:
    from config import vlm_backend, MLX_MODEL_ID, runtime_device

try:  # supports both `uvicorn main:app` and package imports in tests
    from .planning import MODEL_FOR_TASK, plan_query, validate_plan
    from .runtime import execute_plan, loaded_models, INFERENCE_LOCK, _call_depth, generation_metrics
except ImportError:  # pragma: no cover - exercised by the documented CLI invocation
    from planning import MODEL_FOR_TASK, plan_query, validate_plan
    from runtime import execute_plan, loaded_models, INFERENCE_LOCK, _call_depth, generation_metrics

app = FastAPI(title="open-nano-banana", version="0.2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def profile_nodes(nodes, profile):
    if profile not in ('compact', 'samtok'):
        raise HTTPException(422, 'profile must be compact or samtok')
    if profile == 'samtok':
        if __package__:
            from .samtok import with_profile
        else:
            from backend.samtok import with_profile
        return with_profile(nodes)
    return nodes


@app.get('/profiles')
def profiles():
    from backend.samtok import profile_info
    return {'compact': {'id':'compact', 'model':MODEL_FOR_TASK['caption'][0],
                         'runtime_checkpoint':MLX_MODEL_ID if vlm_backend()=='mlx' else MODEL_FOR_TASK['caption'][0],
                         'available':True, 'generation_metrics':generation_metrics()}, 'samtok':profile_info()}


@app.get('/health')
def health() -> dict[str, Any]:
    from backend.samtok import profile_info
    info=profile_info()
    return {'ok':True, 'loaded_models':loaded_models()+info['loaded_models'], 'inference':'local',
            'profile':{'vlm':MODEL_FOR_TASK['caption'][0], 'regions':MODEL_FOR_TASK['regions'][0], 'depth':MODEL_FOR_TASK['depth'][0]},
            'vlm_runtime':{'backend':vlm_backend(), 'checkpoint':MLX_MODEL_ID if vlm_backend()=='mlx' else MODEL_FOR_TASK['caption'][0]},
            'specialist_device':runtime_device(), 'samtok':info}


@app.get("/tasks")
def tasks(profile: str = 'compact') -> dict[str, Any]:
    profile_nodes([], profile)
    from backend.samtok import MODEL_ID, CODEC_ID
    return {task: {'model': (MODEL_ID + (' + ' + CODEC_ID if task == 'regions' else ''))
                   if profile == 'samtok' and task != 'depth' else model, 'output':output}
            for task,(model,output) in MODEL_FOR_TASK.items()}


@app.post("/plan")
async def plan(query: str = Form(...), profile: str = Form("compact")) -> dict[str, Any]:
    try:
        nodes = profile_nodes(plan_query(query), profile)
        validate_plan(nodes)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"query": query, "plan": [node.to_dict() for node in nodes]}


@app.post("/run")
def run(query: str = Form(...), image: UploadFile = File(...), profile: str = Form("compact")) -> dict[str, Any]:
    if not query.strip():
        raise HTTPException(422, "query must not be empty")
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(image.file.read()))).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(400, f"Invalid image: {exc}") from exc
    nodes = profile_nodes(plan_query(query), profile)
    validate_plan(nodes)
    with INFERENCE_LOCK:
        if profile == 'samtok':
            from backend.samtok import adapters
            execution = execute_plan(img, query, nodes, adapters(_call_depth))
        else:
            execution = execute_plan(img, query, nodes)
    return {
        "query": query,
        "image": {"width": img.width, "height": img.height},
        "execution_mode": "local",
        "profile": profile,
        "plan": [node.to_dict() for node in nodes],
        "trace": execution["trace"],
        "outputs": execution["results"],
    }


import json
if __package__:
    from .compare import compare
else:
    from compare import compare

EVAL = Path(__file__).resolve().parents[1] / "evals"


@app.get("/examples")
def examples():
    return json.loads((EVAL / "domain_examples.json").read_text(encoding="utf8"))["cases"]


@app.post("/compare")
def compare_prompt(query: str = Form(...), image: UploadFile = File(...),
                   baseline: bool = Form(False), profile: str = Form("compact")):
    if profile != 'compact':
        raise HTTPException(422, 'The feedback controller requires detector confidence scores. Use /run with profile=samtok for generative masks.')
    if not query.strip():
        raise HTTPException(422, "Empty query")
    try:
        source = ImageOps.exif_transpose(Image.open(image.file)).convert("RGB")
    except (OSError, ValueError):
        raise HTTPException(400, "Invalid image")
    return compare(source, query, baseline)


from backend.studio import router as studio_router
app.include_router(studio_router)


@app.get("/studio/tracks/{name}")
def track_scene(name: str):
    from fastapi.responses import FileResponse
    if name not in ('pick','top','matcha'):
        raise HTTPException(404,"Unknown tracking sequence")
    file = EVAL.parent/'outputs/tracking'/f'{name}.studio.json'
    if not file.is_file():
        raise HTTPException(404,"Tracking output unavailable. Run python -m evals.video_e2e")
    return FileResponse(file,media_type="application/json",headers={"Cache-Control":"no-store"})


@app.get("/studio/geometry/{asset}")
def geometry_asset(asset: str):
    """Serve only the published, frame-aligned comparison and timeline."""
    from fastapi.responses import FileResponse
    if asset not in {"geometry.mp4", "timeline.json", "gallery.json"} and not (
        asset.endswith(".webp") and asset[:-5].replace("-", "").isalnum()
    ):
        raise HTTPException(404, "Unknown geometry asset")
    path = EVAL.parent / "docs" / "geometry" / asset
    if not path.is_file():
        raise HTTPException(404, "Geometry comparison unavailable")
    return FileResponse(path)


app.mount("/photos", StaticFiles(directory=EVAL / "domain_images"), name="photos")
app.mount("/", StaticFiles(directory=Path(__file__).resolve().parents[1] / "frontend", html=True), name="frontend")
