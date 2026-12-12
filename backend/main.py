"""HTTP API for local, query-planned perception task graphs."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

try:  # supports both `uvicorn main:app` and package imports in tests
    from .planning import MODEL_FOR_TASK, plan_query, validate_plan
    from .runtime import execute_plan, loaded_models
except ImportError:  # pragma: no cover - exercised by the documented CLI invocation
    from planning import MODEL_FOR_TASK, plan_query, validate_plan
    from runtime import execute_plan, loaded_models

app = FastAPI(title="open-nano-banana", version="0.2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health() -> dict[str, Any]:
    return {"ok": True, "loaded_models": loaded_models(), "inference": "local"}


@app.get("/tasks")
def tasks() -> dict[str, Any]:
    return {task: {"model": model, "output": output} for task, (model, output) in MODEL_FOR_TASK.items()}


@app.post("/plan")
async def plan(query: str = Form(...)) -> dict[str, Any]:
    try:
        nodes = plan_query(query)
        validate_plan(nodes)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"query": query, "plan": [node.to_dict() for node in nodes]}


@app.post("/run")
async def run(query: str = Form(...), image: UploadFile = File(...)) -> dict[str, Any]:
    if not query.strip():
        raise HTTPException(422, "query must not be empty")
    try:
        img = Image.open(io.BytesIO(await image.read())).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(400, f"Invalid image: {exc}") from exc
    nodes = plan_query(query)
    validate_plan(nodes)
    execution = execute_plan(img, query, nodes)
    return {
        "query": query,
        "image": {"width": img.width, "height": img.height},
        "execution_mode": "local",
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
                   baseline: bool = Form(False)):
    if not query.strip():
        raise HTTPException(422, "Empty query")
    try:
        source = Image.open(image.file).convert("RGB")
    except (OSError, ValueError):
        raise HTTPException(400, "Invalid image")
    return compare(source, query, baseline)


app.mount("/photos", StaticFiles(directory=EVAL / "domain_images"), name="photos")
app.mount("/", StaticFiles(directory=Path(__file__).resolve().parents[1] / "frontend", html=True), name="frontend")
