# open-nano-banana

An open-source library for composing a small set of local vision models into useful image workflows. A query selects only the required tasks; each task returns structured results that downstream tasks can reuse. The model set is selected for strong performance under an 8B-parameter ceiling, then will be compared on use cases contributed to the evaluation suite.

## Model strategy

The first model profile keeps the pool small:

| Role | Model | Why it is here |
| --- | --- | --- |
| Text-prompted object localization and segmentation | [SAM 3](https://huggingface.co/facebook/sam3) | One model returns boxes and masks for open-vocabulary concept prompts, avoiding separate detector and mask models. Meta reports a 2× gain over prior systems on its SA-Co promptable concept segmentation benchmark. |
| Visual reasoning, OCR, and final answers | [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | A single 4B VLM covers several language-guided tasks; the model card lists Apache-2.0 and describes OCR and spatial reasoning capabilities. |
| Relative depth | [Depth Anything 3 Small](https://huggingface.co/depth-anything/DA3-SMALL) | An 80M-parameter model adds relative-depth estimates only for spatial queries. |

These are starting candidates, not an assertion that every model is best for every use case. The use-case suite should show where each model helps, whether a composition beats a simpler path, and when a task should be removed. SAM 3 weights are gated by the model provider and use Meta's SAM License; users need to review and accept its terms before loading weights. The library does not redistribute model weights.

## Run the API

Python 3.10+ is required. Install a PyTorch build appropriate for the machine, then install the project dependencies:

```bash
pip install -r requirements.txt
uvicorn backend.main:app --reload
```

The first model call downloads weights to the local Hugging Face cache. Inference runs locally. Endpoints:

SAM 3 access is gated by Meta. After reviewing and accepting the model terms, authenticate locally with `hf auth login` before the first `/run` call. Keep the Hugging Face token out of source control.

- `GET /health` — model loading state.
- `GET /tasks` — task and model catalog.
- `POST /plan` — multipart form field `query`; returns the selected task graph without loading weights.
- `POST /run` — multipart form fields `query` and `image`; executes the graph and returns per-task outputs and timings.

## Evaluation and CI

The evaluation runner accepts a JSONL use-case suite maintained by project contributors. Each case pairs an image and query with its expected task set and measurable output checks. Supported checks include object-box IoU, mask IoU, OCR text, caption terms, relative-depth ordering, and a task-count budget. The repo intentionally ships no benchmark queries or expected answers yet; these should come from real use cases.

Once `evals/cases.jsonl` is added, CI validates its schema. Model-free unit tests run on every pull request. The workflow also supports an opt-in real-model job on a self-hosted GPU runner; add an `HF_TOKEN` repository secret after accepting the gated SAM 3 terms. Real model evaluation can also run locally with:

```bash
python evals/evaluator.py evals/cases.jsonl --base-dir .
```

This downloads and executes local models, so the first run needs network access to the model host and sufficient RAM/VRAM. Store test images and masks under the repository or a documented local dataset path; do not put private user images in CI fixtures.

## Current scope and limitations

- The planner is a deterministic, inspectable first version; the task graph and model adapters are replaceable so a learned decision model can be evaluated later.
- SAM 3 accepts short concept prompts; complex relational queries may need VLM planning or task decomposition.
- Depth Anything 3 Small estimates relative depth, not metric distance.
- CI unit tests exercise planning, graph dependencies, failure propagation, and evaluation logic without downloading model weights. Use-case scoring is enabled when the project suite is added.

See [the architecture and roadmap](docs/architecture.md) and [the evaluation case format](evals/README.md).
