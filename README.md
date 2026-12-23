# open-nano-banana

An open-source library for composing a small set of local vision models into image and video workflows. A query selects only the required tasks; each task returns structured results that downstream tasks can reuse. The model set is selected for strong performance under an 8B-parameter ceiling, then will be compared on use cases contributed to the evaluation suite.

## Execution graph

[![Studio, task API, local inference and offline evaluation paths](docs/architecture.svg)](docs/architecture.md)

Orange arrows show quality checks, bounded retries and repeated processing.

[Architecture guide](docs/architecture.md) · [Full-size PNG](docs/architecture.png) · [SDK and CLI](docs/inference.md)

## Automatic quality feedback

| [Factory](docs/feedback/m1.mp4) | [Soldering](docs/feedback/solder.mp4) | [Robotics](docs/feedback/robotics.mp4) |
|---|---|---|
| [![Factory retry](docs/feedback/m1.jpg)](docs/feedback/m1.mp4) | [![Wire retry](docs/feedback/solder.jpg)](docs/feedback/solder.mp4) | [![Gripper retry](docs/feedback/robotics.jpg)](docs/feedback/robotics.mp4) |

**Watch 2.33 s in Factory or 14.00 s in Soldering.** Gold marks accepted retries.
The scene controller checks missing or unstable masks, changes prompts or
preprocessing, and makes at most one extra SAM call per input. It accepted
changes on 61 of 228 retried inputs. Wire coverage rose from 277 to 326
frames including optical flow. Factory gaps fell by one and long-absence
identity scores were unchanged.

```sh
python -m inference scene clip.mp4 --target finger --target wire --out outputs/review
```

[SDK and CLI](docs/inference.md#automatic-scene-feedback) · [Feedback decisions, CI and media credits](docs/feedback/README.md)

## SAM 3 Video and temporal memory

| [Bottling line · 63.64 s](docs/memory/factory.mp4) | [Fingers, wire and resistors · 26.97 s](docs/memory/solder.mp4) |
|---|---|
| [![Geometry baseline, memory and scene masks](docs/memory/factory.jpg)](docs/memory/factory.mp4) | [![Soldering session IDs and temporal IDs](docs/memory/solder.jpg)](docs/memory/solder.mp4) |

In the English factory comparison, watch **44.89 s** for bottle 48.
Memory adds **65 estimates** to the geometry baseline, leaving **417**
positions unresolved. Only direct observations count. On 419 simulated
long absences, correct links rose from 20 to **54** and wrong links from
one to two. The shifted test produced eight wrong links. Physical totals
remain unverified.

Both exports cover every frame. SAM 3 runs every 12 frames and at the
end. Bidirectional flow fills supported intervals. Run
`python -m evals.geometry_pipeline --all-ci --memory` after
[setup](docs/memory/README.md#reproduce).
[Results, limitations and media credits](docs/memory/README.md)

## Geometry-aware tracking in Studio

[![English comparison of appearance tracking, geometry-aware tracking, DA3 Large depth and RGB surface normals](docs/geometry/preview.jpg)](docs/geometry/geometry.mp4)

[Full English comparison](docs/geometry/geometry.mp4) · [Studio player](http://127.0.0.1:8000/geometry.html) · [CI results and model sources](docs/geometry/README.md)

Watch **32.34 s** for the additional estimate of bottle 35. Across 1,310
frames, DA3 Large 1.1 and an independent DINOv2 normal estimator recovered
234 of 716 missing positions, up from 227 with appearance and motion.
This baseline leaves 482 positions blank. Only green observations count.
The simulated 20–50 frame outages produced 20 correct links and one wrong
link across 419 opportunities. Most long outages still break identity.

Open **Video tracking → Geometry** on the local server to scrub the recording,
blend depth or normals with RGB, inspect IDs, or compare the two depth
models in **CI gallery**. Run `python -m evals.geometry_pipeline --all-ci`
for fresh local evaluation after [setup](docs/geometry/README.md#reproduce).

## Previous bottling comparison · motion and appearance Re-ID

[![English comparison of short-window tracking and recovered bottle positions](docs/verified/preview.jpg)](docs/verified/verified.mp4)

[Full English demo](docs/verified/verified.mp4) · [Method and CI results](docs/verified/README.md) · [Per-frame counts](docs/verified/verified.csv)

At **32.68 s**, compare bottles 33 and 34. Across 1,310 frames the updated
tracker recovered 55 more positions, leaving **489 of 716** unresolved.
It matched 432 of 480 withheld boxes at IoU ≥ 0.5. Blue estimates never
enter the count. All frames passed ID, mask and overlapping-box checks.

The sidebar shows simulated 40-frame outages, including a wrong link at
46 s. Most long gaps remain unlinked. Counts describe visible observations
per frame, not unique physical bottles across the recording.

Run `python -m evals.bottle_pipeline` to repeat inference from the source video.

## Full-length video tracking and counting

[English demos, frame counts, ID trajectories and verification](docs/full/README.md)

[![24 numbered drones in the full-length tracking export](docs/full/formation.jpg)](docs/full/d0.mp4)

| Recording | Frames processed | Detector |
|---|---:|---|
| [Manufacturing line](docs/full/m1.mp4) | 1,310 / 1,310 | YOLO11n + Grounding DINO Tiny |
| [Multi-drone flight](docs/full/d0.mp4) | 8,916 / 8,916 | Drone YOLO11n + stage light markers |
| [Aerial traffic across the whole frame](docs/full/p0.mp4) | 937 / 937 | VisDrone YOLO26s |

The full-length runner processes every decoded frame. It counts distinct
observed IDs per frame and leaves missed detections empty. IDs are local
to a continuous shot. Cuts, occlusions and re-entry prevent a verified
count of unique physical objects across an entire recording.

Run `python -m evals.full_loop all` for fresh inference after
[setup](docs/full/README.md#reproduce). Check the published counts with
`python -m evals.check_full_exports` using only Python 3.12.

## Studio video demos

[Watch the full English demo (MP4)](docs/demos/studio.mp4) or choose a clip below.
The preview shows actual Molmo3 tracks and SAM 3 masks. Playback is paced for
review, and the Studio clock shows the original video time.

[![Studio tracking a pot, a running dog, a kettle and a robot gripper](docs/demos/preview.gif)](docs/demos/studio.mp4)

| Domain | Watch the clip | What to look for |
|---|---|---|
| Manufacturing | [Bottling line](docs/demos/bottling.mp4) | See how a fifth bottle is recovered behind the machinery. |
| Drone tracking | [Flight training](docs/demos/drone.mp4) | Follow one drone through descent and ascent. |
| Aerial traffic | [Chicago interchange](docs/demos/traffic.mp4) | Count three cars inside the highlighted road segment and isolate one ID. |
| Robotics | [Pick and place](docs/demos/robotics.mp4) | Turn on masks and trails, then isolate the blue pot. |
| Animal motion | [Dog in motion](docs/demos/dog.mp4) | Follow the dog as it turns and jumps. |
| Everyday activities | [Pouring coffee](docs/demos/coffee.mp4) | Compare the moving kettle with the blue mug. |
| Food preparation | [Making matcha](docs/demos/matcha.mp4) | Switch from the overhead view to the individual gripper jaws on the wrist camera. |
| Developer workflow | [Offline CLI result](docs/demos/cli-pick.mp4) | Scrub a local MP4 export starting one second into the recording. |

[Watch the English tracking and counting demo](docs/demos/counting.mp4) · [Frame-level results](docs/demos/counts.json)

Across 21 sampled frames, Molmo3 returned 54 of 55 expected observations.
Optical flow and a new SAM 3 mask recovered the partially hidden bottle in
the last sample. Counts cover the displayed windows and crops only.
[Video sources, sampling and reproduction commands](docs/demos/README.md)

## CLI and Python SDK

[Install and run local inference](docs/inference.md) on your own images and videos.
From the repository root, run these commands after setup.

```sh
python -m inference image photo.jpg --question 'What objects are visible?'
python -m inference video clip.mp4 --target 'the robot gripper' --out outputs/my-clip
```

Open `outputs/my-clip/review.html` offline or read `tracks.json` in your application.
Video inference defaults to the first four seconds at two samples per second.
Use `--start`, `--duration` and `--fps` to choose the window.

## Video tracking in Studio

Choose **Video tracking** in the Studio menu or open
[the local player](http://127.0.0.1:8000/tracking.html). Scrub by source
frame, step between samples, or play at the sampling rate. Toggle boxes,
masks and trails separately. Select an object in the list or click its box
to isolate the track. Select it again to restore all tracks.

| Source | Window from file start | Targets | Motion check |
|---|---|---|---|
| [UCSD pick and place](https://huggingface.co/datasets/lerobot/ucsd_pick_and_place_dataset) | 0–6 s, 2 fps | Blue pot and gripper | Both travel right, gripper above pot |
| [Matcha overhead](https://huggingface.co/datasets/SIGRoboticsUIUC/matcha-making-final-dataset) | 0–16 s, 1 fps | Right gripper and central bowl | Gripper approaches bowl |
| [Matcha left wrist](https://huggingface.co/datasets/SIGRoboticsUIUC/matcha-making-final-dataset) | 0–4 s, 2 fps | Two gripper fingers | Left and right identities stay ordered |

The [source manifest](evals/references.json) pins the original videos and
checksums. See [reference notes](evals/REFERENCES.md) for camera paths,
licenses, frame QA and the three pending Roboflow image exports.

### Reproduce the video checks

Install the backend dependencies, use Transformers 5.27.1 and authenticate
with Hugging Face using an account with access to facebook/sam3. The first
run needs network access for missing models and videos. For the browser
check install Node.js and Chromium through Playwright.

```sh
python -m pip install -r backend/requirements.txt transformers==5.27.1
npm ci --prefix evals/dci --ignore-scripts
(cd evals/dci && npx playwright install chromium)
python -m evals.video_e2e
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

The loop verifies source bytes and runs new inference for frame QA and
tracking. [Molmo3-4B](https://huggingface.co/allenai/Molmo3-4B) emits
timestamped points and IDs for each target prompt. IDs are scoped by target.
SAM 3 uses these points and the other targets as negative prompts. Boxes
enclose the connected mask containing the point. Trails join successive
observations without filling gaps. Missing masks show as points only.

Open `outputs/tracking/review.html` for the portable player or read
`outputs/tracking/audit.json` for per-target support and displacement.
The tests check identity, mask containment, motion and browser controls.
These short windows have no pixel-level ground truth. Gripper masks can
include part of the arm or just one finger. Tracking does not run over the
entire recording. Generated frames, videos and weights stay outside Git.

## Studio

Run `sh run-local.sh` and open http://127.0.0.1:8000/. The citrus example uses
saved SAMTok predictions with shortened names. New uploads run local detection and
text extraction. Studio prefers SAMTok when prepared and otherwise starts with
Compact. Choose the profile before uploading, or use Detect layers again to
rebuild from the original. Export edits before rebuilding.

Hover to see a mask, drag to move, and double-click a title to edit. Ask one
question or request one change per prompt. Try “Make the can mint green”.
The editable SVG embeds photo cutouts and typesets recovered text with an
approximate font. PNG preserves unedited lettering. Edits stay in the tab.

The Studio API uses multipart POST /studio/import and /studio/query. A bounded
GrabCut pass refines instance contours. Overlapping image patches and local
inpainting estimate the hidden background. Cast shadows, reflections, hair and
large missing surfaces can show seams. Generative replacement is unavailable.
Run `.venv/bin/python evals/studio_profile.py` against the local server to
check model routing and reconstruction on two fixtures. The [initial API
report](comparisons/studio/report.json) predates the final boundary refinement.

## Current local model profile (2026-12-12)

The active runtime uses **Qwen3.5-4B** for VLM routing, visual answers, OCR,
and synthesis; **SAM 3** for text-prompted masks/boxes; **Depth Anything 3 Small**
for relative depth. This preserves the original model-composition design and
8B-per-model ceiling. It does not use the old BLIP / EasyOCR / Mask2Former /
Grounding DINO / Depth Anything V2 demo pool.

On this Apple Silicon Mac, `sh run-local.sh` uses the same Qwen3.5-4B architecture
in the explicitly identified `mlx-community/Qwen3.5-4B-4bit` checkpoint via MLX.
Quantization is a runtime choice, not a claim of identical full-precision quality.
The worker runs in `.venv-vlm` (NumPy 2) while SAM 3/DA3 run in `.venv`
(NumPy 1), communicating only through local stdin/stdout. The startup script
prepares both environments. DA3 optional 3D exporters are patched to load lazily
on macOS, avoiding an eager OpenMP conflict without changing model computation.
Other platforms use the official `Qwen/Qwen3.5-4B` weights through Transformers.
`VLM_BACKEND=transformers` selects that path explicitly. `VLM_MODEL_ID` can select
a separate benchmark model; the catalog and health response expose its identity.

Open http://127.0.0.1:8000/pipeline.html for the deterministic task graph and
http://127.0.0.1:8000/compare.html for VLM routing, tool feedback and final answers.
Historical saved previews are still labeled with the models that produced them;
they are not evidence from the upgraded model. Run live inference for new outputs.

`/health` reports the logical VLM, actual runtime checkpoint/backend, specialist
device and loaded model keys. SAM 3 terms/access must already be granted. Tokens
are read locally; no secrets are written to reports or source files.

SAMTok-v2 is available as an opt-in runtime profile. See
[the SAMTok setup and validation guide](docs/samtok.md). It does not silently
replace the compact profile. Its generated masks are explicitly unscored.

## Model strategy

The first model profile keeps the pool small:

| Role | Model | Why it is here |
| --- | --- | --- |
| Text-prompted object localization and segmentation | [SAM 3](https://huggingface.co/facebook/sam3) | One model returns boxes and masks for open-vocabulary concept prompts, avoiding separate detector and mask models. Meta reports a 2× gain over prior systems on its SA-Co promptable concept segmentation benchmark. |
| Visual reasoning, OCR, and final answers | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | The current 4B multimodal VLM covers several language-guided tasks; the model card lists Apache-2.0 and describes OCR and spatial reasoning capabilities. |
| Relative depth | [Depth Anything 3 Small](https://huggingface.co/depth-anything/DA3-SMALL) | An 80M-parameter model adds relative-depth estimates only for spatial queries. |

These are starting candidates, not an assertion that every model is best for every use case. The use-case suite should show where each model helps, whether a composition beats a simpler path, and when a task should be removed. SAM 3 weights are gated by the model provider and use Meta's SAM License; users need to review and accept its terms before loading weights. The library does not redistribute model weights.

### Selectable unified-model profile: SAMTok-v2

[SAMTok-v2](https://github.com/Multimedia-Semantic-Analytics-Lab/SAMTok-v2) is a strong candidate for the next comparison: its 0.8B, 2B, and 4B variants combine referring segmentation, region captioning, dense grounded captioning, and VQA in one Qwen3.5-based checkpoint. The project reports that the 4B model is close to its Qwen3.5-4B backbone on general VQA while adding region and mask capabilities. It is Apache-2.0 and provides a separate SAMTok-v2 tokenizer for converting region tokens to masks.

SAMTok-v2-4B is now a selectable local runtime profile using a verified MLX
conversion and the official region tokenizer. The fixture comparison passed 6/7
checks, versus 5/7 for the compact workflow; this is not a general benchmark
ranking. The small marker remained a SAMTok failure. See
[the full results](comparisons/samtok/README.md) and
[setup instructions](docs/samtok.md). The compact profile stays the default until
broader user-authored evaluations justify changing it. 0.8B/2B variants have not
been evaluated here.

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

## Compare prompts with local LLM routing

Open [/compare.html](http://127.0.0.1:8000/compare.html) after starting uvicorn.
Run one prompt, all ten, or upload another image. POST /compare accepts multipart
image and query fields and an optional baseline=true for an independent answer.
The original /run and /plan paths retain deterministic routing for regression comparisons.

The optional GGUF router infers intent and selects tools. A visual router
takes over when the small model is unavailable or returns an invalid plan.
The direct baseline runs independently when requested. Select the soccer card
and run the example prompts sequentially to compare traces for one photo.
Saved predictions on that card predate the new controller.

Run python -m evals.compare for per-case JSON in comparisons/. The manual GPU
workflow uploads these reports, including failures. Ground truth is optional for
comparison. The separate scored suite still uses evals/cases.jsonl.

The saved preview uses Qwen3-VL-4B-Instruct on CPU with Transformers 4.57.3,
long side capped at 320 pixels, greedy decoding and a batch of ten. It records
the raw router output before the request rules and an independent direct answer
(up to 90 generated tokens). These are ungraded model predictions. Proposed
targets can come from the question itself and do not establish detection.


## English routing and intermediate review

Open /compare.html for the ten original English prompts, router decisions, per-instance
overlays and saved direct answers. Install llama-cpp-python and set ROUTER_GGUF to
the local Qwen/Qwen3-0.6B-GGUF file Qwen3-0.6B-Q8_0.gguf to enable text routing.
Without this file or on inference failure the existing image-aware router runs.
The legacy /plan and /run endpoints keep deterministic routing.

Each live step records its input step IDs, reason, latency and intermediate
output. The controller caps traces at 32 calls and applies at most one retry per
operation. The LLM proposes the initial plan. Quality checks decide subsequent
calls. Inspect actual calls separately from the proposed plan.

```mermaid
flowchart TD
    Q[Image and English request] --> R[Infer goal and tools]
    R --> S[Segment instances]
    R --> P[Human pose]
    R --> D[Relative depth]
    R --> O[OCR]
    S -->|Weak or empty| V[Visual target refinement]
    V --> S2[Segment again at lower threshold]
    S2 --> M[Retain best valid masks]
    S -->|Confident| M
    P -->|No usable skeleton| C[Get person masks and crop boxes]
    C --> P2[Estimate pose on crops]
    M -->|Requested color change| E[Masked tint]
    E -->|Weak change| E2[Reapply stronger tint to original]
    D -->|Nonflat and requested| N[Approximate normals]
    O -->|Blank| O2[Increase contrast and transcribe]
    M --> A[Answer with evidence and warnings]
    E --> A
    E2 --> A
    N --> A
    D --> A
    P --> A
    P2 --> A
    O --> A
    O2 --> A
    R -->|Plain question| A
```

Install torchvision matching torch for COCO Keypoint R-CNN. Weights download on
first use. Five joints with logits above 2 on one accepted person stop the pose
retry. At most six crops are processed. Normals use the normalized 8-bit depth
preview and screen-space gradients, with no camera calibration. Recolor applies
to all confident masks for selected concepts. Specify a CSS color. This is a
local tint, with no inpainting or object replacement. Verify the intermediate
mask before using an edit. Weak edits and changes outside the mask are flagged.
The retry keeps the same edit target. Errors remain visible for manual review.

The original task lists are provisional. On these ten prompts the rules matched
10/10 task sets after earlier tuning on the same prompts. The 0.6B model requested
OCR zero times and the raw 4B router requested it ten times. Three prompts expect
OCR. The small model extracted cables missed by the visual router but also returned
instruction fragments. Text routing saves a visual pass on explicit queries and
adds a separate checkpoint. Visual grounding can recover implicit targets.
A supervised multi-label classifier could reduce latency for stable tasks but
needs held-out labels, especially depth and negative cases, and separate target extraction.
No such classifier has been trained. Reproduce the raw comparison with python -m evals.routes.

Live SAM 3 retries once at 0.25 instead of 0.35 if masks are absent, invalid or
below 0.5 confidence. Retain the attempt with the highest valid score, breaking
ties by instance count. Empty OCR gets one focused retry. Flat depth is flagged
and excluded. Confidence does not measure accuracy.

Saved masks are an independent fixed-class baseline. Run python -m evals.instances
with the path to Kalray/yolov8n-seg yolov8n-seg.optimized.onnx using onnxruntime
and opencv-python-headless. A 480px square input retries at 640 if no detection
reaches 0.6. Review both attempts. Polygon previews approximate mask boundaries.
The model mistakes the jewelry display for a book and cannot resolve cable runs.
SAM 3 and DA3 have no saved results here. Use annotated masks to measure IoU.

[Run the DCI scene replay and extract OCR components by grid](evals/dci/README.md)
