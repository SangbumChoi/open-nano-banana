# Architecture and evaluation plan

## Goal

Turn an image and language query into a small, inspectable task graph. Run task-specific open-weight models locally, pass typed results between tasks, and test whether each model improves real user outcomes. The longer-term research direction is to study how small specialized models and VLMs can compose into broader multimodal and world-model behavior; the current library does not claim to be a world model.

## Execution graph

[![Interactive, local and offline execution paths](architecture.svg)](architecture.png)

Follow the arrows from the input to one of three entry points. Blue covers the server, teal covers local inference, and purple covers offline evaluation. Arrows show data dependencies. Dashed arrows mark optional gap recovery. Orange arrows show repeated steps and quality decisions. Branches show available paths and do not imply concurrent execution.

- **Studio** uses the [scene endpoints](../backend/studio.py) for component selection, text regions and vector export. The [task API](../backend/main.py) exposes planning and execution separately. The diagram follows `/run` through execution. Use `/plan` to stop after planning.
- **Python and CLI** call [inference.py](../inference.py) directly. Image questions return an answer immediately. Only the video branch samples frames, grounds targets, applies masks and optionally recovers gaps. See the [inference guide](inference.md).
- **Offline evaluation** runs through the [pipeline](../evals/geometry_pipeline.py). The [scene tracker](../evals/scene_memory.py) passes mask evidence to the [factory audit](../evals/memory_audit.py). Estimated positions stay out of observed counts. The separate [identity trials](../evals/temporal_memory.py) hide intermediate frames and match anonymous fragments using visible endpoints and their histories.
- **Playback** reads exported tracks and geometry from the server. The [temporal comparisons](memory/README.md) are offline videos. The [geometry viewer](geometry/README.md) uses its own published assets.

[Editable SVG](architecture.svg) · [PNG](architecture.png)

### Quality feedback

The [scene controller](../evals/feedback.py) handles `inference scene` and
the scene part of `geometry_pipeline --feedback`. It examines the first
pass, selects a retry policy, invokes SAM 3 in an isolated session and
retains only qualifying changes. This is a bounded rule-based controller.
The local scene command writes masks and a trace. The evaluation command
also runs two domain-specific feedback paths.

```mermaid
flowchart TD
  B[Fresh first pass] --> Q{Quality check}
  Q -->|Pass| K[Keep original]
  Q -->|Missing class| C[Contrast and targeted prompts]
  Q -->|Unstable mask| M[Mirror input and restore coordinates]
  C --> S[SAM 3 Video retry]
  M --> S
  S --> A{Mask and score gates}
  A -->|Reject| K
  A -->|Accept| U[Update scene]
  K --> T[Record decision]
  U --> T
  T -->|Next anchor| Q
  T -->|End of scene| O[Selected scene and trace]
  B --> F[Factory gaps with visible endpoints]
  F --> P[SAM 3 point prompts]
  P --> V{Shape, overlap and confidence}
  V -->|Pass| E[Estimate only]
  V -->|Fail| X[Leave gap empty]
  B --> D[Drone and traffic gaps]
  D --> R[Mirror and run detector]
  R --> H[Rebuild tracks in both directions]
  H --> G{Fewer gaps and stable IDs?}
  G -->|Yes| Z[Select candidate tracks]
  G -->|No| K2[Restore baseline tracks]
```

The [factory retry](../evals/feedback_points.py) uses automatically
projected points and a separate promptable tracker model. The
[field retry](../evals/feedback_field.py) has a five-percent frame budget.
See [quality gates and results](feedback/README.md).

### What each loop carries forward

| Return edge | State and stopping condition |
|---|---|
| Next edit | Studio recomposes the current layers after a user edit. The user can edit again or export. |
| Next anchor | [SAM 3 Video](../evals/sam_memory.py) processes every twelfth frame by default plus the final frame. Each block of 12 anchors starts a new model session. |
| Next interval | [Scene memory](../evals/scene_memory.py) carries the right anchor forward as the next left anchor. The ID bank retains up to 12 observations per track and expires tracks after 90 frames. Forward and backward flow must agree on ID and box IoU ≥ 0.35 to emit an intermediate mask. Missing evidence leaves a gap. |
| Next cut | [Identity trials](../evals/temporal_memory.py) advance the cut by ten frames for each 20, 30, 40 and 50 frame outage. The audit repeats with a five-frame offset. Each trial scores a fresh assignment. |

## Initial compact model profile

- **SAM 3** handles text-prompted localization and segmentation in one model call. It returns boxes, masks, and scores. This reduces model count compared with pairing a text detector and a separate promptable segmenter. Access is gated and the weights use Meta's SAM License, so it is optional for any deployment that cannot use those terms.
- **Qwen3.5-4B** handles OCR, open-ended visual understanding, and answer synthesis. It is the only generative VLM in the initial pool and is below the 8B cap.
- **Depth Anything 3 Small** (80M parameters, Apache 2.0) runs only when a query needs spatial ordering. Its output is relative depth, not physical distance.

The pool is deliberately short. It is a set of candidates, not a fixed truth: evaluate the user's real image/query cases and compare full composition with simpler runs. Keep a model only when it improves a relevant quality metric enough to justify its latency and memory cost.

### Unified-model candidate: SAMTok-v2

SAMTok-v2 should be included in the next model comparison as a unified alternative to the SAM 3 + Qwen VLM path. Its 0.8B, 2B, and 4B variants combine referring segmentation, region captioning, dense grounded captioning, and VQA; the official implementation uses a separate tokenizer to decode generated region tokens into masks. The upstream project is Apache-2.0 and documents inference through Transformers, but its tokenizer, submodule, and CUDA-oriented setup add integration and deployment requirements.

Do not replace the current adapters based only on paper scores. Benchmark SAMTok-v2-0.8B and -4B against the current composition on the same domain examples, including task quality, latency, peak VRAM, total resident parameters, and CPU feasibility. Keep the current model profile available until those results establish whether the unified model's quality/resource trade-off fits the use cases.

## Task contracts

Each task should declare a stable name, model identifier, input contract, output schema, dependencies, and resource/license metadata. Spatial outputs use pixel-coordinate `xyxy` boxes and record the source image dimensions. Masks are returned as lossless PNG data in the API and compared against annotated masks in evaluation.

Current tasks:

| Task | Output | Upstream input |
| --- | --- | --- |
| `regions` | Per-instance labels, confidence, box, mask | Image and a short text concept |
| `depth` | Relative-depth map and per-region summaries | Image and optional regions |
| `ocr` | Transcribed text, optionally scoped to a region | Image and optional regions |
| `caption` | VLM answer to an image question | Image and query |
| `synthesis` | Grounded response using region and depth evidence | Image and upstream task results |

## CI and real-use-case evaluation

Contributor-authored evaluation cases belong in `evals/cases.jsonl`; the repository does not prescribe the user's query set. One JSON object per line contains:

- a stable case `id`;
- relative `image` path and natural-language `query`;
- `expected_tasks`, to test whether the planner composes the intended models;
- optional `max_tasks`, to penalize model overuse;
- one or more checks tied to annotated outputs.

Supported checks: `grounding_iou` (`label`, `box`, optional `min_iou`), `mask_iou` (`label`, relative `mask` path, optional `min_iou`), `ocr_contains` (`text`), `caption_contains` (`terms`), and `depth_order` (`near_index`, `far_index`). The evaluator reports per-case checks and exits nonzero when any case fails.

Every pull request runs fast model-free tests for planner routing, task dependency flow, error propagation, metrics, and compilation. If a case file is present, CI validates its format. Full model inference is run locally or on a suitably provisioned runner; it is intentionally not a hidden download in the fast CI job.

To measure whether the composition itself helps, case suites should include paired runs or checks for the target model set and a simpler baseline. Track task success, localization/mask quality, OCR quality, latency, and peak memory. A task should be considered useful only when the case suite shows a reproducible gain on the intended use cases.

## Roadmap

1. **Foundation:** stable schemas, compact model catalog, local adapter loading, task graph validation, and reproducible CI.
2. **Use-case suite:** add real, consented images and annotations; measure model contribution and task budget against simple baselines.
3. **Learned planning:** compare a local small VLM decision model with the deterministic planner using plan accuracy, output quality, and cost.
4. **Reuse and fine-tuning:** add feature-level sharing only for compatible models; fine-tune only when the suite reveals a concrete gap and publish reproducible recipes.

## SAMTok local integration update

`profile=samtok` selects SAMTok-v2-4B (local MLX mixed 4bit conversion) for region
generation, OCR, VQA and synthesis, with its official region tokenizer on MPS.
DA3 remains the spatial auxiliary. Both runtime profiles preserve the same DAG
contracts. Generated mask scores are null, and the detector-confidence feedback
controller rejects this profile instead of applying a fictional threshold.

The first fixture comparison and transparent object-layer browser path have run;
see `comparisons/samtok/README.md`. This does not establish general superiority,
full-precision equivalence, dense-grounded-captioning coverage or shared encoder
features across independent requests. The default profile remains compact.
