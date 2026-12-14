# Architecture and evaluation plan

## Goal

Turn an image and language query into a small, inspectable task graph. Run task-specific open-weight models locally, pass typed results between tasks, and test whether each model improves real user outcomes. The longer-term research direction is to study how small specialized models and VLMs can compose into broader multimodal and world-model behavior; the current library does not claim to be a world model.

## Runtime flow

```text
image + query
     ↓
query planner → validated task DAG → local model adapters
                                     ↓
                    typed results / reusable image regions
                                     ↓
                           final answer + trace
```

The planner should select a minimal task set. The executor validates dependencies, reuses upstream outputs, records per-node time and errors, and skips only tasks whose prerequisites failed. The current planner is deterministic to keep CI reproducible. The planner interface can later host a learned decision model, with its plans scored against the same use-case suite.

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
