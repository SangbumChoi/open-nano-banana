# Evaluation case format

Add contributor-authored examples to `cases.jsonl` after curating the query, image, and annotations. Each non-empty line is one JSON case. The current repository intentionally contains no benchmark prompts or expected outputs.

```json
{
  "id": "stable-case-id",
  "image": "path/to/image.png",
  "query": "natural language request written by the contributor",
  "expected_tasks": ["regions", "ocr"],
  "max_tasks": 2,
  "checks": [
    {"type": "grounding_iou", "label": "target", "box": [0, 0, 10, 10], "min_iou": 0.5},
    {"type": "mask_iou", "label": "target", "mask": "path/to/mask.png", "min_iou": 0.5},
    {"type": "ocr_contains", "text": "expected visible text"},
    {"type": "caption_contains", "terms": ["expected", "concepts"]},
    {"type": "depth_order", "near_index": 0, "far_index": 1}
  ]
}
```

This is a field-format illustration only, not a benchmark item. Image and mask paths are resolved from the `--base-dir` supplied to `evals/evaluator.py`. `mask` is resolved relative to the image's directory. Grounding and masks use pixel `xyxy` coordinates in the original image. `depth_order` indexes the SAM 3 region list, starting at zero; the depth check compares mean relative depth, where a smaller value indicates a nearer region.

Run schema validation without loading models:

```bash
python evals/evaluator.py evals/cases.jsonl --base-dir . --validate-only
```

Run local model evaluation:

```bash
python evals/evaluator.py evals/cases.jsonl --base-dir .
```

Keep personal or confidential images out of committed CI fixtures. Add a data-source and license note when a case uses externally sourced material.
