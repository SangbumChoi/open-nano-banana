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

## Incoming example domains

The initial photo set spans several tasks. Use it to shape coverage; do not treat these descriptions as expected answers until the user supplies or confirms the target facts and annotations.

| Example | Shared checks | Domain-specific checks to prepare |
| --- | --- | --- |
| Food bowl | Identify visible items; localize requested objects | Ingredient/ topping labels (e.g. bacon, cheese, mushrooms), ingredient masks, recipe/how-to answer grounded in the identified dish; optional edit request such as changing one ingredient's color |
| Subway station infrastructure | Scene and text understanding | Detect cable/pipeline runs and line/route features; read station or line signs; preserve spatial relations between cable bundles, platform, and signage |
| Jewelry display | Detect and distinguish object types | Ring vs necklace/earrings classification, per-item masks, visual material/color/texture attributes, compare visible items by price only when a supplied catalog or price source exists, read brand labels |
| Yeonhui-dong cafe storefront | OCR, sign localization, Korean/Latin name normalization | Resolve the business to a map/place record; retrieve address and official/social links only from a configured search/maps source, and score the match against an owner-provided reference record |
| Korean street food | Multi-object recognition and segmentation | Identify tteokbokki, sundae, skewers, and fried foods; count or localize items; distinguish visually similar dishes when the reference labels are supplied |
| Car damage | Vehicle-part detection and localization | Segment scratch/dent regions, identify affected component (bumper, door, fender), describe damage type/severity, recognize make/model only when visible evidence supports it |
| Traditional clothing exhibit | Object/part recognition and OCR | Identify garment components and likely cultural origin/period using a curated knowledge record; allow edits scoped to selected garment parts |
| High-contrast concept-car image | Robust scene understanding | Handle exposure/contrast distortion; detect car silhouette and visible design features; avoid overconfident make/model identification from ambiguous imagery |
| Monochrome city scene | Recognition under grayscale/style variation | Identify landmarks/objects and preserve relative layout; color/style edits can be judged only with a defined target or reference image |
| Soccer training scene | Person/object detection and segmentation | Locate players and ball; classify action/pose and player-ball relations; video tracking is out of scope for a still image |

Every curated case should include a natural-language query and a small set of observable expected outputs. Shared CI checks should cover planner task selection, grounded object localization/masks, OCR where text is present, answer support, and task budget. Add specialized checks only when reference labels exist. For factual lookups such as prices, venue identity, addresses, or social accounts, store a timestamped reference record and evaluate retrieval separately from visual recognition; the local-only model CI must not depend on live Google Maps or Instagram responses. Image edits need their own reference-based or human-rated evaluation and should not be marked as passing from text similarity alone.

Candidate check types beyond the current evaluator include `class_label`, `attribute_match`, `relation_match`, `count_match`, `component_match`, and `reference_lookup`. Add them only alongside deterministic annotations and unit-tested scoring rules. For generated edits, retain the source image, edit prompt, expected target region/attribute, and a human-reviewed outcome rubric.

Run schema validation without loading models:

```bash
python evals/evaluator.py evals/cases.jsonl --base-dir . --validate-only
```

Run local model evaluation:

```bash
python evals/evaluator.py evals/cases.jsonl --base-dir .
```

Keep personal or confidential images out of committed CI fixtures. Add a data-source and license note when a case uses externally sourced material.

The current user-provided photo inputs and task prompts are in `domain_images/` and `domain_examples.json`. This is an input-only comparison set: `checks_pending` names the annotations still needed before numeric quality scores are meaningful. Keep the original photos in this folder; do not include personal or externally sourced images without contributor authorization and a license/source note. External lookups (maps, prices, social profiles) require frozen reference records to make results reproducible.
