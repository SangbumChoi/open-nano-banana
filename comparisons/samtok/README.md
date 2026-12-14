# SAMTok-v2-4B local comparison results

Actual weights were executed on this Mac. SAMTok uses a locally converted MLX
4bit model with the official region tokenizer on MPS. Eligible layers are 4bit;
other floating-point layers remain, giving the converter-reported average of
5.240 bits per weight. This is a quantized derivative, not a full-precision run.

## Fixture checks

| Check | SAMTok profile | Compact profile |
| --- | --- | --- |
| Soccer image description | Pass | Pass |
| Exact OCR text | Pass | Pass |
| One left cat; right excluded | Pass · 1 masks | Fail · 2 masks |
| Exactly two cat masks | Pass · 2 masks | Fail · 3 masks |
| Annotated ball point | Pass · 1 masks | Pass · 5 masks |
| Annotated marker point | Fail · 0 masks | Pass · 4 masks |
| Regions → depth → answer | Pass | Pass |

**Summary: SAMTok 6/7 checks; compact 5/7 checks.**

SAMTok correctly distinguished the left cat and returned two separate cats for
“all cats.” The compact pipeline returned both cats for the left-only request
and three masks (including a union) for the all-cats request. SAMTok reported no
such object for the small training cone; the compact path included the marker
point among four proposed masks. Ball/marker checks test target-point inclusion
and exclusion of the other annotation, not an exact instance count or full IoU.

## Confirmed end-to-end path

Browser file chooser upload → select SAMTok → referring segmentation → unscored
predicted mask → transparent PNG download passed. The exported
[left-cat-layer.png](left-cat-layer.png) has the original 640 × 480 frame,
opaque pixels at the left-cat annotation and transparent pixels at the right cat.
RGB values in fully opaque pixels match the original image exactly. Browser
error log was empty; narrow layout was inspected with no horizontal overflow.

## Codec sanity checks

The released region codec ran on MPS with float32 model parameters. Its box
prompt selected the left cat. Encoding and decoding a SAM3-predicted ball mask
gave IoU **0.7214** against that prediction, with the ball point retained. This
is codec reconstruction agreement against a model prediction, not ground-truth
scene segmentation accuracy. See [codec-report.json](codec-report.json).

## Reproduce

```sh
sh scripts/setup_samtok.sh
sh run-local.sh
.venv/bin/python evals/samtok_profile.py
```

32 model-free tests also passed. [report.json](report.json) includes raw output
file references, per-case timing, quantization provenance and generation memory
metrics. Each profile/case JSON retains actual task outputs and traces.

## Interpretation limits

These are example fixtures, not a held-out benchmark. Different model-specific
prompts/processors and resolutions are used; the result compares whole workflows,
not isolated checkpoint accuracy. Initial model/codec loads are included in
request timings, so the times are not a controlled speed ranking. MLX peak
memory excludes the separate PyTorch codec/SAM3 process allocations.

The initial marker response was categorized as malformed output because the
absence parser did not recognize “no such object.” The parser now treats that
as an empty detection result. The marker point check still fails; the original
[response](samtok-marker-before-absence-parser.json) is retained.

Object cutout exports follow the supplied [video’s segmentation/selective-editing
workflow](https://www.youtube.com/watch?v=U-h2B8L5haQ&t=407s). SVG text recovery
and generative inpainting are not implemented by this profile.
