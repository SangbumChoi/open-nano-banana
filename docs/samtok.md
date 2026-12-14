# SAMTok-v2 local profile

The optional `samtok` profile uses **MSALabPKU/SAMTok-v2-4B** for visual answers,
OCR and referring/generalized segmentation, plus the released
**MSALabPKU/SAMTok-v2-Tokenizer** to decode generated region tokens into masks.
Depth Anything 3 Small remains an auxiliary depth adapter for spatial queries.
The compact Qwen3.5 + SAM3 profile stays independently selectable.

## Setup on this Mac

Prepare the two environments with `run-local.sh`, then stop the application
server before the memory-intensive model conversion. Run:

```sh
sh scripts/setup_samtok.sh
sh run-local.sh
```

The setup script checks out a pinned official SAMTok source commit and its SAM2
submodule, installs the local tokenizer implementation, downloads pinned official
weights, and converts the VLM locally with MLX-VLM 0.8.4 to affine 4bit / group
size 64. It verifies all **4,098 region tokens** survived conversion and writes
`models/SAMTok-v2-4B-4bit/conversion.json` only on success. This is a local
quantized derivative, not an official prequantized checkpoint or a claim of
full-precision quality equivalence. No remote-code loading or model upload is
used.

Original downloads are about **12.7 GB** (VLM + region tokenizer), plus the local
MLX conversion. The separate `sam2.1_hiera_large.pt` is unnecessary: the released
region tokenizer contains the complete saved model state. Source and weights
under `models/` are ignored by Git. Upstream uses Apache-2.0; weights are not
redistributed by this repository.

## Run

Select **SAMTok-v2-4B** on the main upload page, enter a query and run the local
pipeline. Referring expressions such as “the cat on the left” are preserved.
SAMTok mask rows show **VLM mask · unscored**, not fabricated confidence values.

The API supports `profile=samtok` on multipart `POST /plan` and `POST /run`, and
on `GET /tasks?profile=samtok`. `GET /profiles` exposes readiness, checkpoint,
quantization, codec and the latest generation allocator metrics.

Examples:

- `Describe this image in one sentence.`
- `Read all visible text. Return only the transcription.`
- `Segment the cat on the left.`
- `Segment all cats.`
- `Which ball is nearest?` — generated regions → DA3 depth → SAMTok answer.

The existing `/compare` feedback controller requires detector confidence scores
and remains compact-profile-only. A SAMTok request there is rejected explicitly;
it never silently switches back to SAM3/Qwen. Use the paired evaluation below to
compare runtime profiles.

## Validation

```sh
.venv/bin/python evals/samtok_profile.py
```

This records both profiles on the same prompts, saving raw JSON, lossless masks,
point checks, OCR text checks, elapsed time and available generation metrics in
`comparisons/samtok/`. It records failures and continues across cases. Read the
case results rather than interpreting process completion as a complete pass.

The image fixtures are a soccer photo already in the repository and the public
[Hugging Face documentation cat image](https://huggingface.co/datasets/huggingface/documentation-images/blob/main/coco_sample.png).
These demo fixtures are not a held-out benchmark. Point checks are not full mask
IoU. First model loads are included in timings. MLX peak memory is the worker's
allocator peak in GB, not total system RAM or combined PyTorch + MLX peak.

Dense grounded captioning, region captioning with encoded prompts and multi-turn
region references are not covered by this initial API profile. SAMTok's full
capabilities are documented by [the official project](https://github.com/Multimedia-Semantic-Analytics-Lab/SAMTok-v2).

## Reusing masks as editable object layers

Each result mask has a **Download transparent PNG** control. It preserves original
object RGB pixels and combines original alpha with the predicted mask; it does
not redraw or regenerate the object. The output keeps the processed image's
coordinate frame and can be stacked in an image editor. Changing the input image
or model profile clears old results, preventing masks from being applied to a
new image accidentally. JPEG EXIF orientation is applied on the server to match
the browser preview.

This small workflow follows the object segmentation / selective-editing direction
in the supplied [Nano Banana 3 video, 6:47](https://www.youtube.com/watch?v=U-h2B8L5haQ&t=407s).
It is not SVG reconstruction, editable text recovery, background inpainting or
Nano Banana-equivalent image generation. Those require separate implementations.
