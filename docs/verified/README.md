# Bottle verification and appearance Re-ID

[Watch the English comparison](verified.mp4) · [Frame IDs](verified.csv) · [Boxes and evidence](verified.jsonl.gz) · [Metrics](metrics.json)

The left view shows the original tracker. Red boxes are rejected segments.
The right view shows retained observations in green and estimated positions in blue.
A fill means a one-to-one FastSAM-S mask matched the box. Only green IDs count.
At **32.82 seconds** (zero-based frame 675), compare the tank and steel assembly
with the estimated location of bottle 36. At **34.23 seconds**, inspect the
metal components at the lower edge.

## Fresh run

The repository ran YOLO11n, Grounding DINO Tiny and FastSAM-S on all 1,310 decoded
frames. SigLIP 2 embedded 5,106 crops across the main and dropout passes.
The two views use the same fresh detector output. No published tracks were
used for inference. Models and original media can be reused between runs.

| Measure | Before | After |
|---|---:|---:|
| Tracked observations | 3,301 | 2,944 |
| Machine review points retained | 9 / 9 | 0 / 9 |
| Bottle review points retained | 50 / 50 | 49 / 50 |
| Positions estimated on retained tracks | 153 with motion | 172 with Re-ID |
| Gaps completely filled on retained tracks | 95 / 260 | 98 / 260 |
| Withheld boxes recovered at IoU ≥ 0.5 | 378 / 480 | 406 / 480 |

The first three rows compare raw tracking and semantic filtering. The
[review points](../../evals/bottle_review_points.json) are hand-selected
midpoint crops from an earlier run, matched by frame and IoU ≥ 0.5 in source
pixels. They are a small development sample. The filter removed one reviewed
blue-capped bottle. The 357 removed observations include uncertain objects.

The last three rows compare motion and template matching with appearance-assisted
recovery on the same retained population. Of 716 missing object positions inside
75 retained segments, 544 remain unresolved. Of 172 estimates, 111 used optical
flow, 8 used templates and 53 used a search crop. Only 33 matched a mask.
The initial 98 segments had 348 gaps, including gaps on rejected tracks.
Excluding a segment does not count as filling its gaps.

For the dropout test, hide observations at indices divisible by five, regenerate
proposals from the surrounding observations and score against the hidden boxes
when both neighbors survive filtering. Motion proposed 381 boxes and Re-ID
proposed 409. A separate test hides just the current ID and queries nearby
tracks with the visible box and embedding. It recovered 478 of 483 tracker
IDs and abstained five times. Both tests use the original tracker as a proxy.
Its association already saw the full video. Neither test establishes ground-truth
physical identity or an exact number of bottles.

## Decision rules

1. Embed padded crops at 224 × 224 with [SigLIP 2 Base](https://huggingface.co/google/siglip2-base-patch16-224/tree/75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2).
   Keep segments whose median best bottle similarity exceeds the best competing
   machine or background score by more than 0.005. Per-frame drift within
   an accepted segment can still survive.
2. For gaps of up to 13 missing frames, compare the current crop to both
   anchors using 768-dimensional unit vectors. Require cosine ≥ 0.78, IoU ≥ 0.2
   and an unambiguous best ID. Reject conflicts with visible bottles.
   Search crops require cosine ≥ 0.90 with a mask or ≥ 0.95 without one.
   All estimates need positive current-frame bottle evidence.
3. Separate segments can join only with mutual endpoint matches, spatial overlap
   and cosine ≥ 0.90 within 14 frames. No additional joins passed on this video.
   Re-ID here supports short gaps within existing tracks. This offline method
   uses future frames and cannot guarantee identity after a long occlusion.

## Reproduce

Install the [video dependencies](../full/README.md#reproduce) and FFmpeg with ffprobe.
Run from the repository root with Python 3.12.

```sh
python -m evals.bottle_pipeline
```

The runner writes to `outputs/verified` by default. Set `BANANA_EVAL_OUT` to
select a separate directory. The compressed JSON lines contain zero-based frames,
source seconds, boxes in 448 × 800 display pixels (x, y, width, height),
original segment IDs, final IDs, semantic margins, evidence type and optional
indices into the locally generated `m1.masks`. The video counter starts at one.
The [earlier motion replay](../bottle-replay.md) uses archived detector output
and a shorter gap window, so its totals use a different population.

## Sources

Video and still adapted from [Olivier Lemoine's bottling line recording](https://commons.wikimedia.org/wiki/File:Cha%C3%AEne_embouteillage_effervescent.ogv).
Scaled, duplicated, annotated and exported without audio under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
[Source hash](../../evals/full_sources.json) · [YOLO weights](../../evals/full_video.py) ·
[Grounding DINO revision](../../evals/full_bottles.py) · [FastSAM-S weights](../../evals/bottle_masks.py) ·
[SigLIP 2 prompts and revision](../../evals/bottle_embedding.py).
