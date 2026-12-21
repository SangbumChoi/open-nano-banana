# Bottle verification and appearance Re-ID

[Watch the English comparison](verified.mp4) · [Frame counts and IDs](verified.csv) · [Boxes](verified.jsonl.gz) · [Metrics](metrics.json)

The left panel shows short-window Re-ID with rejected machine candidates in red.
The right panel shows the updated tracker. Green boxes count as observations,
blue boxes are estimates and fills show one-to-one FastSAM-S matches. At
**32.68 s** compare IDs 33 and 34. The **40-frame test** in the sidebar
uses a separate simulated outage. Watch a match at 26.4 s and a wrong link
at 46 s. The camera panels retain the original observations during the test.

## Full recording

YOLO11n, Grounding DINO Tiny and FastSAM-S ran on all 1,310 frames from the
source. SigLIP 2 embedded 6,071 crops including dropout and comparison
proposals. Both panels use the same new inference pass. No prior predictions
entered it. Model weights and the source video were reused.

| Measure | Short window | Updated |
|---|---:|---:|
| Estimated positions out of 716 missing | 172 | 227 |
| Unresolved positions | 544 | 489 |
| Completely filled gaps out of 260 | 98 | 111 |
| Withheld boxes recovered at IoU ≥ 0.5 | 406 / 480¹ | 432 / 480 |

¹ Previous published dropout result. The other short-window figures were
recomputed in this run. All 172 prior positions were retained. Of 227 estimates,
111 used direct flow, 8 templates, 33 accumulated flow and 75 search crops.
Only 35 had matching masks. More estimates do not establish higher recall.

**Counting.** All frames passed the duplicate check for repeated IDs, shared
mask indices and box pairs with IoU above 0.5. The CSV counts only observed
IDs. There were 2,944 observations across 952 nonempty frames, peaking at 8.
Neither this sum nor the 75 retained segments is a count of physical bottles.
Two distinct boxes can still describe one object, and missed bottles remain
possible. No cross-segment join cleared the gates in the unmodified stream.

**Semantic review.** Filtering removed 357 of 3,301 tracked observations,
including all nine reviewed machine parts and one of 50 reviewed bottles.
The [review points](../../evals/bottle_review_points.json) are selected
development examples matched to new detections by frame and IoU ≥ 0.5.
The original 98 segments contained 348 gaps. Excluding segments does not
count as filling their gaps.

## Re-ID and dropout tests

1. Filter by the median SigLIP 2 bottle versus machine margin above 0.005.
   For gaps of up to 13 missing observations, propagate feature points
   in both directions. Check the current crop against both bounding observations,
   including when endpoint boxes no longer overlap. Candidate tracks compete
   at their own time-adjusted positions. Reject conflicts with visible IDs.
2. Consider separate segments up to 60 frames apart. Beyond 14 frames, require
   consistent motion, spatial overlap, a gallery of up to six 768-dimensional
   vectors per endpoint and matching 8 × 16 grayscale patterns. Require mutual
   unambiguous matches. Leave unsupported interiors blank.
3. Remove detections every fifth frame and regenerate proposals. The updated
   method returned 435 boxes, of which 432 matched the withheld boxes at IoU
   ≥ 0.5. Motion and templates alone matched 378. When only the current ID
   was hidden, 478 of 483 were recovered with five abstentions.

For longer outages we split tracks at ten-frame intervals and remove the
entire intervening window. Reconnect anonymous halves, including distractors.
The denominator counts IDs present at both boundaries. Wrong links include
matches to other IDs. Entries in the metrics list zero-based start, end,
original ID and matched segment's source ID.

| Hidden frames | Same-ID opportunities | Correct links | Wrong links |
|---|---:|---:|---:|
| 20 | 145 | 6 | 0 |
| 30 | 114 | 4 | 0 |
| 40 | 90 | 3 | 1 |
| 50 | 70 | 1 | 1 |

Most links were declined. Shifting the test windows by five frames produced
13 correct links across 425 opportunities and no wrong links. Windows overlap.
These are development tests using tracker IDs and boxes from the full clip,
not independent annotations of physical identity. The offline algorithm uses
future observations. Long occlusions remain a major limitation.

## CI coverage

[Image spot checks, cap edits and video results](ci-review.json) · [Image prompts](../../evals/domain_examples.json) · [Video sources](../../evals/references.json)

The two GPU jobs ran locally on Apple Silicon because no self-hosted GPU
runner was registered. The 11 image prompts produced outputs. Of 25 selected
checks, 22 matched. Misses were red rice cakes, dark sausage slices and a
bumper scuff. Tiled cap segmentation returned 155 proposals versus 99 on
the whole image. All six row IDs were distinct and all nine editing checks
passed. These are proposals, not a verified cap total.

Molmo3 and SAM 3 tracked two targets each in the pick-and-place, overhead
and matcha CI windows (13, 17 and 9 observations per target). Studio playback,
seeking, isolation, overlays and mobile layout passed. Three Roboflow stills
await original exports. Drone and aerial-traffic exports were checked for
integrity without rerunning their detectors. No optional cases file was present.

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
