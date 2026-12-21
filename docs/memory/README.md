# Temporal memory across the scene

[Factory comparison · 63.64 s](factory.mp4) · [Soldering comparison · 26.97 s](solder.mp4) · [Baseline](large.json) · [Reconnection and repair results](memory.json)

## Watch the evidence

[![Factory baseline, estimated positions and scene masks](factory.jpg)](factory.mp4)

At **22.74–23.90 s**, the detector keeps boxes even when the scene model
loses track during camera motion. At **44.89 s**, a SAM anchor supports an
additional estimate for ID 48. The left and center panels share bottle IDs.
Green boxes count, blue boxes are earlier estimates, and gold boxes are new
estimates. The right panel uses its own IDs and includes cables, pipes and
hands. An empty mask panel means the scene pass abstained.

[![Soldering with session and temporal IDs](solder.jpg)](solder.mp4)

At **14.40 s**, look for the thin gold wire approaching the joint. Pink marks
fingers and green marks resistor predictions. The left panel shows SAM
session IDs, which restart every 12 anchors. The right panel carries
appearance and motion history across resets. SAM missed the iron and
sometimes split the resistors. These videos include all decoded frames.

## Long absences

We removed 20–50 consecutive frames from the association input. Each side
gets an independent shuffle. Each gallery contains up to 12 visible
observations within 30 frames of the endpoint. SIFT matches and a robust
affine fit estimate camera motion from the two visible endpoints. We combine
that estimate with velocity, SigLIP 2 similarity, crop texture, relative depth
and RGB-derived surface normals. One-to-one assignment permits abstention.
The test excludes SAM session IDs and all intermediate images from matching.
Only the scorer sees the original segment keys. The retained segment set
comes from the same full-clip semantic filter as the baseline.

| Hidden frames | Eligible pairs | Baseline correct / wrong | Memory correct / wrong |
|---|---:|---:|---:|
| 20 | 145 | 9 / 1 | 24 / 0 |
| 30 | 114 | 6 / 0 | 16 / 1 |
| 40 | 90 | 4 / 0 | 11 / 0 |
| 50 | 70 | 1 / 0 | 3 / 1 |
| Total | 419 | 20 / 1 | 54 / 2 |
| Start shifted five frames | 425 | 23 / 0 | 44 / 8 |

Recovery rose from 4.8% to 12.9%. Of 56 proposed links, 54 agreed with the
original tracker. The shifted run agreed on only 44 of 52. We explored
thresholds on this recording, including the shifted schedule. Both are
development results. Similar bottles and changing camera direction still
cause swaps. A proposed link may involve a segment with no eligible partner.
These trials measure continuity against the original tracks, not physical
identity. The comparison videos keep the baseline bottle segment numbers.

## Missing boxes and counts

| Test | Geometry | With memory |
|---|---:|---:|
| Estimated positions / 716 gaps in observations | 234 | 299 |
| Positions still empty | 482 | 417 |
| Withheld detections with IoU ≥ 0.5 / 480 | 435 | 446 |
| Proposals on those 480 trials | 439 | 450 |
| Counted observations / peak per frame | 2,944 / 8 | 2,944 / 8 |
| Frames with duplicate IDs, reused masks or conflicting footprints | 0 | 0 |

Of 65 extra estimates, 48 came from matching current-frame crops to a
gallery on both sides of a gap, 11 from FastSAM masks, two from direct
SAM 3 Video masks and four from propagated masks. A looser configuration
proposed 197 additions, but review showed boxes extending over equipment
during fast motion. The published configuration requires positive semantic
evidence for gallery retrieval and a correlation floor for search proposals.
The dropout test hides detector boxes while retaining RGB. It tests
localization, unlike the blank-window identity test. Counting excludes all
estimates. Observations repeat across time. We lack independently labeled
unique bottle totals and cannot verify a deduplicated production total.

## Scene coverage

SAM 3 Video ran at stride 12 plus the last frame. The remaining frames use
bidirectional DIS optical flow. Both directions must agree on the temporal
ID and have box IoU ≥ 0.35. Native IDs are scoped to one session. Matching
uses masked color histograms, silhouettes, motion and a 90-frame expiry.
Different labels cannot share an ID. Fewer IDs can also indicate false
merges. The table counts track fragments, with no claim of unique objects.

| Scene | Class | Session IDs → temporal IDs | Frames with output |
|---|---|---:|---:|
| [Factory](m1.scene.json), 111 anchors / 1,310 frames | Bottle | 44 → 32 | 424 |
| | Cable | 50 → 44 | 592 |
| | Pipe | 86 → 79 | 693 |
| | Hand | 4 → 4 | 62 |
| [Soldering](solder.scene.json), 69 anchors / 809 frames | Finger | 8 → 5 | 402 |
| | Wire | 2 → 1 | 277 |
| | Resistor | 16 → 8 | 805 |

## Fresh local CI

We reused source files and model weights. We regenerated model predictions
in a new output directory. The existing Studio playback, overlay, selection,
seek and geometry checks passed at desktop and mobile widths. The new scene
comparison is an offline export.

- The 11 photo cases passed 22/25 visual checks. The red rice cakes, dark
  sausage slices and bumper scuff still failed. The separate tiled cap
  test produced 155 proposals and passed nine edit checks.
- [Multi-class prompt results](scene-cases.json) include zero detections.
  The subway still yielded three cable masks. The free-text SAM pass
  missed the robot grippers and the wrist scene. The existing Molmo3 plus
  prompted SAM path ran separately on the 13 pick, 17 overhead and nine
  wrist frames. These are CI windows only.
- The drone and aerial vehicle pipelines reran their dedicated detectors
  and trackers on 8,916 and 937 frames, producing 57,526 and 130,547
  observations. These clips use their own trackers. The SAM scene tracker
  ran on manufacturing, soldering, the photo set and robotics windows.
- Three Roboflow reference stills had no local source exports.
  [Geometry diagnostics](ci-geometry.json) compare the two depth models
  on 11,213 inputs, with a shared fresh independent normal pass.

## Reproduce

Follow the [environment setup](../geometry/README.md#reproduce). Use a
Hugging Face account with access to [SAM 3](https://huggingface.co/facebook/sam3).
The memory stages use Transformers 5.27.1, bfloat16 on Apple MPS and a
pinned [model revision](../../evals/track_masks.py). The optional CV utility
kernel was unavailable locally. The scene pass suppresses near-identical
same-label boxes before association.

```sh
export BANANA_EVAL_OUT=outputs/memory-run
export VLM_PYTHON="$PWD/.venv-vlm/bin/python"
python -m evals.geometry_pipeline --all-ci --memory
```

The CLI writes English comparisons to `$BANANA_EVAL_OUT/memory-demo/`.
To run SAM on every frame instead, use the following after the baseline
stages. This changes the sampling protocol and cost.

```sh
python -m evals.sam_memory m1 solder --stride 1
python -m evals.scene_memory m1 solder
python -m evals.memory_audit
python -m evals.memory_demo
```

## Sources and next experiments

The factory video and thumbnail adapt [Olivier Lemoine's bottling footage](https://commons.wikimedia.org/wiki/File:Cha%C3%AEne_embouteillage_effervescent.ogv).
The soldering video and thumbnail adapt [Kofani1997's recording](https://commons.wikimedia.org/wiki/File:Soldering_method_on_wires.webm).
Both adaptations are resized, annotated and muted under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
See [factory, drone and traffic imports](../../evals/full_sources.json),
[soldering URL and SHA-256](../../evals/sam_memory.py),
[robotics and Roboflow references](../../evals/references.json),
[photo inputs](../../evals/domain_examples.json) and
[geometry model sources](../geometry/README.md).

Next, test [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
for fingertip constraints and [CoTracker](https://github.com/facebookresearch/co-tracker)
for points along flexible wires. Neither was run here. For bottles, label
entry and exit crossings and verify false merges before using IDs for totals.
