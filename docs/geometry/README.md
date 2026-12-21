# Geometry-aware Re-ID

[English video](geometry.mp4) · [Frame metadata](timeline.json) · [DA3 Small measurements](small.json) · [DA3 Large 1.1 measurements](large.json) · [CI measurements](ci-geometry.json)

Start Studio and open [Geometry](http://127.0.0.1:8000/geometry.html).
Use the display selector to isolate either tracker or map. The opacity
slider blends a map with the geometry panel. Select a numbered box in the
sidebar to see the relative depth and unit XYZ direction averaged over its
interior. The CI gallery compares the RGB, Small, Large and normal outputs
for all 11 photos and a representative frame from each of six videos.

## Bottling line

The left panel uses motion, templates and SigLIP 2 appearance vectors.
The next panel adds scene geometry. At **24.80 s**, compare the bottle
necks against the equipment. At **32.34 s** the second tracker estimates
ID 35 and at **48.87–48.97 s** it propagates ID 63. Blue estimates stay
out of observed counts. All four panels share a single video clock.

| Full clip or simulated test | Appearance | Small + normals | Large 1.1 + normals |
|---|---:|---:|---:|
| Filled positions / 716 | 227 | 231 | 234 |
| Positions still missing | 489 | 485 | 482 |
| Gaps completely filled / 260 | 111 | 111 | 112 |
| Withheld boxes at IoU ≥ 0.5 / 480 | 432 | 434 | 435 |
| Correct hidden IDs / 483 | 478 | 477 | 478 |
| Correct long links / 419 opportunities | 14 | 15 | 20 |
| Wrong long links | 2 | 1 | 1 |
| Correct links on shifted windows / 425 | 13 | 12 | 23 |
| Wrong links on shifted windows | 0 | 0 | 0 |
| Depth edge support for 993 mask outlines | — | 33.3% | 46.2% |

The three runs shared freshly computed YOLO11n and Grounding DINO Tiny
detections, FastSAM-S masks, and 6,071 SigLIP 2 crop embeddings. Both
depth configurations shared the same newly inferred normal maps. Large
retained all prior estimates and added seven. Of its 234 estimates, only
35 had matching masks. The withheld test returned 439 boxes, four of which
missed the overlap threshold. The same-ID probe abstained five times.

Across 1,310 frames we counted 2,944 observed boxes in 952 nonempty frames
with a peak of eight. No repeated IDs, shared masks or box pairs above
0.5 IoU occurred within a frame. These checks cannot establish unique
physical bottle totals over time. On the [selected review points](../../evals/bottle_review_points.json)
the shared semantic filter rejected 9/9 machine parts and kept 49/50 bottles.

### What changed

- Each image is a single view. [DA3 Small](https://huggingface.co/depth-anything/DA3-SMALL/tree/e08cab65ca0ec38e7826075418411ab90cab4da3)
  uses a 224-pixel long edge. [DA3 Large 1.1](https://huggingface.co/depth-anything/DA3-LARGE-1.1/tree/0e109ae307c5982f319a67cf6f9f99ccdc0ec97c)
  uses 336 pixels. Both capacity and resolution change. Depth is scaled
  between frame percentiles 5 and 95, with bright colors farther away.
  Values are relative and can change with camera motion.
- The independent surface normal model uses the final normalized patch tokens
  of [DINOv2 ViT-S/14](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056)
  and the [VisBench normal head](https://huggingface.co/turhancan97/visbench-surface_normal-dinov2_vits14/tree/02f2469ceaea1aab61d4f62e66332a521893be1a).
  It reads RGB alone. The first three channels predict direction. We discard
  the concentration channel, resize to 112 × 112 and normalize the vectors.
  The native 16 × 16 grid limits detail on thin edges and small objects.
- The tracker compares interior depth, vertical depth change, mean orientation
  and directional consistency. Agreement adds a bounded bonus. Requiring
  strong agreement on every frame hurt the initial dropout test. The final
  tracker allows appearance and motion to carry short gaps and requires
  at least nine native patches of footprint area for long links. Missing
  geometry cannot authorize a long join. It never paints the interior of a
  long occlusion based on an ID match alone.

### How to interpret the measurements

We hid every fifth frame's observations and regenerated proposals. For long
gaps, we removed 20, 30, 40 or 50 consecutive frames at ten-frame intervals.
The Large configuration recovered 9, 6, 4 and 1 same-ID links respectively.
Its one incorrect link occurred in a 20-frame outage. The second sweep
shifts starts by five frames. Windows overlap and both sweeps use tracker
IDs as reference. We adjusted the gates after reviewing this clip. These
are development checks with no independent ground truth. No additional
segment merge passed in the uninterrupted recording.

Depth edge support is the mean fraction of each observed FastSAM silhouette
within a 3 × 3 neighborhood of the strongest 10% of depth gradients on the
112 × 112 grid. It measures alignment with a second model. Absolute depth
error and normal angular error require ground truth that these clips lack.

## Cross-domain CI

Each depth configuration covered 11,213 inputs. The independent normal
pass ran once on the same RGB inputs. We checked every map for finite
values and unit-length normals. The [gallery manifest](gallery.json)
records preview indices and attribution. Every inference result was
regenerated locally on Apple Silicon using pinned weights. GitHub's
manual GPU jobs had no registered self-hosted runner.

**Separate association experiment.** To check transfer without changing
the existing drone, car and robot trackers, match boxes across consecutive
frames using one-to-one IoU assignment, then repeat with a depth and
normal penalty. Exclude camera cuts. Scores below count agreement with
the fresh track IDs, including machine proposals on the raw bottling
stream. This is a simpler diagnostic than the full Re-ID pipeline above.
The original IDs are a consistency reference, not human ground truth.

| Source | Frames | Shared IDs | IoU alone | + Small | + Large |
|---|---:|---:|---:|---:|---:|
| Bottling line | 1,310 | 2,855 | 2,843 | 2,841 | 2,839 |
| Drone formation | 8,916 | 56,906 | 56,903 | 56,904 | 56,904 |
| Aerial traffic | 937 | 123,141 | 122,705 | 122,705 | 122,705 |
| Pick and place | 13 | 24 | 19 | 17 | 17 |
| Matcha overhead | 17 | 32 | 32 | 32 | 32 |
| Matcha wrist | 9 | 16 | 16 | 16 | 16 |

The standalone penalty loses matches on the bottling line and pick-and-place.
We keep it diagnostic. For aerial traffic only 2,574 of 130,547 boxes
were large and coherent enough for a descriptor. The drone and aerial
exports reproduced the previous 57,526 and 130,547 observations. The robot
runs use the original Molmo3 and SAM 3 CI windows.

The [11 image prompts](../../evals/domain_examples.json) produced 22/25
matching checks, unchanged from the previous run. Red rice cakes, dark
sausage slices and the bumper scuff still failed. Geometry runs alongside
the original image tasks. It does not modify their masks. Whole-frame
and tiled cap segmentation yielded 155 combined proposals, six distinct
row IDs and nine passing edit checks. Three additional Roboflow reference
stills lack source exports and were excluded. No optional cases file was present.

## Reproduce

Use Python 3.12, FFmpeg, ffprobe and the [full video setup](../full/README.md#reproduce).
For the full suite also install the repository's VLM environment, Node.js
and Playwright. The full run refreshes local comparison and reference outputs.

```sh
python -m pip install -r requirements-full-video.txt
# Run both depth models on the bottling recording
python -m evals.geometry_pipeline

# Or refresh every CI domain and the gallery
npm ci --prefix evals/dci --ignore-scripts
(cd evals/dci && npx playwright install chromium)
python -m evals.geometry_pipeline --all-ci
```

Outputs default to `outputs/geometry`. Set `BANANA_EVAL_OUT` to isolate
another run. The Small pass creates 112 × 112 float16 maps with relative
depth followed by three signed normal channels. The Large pass requires
the matching Small run and reuses only its normal channels. The matcher
reads original frame indices, not elapsed decode time. Studio serves
the reviewed files in `docs/geometry`. To preview a new run there, copy
the contents of `outputs/geometry/studio/` into that directory. Start
`python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`.
Run `node evals/dci/geometry.cjs http://127.0.0.1:8000` for the browser check.

## Media provenance

The comparison, preview and bottling still adapt [Olivier Lemoine's
recording](https://commons.wikimedia.org/wiki/File:Cha%C3%AEne_embouteillage_effervescent.ogv)
under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
They were resized, annotated and rendered without audio. The Chicago
traffic still by Sea Cow retains CC BY-SA 4.0. The drone still by Marco
Tempest retains [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
See [full-video sources and hashes](../../evals/full_sources.json).
Robot frames come from the MIT-licensed UCSD Pick and Place dataset
and the Apache-2.0 Matcha Making dataset. See [dataset revisions and
source URLs](../../evals/references.json). Photo previews use this
repository's uploaded domain examples. The gallery adds model outputs
alongside resized images. See [detector, segmentation and embedding
sources](../verified/README.md#sources).
