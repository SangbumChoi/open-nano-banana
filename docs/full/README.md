# Full-length tracking and counting

Each silent English overlay shows **observed IDs in the current frame**.
The time stamp refers to the original video. The renderer preserves every
decoded frame in order, including empty frames, camera changes and credits.
Use the CSV for counts and the compressed JSON Lines file for individual
trajectories and source-pixel boxes, including small vehicles without a
printed number in the video.

| Recording | Frame counts | All IDs and boxes | Inference record |
|---|---|---|---|
| [Bottling line](m1.mp4) | [CSV](m1.csv) | [JSONL.gz](m1.jsonl.gz) | [Report](m1.json) |
| [Multi-drone performance](d0.mp4) | [CSV](d0.csv) | [JSONL.gz](d0.jsonl.gz) | [Report](d0.json) |
| [Chicago traffic](p0.mp4) | [CSV](p0.csv) | [JSONL.gz](p0.jsonl.gz) | [Report](p0.json) |

## Results and limits

| Recording | Decoded frames | Frames with confirmed tracks | Peak simultaneous IDs | Track segments | Reversible links |
|---|---:|---:|---:|---:|---:|
| Bottles | 1,310 | 1,009 | 8 | 98 | 3,026 / 3,203 |
| Drones | 8,916 | 6,262 | 24 | 351 | 57,058 / 57,175 |
| Road vehicles | 937 | 937 | 193 | 1,105 | 128,017 / 129,442 |

A segment is a sequence of observations with one assigned ID. **Do not sum
the counts or treat the segment total as a unique physical inventory.**
A returning object may receive a new ID, a detector can miss an object,
and visually similar objects may swap IDs. The drone footage contains many
edits. IDs reset at 51 detected transitions. The system cannot identify
individual aircraft across these cuts. The camera also pans between
bottling stations and shows densely packed bottles in the background.
Some boxes include machinery or only part of a bottle. Vehicle counts
include stationary vehicles. No full-length identity annotations are available.

Every published frame is checked for repeated IDs, repeated segment starts,
time order, and pairs of tracked boxes with intersection over union above
0.5. Such overlap is a duplicate warning. Distinct boxes can still be two
detections of the same object. Running association backwards tests whether
the same pair of observations links in both directions. This measures
consistency, not ground-truth tracking accuracy.

### Review windows

These were used for inspection and tuning. They are not held-out benchmarks.
Frame numbers are zero-based and inclusive.

- **Bottling, frames 494–535.** Five IDs stay in the same left-to-right
  order across 42 frames. The detector originally counted some necks and
  bodies separately at a tile seam. Overlap filtering and edge-aware
  association address that failure.
- **Formation flight, frames 4720–5318.** 24 distinct IDs in this continuous
  shot. All 24 are visible to the tracker in 575 frames. In 17 frames it
  reports 23, and in seven it reports 22. Repeated detector support filters
  an extra candidate over the presenter.
- **Traffic, frames 480–570.** The three vehicles reviewed on the elevated
  road retain IDs 741, 681 and 600 in the full-scene export. Their observed
  frame counts are 88, 91 and 91 respectively. The detector sees both
  halves of the entire 1920 × 1080 frame, with 96 pixels of overlap.

## Reproduce

Use Python 3.12 with PyTorch for your platform, FFmpeg, ffprobe and curl.
Run from the repository root. The first command sequence verifies the
committed results without rerunning models.

```sh
python -m evals.check_full_exports
python -m pip install -r requirements-full-video.txt
python -m evals.full_loop all
```

The last command downloads missing weights and original videos, verifies
their hashes and runs fresh inference. Choose `m1`, `d0` or `p0` instead of
`all` for one recording. On Apple Silicon set
`export PYTORCH_ENABLE_MPS_FALLBACK=1` first. Outputs go to
`outputs/full/demo/`. Run `python -m evals.full_loop all --verify-only`
to validate your local exports against the detector logs. Reports include
hashes of model inputs and outputs. Floating-point and video encoder
differences can affect results on other platforms.

The [full-frame runner](../../evals/full_video.py) uses specialized detectors
on every frame. The [short-window SDK](../inference.md) remains available
for Molmo3 and SAM 3 mask tracking. These full-length demos use boxes.

- **Bottles** combine [YOLO11n](https://huggingface.co/webnn/yolo11n)
  on overlapping vertical tiles with a [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny)
  pass over the whole image using the prompt `glass bottle.`.
- **Drones** use [YOLO11n for drone detection](https://huggingface.co/greatkoko/drone-detection-yolo11n)
  on six overlapping tiles. The [auxiliary marker detector](../../evals/full_markers.py)
  is specific to illuminated drones on a neutral stage. Markers alone
  cannot confirm a track. Marker scores are heuristics.
- **Road vehicles** use [EdgeFirst VisDrone YOLO26s](https://huggingface.co/EdgeFirst/visdrone-yolo26-det)
  for cars, vans, trucks and buses, excluding motorcycles.

[Association](../../evals/full_tracks.py) uses motion prediction and one-to-one
assignment, then joins disjoint segments only if endpoint motion agrees
in both directions. Missing boxes are never interpolated. Each record has
`frame`, `time` in seconds and `objects` entries of the form
`[id, x, y, width, height, score]`. Coordinates start at the original
frame's top left. Scores across models are not calibrated probabilities.

## Footage and attribution

The [source manifest](../../evals/full_sources.json) includes exact source
files, checksums and shot boundaries. No original soundtracks or weights
are included. We resized the frames, muted audio and added English titles,
numbered boxes, trails, counts and timestamps.

- [Chaîne embouteillage effervescent](https://commons.wikimedia.org/wiki/File:Cha%C3%AEne_embouteillage_effervescent.ogv)
  by Olivier Lemoine and [Jane M. Byrne Interchange Traffic](https://commons.wikimedia.org/wiki/File:Jane_M._Byrne_Interchange_Traffic.webm)
  by Sea Cow, via Wikimedia Commons. Both adaptations retain
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- [MagicLab – 24 Drone Flight](https://commons.wikimedia.org/wiki/File:MagicLab_-_24_Drone_Flight.webm)
  by Marco Tempest, via Wikimedia Commons, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
  This recording replaces the single-drone training clip for this evaluation.
