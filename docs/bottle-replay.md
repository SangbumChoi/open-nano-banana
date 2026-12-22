# Reviewing missing bottle tracks

Use Python 3.12, the [full video dependencies](full/README.md#reproduce), FFmpeg and ffprobe.
From the repository root run

```sh
python -m evals.bottle_compare --fresh
```

This runs [FastSAM-S](https://huggingface.co/SpatialHub/fastsam-onnx/tree/47e724babb1a5877368a218b76f04b0443eef077)
on every frame of [Olivier Lemoine's bottling video](https://commons.wikimedia.org/wiki/File:Cha%C3%AEne_embouteillage_effervescent.ogv)
and compares it against the [published detector tracks](full/m1.jsonl.gz).
The replay adds overlays and omits audio. It retains [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The original Grounding DINO and YOLO11n results stay fixed. To rerun those models separately, use
`python -m evals.full_loop m1`. This writes a new evaluation under outputs and leaves the published baseline intact.

Open `outputs/full/bottles-reviewed.mp4` for the side-by-side comparison or
`outputs/full/bottles-reviewed.csv` for per-frame IDs. Green boxes are original observations.
Blue boxes are motion estimates supported by a current-frame mask. Gold boxes
are estimates without a matching mask. FastSAM is class-agnostic, so mask
support does not establish that an object is a bottle. Neither kind of estimate
changes the original count. Time stamps are source times, CSV indices start
at zero and the video frame counter starts at one.

## Decision rules

Only consider missing runs of up to six frames bounded by observations of
the same ID. Project image features from both ends, reject inconsistent
forward/backward matches and compare appearance in the actual missing frame.
If flow fails, match templates from both ends against the local image.
Reject conflicts with visible tracks or previously accepted estimates.
Match masks to existing detections first, then to estimates without sharing
a mask. These are offline checks that depend on future frames.

## Validation

The replay identified 934 missing object observations across 348 gaps.
Optical flow supported 174 estimates and template matching added 10.
Of those 184 estimates, 31 had matching masks. The run closed 121 gaps
completely. The other 750 missing observations remain unfilled.

As a proxy test we withheld every fifth frame's observations starting at
index 2 and evaluated IDs seen on both adjacent frames. The hybrid system
returned 400 of 515 boxes, of which 398 reached 0.5 IoU against the withheld
boxes. Flow alone returned 392, with 390 reaching 0.5 IoU. The original
tracking used the entire sequence and these detector boxes can include
machine parts. This test measures reconstruction agreement, not true bottle
recognition. See `outputs/full/m1.replay.stats.json` for run metrics.
