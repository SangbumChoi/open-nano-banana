# Local inference with Python or the CLI

Run from the repository root in Python 3.12. Both interfaces use the same
[Molmo3-4B](https://huggingface.co/allenai/Molmo3-4B) checkpoint.
Video segmentation also requires approved access to
[SAM 3](https://huggingface.co/facebook/sam3). Install a PyTorch build for
your hardware first. The loader selects CUDA, Apple MPS or CPU in that order.

```sh
python -m pip install -r backend/requirements.txt transformers==5.27.1
hf auth login
python -m inference video --help
```

On Apple Silicon, set `export PYTORCH_ENABLE_MPS_FALLBACK=1` before running.
The first run downloads weights. Subsequent calls perform fresh inference
using the installed weights. No Studio server or Node installation is required.

## CLI

Replace the paths with your own local files. These example inputs come
from [UCSD pick and place](https://huggingface.co/datasets/lerobot/ucsd_pick_and_place_dataset)
after running [the reference loop](../README.md#reproduce-the-video-checks).
The [manifest](../evals/references.json) records the pinned source files and checksums.

```sh
python -m inference image outputs/references/pick-0.png --question 'What color is the pot?'

python -m inference video outputs/references/pick.mp4 \
  --target 'the blue pot' --target 'the robot gripper' \
  --start 1 --duration 4 --fps 2 --out outputs/cli-pick
```

Image mode prints the answer. Video mode writes two files, replacing files
with the same names. Open `outputs/cli-pick/review.html` directly in a browser
to scrub frames and toggle boxes, masks and trails. Use `tracks.json` for
downstream code. Both files contain sampled images, so share them only
with people who can access the footage.

## Python SDK

Import directly from the checkout. Pass a string for one target or a list
of distinct descriptions for multiple targets.

```python
from inference import ask_image, track_video, save_video

print(ask_image("outputs/references/pick-0.png", "What color is the pot?"))
scene = track_video("outputs/references/pick.mp4", ["the blue pot", "the robot gripper"],
                    start=1, duration=4, fps=2)
for frame in scene["frames"]:
    for item in frame["items"]:
        print(frame["time"], item["id"], item["point"], item.get("box"))
save_video(scene, "outputs/sdk-pick")
```

## Timing and outputs

- Use constant-frame-rate video decodable by your OpenCV build. MP4 is
  the reference format. If decoding fails, check the codec and ensure
  the last requested frame exists.
- Defaults are start 0 seconds, duration 4 seconds and 2 samples per second.
  Samples include the start and any step landing exactly on the end.
  Choose 2–32 samples per call and an integer sampling rate no higher than
  the source rate. For longer videos, move the start time between calls.
  Object IDs are scoped to a target and window. They do not persist across calls.
- Each frame has an absolute zero-based source index, time in seconds
  derived from the source frame rate, a base64 JPEG and a list of items.
  The scene records source filename, SHA-256 and model revisions.
- Points are pixel coordinates from the top left. Boxes use
  `[x, y, width, height]`. Decode `mask` as a base64 grayscale PNG and
  place its top left at `[x, y]`. A point can lack a box and mask if no
  connected candidate passes filtering. Missing observations are left
  absent. A target with no tracks raises a runtime error and the CLI exits
  with a nonzero status.

## Process entire recordings

Use the [full-length evaluation CLI](full/README.md#reproduce) to process
every frame of the three pinned recordings, including full-scene aerial
traffic. It exports per-frame IDs, counts, bounding boxes and annotated
video using specialized detectors. The following SDK options apply to
prompt-based Molmo3 and SAM 3 windows.

## Count tracked objects

Video mode includes `scene["counts"]["per_frame"]` and
`scene["counts"]["unique_ids"]`. Studio shows the current count and the
total number of distinct IDs across the window. Selecting one track only
changes the overlay. Separate prompts can refer to the same object, so use
one plural prompt per class for counting. ID switches can inflate totals.

```sh
python -m inference video line.mp4 --target 'all the dark glass bottles' \
  --duration 2 --fps 2 --recover-gaps --out outputs/line
```

The optional flag (Python `recover_gaps=True`) keeps `raw_counts` and
attempts one step of forward/backward optical flow from a previously
observed mask. It requires a new SAM 3 mask before reusing an absent ID.
Recovered items have `recovered="flow+sam3"` and cannot seed another
recovery. A departing object can still be mistaken for a nearby object.
The default leaves missed detections absent.

## Automatic scene feedback

Use `scene` for local text-prompted segmentation of an image or a full video.
This entry point uses SAM 3 Video. The existing `image` and `video` commands
retain their Molmo3 behavior. Follow the SAM access instructions above.

```sh
python -m inference scene outputs/field/solder.webm \
  --target finger --target wire --stride 12 --out outputs/wire-review
python -m inference scene evals/domain_images/IMG_2942.webp \
  --target 'rice cake' --target 'sausage slice' --out outputs/food-review
```

```python
from inference import infer_scene

report = infer_scene("outputs/field/solder.webm", ["finger", "wire"],
                     "outputs/wire-review", stride=12, feedback=True)
print(report["retries"], report["accepted_masks"])
```

A fresh first pass writes `baseline.jsonl`. Each weak anchor can trigger one
independent forward pass with changed preprocessing and prompts.
`decisions.jsonl` records the action, requested classes, scores for changes
and accept/keep decisions. Use `--no-feedback` or `feedback=False` to disable
retries. Use a different output directory to preserve a prior run.

`scene.jsonl` contains one row per decoded frame with `shape` in height,
width order. Boxes use x, y, width and height in that resized coordinate
system. The mask is a base64 PNG cropped to its box. Videos include
temporal IDs and a `kind` of `sam` or `flow`. A retry carries
`origin: "retry"`. Flow is estimated from adjacent anchors in both directions.
Set stride to 1 for direct inference on every frame. This is an offline
two-pass workflow and can use future frames. The dedicated factory and
aerial evaluation policies are described in the [feedback report](feedback/README.md).
