# Studio video sources

[Full English walkthrough](studio.mp4) · [Python SDK and CLI setup](../inference.md)

These silent clips are screen captures of Studio with added English captions.
They use sampled frames, generated masks, boxes and trails. The preview GIF
uses excerpts from the same walkthrough. Source video files and weights are
excluded. The labels describe model predictions, with no ground-truth accuracy claim.

| Clip | Original footage | Source window |
|---|---|---|
| [Pick and place](robotics.mp4) | [LeRobot / UCSD pick and place](https://huggingface.co/datasets/lerobot/ucsd_pick_and_place_dataset) | 0–6 s at 2 Hz |
| [Dog](dog.mp4) | [Meta SAM 2 gallery, 01_dog.mp4](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/demo/data/gallery/01_dog.mp4) | Five observations from 0–2 s at 2 Hz |
| [Coffee](coffee.mp4) | [Meta SAM 2 gallery, 04_coffee.mp4](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/demo/data/gallery/04_coffee.mp4) | 0–5 s at 2 Hz |
| [Matcha](matcha.mp4) | [SIGRoboticsUIUC / Matcha making](https://huggingface.co/datasets/SIGRoboticsUIUC/matcha-making-final-dataset) | Overhead 0–16 s at 1 Hz and left wrist 0–4 s at 2 Hz |
| [CLI result](cli-pick.mp4) | Same UCSD file as pick and place | 1–5 s at 2 Hz |

The [source manifest](../../evals/references.json) pins the UCSD and matcha
files, checksums and dataset licenses. The two gallery inputs came from the
local SAM 2 copy under `models/samtok-v2-source/third_parts/sam2/demo/data/gallery`.
Their Git blob IDs match the linked upstream files. See the
[SAM 2 repository license](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/LICENSE)
and [Apache 2.0 text](../../LICENSE).

## Run the gallery examples

After [setup](../inference.md), run from the project root. Set `gallery`
to the folder containing the two original MP4s linked above.

```sh
gallery=models/samtok-v2-source/third_parts/sam2/demo/data/gallery
python -m inference video "$gallery/01_dog.mp4" --target 'the dog' \
  --duration 2.5 --fps 4 --out outputs/dog
python -m inference video "$gallery/04_coffee.mp4" \
  --target 'the metal kettle' --target 'the blue mug' \
  --duration 5 --fps 2 --out outputs/coffee
```

Open each output folder's `review.html` to inspect the full set of samples.
For the dog, Molmo3 returned positions at half-second intervals through 2 s.
The edited clip uses those five frames. The raw export retains all 11 samples,
including those with no observations. No missing positions were interpolated.

For robotics and matcha, run [the reference loop](../../README.md#reproduce-the-video-checks).
For the CLI clip, use the [pick-and-place command](../inference.md#cli).

## Manufacturing, drone flight and aerial traffic

[Watch the English counting demo](counting.mp4) · [Frame-level predictions](counts.json) · [Source hashes and exact FFmpeg crops](../../evals/field_videos.json)

| Video and source | Time in original | Frames at 2 Hz | Unique IDs | Raw observations | After recovery |
|---|---|---:|---:|---:|---:|
| [Bottling line](bottling.mp4) · [Olivier Lemoine, Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Cha%C3%AEne_embouteillage_effervescent.ogv) | 24–26 s | 5 | 5 | 24/25 | 25/25 |
| [Drone](drone.mp4) · [BLM Oregon & Washington, Wikimedia Commons](https://commons.wikimedia.org/wiki/File:BLM_drone_training_%2834216006294%29.webm) | 13–17 s | 9 | 1 | 9/9 | 9/9 |
| [Traffic](traffic.mp4) · [Sea Cow, Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Jane_M._Byrne_Interchange_Traffic.webm) | 16–19 s | 7 | 3 | 21/21 | 21/21 |

The bottle and traffic clips and the combined counting demo are available
under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The BLM source is public domain. Changes include cropping, sampling,
resizing, silent playback, English captions and visual annotations.

The cropped bottle view includes the partial bottle at the right edge.
The traffic clip covers only the highlighted elevated road segment.
The drone example tests one flight, so it does not establish multi-drone
accuracy. Times in the player are relative to each excerpt.

After [setup](../inference.md), install FFmpeg and curl and run
`python -m evals.field_videos --fresh` from the project root. This downloads
missing originals, verifies SHA-256, prepares constant-rate excerpts and runs
fresh tracking and segmentation. The bottling test also retries missing IDs
using optical flow and SAM 3. Run without `--fresh` to audit existing results.
Open `outputs/field/{m1,d2,p0}-review/review.html` for the corresponding player.

The [audit](../../evals/field_videos.py) compares predictions with manually
reviewed landmarks after inference. It checks sample times, distinct IDs,
left-to-right identity order (no crossings in these clips), point support,
tight boxes and mask proximity within four pixels at the review resolution.
These are short, selected clips. Landmark proximity does not measure mask IoU
or continuous tracking between samples.
