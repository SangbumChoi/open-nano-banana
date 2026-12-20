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
