# Automatic quality feedback

[Execution graph](../architecture.md) · [SDK and CLI](../inference.md#automatic-scene-feedback) · [Paired measurements](comparison.json) · [Geometry checks](ci-geometry.json)

The controller can accept the first result, change the inference request, or keep the original after a failed retry. It uses explicit rules and a fixed call budget. The scene path runs in the Python SDK and CLI. Factory recovery and aerial tracking use separate policies in the offline evaluation pipeline.

## Watch the decisions

[![First pass and selected bottles at frame 48](m1.jpg)](m1.mp4)

[Factory · 63.64 seconds](m1.mp4). At **2.33 s**, the retry finds two foreground bottles. Blue shows first-pass masks. Gold shows accepted changes and masks propagated from those changes. The status line identifies the most recent anchor. These are scene masks with their own IDs. Factory count estimates are evaluated separately.

[![A gold mask follows the wire into the soldering joint](solder.jpg)](solder.mp4)

[Soldering · 26.97 seconds](solder.mp4). At **14.00 s**, the first pass misses the thin wire. The second pass uses local contrast enhancement and the prompt “thin solder wire”. The iron remains undetected.

[![Independent gripper point over the selected mask](robotics.jpg)](robotics.mp4)

[Robotics · 28 seconds](robotics.mp4). The clip shows all 39 CI observations, holding each overhead frame for one second. Green circles mark Molmo3 reference points held out of selection. Only gripper masks are shown. Compare the overhead view at **6.50 s** with the unresolved wrist view at **23.50 s**.

## Paired local evaluation

We decoded the source media again and ran the repository's models into a new directory. We reused installed weights. Each policy evaluated the fresh first pass and reran inference only on its selected inputs. Outputs from previous benchmarks were excluded. The baseline reproduced the [previous memory results](../memory/README.md).

| Scene | First-pass inputs | Extra SAM 3 calls | Inputs with accepted changes | Main observation |
|---|---:|---:|---:|---|
| Factory | 111 | 109 | 9 | Bottle mask coverage rose from 424 to 436 frames |
| Soldering | 69 | 69 | 29 | Wire coverage rose from 277 to 326 frames with one temporal ID |
| Pick and place | 13 | 13 | 6 | Gripper masks on 6 frames, up from 0 |
| Matcha overhead | 17 | 17 | 15 | Gripper masks on 14 frames, up from 0 |
| Matcha wrist | 9 | 9 | 0 | No masks for the requested classes |
| Photos | 11 | 11 | 2 | The same 13 of 17 applicable mask probes passed |
| Total | 230 | 228 | 61 | 29 added masks and 55 replacements |

A multi-class query triggers a retry even if just one class is absent. This made retries frequent. The scene pass nearly doubled its model calls. No accuracy gain is implied by more masks alone. The wire and bottle coverage totals include flow between direct SAM anchors. The factory and soldering demos contain every frame, with model anchors every 12 frames plus the last frame.

For pick and overhead combined, 19 of the 20 new gripper masks contained the independent target point from Molmo3. This measures model agreement. No human identity labels were available. The full photo workflow still passed 22/25 checks. Red rice cakes, dark slices and a bumper scuff remained unresolved. Its probe set includes OCR and differs from the 17 prompts applicable to the scene controller. Nine manufacturing cap edit checks and the Studio desktop and mobile checks passed. Three Roboflow stills without local exports were excluded.

### What changed in tracking

| Check | First pass | Selected result |
|---|---:|---:|
| Factory unresolved positions | 417 | 416 |
| Factory withheld boxes at IoU ≥ 0.5 | 446/480 | 446/480 |
| Long absence links, correct / wrong | 54 / 2 | 54 / 2 |
| Shifted links, correct / wrong | 44 / 8 | 44 / 8 |
| Factory observations / peak per frame | 2,944 / 8 | 2,944 / 8 |
| Aerial vehicle gap links | 6,301 | 6,279 |
| Aerial track segments | 1,105 | 1,105 |
| Drone gap links | 269 | 269 |

Gap links connect observations separated by one or more missing frames. They differ from the factory metric, which counts individual empty positions. No selected field frame reused an ID or contained boxes with pairwise IoU above 0.5. These checks do not establish a unique physical count.

The factory point fallback ran on 134 frames and separately on 148 frames of the withheld test. Only one extra factory estimate passed, at frame 469. This is expensive for the observed gain. Estimates are excluded from counts. The long-absence test excludes intermediate RGB and masks, so scene retries cannot improve its score.

The traffic detector reran on 46 of 937 frames. It added 95 candidate boxes, increasing retained observations from 130,547 to 130,642. The drone detector reran on 330 of 8,916 frames. Two candidate boxes did not reduce gaps. The controller restored the baseline with 57,526 observations.

## How the policy works

1. [Scene review](../../evals/feedback.py) flags missing labels, invalid masks, scores below 0.60, or scores below 0.74 with adjacent same-class box IoU below 0.12. Each input gets at most one extra SAM 3 Video call in an independent session.
2. Missing classes trigger local contrast enhancement and targeted prompt variants. Otherwise the controller mirrors the image and maps predictions back. Existing strong objects stay untouched. A replacement must overlap the original by at least 0.50 IoU and improve the confidence and context score by at least 0.06. New masks require confidence ≥ 0.82, or ≥ 0.62 with at least 0.35 neighboring IoU. The controller rejects new masks that substantially duplicate an existing box.
3. [Factory recovery](../../evals/feedback_points.py) switches to SAM 3 Tracker point prompts in unresolved gaps bracketed by positive semantic observations. The point comes from the projected box. The candidate must meet score, overlap, shape and occupancy checks. The original and withheld runs have separate histories.
4. [Field review](../../evals/feedback_field.py) prioritizes short gaps without crossing cuts. It mirrors and reruns the detector on at most 5% of frames, then rebuilds both tracking directions. It accepts the trial only when gap links fall, segment count does not rise and the fraction of reversible links does not fall.
5. [Scoring](../../evals/feedback_audit.py) reads photo probes and Molmo3 reference points only after selection. The [English exports](../../evals/feedback_demo.py) show matched first-pass and selected frames.

## Reproduce

Follow the [memory setup](../memory/README.md#reproduce) and use a clean checkout for the image and browser checks. Select a new output directory. The full run refreshes the repository's comparison and reference outputs.

```sh
export VLM_PYTHON="$PWD/.venv-vlm/bin/python"
export BANANA_EVAL_OUT="outputs/feedback-$(date +%s)"
python -m evals.geometry_pipeline --all-ci --feedback
```

This runs the baseline and adaptive stages in order. For the reported run, independent stages were scheduled concurrently on Apple Silicon and the reference checks used an isolated checkout. Inspect `adaptive/comparison.json`, `adaptive/*.decisions.jsonl`, `adaptive/points.jsonl` and `adaptive/demo/` under the output directory. Use `python -m unittest discover -s tests -p test_scene_feedback.py` for the policy tests without model downloads.

## Media and model credits

The factory and soldering videos and thumbnails adapt [Olivier Lemoine's bottling line](https://commons.wikimedia.org/wiki/File:Cha%C3%AEne_embouteillage_effervescent.ogv) and [Kofani1997's soldering footage](https://commons.wikimedia.org/wiki/File:Soldering_method_on_wires.webm). These resized, annotated, muted comparisons retain [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The robotics comparison uses resized, sampled and annotated frames from [UCSD Pick and Place](https://huggingface.co/datasets/lerobot/ucsd_pick_and_place_dataset) and [SIGRoboticsUIUC Matcha Making](https://huggingface.co/datasets/SIGRoboticsUIUC/matcha-making-final-dataset). See [robotics revisions and licenses](../../evals/references.json), [full video hashes](../../evals/full_sources.json), [soldering import](../../evals/sam_memory.py), [uploaded photo cases](../../evals/domain_examples.json), [SAM 3 revision](../../evals/track_masks.py), [detectors](../../evals/full_video.py) and [geometry sources](../geometry/README.md).
