# External image and video cases

[Source manifest](references.json) records each original URL and local file
under `outputs/references/`. The Hugging Face files use immutable dataset
revisions and SHA-256. Camera names come from the LeRobot repository paths.
The selected timestamps and expected answers were visually reviewed for
this evaluation. They are not official dataset annotations.

| Source and publisher | Import destination | Evaluation |
|---|---|---|
| [korki14 / drones-srdze](https://universe.roboflow.com/korki14/drones-srdze/images/8w5s5PyO61aMWmDbW0aD?queryText=&pageSize=100&startingIndex=0&browseQuery=true) | drones.jpg · pending | Point to drones, excluding birds and clouds |
| [imagenes-lmahz / aerial-cars-rqcqh](https://universe.roboflow.com/imagenes-lmahz/aerial-cars-rqcqh/images/1e8w9pa4nelCKA29HDob?queryText=&pageSize=100&startingIndex=0&browseQuery=true) | cars.jpg · pending | Find cars, including partial vehicles at image edges |
| [sffood / robot-eqzvw](https://universe.roboflow.com/sffood/robot-eqzvw/images/43w6wHM4tQ1maSSYNElq?queryText=&pageSize=100&startingIndex=0&browseQuery=true) | robot.jpg · pending | Separate robots from people and equipment |
| [lerobot / UCSD pick and place](https://huggingface.co/datasets/lerobot/ucsd_pick_and_place_dataset/resolve/5af7ee806291f5b95eafafe29eaf1d31012fcc03/videos/observation.images.image/chunk-000/file-000.mp4) · MIT | pick.mp4 · image | Follow the blue pot from 0 to 3 to 6 s |
| [SIGRoboticsUIUC / matcha making](https://huggingface.co/datasets/SIGRoboticsUIUC/matcha-making-final-dataset/resolve/a20f102658bd634c3004a51c84470bf9d21bd924/videos/observation.images.left/chunk-000/file-000.mp4) · Apache-2.0 | matcha.mp4 · left | Count gripper jaws at 0 s with 2 and 4 s context |
| [SIGRoboticsUIUC / matcha making](https://huggingface.co/datasets/SIGRoboticsUIUC/matcha-making-final-dataset/resolve/a20f102658bd634c3004a51c84470bf9d21bd924/videos/observation.images.top_rgb/chunk-000/file-000.mp4) · Apache-2.0 | top.mp4 · top_rgb | Identify the reaching arm at 15 s with 0 and 30 s context |

Roboflow Universe links are viewer pages. HTTP 403 prevented importing
the files. Supply the exact authorized exports at the paths above to enable
the image prompts. No Roboflow annotations or usage licenses were retrieved.
Answers to unlabelled image prompts require manual review. Missing images
remain labelled as pending in every report.

Run `python -m evals.references --fetch --infer` with the inference
dependencies and Transformers 5.27.1. This downloads missing pinned videos,
checks hashes, extracts zero-based frames, and runs [Molmo3-4B](https://huggingface.co/allenai/Molmo3-4B)
on chronological image sequences. To audit frames only omit `--infer`.
Open `outputs/references/index.html` beside report.json and the PNGs.
The model revision and per-frame source offsets are in the report.

Push and PR tests verify the manifest and synthetic decoding offline.
The CI workflow's manual model evaluation includes the real references
on a self-hosted GPU. The artifact contains the review page, report and
sample frames. Original MP4s stay outside Git and the artifact.
