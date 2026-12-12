# CPU routing and specialist review

| Exact tool sets | Raw Qwen3 0.6B Q8 | With English rules |
|---|---:|---:|
| Existing domain prompts | 1/10 | 10/10 |
| Soccer intent probes | 5/7 | 7/7 |

[Per-request plans and timings](intent_results.json). Median 1345 ms after excluding the first request (3319 ms). These are development prompts used to tune the rules. The seven added probes are engineering examples. The metric compares tool sets after adding prerequisites, excluding caption synthesis. It ignores target names and answer quality. Empty segmentation targets can still require visual grounding. This measures decisions before specialist execution. Reproduce with ROUTER_GGUF pointing to Qwen3-0.6B-Q8_0.gguf and run python -m evals.intent_bench.

## Pose

Keypoint R-CNN on IMG_2744.webp, CPU, four OpenMP threads. Two calls including rendering took 8.71 and 9.05 seconds. Both detected 21 people including background detections. 19 had at least five retained points. No annotated keypoints were available for accuracy scoring. [Coordinates](pose.json).

![Pose preview](pose.webp)

## Failed soccer ball recoloring

YOLOv8n-seg at 480 produced three low scores (0.350, 0.325, 0.305). The 0.5 mask gate rejected them. In a separate resolution sweep, 512 produced a 0.561 detection on a training marker. Recoloring at 0.65 strength took 532 ms. It changed 289 pixels inside the predicted mask and zero outside. The edit passed the pixel check but failed the user intent. Increasing tint strength cannot fix localization. This diagnostic used cached and rerun YOLO predictions, separate from the SAM 3 execution path.

![Incorrectly tinted marker](false-positive.png)

Run python -m evals.geometry_bench with the Kalray ONNX file path. Normals were exercised on a synthetic ramp only. SAM 3 returned HTTP 401. No real DA3, OCR or final VLM evaluation in this run. The pose recovery test uses mocked specialist outputs.
