# Can visual embeddings catch a wrong edit target?

[Source frame](domain_images/IMG_2744.webp) · [Earlier failure](performance.md) · [Raw scores](jepa_results.json)

The 512px YOLO proposal with score 0.561 was a training marker. We froze
candidate centers from the earlier resolution sweep and asked whether a
reference-based reranker could promote a ball. The ranking is offline and
does not bypass the runtime mask confidence gate.

| Original proposal pool | Detector top | Pixel cosine top | I-JEPA top |
|---|---|---|---|
| 480 | Marker | Distant ball | Foreground ball |
| 512 | Marker | Foreground ball | Foreground ball |
| 640 | Unclear white spot | Foreground ball | Foreground ball |

Both rerankers kept the same winners when fed grayscale crops. Detection
was only run on RGB. A distant ball is also valid for the original plural
request. Neither ranking establishes coverage of all balls. On grayscale
I-JEPA even gave the distant ball a negative margin, so a zero cutoff would
miss it. This does not establish an advantage over pixel similarity.

Two hand-picked references from this frame are a ball held by a person
and a white marker. For each fixed 48px crop, subtract cosine similarity
to the marker from similarity to the ball. Compare normalized flattened
pixels and mean-pooled final patch features. Scores are margins, not probabilities.
The three pools reuse one frame and overlapping candidates. The reference
selection uses knowledge of the scene. This measures appearance matching
only. No dynamics, causal prediction or edit quality were evaluated.

Run `python -m evals.jepa_probe` from the root with torch, Pillow, NumPy and
transformers (run used CPU torch 2.8.0, transformers 4.57.3, four OpenMP threads).
[Weights](https://huggingface.co/facebook/ijepa_vith14_1k) are pinned in the script.
The two forward batches of six crops took 17.69 s combined, including first
weight access. This is not a per-query latency measurement.

Before enabling this as a refinement tool, freeze references from other
scenes and compare against pixels on held-out images with similar colors,
occlusions and multiple instances. Measure incorrect edits and missed targets
at equal coverage. For dynamics, use sequences with future frames withheld.
