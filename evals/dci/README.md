# DCI scene replay and OCR

This suite uses the photos from `evals/domain_examples.json` as Studio imports. It tests editing on the layers returned for each photo. It does not score the free-form answers to the original prompts.

## Try the grid

In Studio, choose a profile, then **Open Nano Banana → Open OCR sample**. The 721 × 257 label sheet has two rows, three columns, two independent PASS labels and one blank. To use your own sheet, open the image and choose **Extract text by grid**. Re-extraction starts from the original image and replaces the scene after confirmation.

1. Set rows and columns, up to 36 total cells. The overlay uses one-based IDs in reading order. Equal boundaries are floor(i × width / columns) and floor(j × height / rows). Right and bottom edges are exclusive.
2. For uneven boxes, open **Custom dividers in pixels**. Enter internal x positions such as `220,510` and y positions such as `117` for this sample. The second cell in row two then covers x from 220 through 509 and y from 117 through 256. Positions must increase and exclude the outer image edges.
3. Keep words inside each cell with a margin. Each nonuniform crop goes through OCR. The detector estimates the paper color from the perimeter and groups ink into horizontal bands. Each matching line gets an independent mask translated into image coordinates. Ambiguous line counts produce a review warning. Blank cells retain their location. Widely separated glyphs in single alphabetic strings can trigger a spacing suggestion applied to the label. Check the raw OCR in the warning before accepting a product code.
4. Select a line in Layers. Arrow keys move it one pixel, Shift plus an arrow moves it ten. Double-click to edit. **Export → Selected layer SVG** saves a single component on the original artboard. **Layered SVG** keeps all groups, including the repaired bitmap background. The original cell bounds stay attached as data-grid attributes when the layer moves. SVG text uses an approximate font. PNG retains the source glyph pixels until the text or font changes.

The endpoint accepts multipart POST requests to `/studio/grid` with image, profile, rows, columns and optional xcuts and ycuts. It returns cells, layers and warnings. The grid targets printed text on relatively flat backgrounds. Ruling lines, perspective, textured paper or merged glyphs can interfere.

## Repeat the experiment

Start the local Studio API on port 8000 with both model profiles installed. From the repository root run

```sh
npm ci --prefix evals/dci
.venv/bin/python -m evals.dci_collect
.venv/bin/python -m evals.dci_grid
.venv/bin/python -m evals.dci_loop
.venv/bin/python -m evals.dci_summary
```

Append `--refresh` to collection after changing a model or import pipeline. Otherwise completed scenes are reused by image digest and profile. Rerun grid collection after OCR changes. Replay normally regenerates every effect. Use `--reuse` for incremental replay, or `--strict` to exit nonzero for missing cases, failed checks or poor tray matches. The report is in `comparisons/dci/report.json`, with grid components alongside it and photo renders in `outputs/dci/renders`.

- The same Studio SVG serializer feeds an independent resvg renderer. Replays compare the initial raster with the input, verify layer counts, tint, blur, visibility and reset, and test left, right and down from a common baseline. Movement checks enforce changes inside the union of the old and new masks. Optical flow reports the median displacement error of tracked corners separately. These are image features, not anatomical keypoints.
- Object counts on photos are observations. Synthetic trays have four, five and six washers with known centers. Each expected ring needs a distinct best match with IoU at least 0.75 and matching total count. A contour detector supplies a separate count for high-contrast circular parts with holes.
- For background reconstruction, hide a central square or trim a border before filling. Compare mean absolute RGB error over only those missing pixels on a 0–255 scale. Lower is better. The border methods extrapolate nearby pixels and preserve the center. These tests cannot measure the unseen real scene behind an object.

For the Chromium test, install the browser with `evals/dci/node_modules/.bin/playwright install chromium`, then run `node evals/dci/browser.cjs` against the local server. It reads the sample twice, verifies divider validation and independent movement, and inspects both downloaded SVGs.

If a photo profile produces no object, its discovery check fails and the replay uses a labeled central test crop only to exercise the rendering pipeline.

## Manufacturing line

Run `python -m evals.compare --case manufacturing-line --skip-baseline` and then `python -m evals.manufacturing --collect` after installing the renderer dependencies. Omit `--collect` on subsequent replays of the same image to reuse the cached tile predictions.

The dense inspection test runs SAM 3 on overlapping vertical strips and merges them with full-frame proposals. It rejects weak detections, clipped seam fragments and predominantly non-green regions, assigning overlapping pixels by confidence. It uses visible green bulbs as a proxy for bottles. Occlusion, reflections and fragmented masks can lead to undercounts and overcounts. Standard Studio auto-discovery caps its layer list and should not be used to count this scene.

In `comparisons/manufacturing/inspection.svg`, yellow boxes identify the six manually checked cap centers on the straight run at right. Each must belong to a distinct instance. The separate `layers.svg` contains independently movable PNG cutouts in SVG groups and a reconstructed background. The movement checks use simulated edits of this still image. Neither conveyor speed nor production throughput is measured.
