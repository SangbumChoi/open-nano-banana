"""Independent, class-agnostic FastSAM-S pass on the entire bottling recording."""

import base64
import json
import cv2
import numpy as np

from evals.full_video import ROOT, OUT, checked_download

URL = "https://huggingface.co/SpatialHub/fastsam-onnx/resolve/47e724babb1a5877368a218b76f04b0443eef077/FastSAM-s.onnx"
SHA = "54fc73df090c358b314c5487a8d85bc12ce34ef067337123f43563b84b664ff1"
SIZE = (448, 800)


def masks(session, image):
    small = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)
    blob = cv2.dnn.blobFromImage(small, 1 / 255, swapRB=True)
    output, proto = session.run(None, {"images": blob})
    pred = output[0].T
    pred = pred[pred[:, 4] > 0.25]
    boxes = pred[:, :4].copy()
    boxes[:, :2] -= boxes[:, 2:4] / 2
    result = []
    for i in cv2.dnn.NMSBoxes(boxes.tolist(), pred[:, 4].tolist(), 0.25, 0.65):
        x, y, w, h = boxes[i].round().astype(int)
        left, t = max(0, x), max(0, y)
        r, b = min(SIZE[0], x + w), min(SIZE[1], y + h)
        if (
            r - left < 6
            or b - t < 18
            or (b - t) < (r - left) * 0.9
            or r - left > SIZE[0] * 0.6
        ):
            continue
        logits = np.einsum("i,ijk->jk", pred[i, 5:], proto[0])
        tile = (cv2.resize(logits, SIZE)[t:b, left:r] > 0).astype(np.uint8) * 255
        if cv2.countNonZero(tile) < 60:
            continue
        x0, y0, bw, bh = cv2.boundingRect(tile)
        ok, png = cv2.imencode(".png", tile[y0 : y0 + bh, x0 : x0 + bw])
        if not ok:
            raise ValueError("PNG encoding failed")
        result.append(
            [
                int(left + x0),
                int(t + y0),
                bw,
                bh,
                round(float(pred[i, 4]), 4),
                base64.b64encode(png).decode(),
            ]
        )
    return result


def run():
    import onnxruntime as ort

    OUT.mkdir(parents=True, exist_ok=True)
    source = ROOT / "field/m1.webm"
    spec = json.loads((ROOT.parent / "evals/full_sources.json").read_text())["m1"]
    source.parent.mkdir(exist_ok=True)
    checked_download(spec["url"], source, spec["sha256"])
    path = OUT / "FastSAM-s.onnx"
    checked_download(URL, path, SHA)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4
    s = ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])
    cap = cv2.VideoCapture(str(source))
    temp = OUT / "m1.masks.partial"
    with temp.open("w") as f:
        for n in range(spec["frames"]):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Missing frame {n}")
            proposals = masks(s, frame)
            print(json.dumps([n, proposals]), file=f)
            if n % 100 == 0:
                print(n, len(proposals), flush=True)
        if cap.read()[0]:
            raise ValueError("Unexpected frame count")
    cap.release()
    temp.replace(OUT / "m1.masks")


if __name__ == "__main__":
    run()
