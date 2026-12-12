"""CPU preview for the Kalray YOLOv8n-seg optimized ONNX export."""
import json
import sys
import cv2
import numpy as np
import onnxruntime as ort
from pathlib import Path

labels = ('person bicycle car motorcycle airplane bus train truck boat traffic-light hydrant stop-sign meter bench bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella handbag tie suitcase frisbee skis snowboard sports-ball kite baseball-bat glove skateboard surfboard racket bottle wine-glass cup fork knife spoon bowl banana apple sandwich orange broccoli carrot hot-dog pizza donut cake chair couch plant bed table toilet tv laptop mouse remote keyboard phone microwave oven toaster sink fridge book clock vase scissors teddy hairdryer toothbrush').split()


def detect(session, image, size):
    rgb = cv2.cvtColor(cv2.resize(image, (size, size)), cv2.COLOR_BGR2RGB)
    x = np.zeros((640, 640, 3), np.float32)
    x[:size, :size] = rgb / 255
    proto, a, ma, mb, mc, b, c = session.run(None, {'images': x.transpose(2, 0, 1)[None]})
    candidates = []
    for stride, head, coef in zip((8, 16, 32), (a, b, c), (ma, mb, mc)):
        logits = head[0, 64:]
        for y, i in zip(*np.where(logits.max(0) > -1.1)):
            cls = int(logits[:, y, i].argmax())
            score = float(1 / (1 + np.exp(-logits[cls, y, i])))
            z = head[0, :64, y, i].reshape(4, 16)
            w = np.exp(z - z.max(1, keepdims=True))
            l, t, r, bottom = (w / w.sum(1, keepdims=True)) @ np.arange(16)
            box = np.array([i+.5-l, y+.5-t, l+r, t+bottom]) * stride
            candidates.append((cls, score, box.tolist(), coef[0, :, y, i]))
    rows = []
    for cls in sorted(set(v[0] for v in candidates)):
        group = [v for v in candidates if v[0] == cls]
        keep = cv2.dnn.NMSBoxes([g[2] for g in group], [g[1] for g in group], .25, .45)
        for idx in np.asarray(keep).flatten():
            _, score, (x, y, w, h), weights = group[idx]
            mask = (weights @ proto[0].reshape(32,-1)).reshape(160,160)
            mask = cv2.resize(mask, (640,640))[:size,:size] > 0
            yy, xx = np.ogrid[:size,:size]
            mask &= (xx>=x)&(xx<x+w)&(yy>=y)&(yy<y+h)
            if not mask.any():
                continue
            contours, _ = cv2.findContours(mask.astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            paths = [(cv2.approxPolyDP(p, 1.5, True).reshape(-1,2)*640/size).round().astype(int).tolist() for p in contours if len(p)>2]
            rows.append(dict(label=labels[cls], score=round(score,3), area=round(float(mask.mean()),5), paths=paths))
    return rows


if __name__ == '__main__':
    session = ort.InferenceSession(sys.argv[1], providers=['CPUExecutionProvider'])
    results = {}
    for case in json.loads(Path('evals/domain_examples.json').read_text())['cases']:
        image = cv2.imread(case['image'])
        runs = [detect(session, image, 480)]
        if max((r['score'] for r in runs[0]), default=0) < .6:
            runs.append(detect(session, image, 640))
        results[case['id']] = runs
        print(case['id'], [[r['label'] for r in run][:10] for run in runs])
    Path('frontend/instances.json').write_text(json.dumps(results,separators=(',',':')))
