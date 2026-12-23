"""Run bidirectional mask propagation between SAM 3 anchors and assign scene IDs."""

import base64
from collections import defaultdict
import json
import cv2
import numpy as np
from evals.full_video import OUT, ROOT
from evals.sam_memory import SCENES
from evals.temporal_memory import Memory
from evals.bottle_replay import iou


def decode(item):
    return cv2.imdecode(np.frombuffer(base64.b64decode(item["mask"]), np.uint8), 0)


def unit(x):
    return x / max(1e-7, np.linalg.norm(x))


def describe(im, row):
    items = []
    for o in sorted(row["items"], key=lambda x: -x["score"]):
        x, y, w, h = o["box"]
        tile = decode(o)
        if any(
            a["label"] == o["label"] and iou(a["box"], o["box"]) > 0.85 for a in items
        ):
            continue
        crop = im[y : y + h, x : x + w]
        feat = cv2.calcHist([crop], [0, 1, 2], tile, [6, 6, 6], [0, 256] * 3).flatten()
        pattern = (
            cv2.resize(tile, (12, 12), interpolation=cv2.INTER_AREA)
            .astype(float)
            .flatten()
        )
        items.append(
            dict(
                o,
                native=(row["session"], o["id"]),
                embedding=unit(np.sqrt(feat)),
                pattern=unit(pattern),
            )
        )
    return items


def propagate(images, row):
    gray = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in images]
    engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    h, w = gray[0].shape
    grid = np.indices((h, w), np.float32)[::-1].transpose(1, 2, 0)
    field = grid.copy()
    for a, b in zip(gray, gray[1:]):
        flow = engine.calc(b, a, None)
        field = cv2.remap(
            field, grid + flow, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        objects = []
        for o in row["items"]:
            x, y, bw, bh = o["box"]
            x0, y0 = max(0, x - 100), max(0, y - 100)
            local = field[y0 : y + bh + 100, x0 : x + bw + 100] - np.array(
                [x, y], np.float32
            )
            tile = cv2.remap(decode(o), local, None, cv2.INTER_NEAREST)
            area = cv2.countNonZero(tile)
            if not 0.5 * o["area"] <= area <= 1.8 * o["area"]:
                continue
            left, t, r, d = cv2.boundingRect(tile)
            png = cv2.imencode(".png", tile[t : t + d, left : left + r])[1]
            objects.append(
                dict(
                    o,
                    mask=base64.b64encode(png).decode(),
                    area=area,
                    box=[x0 + left, y0 + t, r, d],
                    kind="flow",
                )
            )
        yield objects


def dense(cap, anchors, shape):
    def read():
        ok, im = cap.read()
        if not ok:
            raise ValueError("Missing source frame")
        return cv2.resize(im, shape[::-1])

    bank = Memory()

    def anchor(row, im):
        items = describe(im, row)
        bank.update(row["frame"], items)
        return dict(
            frame=row["frame"],
            items=[
                dict(
                    {k: v for k, v in x.items() if k not in ("embedding", "pattern")},
                    kind="sam",
                )
                for x in items
            ],
        )

    im = read()
    left = anchor(anchors[0], im)
    if left["frame"] != 0:
        raise ValueError("Missing start")
    yield left
    for raw in anchors[1:]:
        steps = raw["frame"] - left["frame"]
        images = [im] + [read() for _ in range(steps)]
        im = images[-1]
        right = anchor(raw, im)
        reverse = list(propagate(images[:0:-1], right))[::-1]
        for n, (a, b) in enumerate(
            zip(propagate(images[:-1], left), reverse, strict=True), 1
        ):
            other = {x["memory"]: x for x in b}
            objects = []
            for x in a:
                y = other.get(x["memory"])
                if y and iou(x["box"], y["box"]) >= 0.35:
                    objects.append(x if n * 2 <= steps else y)
            yield dict(frame=left["frame"] + n, items=objects)
        yield right
        left = right
    if cap.read()[0]:
        raise ValueError("Missing last anchor")


def run(key, folder=OUT):
    anchors = list(
        map(json.loads, (folder / f"{key}.sam.jsonl").read_text().splitlines())
    )
    cap = cv2.VideoCapture(str(ROOT / "field" / f"{key}.webm"))
    stats = defaultdict(
        lambda: dict(native=set(), memory=set(), sam=0, flow=0, frames=0)
    )
    with (folder / f"{key}.scene.jsonl").open("w") as f:
        for n, row in enumerate(dense(cap, anchors, SCENES[key][1])):
            if n != row["frame"] or len({o["memory"] for o in row["items"]}) != len(
                row["items"]
            ):
                raise ValueError(n)
            for label in {o["label"] for o in row["items"]}:
                stats[label]["frames"] += 1
            for o in row["items"]:
                s = stats[o["label"]]
                s["native"].add(o["native"])
                s["memory"].add(o["memory"])
                s[o["kind"]] += 1
            print(json.dumps(row), file=f)
    cap.release()
    report = dict(frames=n + 1, anchors=len(anchors), labels=stats)
    (folder / f"{key}.scene.json").write_text(json.dumps(report, default=len, indent=2))
    print(json.dumps(report, default=len))


if __name__ == "__main__":
    import sys

    cv2.setNumThreads(2)
    for key in sys.argv[1:]:
        run(key)
