"""Bounded, evidence-driven re-inference for SAM 3 scene queries."""

from collections import Counter
import base64
import json
import os
from pathlib import Path
import cv2
from evals.bottle_replay import iou
from evals.full_video import ROOT, OUT
from evals.sam_memory import Video, SCENES
from evals.scene_memory import decode, describe
from evals.temporal_memory import Memory

# Only rewrite the requested concept, never supply a manual location.
ALIASES = {
    "glass bottle": "glass beverage bottle",
    "human hand": "hand",
    "electrical cable": "electric wire",
    "metal pipe": "metal tube",
    "wire": "thin solder wire",
    "soldering iron": "soldering iron tip",
    "finger": "human finger",
    "robot gripper": "robotic claw",
    "gripper finger": "robot gripper jaw",
    "rice cake": "cylindrical Korean rice cake",
    "sausage slice": "sliced sausage",
    "scratch": "paint scratch",
    "green cap": "green bottle cap",
    "mushroom": "sliced mushroom",
    "cable": "electrical cable",
    "bowl": "round bowl",
    "resistor": "electronic resistor",
}
DEST = OUT / "adaptive"


def valid(o, shape):
    x, y, w, h = o["box"]
    return (
        0 <= x
        and 0 <= y
        and min(w, h) >= 2
        and x + w <= shape[1]
        and y + h <= shape[0]
        and 12 <= o["area"] <= min(w * h, 0.95 * shape[0] * shape[1])
        and 0 <= o["score"] <= 1
    )


def overlap(o, items):
    return max((iou(o["box"], p["box"]) for p in items), default=0.0)


def quality(o, context):
    if not context:
        return o["score"]
    return 0.75 * o["score"] + 0.25 * overlap(o, context)


def retry_image(im, action):
    if action == "mirror":
        return cv2.flip(im, 1)
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(
        lab[:, :, 0]
    )
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def restore(o, width):
    x, y, w, h = o["box"]
    tile = cv2.flip(decode(o), 1)
    ok, png = cv2.imencode(".png", tile)
    if not ok:
        raise ValueError("Failed to encode retry mask")
    return dict(o, box=[width - x - w, y, w, h], mask=base64.b64encode(png).decode())


def refine(model, im, shape, labels, row, neighbors=()):
    """One fresh forward per weak frame. Keep all strong objects and native IDs."""
    original = row["items"]
    selected = list(original)
    requests = {}
    for label in labels:
        now = [o for o in original if o["label"] == label]
        context = [o for r in neighbors for o in r["items"] if o["label"] == label]
        weak = [
            o
            for o in now
            if not valid(o, shape)
            or o["score"] < 0.60
            or (o["score"] < 0.74 and context and overlap(o, context) < 0.12)
        ]
        if not now or weak:
            requests[label] = (now, context, weak)
    audit = dict(frame=row["frame"], action="pass", decisions=[])
    if not requests:
        return row, audit
    missing = any(not t[0] for t in requests.values())
    action = "contrast" if missing else "mirror"
    prompts = {k: ALIASES.get(k, k) if missing else k for k in requests}
    if len(set(prompts.values())) != len(prompts):
        prompts = {k: k for k in requests}
    audit.update(action=action, prompts=prompts)
    model.start(list(prompts.values()))
    results = model.step(0, retry_image(im, action), shape)
    if action == "mirror":
        results = [restore(o, shape[1]) for o in results]
    for label, (now, context, weak) in requests.items():
        options = [
            dict(o, label=label)
            for o in results
            if o["label"] == prompts[label] and valid(o, shape)
        ]
        options.sort(key=lambda o: -quality(o, context))
        changes = []
        if not now:
            for o in options:
                supported = overlap(o, context) >= 0.35
                if o["score"] < (0.62 if supported else 0.82):
                    continue
                if overlap(o, selected) > 0.65:
                    continue
                # Retry IDs are local to a single frame. Never inherit a session ID.
                chosen = dict(o, id=f"retry-{row['frame']}-{o['id']}", origin="retry")
                selected.append(chosen)
                changes.append(
                    dict(id=chosen["id"], after=o["score"], support=supported)
                )
        else:
            for prev in weak:
                best = next(
                    (
                        o
                        for o in options
                        if overlap(o, [prev]) >= 0.5
                        and quality(o, context) >= quality(prev, context) + 0.06
                        and o["score"] >= max(0.60, prev["score"])
                        and overlap(
                            o,
                            [
                                p
                                for p in selected
                                if p is not prev and p["label"] == label
                            ],
                        )
                        < 0.65
                    ),
                    None,
                )
                if best is None:
                    continue
                selected[selected.index(prev)] = dict(
                    best, id=prev["id"], origin="retry"
                )
                options.remove(best)
                changes.append(
                    dict(id=prev["id"], before=prev["score"], after=best["score"])
                )
        audit["decisions"].append(
            dict(
                label=label,
                trigger="missing" if not now else "weak_or_unstable",
                candidates=sum(o["label"] == prompts[label] for o in results),
                decision="accept" if changes else "keep",
                changes=changes,
            )
        )
    return dict(row, items=selected), audit


def rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def retry_clip(model, key):
    prompts, shape = SCENES[key]
    base = rows(OUT / f"{key}.sam.jsonl")
    cap = cv2.VideoCapture(str(ROOT / "field" / f"{key}.webm"))
    n = -1
    with (
        (DEST / f"{key}.sam.jsonl").open("w") as f,
        (DEST / f"{key}.decisions.jsonl").open("w") as trace,
    ):
        for i, row in enumerate(base):
            while n < row["frame"]:
                ok, im = cap.read()
                if not ok:
                    raise ValueError(key)
                n += 1
            after, event = refine(
                model,
                im,
                shape,
                prompts,
                row,
                base[max(0, i - 1) : i] + base[i + 1 : i + 2],
            )
            print(json.dumps(after), file=f)
            print(json.dumps(event), file=trace, flush=True)
            if i % 10 == 0:
                print(key, n, event["action"], flush=True)
    cap.release()


def retry_cases(model):
    from evals import tracking
    from evals.scene_cases import TARGETS

    stats = {}

    def run(key, images):
        bank = Memory()
        base = rows(OUT / f"{key}.scene.jsonl")
        counts = Counter({label: 0 for label in TARGETS[key]})
        with (
            (DEST / f"{key}.scene.jsonl").open("w") as f,
            (DEST / f"{key}.decisions.jsonl").open("w") as trace,
        ):
            for n, (im, row) in enumerate(zip(images, base, strict=True)):
                shape = row["shape"]
                result, event = refine(
                    model,
                    im,
                    shape,
                    TARGETS[key],
                    row,
                    base[max(0, n - 1) : n] + base[n + 1 : n + 2],
                )
                items = describe(cv2.resize(im, shape[::-1]), dict(result, session=0))
                bank.update(n, items)
                counts.update(x["label"] for x in items)
                result["items"] = [
                    {k: v for k, v in o.items() if k not in ("embedding", "pattern")}
                    for o in items
                ]
                print(json.dumps(result), file=f)
                print(json.dumps(event), file=trace)
        stats[key] = counts
        print(key, counts, flush=True)

    for case in json.loads(
        Path(__file__).with_name("domain_examples.json").read_text()
    )["cases"]:
        run(case["id"], [cv2.imread(str(ROOT.parent / case["image"]))])
    tracking.OUT = Path(os.getenv("BANANA_REFERENCE_DIR", ROOT / "references"))
    for case in tracking.CASES:
        if case["id"] in tracking.WINDOWS:
            _, images = tracking.frames(case)
            run(case["id"], images[:, :, :, ::-1].copy())
    (DEST / "scene-cases.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="+", choices=[*SCENES, "suite"])
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True, parents=True)
    model = Video()
    for key in args.cases:
        if key == "suite":
            retry_cases(model)
        else:
            retry_clip(model, key)


def infer_scene(path, targets, out, *, stride=12, feedback=True):
    """Process a local still or a complete video. Each run starts with a new SAM session."""
    if isinstance(targets, str):
        targets = [targets]
    labels = [label.strip() for label in targets]
    if not labels or not all(labels) or len(set(labels)) != len(labels):
        raise ValueError("Use distinct nonempty targets")
    if not isinstance(stride, int) or stride < 1:
        raise ValueError("Stride must be a positive integer")
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    from evals.scene_memory import dense

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    image = cv2.imread(str(path)) if cv2.haveImageReader(str(path)) else None

    def frames():
        if image is not None:
            yield 0, image
            return
        cap = cv2.VideoCapture(str(path))
        n = 0
        try:
            while True:
                ok, im = cap.read()
                if not ok:
                    break
                if n % stride == 0:
                    yield n, im
                last = im
                n += 1
            if not n:
                raise ValueError("Unreadable media")
            if (n - 1) % stride:
                yield n - 1, last
        finally:
            cap.release()

    model = Video()
    base = []
    for i, (n, im) in enumerate(frames()):
        if not i:
            shape = [max(1, round(x * 800 / max(im.shape[:2]))) for x in im.shape[:2]]
        if i % 12 == 0:
            model.start(labels)
        base.append(dict(frame=n, session=i // 12, items=model.step(i % 12, im, shape)))
    selected = []
    attempts = accepted = 0
    with (
        (out / "decisions.jsonl").open("w") as log,
        (out / "baseline.jsonl").open("w") as first,
    ):
        for i, ((n, im), row) in enumerate(zip(frames(), base, strict=True)):
            if n != row["frame"]:
                raise ValueError("Input changed during inference")
            print(json.dumps(row), file=first)
            result, event = (
                refine(
                    model,
                    im,
                    shape,
                    labels,
                    row,
                    base[max(0, i - 1) : i] + base[i + 1 : i + 2],
                )
                if feedback
                else (row, dict(frame=n, action="disabled", decisions=[]))
            )
            attempts += event["action"] not in ("pass", "disabled")
            accepted += sum(len(x["changes"]) for x in event["decisions"])
            print(json.dumps(event), file=log)
            selected.append(result)
    cap = cv2.VideoCapture(str(path)) if image is None else None
    try:
        with (out / "scene.jsonl").open("w") as f:
            for row in dense(cap, selected, shape) if cap is not None else selected:
                print(json.dumps(dict(row, shape=shape)), file=f)
    finally:
        if cap is not None:
            cap.release()
    return dict(
        frames=base[-1]["frame"] + 1,
        anchors=len(base),
        retries=attempts,
        accepted_masks=accepted,
        output=str(out),
    )
