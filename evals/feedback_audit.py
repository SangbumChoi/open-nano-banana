"""Compare paired predictions on the same decoded inputs, without ground-truth claims."""

from collections import Counter
import json
import os
import re
from pathlib import Path
from evals.feedback import rows, DEST
from evals.full_video import OUT
from evals.sam_memory import SCENES
from evals.scene_cases import TARGETS
from evals import scene_memory, memory_audit


def summarize(key):
    events = rows(DEST / f"{key}.decisions.jsonl")
    suffix = "sam" if key in SCENES else "scene"
    before, after = [rows(folder / f"{key}.{suffix}.jsonl") for folder in (OUT, DEST)]
    stats = Counter()
    decisions = Counter()
    for a, b, e in zip(before, after, events, strict=True):
        if a["frame"] != b["frame"] or e["frame"] != b["frame"]:
            raise ValueError(key)
        left = {o["label"] for o in a["items"]}
        right = {o["label"] for o in b["items"]}
        if left - right:
            raise ValueError("Lost requested class")
        stats["inputs"] += 1
        stats["original_label_frames"] += len(left)
        stats["selected_label_frames"] += len(right)
        stats["calls"] += e["action"] != "pass"
        stats["accepted_frames"] += any(d["changes"] for d in e["decisions"])
        for d in e["decisions"]:
            decisions[d["decision"]] += 1
            for change in d["changes"]:
                stats["replaced" if "before" in change else "new"] += 1
    return dict(stats, decisions=dict(decisions))


def spot_audit(folder):
    # Independent diagnostics. No annotated coordinates enter selection.
    root = Path(os.environ.get("BANANA_CI_DIR", OUT.parent.parent))
    probes = json.loads((root / "evals/domain_probes.json").read_text())
    hits = {}
    for name, probe in probes.items():
        width, height = probe["size"]
        (row,) = rows(folder / f"{name}.scene.jsonl")
        sy, sx = row["shape"][0] / height, row["shape"][1] / width
        for target, pattern, x, y, r in probe["points"]:
            if not any(re.search(pattern, label, re.I) for label in TARGETS[name]):
                continue
            hit = False
            for o in row["items"]:
                if o["score"] < 0.5 or not re.search(pattern, o["label"], re.I):
                    continue
                a, b, w, h = o["box"]
                x0, y0 = max(0, int((x - r) * sx) - a), max(0, int((y - r) * sy) - b)
                x1, y1 = (
                    min(w, int((x + r + 1) * sx) - a),
                    min(h, int((y + r + 1) * sy) - b),
                )
                if x0 < x1 and y0 < y1 and scene_memory.decode(o)[y0:y1, x0:x1].any():
                    hit = True
                    break
            hits[name + "/" + target] = hit
    return hits


def gripper_audit(folder):
    root = Path(os.environ.get("BANANA_CI_DIR", OUT.parent.parent))
    output = {}
    for k, target in [("top", "right"), ("pick", "gripper")]:
        track = json.loads((root / "outputs/tracking" / f"{k}.studio.json").read_text())
        stats = Counter(frames=len(track["frames"]), points=0, mask_frames=0, hits=0)
        for r, reference in zip(
            rows(folder / f"{k}.scene.jsonl"), track["frames"], strict=True
        ):
            masks = [o for o in r["items"] if o["label"] == "robot gripper"]
            stats["mask_frames"] += bool(masks)
            for point in reference["items"]:
                if point["id"].split("-")[0] != target:
                    continue
                stats["points"] += 1
                h, w = r["shape"]
                x, y = point["point"]
                for o in masks:
                    a, b, c, d = o["box"]
                    u, v = (
                        round(x * w / track["width"]) - a,
                        round(y * h / track["height"]) - b,
                    )
                    if 0 <= u < c and 0 <= v < d and scene_memory.decode(o)[v, u]:
                        stats["hits"] += 1
                        break
        output[k] = dict(stats)
    return output


def main(all_ci):
    for key in SCENES:
        scene_memory.run(key, DEST)
    memory_audit.main(DEST, rows(DEST / "points.jsonl"))
    report = {
        "scenes": {k: summarize(k) for k in [*SCENES, *(TARGETS if all_ci else ())]}
    }
    for folder, name in [(OUT, "baseline"), (DEST, "selected")]:
        result = json.loads((folder / "memory.json").read_text())
        for key in ("occlusion", "shifted_occlusion"):
            for bucket in result[key].values():
                bucket.pop("links")
        report[name] = result
        for key in SCENES:
            report[name][key] = json.loads((folder / f"{key}.scene.json").read_text())
        if all_ci:
            report[name]["grippers"] = gripper_audit(folder)
            report[name]["mask_spots"] = spot_audit(folder)
            report[name]["cases"] = json.loads(
                (folder / "scene-cases.json").read_text()
            )
    if all_ci:
        for key in ["d0", "p0"]:
            item = json.loads((DEST / f"{key}.decision.json").read_text())
            item.pop("calls")
            report[key] = item
    (DEST / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--all-ci", action="store_true")
    main(parser.parse_args().all_ci)
