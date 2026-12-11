"""Run a user-authored JSONL use-case suite against local models."""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.planning import plan_query, validate_plan  # noqa: E402
from backend.runtime import execute_plan  # noqa: E402


def load_cases(path: Path) -> list[dict[str, Any]]:
    cases = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            case = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        required = {"id", "image", "query", "expected_tasks", "checks"}
        missing = required - case.keys()
        if missing:
            raise ValueError(f"{path}:{line_number}: missing fields: {', '.join(sorted(missing))}")
        if not isinstance(case["expected_tasks"], list) or not isinstance(case["checks"], list):
            raise ValueError(f"{path}:{line_number}: expected_tasks and checks must be arrays")
        for check_index, check in enumerate(case["checks"], 1):
            kind = check.get("type") if isinstance(check, dict) else None
            fields = {
                "grounding_iou": {"label", "box"}, "mask_iou": {"label", "mask"},
                "ocr_contains": {"text"}, "caption_contains": {"terms"},
                "depth_order": {"near_index", "far_index"},
            }
            if kind not in fields:
                raise ValueError(f"{path}:{line_number}: unsupported check type at checks[{check_index - 1}]")
            missing_check_fields = fields[kind] - check.keys()
            if missing_check_fields:
                raise ValueError(f"{path}:{line_number}: check {check_index} missing fields: "
                                 f"{', '.join(sorted(missing_check_fields))}")
        cases.append(case)
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError(f"{path}: case ids must be unique")
    return cases


def validate_case_files(cases: list[dict[str, Any]], base_dir: Path) -> None:
    for case in cases:
        image_path = (base_dir / case["image"]).resolve()
        if not image_path.is_file():
            raise FileNotFoundError(f"{case['id']}: image not found: {image_path}")
        for check in case["checks"]:
            if check["type"] == "mask_iou":
                mask_path = (image_path.parent / check["mask"]).resolve()
                if not mask_path.is_file():
                    raise FileNotFoundError(f"{case['id']}: mask not found: {mask_path}")


def _iou(left: list[float], right: list[float]) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_left = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    area_right = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    return intersection / max(area_left + area_right - intersection, 1e-9)


def check_case(case: dict[str, Any], image_path: Path, execution: dict[str, Any]) -> list[dict[str, Any]]:
    plan = plan_query(case["query"])
    validate_plan(plan)
    actual_tasks = [node.task for node in plan]
    checks = [{"name": "task_plan", "passed": set(actual_tasks) == set(case["expected_tasks"]),
               "expected": case["expected_tasks"], "actual": actual_tasks}]
    max_tasks = case.get("max_tasks")
    if max_tasks is not None:
        checks.append({"name": "task_budget", "passed": len(actual_tasks) <= int(max_tasks),
                       "expected": int(max_tasks), "actual": len(actual_tasks)})

    node_map = {node.task: execution["results"][node.id].get("output")
                for node in plan if execution["results"].get(node.id, {}).get("status") == "ok"}
    for index, check in enumerate(case["checks"], 1):
        kind = check["type"]
        name = check.get("name", f"{kind}_{index}")
        passed = False
        detail: dict[str, Any] = {}
        if kind == "ocr_contains":
            output = node_map.get("ocr", {})
            text = output.get("text", "") if isinstance(output, dict) else " ".join(
                row.get("text", "") for row in output)
            expected = str(check["text"]).casefold()
            passed = expected in text.casefold()
            detail = {"expected": check["text"], "actual": text}
        elif kind == "grounding_iou":
            predictions = node_map.get("regions", [])
            target = str(check["label"]).casefold()
            matches = [row for row in predictions if target in row.get("label", "").casefold()]
            best = max((_iou(row["box"], check["box"]) for row in matches), default=0.0)
            threshold = float(check.get("min_iou", 0.5))
            passed = best >= threshold
            detail = {"min_iou": threshold, "best_iou": round(best, 4)}
        elif kind == "mask_iou":
            predictions = node_map.get("regions", [])
            target = str(check["label"]).casefold()
            matches = [row for row in predictions if target in row.get("label", "").casefold()]
            if matches:
                predicted = Image.open(io.BytesIO(base64.b64decode(matches[0]["mask_png_base64"]))).convert("1")
                expected = Image.open((image_path.parent / check["mask"]).resolve()).convert("1")
                if predicted.size != expected.size:
                    predicted = predicted.resize(expected.size, Image.Resampling.NEAREST)
                # Pixel counts, not bounding-box areas.
                pred_bits, expected_bits = list(predicted.getdata()), list(expected.getdata())
                inter_count = sum(a and b for a, b in zip(pred_bits, expected_bits))
                union_count = sum(a or b for a, b in zip(pred_bits, expected_bits))
                score = inter_count / max(union_count, 1)
                threshold = float(check.get("min_iou", 0.5))
                passed = score >= threshold
                detail = {"min_iou": threshold, "mask_iou": round(score, 4)}
        elif kind == "caption_contains":
            output = node_map.get("caption", {})
            caption = str(output.get("answer", "") if isinstance(output, dict) else output).casefold()
            missing = [term for term in check["terms"] if str(term).casefold() not in caption]
            passed = not missing
            detail = {"missing_terms": missing, "actual": caption}
        elif kind == "depth_order":
            values = node_map.get("depth", {}).get("region_depths", [])
            by_index = {int(row["instance_index"]): float(row["mean_relative_depth"])
                        for row in values}
            near, far = int(check["near_index"]), int(check["far_index"])
            passed = near in by_index and far in by_index and by_index[near] < by_index[far]
            detail = {"near_value": by_index.get(near), "far_value": by_index.get(far),
                      "interpretation": "lower relative depth means nearer"}
        else:
            raise ValueError(f"unsupported check type: {kind}")
        checks.append({"name": name, "passed": passed, **detail})
    return checks


def run_suite(cases: list[dict[str, Any]], base_dir: Path) -> dict[str, Any]:
    results = []
    for case in cases:
        image_path = (base_dir / case["image"]).resolve()
        if not image_path.is_file():
            raise FileNotFoundError(f"{case['id']}: image not found: {image_path}")
        image = Image.open(image_path).convert("RGB")
        plan = plan_query(case["query"])
        validate_plan(plan)
        execution = execute_plan(image, case["query"], plan)
        checks = check_case(case, image_path, execution)
        results.append({"id": case["id"], "passed": all(item["passed"] for item in checks), "checks": checks,
                        "trace": execution["trace"]})
    check_count = sum(len(result["checks"]) for result in results)
    passed_count = sum(sum(check["passed"] for check in result["checks"]) for result in results)
    return {"cases": len(results), "passed_cases": sum(row["passed"] for row in results),
            "checks": check_count, "passed_checks": passed_count,
            "pass_rate": passed_count / max(check_count, 1), "results": results}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, help="JSONL use-case suite")
    parser.add_argument("--base-dir", type=Path, default=ROOT, help="base directory for case image paths")
    parser.add_argument("--validate-only", action="store_true", help="check dataset syntax without loading models")
    args = parser.parse_args()
    cases = load_cases(args.cases)
    if not cases:
        raise SystemExit("The case file contains no use cases; add user-authored cases before running model evaluation.")
    validate_case_files(cases, args.base_dir)
    if args.validate_only:
        print(json.dumps({"valid_cases": len(cases)}, indent=2))
        return 0
    report = run_suite(cases, args.base_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed_cases"] == report["cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
