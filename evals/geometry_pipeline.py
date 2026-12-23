"""Fresh video and optional local CI comparison, keeping published exports untouched."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


def stages(all_ci, memory=False, feedback=False):
    yield from (
        "full_video m1",
        "full_bottles",
        "full_tracks m1",
        "bottle_masks",
        "bottle_embedding",
    )
    if all_ci:
        yield from (
            "compare",
            "manufacturing --collect",
            "domain_audit",
            "video_e2e",
            "full_loop d0",
            "full_loop p0",
        )
    yield "geometry photos windows m1 p0 d0" if all_ci else "geometry m1"
    yield "geometry_reid"
    yield (
        "geometry --large photos windows m1 p0 d0" if all_ci else "geometry --large m1"
    )
    yield "geometry_reid --large"
    yield "geometry_render --large"
    if all_ci:
        yield "geometry_audit"
        yield "geometry_gallery"
    if memory or feedback:
        yield "sam_memory m1 solder"
        yield "scene_memory m1 solder"
        if all_ci:
            yield "scene_cases"
        yield "memory_audit"
        yield "memory_demo"
    if feedback:
        yield "feedback m1 solder suite" if all_ci else "feedback m1 solder"
        if all_ci:
            yield "feedback_field d0 p0"
        yield "feedback_points"
        yield "feedback_audit --all-ci" if all_ci else "feedback_audit"
        yield "feedback_demo --all-ci" if all_ci else "feedback_demo"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--all-ci",
        action="store_true",
        help="Also refresh image comparisons, reference windows and other full recordings.",
    )
    parser.add_argument(
        "--memory",
        action="store_true",
        help="Add SAM 3 video, soldering, temporal association and English comparisons.",
    )
    parser.add_argument(
        "--feedback",
        action="store_true",
        help="Run memory, quality-triggered re-inference and paired comparisons.",
    )
    args = parser.parse_args()
    out = Path(os.environ.get("BANANA_EVAL_OUT", "outputs/geometry"))
    env = dict(os.environ, BANANA_EVAL_OUT=str(out))
    for stage in stages(args.all_ci, args.memory, args.feedback):
        print("Running", stage, flush=True)
        subprocess.run(
            [sys.executable, "-u", "-m", *("evals." + stage).split()],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
