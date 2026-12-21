"""Fresh video and optional local CI comparison, keeping published exports untouched."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


def stages(all_ci):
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
    yield "geometry --large photos windows m1 p0 d0" if all_ci else "geometry --large m1"
    yield "geometry_reid --large"
    yield "geometry_render --large"
    if all_ci:
        yield "geometry_audit"
        yield "geometry_gallery"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--all-ci",
        action="store_true",
        help="Also refresh image comparisons, reference windows and other full recordings.",
    )
    args = parser.parse_args()
    out = Path(os.environ.get("BANANA_EVAL_OUT", "outputs/geometry"))
    env = dict(os.environ, BANANA_EVAL_OUT=str(out))
    for stage in stages(args.all_ci):
        print("Running", stage, flush=True)
        subprocess.run(
            [sys.executable, "-u", "-m", *("evals." + stage).split()],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
