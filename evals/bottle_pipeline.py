"""Run every detector on m1, then review fresh observations and render."""

import os
from pathlib import Path
import subprocess
import sys

STAGES = (
    "full_video m1",
    "full_bottles",
    "full_tracks m1",
    "bottle_masks",
    "bottle_embedding",
    "bottle_verify",
    "bottle_compare --verified",
)


def main():
    out = Path(os.environ.get("BANANA_EVAL_OUT", "outputs/verified"))
    env = dict(os.environ, BANANA_EVAL_OUT=str(out))
    for stage in STAGES:
        print(f"Running {stage}", flush=True)
        subprocess.run(
            [sys.executable, "-m", *("evals." + stage).split()], env=env, check=True
        )


if __name__ == "__main__":
    main()
