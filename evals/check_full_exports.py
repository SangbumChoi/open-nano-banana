"""Check the published exports without model downloads, using the standard library."""

from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1] / "docs/full"


def overlaps(items):
    # Flag near-identical 2D footprints even if the tracker assigned distinct IDs.
    ordered = sorted(items, key=lambda row: row[1])
    for pos, (i, x, y, w, h, _) in enumerate(ordered):
        for j, a, b, c, d, _ in ordered[pos + 1 :]:
            if a >= x + w:
                break
            intersection = (min(a + c, x + w) - a) * max(
                0, min(y + h, b + d) - max(y, b)
            )
            if intersection > 0.5 * (w * h + c * d - intersection):
                yield i, j


def review_window(key, frames):
    """Regression assertions for these specific published exports, not training labels."""
    if key == "m1":
        for row in frames[494:536]:
            order = [obj[0] for obj in sorted(row, key=lambda o: o[1] + o[3] / 2)]
            if order != [31, 27, 26, 32, 29]:
                raise ValueError("Bottle ID order changed")
    elif key == "d0":
        shot = frames[4720:5319]
        if len({o[0] for row in shot for o in row}) != 24 or Counter(
            map(len, shot)
        ) != {24: 575, 23: 17, 22: 7}:
            raise ValueError("Drone formation changed")
    elif key == "p0":
        counts = Counter(o[0] for row in frames[480:571] for o in row)
        if [counts[i] for i in (741, 681, 600)] != [88, 91, 91]:
            raise ValueError("Road segment continuity changed")


def check(folder, key):
    report = json.loads((folder / f"{key}.json").read_text())
    for ext in ("mp4", "jsonl.gz", "csv"):
        file = folder / f"{key}.{ext}"
        with file.open("rb") as f:
            if (
                hashlib.file_digest(f, "sha256").hexdigest()
                != report["sha256"][file.name]
            ):
                raise ValueError(f"Checksum failed for {file}")
    seen = set()
    in_shot = set()
    peak = observations = active = gaps = 0
    last = {}
    windows = []
    time = -1
    with (
        gzip.open(folder / f"{key}.jsonl.gz", "rt") as tracks,
        (folder / f"{key}.csv").open() as log,
    ):
        for n, (line, row) in enumerate(zip(tracks, csv.DictReader(log), strict=True)):
            frame = json.loads(line)
            items = frame["objects"]
            windows.append(items)
            ids = {item[0] for item in items}
            if n in report["cuts"]:
                in_shot.clear()
            if (ids & seen) - in_shot:
                raise ValueError(f"{key} frame {n} carried an ID across an edit")
            if not (
                int(row["frame"]) == frame["frame"] == n
                and time < frame["time"] == float(row["source_seconds"])
                and len(ids) == len(items) == int(row["visible_track_ids"])
                and len(ids - seen) == int(row["new_track_segments"])
            ):
                raise ValueError(f"{key} frame {n} inconsistent IDs, time or counts")
            if any(overlaps(items)):
                raise ValueError(f"{key} frame {n} box pair above 0.5 IoU")
            time = frame["time"]
            gaps += sum(i in last and last[i] + 1 < n for i in ids)
            last.update(dict.fromkeys(ids, n))
            seen.update(ids)
            in_shot.update(ids)
            peak = max(peak, len(items))
            observations += len(items)
            active += bool(items)
    calculated = dict(
        frames=n + 1,
        track_segments=len(seen),
        peak=peak,
        observations=observations,
        gap_links=gaps,
        frames_with_tracks=active,
    )
    if any(value != report[k] for k, value in calculated.items()):
        raise ValueError(f"{key} aggregate mismatch")
    review_window(key, windows)
    print(key, calculated)


if __name__ == "__main__":
    for key in ("p0", "m1", "d0"):
        check(FOLDER, key)
