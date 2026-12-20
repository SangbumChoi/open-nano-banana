"""Find illuminated drone markers on the neutral backdrop of the MagicLab performance."""

import json
import cv2 as cv
import numpy as np

from evals.full_video import OUT, ROOT


def lamps(frame):
    image = cv.resize(frame, (960, 540), interpolation=cv.INTER_AREA)
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    b, g, r = cv.split(image)
    light = cv.max(b, cv.max(g, r))
    delta = cv.subtract(light, cv.blur(gray, (35, 35)))
    contours, _ = cv.findContours(
        ((delta > 19) & (light > 145)).astype("uint8"),
        cv.RETR_EXTERNAL,
        cv.CHAIN_APPROX_SIMPLE,
    )
    candidates = []
    for contour in contours:
        x, y, w, h = cv.boundingRect(contour)
        if not (
            3 <= w <= 53
            and 3 <= h <= 53
            and 0.55 <= w / h <= 1.6
            and cv.contourArea(contour) > 0.29 * w * h
        ):
            continue
        d = max(w, h)
        cx = x + w // 2
        cy = y + h
        if cy + d >= 540 or cx < 2 * d or cx + 2 * d >= 960:
            continue
        body = gray[cy - 1 : cy + d, cx - 2 * d : cx + 2 * d]
        mid = body[:, d : 3 * d]
        flank = gray[max(0, y - d) : cy, cx - 2 * d : cx + 2 * d]
        bg = flank.mean()
        if mid.min() > bg - 36 or mid.mean() < bg - 80:
            continue
        if np.sum(body[:, :d] < bg - 10) < 1 or np.sum(body[:, 3 * d :] < bg - 10) < 1:
            continue
        if np.mean(flank < bg - 35) > 0.10:
            continue
        candidates.append([int(2 * cx - 4 * d), 2 * y, 8 * d, 4 * d, 0.5])
    return candidates


if __name__ == "__main__":
    cv.setNumThreads(2)
    cap = cv.VideoCapture(str(ROOT / "field/d0.webm"))
    temp = OUT / "markers.partial"
    with temp.open("w") as output:
        n = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rows = lamps(frame)
            print(json.dumps(rows), file=output)
            if n % 500 == 0:
                print(n, len(rows), flush=True)
            n += 1
    cap.release()
    if n != 8916:
        raise ValueError(f"Unexpected frame count {n}")
    temp.replace(OUT / "markers.jsonl")
