"""Estimate image registration from two visible RGB endpoints only."""

import cv2
import numpy as np
from evals.full_video import ROOT


class Registration:
    def __init__(self):
        cv2.setNumThreads(3)
        self.data = {}
        cap = cv2.VideoCapture(str(ROOT / "field/m1.webm"))
        sift = cv2.SIFT_create(nfeatures=850, contrastThreshold=0.018)
        n = 0
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if n % 5 in (0, 1):
                small = cv2.resize(image, (448, 800), interpolation=cv2.INTER_AREA)
                points, desc = sift.detectAndCompute(
                    cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), None
                )
                self.data[n] = np.float32([p.pt for p in points]), desc
            n += 1
        cap.release()

    def __call__(self, a, b):
        p, x = self.data[a]
        q, y = self.data[b]
        if x is None or y is None or min(len(x), len(y)) < 2:
            return None
        pairs = [
            m
            for m, n in cv2.BFMatcher().knnMatch(x, y, k=2)
            if m.distance < 0.72 * n.distance
        ]
        if len(pairs) < 8:
            return None
        src = np.float32([p[m.queryIdx] for m in pairs])
        dst = np.float32([q[m.trainIdx] for m in pairs])
        matrix, inliers = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=5)
        if matrix is None or inliers.sum() < 7 or inliers.mean() < 0.25:
            return None
        return matrix
