"""Team assignment from jersey colour with k-means written from scratch.

Each detection's torso (upper-middle of the box) gives a median colour in Lab
space; a track's colour is the median over its detections. k-means (Lloyd's
algorithm with k-means++ seeding) splits tracks into teams; k=3 lets the
referees fall into their own cluster.
"""
from __future__ import annotations

import cv2
import numpy as np


def torso_colour(frame: np.ndarray, box) -> np.ndarray:
    x1, y1, x2, y2 = map(int, box)
    w, h = x2 - x1, y2 - y1
    crop = frame[y1 + int(0.2 * h): y1 + int(0.55 * h), x1 + int(0.25 * w): x2 - int(0.25 * w)]
    if crop.size == 0:
        crop = frame[max(y1, 0):max(y2, 1), max(x1, 0):max(x2, 1)]
    if crop.size == 0:
        return np.full(3, np.nan)
    lab = cv2.cvtColor(crop.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    return np.median(lab, axis=0)


def kmeans(X: np.ndarray, k: int, n_init: int = 10, iters: int = 100, seed: int = 0):
    """Lloyd's k-means with k-means++ init. Returns (labels, centroids, SSE)."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        C = [X[rng.integers(len(X))]]
        for _ in range(1, k):
            d2 = np.min(((X[:, None] - np.array(C)[None]) ** 2).sum(2), axis=1)
            p = d2 / d2.sum() if d2.sum() > 0 else np.full(len(X), 1 / len(X))
            C.append(X[rng.choice(len(X), p=p)])
        C = np.array(C, float)
        for _ in range(iters):
            lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(2), axis=1)
            newC = np.array([X[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(k)])
            if np.allclose(newC, C):
                break
            C = newC
        sse = ((X - C[lab]) ** 2).sum()
        if best is None or sse < best[2]:
            best = (lab, C, sse)
    return best


def assign_teams(track_colours: dict[int, np.ndarray], k: int = 2, seed: int = 0) -> dict[int, int]:
    ids = [t for t, c in track_colours.items() if np.all(np.isfinite(c))]
    X = np.array([track_colours[t] for t in ids])
    if len(ids) < k:
        return {t: 0 for t in ids}
    lab, C, _ = kmeans(X, k, seed=seed)
    # stable naming: team 0 is the darker kit (lower L*)
    order = np.argsort(C[:, 0])
    remap = {old: new for new, old in enumerate(order)}
    return {t: remap[l] for t, l in zip(ids, lab)}
