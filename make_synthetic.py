"""Render a synthetic broadcast-style flag football play with known ground truth.

The camera sits high on one sideline and pans to follow the play, so this tests
the homography, the camera-motion chain, the tracker and team assignment
together. Output: data/synthetic/play.mp4, truth.csv, calibration.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from flagtrack.field import FIELD_LENGTH, FIELD_WIDTH, apply_h, field_lines, landmark_points

M, S = 15, 12                         # canvas margin (yd), pixels per yard
W_IMG, H_IMG = 1280, 720
FPS = 30
RED, BLUE = (40, 40, 215), (200, 70, 25)


def canvas2field() -> np.ndarray:
    # canvas u=(x+M)*S, v=(W+M-y)*S  ->  x=u/S-M, y=W+M-v/S
    return np.array([[1 / S, 0, -M], [0, -1 / S, FIELD_WIDTH + M], [0, 0, 1]], float)


def field2img(cx: float) -> np.ndarray:
    src = np.float32([[cx - 19, FIELD_WIDTH], [cx + 19, FIELD_WIDTH], [cx + 13, 0], [cx - 13, 0]])
    dst = np.float32([[170, 170], [1110, 170], [1260, 700], [20, 700]])
    return cv2.getPerspectiveTransform(src, dst)


def make_canvas(rng) -> np.ndarray:
    h, w = int((FIELD_WIDTH + 2 * M) * S), int((FIELD_LENGTH + 2 * M) * S)
    c = np.zeros((h, w, 3), np.uint8)
    c[:] = (40, 120, 45)
    grass = rng.normal(0, 14, (h, w, 1))
    c = np.clip(c + grass, 0, 255).astype(np.uint8)
    # mowing stripes every 5 yd
    for x in range(0, int(FIELD_LENGTH), 10):
        u0 = int((x + M) * S); c[:, u0:u0 + 5 * S] = np.clip(c[:, u0:u0 + 5 * S] * 1.08, 0, 255)
    # crowd / boards outside the field: busy texture gives ORB something to match
    crowd = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    crowd = cv2.GaussianBlur(crowd, (3, 3), 0)
    inside = np.zeros((h, w), bool)
    inside[int(M * S) - 3 * S:int((FIELD_WIDTH + M) * S) + 3 * S,
           int(M * S) - 3 * S:int((FIELD_LENGTH + M) * S) + 3 * S] = True
    c[~inside] = (crowd[~inside] * 0.5 + 40).astype(np.uint8)
    for (x0, y0), (x1, y1) in field_lines():
        p0 = (int((x0 + M) * S), int((FIELD_WIDTH + M - y0) * S))
        p1 = (int((x1 + M) * S), int((FIELD_WIDTH + M - y1) * S))
        cv2.line(c, p0, p1, (235, 235, 235), 2)
    return c


def player_paths(n_frames: int) -> pd.DataFrame:
    t = np.arange(n_frames) / FPS
    los = 35.0
    rows = []
    def add(pid, team, xs, ys):
        for i in range(n_frames):
            rows.append({"frame": i, "pid": pid, "team": team, "x": xs[i], "y": ys[i]})
    ramp = np.clip(t / 1.2, 0, 1)                       # acceleration phase
    dist = 7.5 * (t - 0.6 * (1 - np.exp(-t / 0.6)))      # ~7.5 yd/s top speed
    # offense attacks +x
    add(1, "red", los - 5 - 1.5 * ramp, 12.5 + 0 * t)                       # QB drop
    add(2, "red", los - 1 + dist, 3 + 0 * t)                                # go route
    add(3, "red", los - 1 + np.minimum(dist, 6) + 0 * t,
        21 - np.clip(dist - 6, 0, None) * 0.9)                              # slant
    add(4, "red", los - 1 + np.minimum(dist, 8),
        9 - np.clip(dist - 8, 0, None) * 0.8)                               # out
    add(5, "red", los - 1 + np.minimum(dist, 10) - np.clip(dist - 10, 0, 2), 16 + 0 * t)  # curl
    # defense: lag the receivers with a cushion
    add(6, "blue", los + 6 + np.clip(dist - 2, 0, None) * 0.95, 4 + 0 * t)
    add(7, "blue", los + 5 + np.clip(dist - 4, 0, None) * 0.5, 19 - np.clip(dist - 6, 0, None) * 0.7)
    add(8, "blue", los + 7 + np.clip(dist - 6, 0, None) * 0.6, 10 - np.clip(dist - 8, 0, None) * 0.5)
    add(9, "blue", los + 8 + 0 * t, 15 + 0 * t)
    add(10, "blue", los + 1 - np.clip(dist, 0, 4.5), 12.5 + 0.5 * np.sin(t))  # rusher
    return pd.DataFrame(rows)


def render(out_dir: Path, seconds: float = 6.0, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = int(seconds * FPS)
    truth = player_paths(n)
    canvas = make_canvas(rng)
    C2F = canvas2field()
    vw = cv2.VideoWriter(str(out_dir / "play.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W_IMG, H_IMG))
    for i in range(n):
        cx = 30 + 12 * (i / n)                          # camera pans with the play
        F2I = field2img(cx)
        img = cv2.warpPerspective(canvas, F2I @ C2F, (W_IMG, H_IMG), flags=cv2.INTER_LINEAR)
        fr = truth[truth.frame == i].copy()
        fr["depth"] = -fr["y"]                           # far players drawn first
        for _, p in fr.sort_values("y", ascending=False).iterrows():
            u, v = apply_h(F2I, [[p.x, p.y]])[0]
            u2, _ = apply_h(F2I, [[p.x + 1, p.y]])[0]
            ppy = abs(u2 - u)                            # pixels per yard here
            h = 1.9 * ppy; w = 0.55 * ppy
            col = RED if p.team == "red" else BLUE
            cv2.rectangle(img, (int(u - w / 2), int(v - h)), (int(u + w / 2), int(v)), col, -1)
            cv2.circle(img, (int(u), int(v - h - 0.15 * ppy)), max(2, int(0.2 * ppy)), (150, 180, 220), -1)
        vw.write(img)
    vw.release()
    truth.to_csv(out_dir / "truth.csv", index=False)
    # calibration "clicks" on frame 0, with ~1.5 px of human clicking error
    lm = landmark_points(); F2I0 = field2img(30)
    clicks = []
    for name in ["goal_line_L_far", "midfield_far", "midfield_near", "nrz_L_near",
                 "nrz_mid_R_far", "nrz_mid_R_near", "nrz_L_far"]:
        u, v = apply_h(F2I0, [lm[name]])[0] + rng.normal(0, 1.5, 2)
        if 0 <= u < W_IMG and 0 <= v < H_IMG:
            clicks.append({"name": name, "pixel": [round(float(u), 1), round(float(v), 1)]})
    (out_dir / "calibration.json").write_text(json.dumps({"frame": 0, "landmarks": clicks}, indent=2))
    print(f"wrote {n} frames, {len(clicks)} landmarks -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seconds", type=float, default=6.0)
    a = ap.parse_args()
    render(Path(a.out), a.seconds)
