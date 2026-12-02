"""The liquid reveal: one play shown three ways in a vertical 1080x1920 clip.

    WHAT THE CAMERA SEES  ->  WHAT THE MODEL SEES  ->  WHAT THE DATA SAYS
    (raw broadcast frame)     (boxes, IDs, kit colours)  (top-down field in yards, with trails)

Each change of layer is an orange-edged liquid blob that grows out of the players, the same
liquid as the brand's logo animation. Used for the Day 1 reel and as the demo clip on the site.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import pandas as pd

from .coverage import draw_on
from .viz import KIT, kit_colours, minimap

W, H = 1080, 1920
NAVY, CHALK, ORANGE = (34, 21, 12), (245, 237, 232), (31, 90, 255)   # BGR
LABELS = ["WHAT THE CAMERA SEES", "WHAT THE MODEL SEES", "WHAT THE DATA SAYS"]


def blob_mask(shape, cx: float, cy: float, R: float, t: float) -> np.ndarray:
    """Filled wobbly circle: the liquid edge."""
    h, w = shape
    a = np.linspace(0, 2 * math.pi, 200, endpoint=False)
    r = R * (1 + .07 * np.sin(5 * a + t * 7) + .05 * np.sin(9 * a - t * 5) + .03 * np.sin(13 * a + t * 11))
    pts = np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1).astype(np.int32)
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [pts], 255, cv2.LINE_AA)
    return m


def _fit(img: np.ndarray, box_w: int, box_h: int) -> np.ndarray:
    s = min(box_w / img.shape[1], box_h / img.shape[0])
    return cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)


def _canvas(img: np.ndarray, label: str, sub: str) -> np.ndarray:
    """Place a layer in the vertical frame: label on top, picture in the middle band."""
    c = np.full((H, W, 3), NAVY, np.uint8)
    pic = _fit(img, W, 1180)
    y0, x0 = (H - pic.shape[0]) // 2 + 40, (W - pic.shape[1]) // 2
    c[y0:y0 + pic.shape[0], x0:x0 + pic.shape[1]] = pic
    cv2.putText(c, label, (60, 300), cv2.FONT_HERSHEY_DUPLEX, 1.9, CHALK, 3, cv2.LINE_AA)
    cv2.putText(c, sub, (60, 370), cv2.FONT_HERSHEY_DUPLEX, 1.0, (189, 168, 154), 2, cv2.LINE_AA)
    return c


def liquid_reveal(video_path: str, raw: pd.DataFrame, tracking: pd.DataFrame, fps: float, out_path: str,
                  start: int = 0, end: int | None = None, trail_s: float = 1.5,
                  phases: tuple[float, float] = (.3, .62), flow_s: float = .8, cov=None) -> None:
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    end = end or int(raw["frame"].max()) + 1
    n = end - start
    base, to_px = minimap(S=14)
    club = tracking.drop_duplicates("nflId").set_index("nflId")["club"].to_dict()
    kit = kit_colours(raw, club)
    by_frame = dict(tuple(raw.groupby("frame")))
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    flow = max(1, int(flow_s * fps))
    t1, t2 = int(phases[0] * n), int(phases[1] * n)
    for k in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        fi = start + k
        dets = by_frame.get(fi, pd.DataFrame())
        seen = frame.copy()
        for _, d in dets.iterrows():
            col = kit.get(club.get(d.track_id), KIT["unknown"])
            p1, p2 = (int(d.x1) - 4, int(d.y1) - 4), (int(d.x2) + 4, int(d.y2) + 4)
            cv2.rectangle(seen, p1, p2, CHALK, 2, cv2.LINE_AA)            # white box, kit-coloured ID tag
            label = (cov.roles.get(int(d.track_id)) if cov else None) or str(int(d.track_id))
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .6, 2)
            cv2.rectangle(seen, (p1[0], p1[1] - th - 8), (p1[0] + tw + 8, p1[1]), col, -1)
            cv2.putText(seen, label, (p1[0] + 4, p1[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, .6, CHALK, 2, cv2.LINE_AA)
        mm = base.copy()
        t = fi / fps
        win = tracking[(tracking["time"] <= t + 1e-6) & (tracking["time"] >= t - trail_s)].dropna(subset=["x"])
        for pid, g in win.groupby("nflId"):
            col = kit.get(club.get(pid), KIT["unknown"])
            pts = np.array([to_px(x, y) for x, y in g[["x", "y"]].to_numpy()], np.int32)
            if len(pts) > 1:
                cv2.polylines(mm, [pts], False, col, 2, cv2.LINE_AA)
            cv2.circle(mm, tuple(pts[-1]), 9, col, -1, cv2.LINE_AA)
        if cov is not None:                    # roles, man lines, and zones once the ball is snapped
            now = tracking.loc[(tracking["time"] - t).abs() < .051].dropna(subset=["x"])
            mm = draw_on(mm, to_px, cov, now, scale=1.2, zones=t >= cov.window[0])
            sub3 = f"{cov.family}: {cov.detail}"
        else:
            sub3 = "positions in yards, 10 times a second"
        layers = [_canvas(frame, LABELS[0], "one broadcast camera"),
                  _canvas(seen, LABELS[1], "every player, every frame"),
                  _canvas(mm, LABELS[2], sub3)]
        # where the liquid starts: the middle of the players on screen
        if len(dets):
            fx, fy = ((dets.x1 + dets.x2) / 2).mean(), dets.y2.mean()
            pic_scale = min(W / frame.shape[1], 1180 / frame.shape[0])
            cx = (W - frame.shape[1] * pic_scale) / 2 + fx * pic_scale
            cy = (H - frame.shape[0] * pic_scale) / 2 + 40 + fy * pic_scale
        else:
            cx, cy = W / 2, H / 2
        out = layers[0] if k < t1 else layers[1] if k < t2 else layers[2]
        for edge, a, b in ((t1, 0, 1), (t2, 1, 2)):
            if edge <= k < edge + flow:
                u = (k - edge) / flow
                e = u ** 3 if u < .5 else 1 - (-2 * u + 2) ** 3 / 2
                R = 1 + e * 2300
                m = blob_mask((H, W), cx, cy, R, t)
                rim = blob_mask((H, W), cx, cy, R + 12, t)
                out = layers[a].copy()
                out[rim > 0] = ORANGE           # the orange liquid front
                out[m > 0] = layers[b][m > 0]
        vw.write(out)
    cap.release()
    vw.release()
