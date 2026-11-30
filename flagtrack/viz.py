"""Headline visuals: broadcast + top-down side by side, separation chart, routes."""
from __future__ import annotations

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .field import FIELD_LENGTH, FIELD_WIDTH, field_lines

KIT = {"dark": (60, 60, 200), "light": (230, 180, 60), "official": (40, 40, 40), "unknown": (128, 128, 128)}
KIT_MPL = {k: tuple(c / 255 for c in v[::-1]) for k, v in KIT.items()}


def kit_colours(raw: pd.DataFrame, club: dict) -> dict:
    """Each team's real kit colour (median torso Lab -> BGR), boosted for visibility."""
    out = {}
    r = raw.assign(club=raw["track_id"].map(club))
    for c, g in r.groupby("club"):
        lab = np.uint8([[g[["L", "A", "B"]].median().to_numpy()]])
        bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)[0, 0].astype(int)
        hsv = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0].astype(int)
        hsv[1] = min(255, hsv[1] + 40); hsv[2] = max(hsv[2], 150)
        out[c] = tuple(int(v) for v in cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0, 0])
    return out


def minimap(S: int = 10, pad: int = 12) -> tuple[np.ndarray, callable]:
    w, h = int(FIELD_LENGTH * S + 2 * pad), int(FIELD_WIDTH * S + 2 * pad)
    img = np.full((h, w, 3), (52, 110, 58), np.uint8)
    to_px = lambda x, y: (int(pad + x * S), int(pad + (FIELD_WIDTH - y) * S))
    for (x0, y0), (x1, y1) in field_lines():
        cv2.line(img, to_px(x0, y0), to_px(x1, y1), (230, 230, 230), 1, cv2.LINE_AA)
    return img, to_px


def side_by_side(video_path: str, raw: pd.DataFrame, tracking: pd.DataFrame, fps: float,
                 out_path: str, start: int = 0, end: int | None = None, trail_s: float = 1.5) -> None:
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    end = end or int(raw["frame"].max()) + 1
    base, to_px = minimap()
    club = tracking.drop_duplicates("nflId").set_index("nflId")["club"].to_dict()
    kit = kit_colours(raw, club)
    vw = None
    t0 = tracking["time"].min()
    by_frame = dict(tuple(raw.groupby("frame")))
    for fi in range(start, end):
        ok, frame = cap.read()
        if not ok:
            break
        for _, d in by_frame.get(fi, pd.DataFrame()).iterrows():
            col = kit.get(club.get(d.track_id), KIT["unknown"])
            cv2.rectangle(frame, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), col, 2)
            cv2.putText(frame, str(int(d.track_id)), (int(d.x1), int(d.y1) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)
        mm = base.copy()
        t = fi / fps
        win = tracking[(tracking["time"] <= t + 1e-6) & (tracking["time"] >= t - trail_s)].dropna(subset=["x"])
        for pid, g in win.groupby("nflId"):
            col = kit.get(club.get(pid), KIT["unknown"])
            pts = np.array([to_px(x, y) for x, y in g[["x", "y"]].to_numpy()], np.int32)
            if len(pts) > 1:
                cv2.polylines(mm, [pts], False, col, 1, cv2.LINE_AA)
            cv2.circle(mm, tuple(pts[-1]), 6, col, -1, cv2.LINE_AA)
            cv2.putText(mm, str(int(pid)), (pts[-1][0] + 7, pts[-1][1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        scale = frame.shape[1] / mm.shape[1]
        mm = cv2.resize(mm, (frame.shape[1], int(mm.shape[0] * scale)))
        out = np.vstack([frame, mm])
        if vw is None:
            vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out.shape[1], out.shape[0]))
        vw.write(out)
    cap.release()
    if vw is not None:
        vw.release()


def separation_chart(sep: pd.DataFrame, out_path: str, throw_time: float | None = None) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    for pid, g in sep.groupby("nflId"):
        ax.plot(g["time"] - sep["time"].min(), g["separation_yd"], lw=2, label=f"#{int(pid)}")
    if throw_time is not None:
        ax.axvline(throw_time - sep["time"].min(), color="0.3", ls="--", lw=1)
        ax.text(throw_time - sep["time"].min(), ax.get_ylim()[1] * 0.95, " throw", va="top", fontsize=9)
    ax.set_xlabel("Seconds after snap"); ax.set_ylabel("Yards to nearest defender")
    ax.set_title("Receiver separation", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, ncol=5, fontsize=8)
    fig.tight_layout(); fig.savefig(out_path); plt.close(fig)


def route_chart(vecs: np.ndarray, labels: np.ndarray, ids, out_path: str) -> None:
    n = vecs.shape[1] // 2
    fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
    cmap = plt.get_cmap("tab10")
    for v, l, pid in zip(vecs, labels, ids):
        ax.plot(v[n:], v[:n], color=cmap(l), lw=2)      # across on x, downfield on y
        ax.annotate(f"#{pid}", (v[-1], v[n - 1]), fontsize=8)
    ax.axhline(0, color="0.6", lw=1)
    ax.set_xlabel("Yards across (from start)"); ax.set_ylabel("Yards downfield (from start)")
    ax.set_title("Routes, coloured by k-means cluster", loc="left", fontweight="bold")
    ax.set_aspect("equal"); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out_path); plt.close(fig)
