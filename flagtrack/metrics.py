"""Football metrics from clean tracking: speed profile, separation, routes."""
from __future__ import annotations

import numpy as np
import pandas as pd


def player_summary(trk: pd.DataFrame) -> pd.DataFrame:
    g = trk.dropna(subset=["x"]).groupby(["nflId", "club"])
    out = g.agg(frames=("frameId", "size"), top_speed_yds=("s", "max"),
                mean_speed_yds=("s", "mean"), distance_yd=("dis", "sum"),
                max_accel=("a", "max")).reset_index()
    out["top_speed_mph"] = out["top_speed_yds"] * 3600 / 1760
    return out.round(2).sort_values("top_speed_yds", ascending=False)


def separation(trk: pd.DataFrame, offense: str, defense: str) -> pd.DataFrame:
    """Per frame, each offensive player's distance to the nearest defender."""
    rows = []
    for fid, f in trk.dropna(subset=["x"]).groupby("frameId"):
        o = f[f["club"] == offense]; d = f[f["club"] == defense]
        if o.empty or d.empty:
            continue
        D = np.linalg.norm(o[["x", "y"]].to_numpy()[:, None] - d[["x", "y"]].to_numpy()[None], axis=2)
        j = D.argmin(1)
        for k, (_, r) in enumerate(o.iterrows()):
            rows.append({"frameId": fid, "time": r["time"], "nflId": r["nflId"],
                         "separation_yd": D[k, j[k]], "nearest_def": d.iloc[j[k]]["nflId"]})
    return pd.DataFrame(rows)


def route_vectors(trk: pd.DataFrame, club: str, start_frame: int, seconds: float = 3.0,
                  n_points: int = 12) -> tuple[list[int], np.ndarray]:
    """Each player's path from start_frame, relative to where they started,
    resampled to n_points (x, y) pairs. Downfield is flipped to always be +x."""
    ids, vecs = [], []
    end = start_frame + int(seconds * 10)
    sub = trk[(trk["club"] == club) & trk["frameId"].between(start_frame, end)].dropna(subset=["x"])
    for pid, g in sub.groupby("nflId"):
        if len(g) < 0.8 * (end - start_frame):
            continue
        p = g[["x", "y"]].to_numpy() - g[["x", "y"]].to_numpy()[0]
        ids.append(int(pid)); vecs.append(p)
    if not vecs:
        return [], np.empty((0, 2 * n_points))
    # attack direction = sign of the mean x displacement of the whole unit
    sign = np.sign(np.mean([v[-1, 0] for v in vecs])) or 1.0
    out = []
    for p in vecs:
        p = p * np.array([sign, 1.0])
        t = np.linspace(0, 1, len(p)); tt = np.linspace(0, 1, n_points)
        out.append(np.r_[np.interp(tt, t, p[:, 0]), np.interp(tt, t, p[:, 1])])
    return ids, np.array(out)
