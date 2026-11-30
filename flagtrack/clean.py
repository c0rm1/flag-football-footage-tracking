"""Turn raw per-frame positions into Big Data Bowl-style 10 Hz tracking.

Steps (Data Mining Practical 1 techniques, applied to motion):
1. resample each track to 10 Hz on a common clock
2. interpolate short gaps (occlusion), leave long gaps missing
3. flag impossible jumps with the 1.5 x IQR rule on frame-to-frame speed and a
   physical cap (no flag player exceeds ~11 yd/s), set them missing, re-interpolate
4. Savitzky-Golay smoothing, then s (speed), a (acceleration), dir, dis
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

HZ = 10
MAX_SPEED = 11.0       # yd/s; elite sprinters top out ~10.5 yd/s
MAX_GAP_S = 1.0


def iqr_bounds(x: np.ndarray, k: float = 1.5) -> tuple[float, float]:
    q1, q3 = np.nanpercentile(x, [25, 75])
    return q1 - k * (q3 - q1), q3 + k * (q3 - q1)


def resample_track(df: pd.DataFrame, fps: float) -> pd.DataFrame:
    """df: frame, x, y for one track -> 10 Hz rows with gaps interpolated."""
    t = df["frame"].to_numpy() / fps
    t0, t1 = np.ceil(t.min() * HZ) / HZ, np.floor(t.max() * HZ) / HZ
    if t1 <= t0:
        return pd.DataFrame(columns=["time", "x", "y", "interp"])
    grid = np.round(np.arange(t0, t1 + 1e-9, 1 / HZ), 3)
    x = np.interp(grid, t, df["x"]); y = np.interp(grid, t, df["y"])
    # distance in time to nearest real observation: mark long gaps missing
    idx = np.searchsorted(t, grid).clip(1, len(t) - 1)
    gap = np.minimum(np.abs(grid - t[idx - 1]), np.abs(t[idx] - grid))
    prev_obs = t[idx - 1]; next_obs = t[idx]
    span = next_obs - prev_obs
    long_gap = (span > MAX_GAP_S) & (gap > 1 / HZ)
    x[long_gap] = np.nan; y[long_gap] = np.nan
    return pd.DataFrame({"time": grid, "x": x, "y": y, "interp": gap > 0.5 / HZ})


def clean_track(tr: pd.DataFrame, smooth_window: int = 7) -> tuple[pd.DataFrame, int]:
    tr = tr.copy()
    step = np.hypot(tr["x"].diff(), tr["y"].diff()) * HZ   # yd/s
    lo, hi = iqr_bounds(step.to_numpy())
    bad = (step > max(hi, 0)) & (step > MAX_SPEED)        # outlier AND physically impossible
    n_bad = int(bad.sum())
    tr.loc[bad, ["x", "y"]] = np.nan
    tr[["x", "y"]] = tr[["x", "y"]].interpolate(limit=int(MAX_GAP_S * HZ), limit_area="inside")
    ok = tr["x"].notna()
    if ok.sum() >= smooth_window:
        for c in ["x", "y"]:
            v = tr.loc[ok, c].to_numpy()
            tr.loc[ok, c] = savgol_filter(v, smooth_window, 2)
    vx = np.gradient(tr["x"].to_numpy()) * HZ
    vy = np.gradient(tr["y"].to_numpy()) * HZ
    tr["s"] = np.hypot(vx, vy)
    tr["a"] = np.abs(np.gradient(tr["s"].to_numpy()) * HZ)
    tr["dis"] = np.hypot(tr["x"].diff(), tr["y"].diff()).fillna(0)
    # BDB convention: dir measured clockwise from +y, in degrees
    tr["dir"] = (np.degrees(np.arctan2(vx, vy)) + 360) % 360
    return tr, n_bad


def to_tracking(raw: pd.DataFrame, fps: float, team_of: dict[int, int],
                game_id: str = "game", play_id: int = 1) -> tuple[pd.DataFrame, dict]:
    """raw: columns track_id, frame, x, y -> BDB-style tracking table."""
    rows, report = [], {"tracks": 0, "outliers_removed": 0}
    for tid, g in raw.groupby("track_id"):
        r = resample_track(g.sort_values("frame"), fps)
        if len(r) < 5:
            continue
        r, n_bad = clean_track(r)
        report["tracks"] += 1
        report["outliers_removed"] += n_bad
        r.insert(0, "nflId", int(tid))
        r["club"] = {0: "dark", 1: "light", 2: "official"}.get(team_of.get(tid, -1), "unknown")
        rows.append(r)
    out = pd.concat(rows, ignore_index=True)
    out.insert(0, "playId", play_id)
    out.insert(0, "gameId", game_id)
    out["frameId"] = np.round(out["time"] * HZ).astype(int) - int(round(out["time"].min() * HZ)) + 1
    cols = ["gameId", "playId", "nflId", "frameId", "time", "club", "x", "y", "s", "a", "dis", "dir", "interp"]
    return out[cols].round({"x": 2, "y": 2, "s": 2, "a": 2, "dis": 2, "dir": 1}), report
