"""Who's who, and what coverage the defence played.

Offence (5v5 flag): QB, C (the snapper, if there is one), and receivers X, Y, Z
(X and Z are the widest on each side, Y the slot; a fourth receiver is H).
Defence: R (rusher), corners SC/WC (strong- and weak-side), safeties SS/WS (or FS if
only one is deep), and N (nickel) for anyone left underneath.
The strong side is the side of the ball with more receivers (ties go to Y's side).

Coverage, per defender, over the window from the snap to the throw (or 3 s):
  man   it moves with one receiver: of the receivers within 7 yd on average who actually ran
        (> 3 yd), the one whose frame-to-frame direction it matches best, if that match is a
        mean cosine of 0.6 or more and the defender itself moved more than 3 yd
  zone  everything else; "deep" if it is 9+ yd past the line of scrimmage by the end
Family: man defenders + deep zones -> Cover 0 / 1 / 2-Man; mostly zone -> Cover 2 / 3 / 4
by the number of deep defenders. Each rule is printed in coverage.json so it can be argued with.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd

ORANGE, CHALK, NAVY, MUTE = (31, 90, 255), (245, 237, 232), (34, 21, 12), (189, 168, 154)   # BGR
ZONE_COLS = [(255, 190, 90), (120, 220, 140), (90, 200, 255), (210, 140, 255), (160, 160, 255)]


@dataclass
class Coverage:
    roles: dict = field(default_factory=dict)        # nflId -> role label
    side: dict = field(default_factory=dict)         # "offense"/"defense" per nflId
    assign: dict = field(default_factory=dict)       # defender -> {"type": man|zone|rush, "on": receiver, "deep": bool, ...}
    family: str = ""
    detail: str = ""
    strong: str = ""                                 # "left" or "right" from the offence's view
    los: float = 0.0
    dirn: int = 1                                    # +1 if the offence attacks +x
    window: tuple = (0.0, 0.0)

    def to_json(self) -> dict:
        return {"family": self.family, "detail": self.detail, "strong_side": self.strong, "los_x": round(self.los, 2),
                "attacking": "+x" if self.dirn > 0 else "-x",
                "roles": {str(k): v for k, v in self.roles.items()},
                "assignments": {self.roles.get(k, str(k)): v for k, v in self.assign.items()},
                "window_s": [round(w, 2) for w in self.window],
                "rules": __doc__.split("Coverage, per defender,")[1].strip()}


def _at(trk: pd.DataFrame, t: float) -> pd.DataFrame:
    """One row per player, nearest to time t."""
    i = (trk["time"] - t).abs().groupby(trk["nflId"]).idxmin()
    return trk.loc[i.values].set_index("nflId")


def analyse(trk: pd.DataFrame, offense: str, snap_t: float, throw_t: float | None = None, window_s: float = 3.0) -> Coverage:
    trk = trk.dropna(subset=["x", "y"])
    defense = "light" if offense == "dark" else "dark"
    snap = _at(trk, snap_t)
    off, de = snap[snap.club == offense], snap[snap.club == defense]
    cov = Coverage()
    cov.dirn = 1 if de.x.mean() > off.x.mean() else -1
    depth = lambda x: (x - cov.los) * cov.dirn                     # + = downfield for the offence
    # line of scrimmage: just in front of the offence's front-most player
    cov.los = float(off.x.max() if cov.dirn > 0 else off.x.min())
    # --- offence ---
    qb = int((off.x * -cov.dirn).idxmax())                          # deepest behind the line
    qy = float(off.loc[qb, "y"])
    rest = off.drop(index=qb)
    c = None
    near_ball = rest[(rest.y - qy).abs() < 2.5]
    if len(rest) >= 4 and len(near_ball):                            # a snapper sits over the ball
        c = int((near_ball.y - qy).abs().idxmin())
    cov.roles[qb] = "QB"
    if c is not None:
        cov.roles[c] = "C"
    recv = rest.drop(index=[c]) if c is not None else rest
    # left/right from the offence's view (facing +x, left is +y)
    lat = (recv.y - qy) * cov.dirn                                   # + = offence's left
    order = lat.sort_values(ascending=False)
    names = {}
    if len(order):
        names[int(order.index[0])] = "X"                             # widest left
    if len(order) > 1:
        names[int(order.index[-1])] = "Z"                            # widest right
    inner = list(order.index[1:-1])
    for pid, nm in zip(sorted(inner, key=lambda p: abs(lat[p])), ["Y", "H"]):
        names[int(pid)] = nm
    cov.roles.update(names)
    n_left, n_right = int((lat > 0).sum()), int((lat < 0).sum())
    y_side = "left" if ("Y" in names.values() and lat[[k for k, v in names.items() if v == "Y"][0]] > 0) else "right"
    cov.strong = "left" if n_left > n_right else "right" if n_right > n_left else y_side
    recv_ids = list(names)
    # --- defence ---
    t1 = throw_t if throw_t is not None else snap_t + window_s
    t1 = min(t1, snap_t + window_s)
    cov.window = (snap_t, t1)
    win = trk[(trk.time >= snap_t) & (trk.time <= t1 + 1e-6)]
    end = _at(win, t1)
    qb_path = win[win.nflId == qb].set_index("time")[["x", "y"]]
    d_ids = list(de.index)
    rusher = None
    for d in d_ids:                                                  # the rusher closes on the QB
        p = win[win.nflId == d].set_index("time")[["x", "y"]].join(qb_path, rsuffix="_qb", how="inner")
        if len(p) and np.hypot(p.x - p.x_qb, p.y - p.y_qb).min() < 3.0 and depth(de.loc[d, "x"]) < 9:
            if rusher is None or depth(de.loc[d, "x"]) < depth(de.loc[rusher, "x"]):
                rusher = d
    if rusher is not None:
        cov.roles[rusher] = "R"
        cov.assign[rusher] = {"type": "rush"}
    cover = [d for d in d_ids if d != rusher]
    dl = {d: (de.loc[d, "y"] - qy) * cov.dirn for d in cover}         # + = offence's left
    deep0 = sorted(cover, key=lambda d: -depth(de.loc[d, "x"]))
    safeties = [d for d in deep0 if depth(de.loc[d, "x"]) >= 6][:2]
    others = [d for d in cover if d not in safeties]
    strong_sign = 1 if cov.strong == "left" else -1
    if len(safeties) == 2:
        a, b = sorted(safeties, key=lambda d: -dl[d] * strong_sign)
        cov.roles[a], cov.roles[b] = "SS", "WS"
    elif len(safeties) == 1:
        cov.roles[safeties[0]] = "FS"
    corners = sorted(others, key=lambda d: -abs(dl[d]))[:2]
    for d in corners:
        cov.roles[d] = "SC" if dl[d] * strong_sign > 0 else "WC"
    if len(corners) == 2 and cov.roles[corners[0]] == cov.roles[corners[1]]:
        inner_c = min(corners, key=lambda d: abs(dl[d]))
        cov.roles[inner_c] = "N"
    for d in others:
        cov.roles.setdefault(d, "N")
    # --- who covered whom ---
    def stats(dp, r):
        rp = win[win.nflId == r].set_index("time")[["x", "y"]]
        j = dp.join(rp, rsuffix="_r", how="inner").sort_index()
        if len(j) < 3:
            return None
        dist = np.hypot(j.x - j.x_r, j.y - j.y_r)
        v = j.diff().dropna()
        sp_d, sp_r = np.hypot(v.x, v.y), np.hypot(v.x_r, v.y_r)
        ok = (sp_d > 1e-3) & (sp_r > 1e-3)
        cos = float(((v.x * v.x_r + v.y * v.y_r)[ok] / (sp_d * sp_r)[ok]).mean()) if ok.any() else 0.0
        ran = float(np.hypot(j.x_r.iloc[-1] - j.x_r.iloc[0], j.y_r.iloc[-1] - j.y_r.iloc[0]))
        return {"dist": dist, "mean_d": float(dist.mean()), "cos": cos, "ran": ran}
    for d in cover:
        dp = win[win.nflId == d].set_index("time")[["x", "y"]]
        S = {r: s_ for r in recv_ids if (s_ := stats(dp, r))}
        if not S:
            continue
        moved = float(np.hypot(dp.x.iloc[-1] - dp.x.iloc[0], dp.y.iloc[-1] - dp.y.iloc[0])) if len(dp) > 1 else 0
        deep = depth(end.loc[d, "x"]) >= 9 if d in end.index else False
        near = {r: v for r, v in S.items() if v["mean_d"] <= 7 and v["ran"] > 3}
        best = max(near, key=lambda r: near[r]["cos"] - .05 * near[r]["mean_d"]) if near else min(S, key=lambda r: S[r]["mean_d"])
        b_ = S[best]
        if best in near and moved > 3 and b_["cos"] >= .6:
            cov.assign[d] = {"type": "man", "on": cov.roles.get(int(best), str(best)), "on_id": int(best),
                             "mean_yd": round(b_["mean_d"], 1), "mirror": round(b_["cos"], 2), "deep": bool(deep)}
        else:
            pts = dp.to_numpy()
            cov.assign[d] = {"type": "zone", "deep": bool(deep), "centre": [round(v, 2) for v in pts.mean(0)],
                             "spread_yd": [round(v, 2) for v in np.maximum(pts.std(0) * 2, 2.5)],
                             "nearest": cov.roles.get(int(best), str(best)), "mean_yd": round(b_["mean_d"], 1)}
    man = [d for d, a in cov.assign.items() if a["type"] == "man"]
    deep_z = [d for d, a in cov.assign.items() if a["type"] == "zone" and a["deep"]]
    under_z = [d for d, a in cov.assign.items() if a["type"] == "zone" and not a["deep"]]
    if len(man) >= max(2, len(under_z) + 1):
        cov.family = {0: "Cover 0", 1: "Cover 1"}.get(len(deep_z), "2-Man")
        cov.detail = {0: "man everywhere, no deep help", 1: "man underneath, one deep safety"}.get(len(deep_z), "man underneath, two deep")
    else:
        cov.family = {0: "Zone (no deep)", 1: "Cover 1 zone", 2: "Cover 2", 3: "Cover 3"}.get(len(deep_z), "Cover 4")
        cov.detail = f"zone: {len(deep_z)} deep, {len(under_z)} underneath" + (f", {len(man)} in man" if man else "")
    if rusher is not None:
        cov.detail += ", one rusher"
    for pid in list(off.index) + list(de.index):
        cov.side[int(pid)] = "offense" if pid in off.index else "defense"
    cov.roles = {int(k): v for k, v in cov.roles.items()}
    cov.assign = {int(k): v for k, v in cov.assign.items()}
    return cov


# ----------------------------------------------------------------------------------- drawing
def draw_on(img: np.ndarray, to_px, cov: Coverage, trk_now: pd.DataFrame | None = None, scale: float = 1.0,
            zones: bool = True, labels: bool = True) -> np.ndarray:
    """Draw zones, man lines and role labels on a top-down field image (to_px: yards -> pixel)."""
    out = img.copy()
    if zones:
        over = out.copy()
        for k, (d, a) in enumerate(sorted(cov.assign.items())):
            if a["type"] != "zone":
                continue
            cx, cy = to_px(*a["centre"])
            sx, sy = (max(a["spread_yd"][0], 6), max(a["spread_yd"][1], 7)) if a["deep"] else (max(a["spread_yd"][0], 3), max(a["spread_yd"][1], 4))
            ex, ey = to_px(a["centre"][0] + sx, a["centre"][1] + sy)
            ax = (max(abs(ex - cx), 14), max(abs(ey - cy), 14))
            col = ZONE_COLS[k % len(ZONE_COLS)]
            cv2.ellipse(over, (cx, cy), ax, 0, 0, 360, col, -1, cv2.LINE_AA)
            cv2.ellipse(out, (cx, cy), ax, 0, 0, 360, col, 2, cv2.LINE_AA)
        out = cv2.addWeighted(over, .22, out, .78, 0)
    if trk_now is not None:
        pos = trk_now.set_index("nflId")[["x", "y"]]
        for d, a in cov.assign.items():
            if a["type"] == "man" and d in pos.index and a["on_id"] in pos.index:
                p, q = to_px(*pos.loc[d]), to_px(*pos.loc[a["on_id"]])
                n = int(np.hypot(q[0] - p[0], q[1] - p[1]) // 10) + 1
                for i in range(0, n, 2):          # dashed man line
                    u0, u1 = i / n, min(1, (i + 1) / n)
                    cv2.line(out, (int(p[0] + (q[0] - p[0]) * u0), int(p[1] + (q[1] - p[1]) * u0)),
                             (int(p[0] + (q[0] - p[0]) * u1), int(p[1] + (q[1] - p[1]) * u1)), CHALK, 2, cv2.LINE_AA)
        if labels:
            for pid, (x, y) in pos.iterrows():
                lab = cov.roles.get(int(pid))
                if not lab:
                    continue
                u, v = to_px(x, y)
                fs = .55 * scale
                (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_DUPLEX, fs, 1)
                bg = ORANGE if cov.side.get(int(pid)) == "offense" else CHALK
                fg = CHALK if bg == ORANGE else NAVY
                x0, y0 = u + int(10 * scale), v - int(10 * scale)
                cv2.rectangle(out, (x0 - 3, y0 - th - 4), (x0 + tw + 3, y0 + 4), bg, -1)
                cv2.putText(out, lab, (x0, y0), cv2.FONT_HERSHEY_DUPLEX, fs, fg, 1, cv2.LINE_AA)
    return out


def coverage_chart(trk: pd.DataFrame, cov: Coverage, out_path: str, offense: str) -> None:
    """Top-down picture of the play at the end of the window: routes, zones, man lines, labels."""
    from .viz import minimap
    base, to_px = minimap(S=16)
    t0, t1 = cov.window
    win = trk[(trk.time >= t0) & (trk.time <= t1 + 1e-6)].dropna(subset=["x", "y"])
    img = base.copy()
    u, _ = to_px(cov.los, 0); cv2.line(img, (u, 0), (u, img.shape[0]), ORANGE, 2, cv2.LINE_AA)
    for pid, g in win.groupby("nflId"):
        col = ORANGE if g.club.iloc[0] == offense else CHALK
        pts = np.array([to_px(x, y) for x, y in g.sort_values("time")[["x", "y"]].to_numpy()], np.int32)
        if len(pts) > 1:
            cv2.polylines(img, [pts], False, col, 2, cv2.LINE_AA)
    now = _at(win, t1).reset_index()
    img = draw_on(img, to_px, cov, now, scale=1.3)
    for _, r in now.iterrows():
        col = ORANGE if r.club == offense else CHALK
        cv2.circle(img, to_px(r.x, r.y), 9, col, -1, cv2.LINE_AA)
    pad = np.full((110, img.shape[1], 3), NAVY, np.uint8)
    cv2.putText(pad, cov.family.upper(), (20, 52), cv2.FONT_HERSHEY_DUPLEX, 1.5, CHALK, 2, cv2.LINE_AA)
    cv2.putText(pad, cov.detail, (20, 92), cv2.FONT_HERSHEY_DUPLEX, .8, MUTE, 1, cv2.LINE_AA)
    cv2.imwrite(out_path, np.vstack([pad, img]))


def save(cov: Coverage, path: str) -> None:
    with open(path, "w") as f:
        json.dump(cov.to_json(), f, indent=2, default=float)
