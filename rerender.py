"""Re-derive teams/coverage/video from a finished tracking run (CPU only, no detector).

    python rerender.py outputs/claddagh/play42 teams.json --offense light --snap 111040 [--throw F] [--start S --end E]

teams.json maps track_id -> "dark" | "light" | "official" | "drop" (checked by eye on ids_*.jpg).
Tracks whose median position is off the pitch are dropped automatically (sideline coaches, other games).
"""
import argparse, json
from pathlib import Path
import pandas as pd
from flagtrack.clean import to_tracking
from flagtrack.coverage import analyse, coverage_chart, save as save_cov
from flagtrack.metrics import player_summary, separation
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("teams")
ap.add_argument("--offense", default="light"); ap.add_argument("--snap", type=int, required=True)
ap.add_argument("--throw", type=int); ap.add_argument("--start", type=int); ap.add_argument("--end", type=int)
ap.add_argument("--video", default="data/raw/claddagh.mp4"); ap.add_argument("--no-video", action="store_true")
a = ap.parse_args(); out = Path(a.out)
raw = pd.read_csv(out / "raw_detections.csv"); fps = 30.0
lab = {int(k): v for k, v in json.loads(Path(a.teams).read_text()).items()}
med = raw.groupby("track_id")[["x", "y"]].median()
on = med[(med.y > -0.75) & (med.y < 25.75) & (med.x > -1) & (med.x < 71)].index
keep = [t for t in on if lab.get(int(t), "drop") != "drop"]
raw = raw[raw.track_id.isin(keep)]
code = {"dark": 0, "light": 1, "official": 2}
trk, rep = to_tracking(raw, fps, {t: code[lab[int(t)]] for t in keep})
start = a.start if a.start is not None else int(raw.frame.min()); end = a.end or int(raw.frame.max()) + 1
t_of = lambda f: (f - start) / fps + trk.time.min()
trk.to_csv(out / "tracking_checked.csv", index=False)
de = "dark" if a.offense == "light" else "light"
summ = player_summary(trk); sep = separation(trk, a.offense, de)
cov = analyse(trk, a.offense, t_of(a.snap), None if a.throw is None else t_of(a.throw))
save_cov(cov, str(out / "coverage.json")); coverage_chart(trk, cov, str(out / "coverage.png"), a.offense)
rep.update({"fps": fps, "frames": end - start, "teams_checked_by_eye": True, "coverage": f"{cov.family}: {cov.detail}",
            "top_speed_yds": summ.set_index("nflId")["top_speed_yds"].to_dict()})
if a.throw is not None and len(sep):
    at = sep.loc[(sep["time"] - t_of(a.throw)).abs() < 0.051]
    rep["separation_at_throw"] = at.set_index("nflId")["separation_yd"].round(2).to_dict()
old = out / "report.json"
if old.exists():
    rep["calib_reproj_error_yd"] = json.loads(old.read_text()).get("calib_reproj_error_yd")
(out / "report.json").write_text(json.dumps(rep, indent=2, default=float))
print(json.dumps({k: v for k, v in rep.items() if not isinstance(v, dict)}, indent=2, default=float)); print("roles", cov.roles)
if not a.no_video:
    from flagtrack.liquid import liquid_reveal
    liquid_reveal(a.video, raw, trk, fps, str(out / "liquid.mp4"), start=start, end=end, cov=cov)
    print("liquid ok")
