"""Flag football footage -> tracking data, metrics and visuals.

    python run.py --video data/raw/claddagh_final.mp4 --calib config/claddagh_play1.json \
                  --start 5400 --end 5700 --snap 5430 --throw 5480 --offense dark

    python run.py --synthetic          # end-to-end demo on the generated play
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from flagtrack import pipeline
from flagtrack.detect import ColourBlobDetector
from flagtrack.field import Calibration
from flagtrack.metrics import player_summary, route_vectors, separation
from flagtrack.teams import kmeans
from flagtrack.viz import route_chart, separation_chart, side_by_side


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video"); ap.add_argument("--calib")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--start", type=int, default=None, help="first frame (defaults to the calibration frame)")
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--stride", type=int, default=1, help="process every Nth frame (CPU: 2-3)")
    ap.add_argument("--weights", default="yolo11n.pt", help="yolo11s.pt is better on a GPU")
    ap.add_argument("--teams", type=int, default=2, help="3 if referees are on the field")
    ap.add_argument("--snap", type=int, default=None, help="snap frame (for routes/separation)")
    ap.add_argument("--throw", type=int, default=None, help="throw frame")
    ap.add_argument("--offense", default="dark", choices=["dark", "light"])
    ap.add_argument("--route-k", type=int, default=3)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()

    if a.synthetic:
        from make_synthetic import render
        syn = Path("data/synthetic")
        if not (syn / "play.mp4").exists():
            render(syn)
        a.video, a.calib = str(syn / "play.mp4"), str(syn / "calibration.json")
        a.snap, a.throw = a.snap or 0, a.throw or 75
        a.offense = "light"  # red kit has the higher L* (lightness) of the two
        detector = ColourBlobDetector()
    else:
        from flagtrack.detect import YoloDetector
        detector = YoloDetector(a.weights)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    calib = Calibration.load(a.calib)
    start = calib.ref_frame if a.start is None else a.start
    print(f"Calibration: {calib.reproj_error_yd:.2f} yd mean reprojection error")
    res = pipeline.run(a.video, calib, detector, start=start, end=a.end, stride=a.stride, n_teams=a.teams)
    fps = res.fps

    res.raw.to_csv(out / "raw_detections.csv", index=False)
    res.tracking.to_csv(out / "tracking.csv", index=False)
    summ = player_summary(res.tracking); summ.to_csv(out / "player_summary.csv", index=False)
    defense = "light" if a.offense == "dark" else "dark"
    sep = separation(res.tracking, a.offense, defense); sep.to_csv(out / "separation.csv", index=False)

    report = dict(res.report)
    snap_fid = 1 + round(((a.snap if a.snap is not None else start) - start) / fps * 10)
    throw_t = None if a.throw is None else (a.throw - start) / fps + res.tracking["time"].min()
    if len(sep):
        s = sep[sep["time"] >= res.tracking["time"].min() + (snap_fid - 1) / 10]
        separation_chart(s, str(out / "separation.png"), throw_t)
        if throw_t is not None:
            at = sep.loc[(sep["time"] - throw_t).abs() < 0.051]
            report["separation_at_throw"] = at.set_index("nflId")["separation_yd"].round(2).to_dict()
    ids, vecs = route_vectors(res.tracking, a.offense, snap_fid)
    if len(vecs) >= a.route_k:
        lab, _, sse = kmeans(vecs, a.route_k, seed=0)
        route_chart(vecs, lab, ids, str(out / "routes.png"))
        report["route_clusters"] = {int(i): int(l) for i, l in zip(ids, lab)}
    report["top_speed_yds"] = summ.set_index("nflId")["top_speed_yds"].to_dict()
    from flagtrack.coverage import analyse, coverage_chart, save as save_cov   # roles (QB, C, X, Y, Z / R, SC, WC, SS, WS) + coverage
    t0 = res.tracking["time"].min() + (snap_fid - 1) / 10
    cov = analyse(res.tracking, a.offense, t0, throw_t)
    save_cov(cov, str(out / "coverage.json")); coverage_chart(res.tracking, cov, str(out / "coverage.png"), a.offense)
    report["coverage"] = f"{cov.family}: {cov.detail}"
    if not a.no_video:
        side_by_side(a.video, res.raw, res.tracking, fps, str(out / "side_by_side.mp4"),
                     start=start, end=a.end)
        from flagtrack.liquid import liquid_reveal   # vertical camera -> model -> data clip for the reel
        liquid_reveal(a.video, res.raw, res.tracking, fps, str(out / "liquid.mp4"), start=start, end=a.end, cov=cov)
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps({k: v for k, v in report.items() if not isinstance(v, dict)}, indent=2, default=float))
    print(f"Outputs in {out.resolve()}")


if __name__ == "__main__":
    main()
