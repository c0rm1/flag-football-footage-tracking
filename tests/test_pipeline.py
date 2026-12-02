"""End-to-end and unit tests. The synthetic play has exact ground truth."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flagtrack import pipeline
from flagtrack.clean import iqr_bounds, to_tracking
from flagtrack.detect import ColourBlobDetector
from flagtrack.field import Calibration, apply_h, landmark_points
from flagtrack.teams import kmeans
from make_synthetic import field2img, render

SYN = Path("data/synthetic")


@pytest.fixture(scope="module")
def run_result():
    if not (SYN / "play.mp4").exists():
        render(SYN)
    cal = Calibration.load(SYN / "calibration.json")
    return pipeline.run(str(SYN / "play.mp4"), cal, ColourBlobDetector(), log_every=0)


@pytest.fixture(scope="module")
def truth():
    return pd.read_csv(SYN / "truth.csv")


def _match(raw, truth):
    errs, pairs = [], {}
    for tid, g in raw.groupby("track_id"):
        m = g.merge(truth, on="frame", suffixes=("", "_t"))
        d = np.hypot(m.x - m.x_t, m.y - m.y_t)
        pid = m.assign(d=d).groupby("pid").d.mean().idxmin()
        pairs[tid] = pid
        errs.append(d[m.pid == pid])
    return pd.concat(errs), pairs


def test_homography_exact():
    H = field2img(35)
    lm = landmark_points()
    pts = np.array([lm[k] for k in ["midfield_far", "midfield_near", "goal_line_R_far", "nrz_L_near"]])
    cal = Calibration.from_correspondences(apply_h(H, pts), pts)
    assert cal.reproj_error_yd < 1e-6


def test_camera_chain_drift(run_result):
    worst = 0
    for f, H in run_result.H_per_frame.items():
        Ht = np.linalg.inv(field2img(30 + 12 * f / 180))
        p = np.array([[300, 400], [900, 300], [640, 650]], float)
        worst = max(worst, np.linalg.norm(apply_h(H, p) - apply_h(Ht, p), axis=1).max())
    assert worst < 0.75, f"pan drift {worst:.2f} yd"


def test_position_accuracy(run_result, truth):
    err, _ = _match(run_result.raw, truth)
    assert err.median() < 0.25
    assert (err < 1.0).mean() > 0.9


def test_team_purity(run_result, truth):
    _, pairs = _match(run_result.raw, truth)
    team = truth.drop_duplicates("pid").set_index("pid")["team"]
    for k in (0, 1):
        kits = {team[pairs[t]] for t, c in run_result.teams.items() if c == k}
        assert len(kits) == 1, f"cluster {k} mixes kits {kits}"


def test_speeds_physical(run_result):
    assert run_result.tracking["s"].max() < 9.0      # true top speed is 7.5 yd/s


def test_iqr_rule():
    lo, hi = iqr_bounds(np.array([1, 2, 3, 4, 100.0]))
    assert lo == pytest.approx(-1.0) and hi == pytest.approx(7.0)


def test_kmeans_separates_blobs():
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(0, .1, (20, 2)), rng.normal(5, .1, (20, 2))]
    lab, C, _ = kmeans(X, 2)
    assert len(set(lab[:20])) == 1 and len(set(lab[20:])) == 1 and lab[0] != lab[-1]


def test_cleaning_removes_teleport():
    f = np.arange(60)
    raw = pd.DataFrame({"track_id": 1, "frame": f, "x": f * 0.2, "y": 5.0})
    raw.loc[30, "x"] = 40.0                           # detector glitch: 34 yd jump
    trk, rep = to_tracking(raw, fps=30, team_of={1: 0})
    assert rep["outliers_removed"] >= 1 and trk["s"].max() < 9


def test_coverage_reads_cover_1_on_the_known_play():
    """Ground truth: three defenders mirror three receivers, one sits deep, one rushes -> Cover 1."""
    import pandas as pd
    from flagtrack.coverage import analyse
    from make_synthetic import player_paths
    t = player_paths(180); t = t[t.frame % 3 == 0]
    trk = pd.DataFrame({"nflId": t.pid, "time": t.frame / 30, "x": t.x, "y": t.y,
                        "club": t.team.map({"red": "light", "blue": "dark"})})
    cov = analyse(trk, "light", 0.0, 2.5)
    assert cov.family == "Cover 1"
    assert cov.roles[1] == "QB" and cov.roles[10] == "R"
    assert {cov.assign[d]["on_id"] for d in (6, 7, 8)} == {2, 3, 4}
