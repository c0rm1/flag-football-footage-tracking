"""Video -> raw field positions -> clean tracking. The whole Day 1 pipeline."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd

from .camera import CameraTracker
from .clean import to_tracking
from .field import FIELD_LENGTH, FIELD_WIDTH, Calibration, apply_h
from .teams import assign_teams, torso_colour
from .track import FieldTracker


@dataclass
class RunResult:
    raw: pd.DataFrame
    tracking: pd.DataFrame
    teams: dict
    fps: float
    H_per_frame: dict = field(default_factory=dict)
    report: dict = field(default_factory=dict)


def field_mask(shape, H_img2field: np.ndarray, margin_yd: float = 2.0) -> np.ndarray:
    """Pixels whose ground point lies on the field (+ margin). Removes bench/crowd."""
    corners = np.array([[-margin_yd, -margin_yd], [FIELD_LENGTH + margin_yd, -margin_yd],
                        [FIELD_LENGTH + margin_yd, FIELD_WIDTH + margin_yd],
                        [-margin_yd, FIELD_WIDTH + margin_yd]])
    poly = apply_h(np.linalg.inv(H_img2field), corners)
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 255)
    return m


def _merged(box, dets, max_aspect: float = 0.75) -> bool:
    """Occlusion guard. A box much wider than a standing/running person is
    almost certainly two players fused into one; its foot point lies between
    them, so it is skipped and the tracker coasts on its prediction instead."""
    x1, y1, x2, y2 = box
    return (x2 - x1) / max(y2 - y1, 1) > max_aspect


def run(video_path: str, calib: Calibration, detector, start: int = 0, end: int | None = None,
        stride: int = 1, pan: bool = True, n_teams: int = 2, game_id: str = "game",
        play_id: int = 1, log_every: int = 100) -> RunResult:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end = n_total if end is None else min(end, n_total)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    if calib.ref_frame != start:
        raise ValueError(f"Calibrate on the first processed frame ({start}); got {calib.ref_frame}")

    cam = CameraTracker() if pan else None
    tracker = FieldTracker(gate_yd=2.5 * stride, max_age=max(3, 15 // stride))
    H = calib.H_img2field.copy()
    H_log, rows = {}, []
    t0 = time.time()
    for fi in range(start, end):
        ok, frame = cap.read()
        if not ok:
            break
        if (fi - start) % stride:
            # keep the camera chain continuous even on skipped frames
            if cam is not None:
                H = H @ cam.step(frame)
            continue
        dets = detector(frame, field_mask(frame.shape, H))
        if cam is not None:
            H = H @ cam.step(frame, [d.box for d in dets])
            if fi == start:
                H = calib.H_img2field.copy()
        H_log[fi] = H.copy()
        if dets:
            feet = np.array([d.foot for d in dets])
            xy = apply_h(H, feet)
            cols = [torso_colour(frame, d.box) for d in dets]
            keep = [i for i, (x, y) in enumerate(xy)
                    if -3 <= x <= FIELD_LENGTH + 3 and -3 <= y <= FIELD_WIDTH + 3
                    and not _merged(dets[i].box, dets)]
            tracker.update(fi, xy[keep], [dets[i].box for i in keep], [cols[i] for i in keep])
        if log_every and (fi - start) % log_every == 0 and fi > start:
            rate = (fi - start) / (time.time() - t0)
            print(f"  frame {fi}/{end}  {rate:.1f} fps  active tracks {len(tracker.active)}")
    cap.release()

    for tr in tracker.tracks():
        for f, x, y, box, col in tr.history:
            rows.append({"track_id": tr.tid, "frame": f, "x": x, "y": y,
                         "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3],
                         "L": col[0], "A": col[1], "B": col[2]})
    raw = pd.DataFrame(rows)
    if raw.empty:
        raise RuntimeError("No confirmed tracks: check calibration and detector")
    colours = {t: g[["L", "A", "B"]].median().to_numpy() for t, g in raw.groupby("track_id")}
    teams = assign_teams(colours, k=n_teams)
    tracking, report = to_tracking(raw, fps, teams, game_id=game_id, play_id=play_id)
    report.update({"fps": fps, "frames": end - start, "camera_match_failures":
                   getattr(cam, "fail_count", 0), "calib_reproj_error_yd": calib.reproj_error_yd})
    return RunResult(raw, tracking, teams, fps, H_log, report)
