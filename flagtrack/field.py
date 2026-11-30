"""Field geometry and pixel <-> field homographies.

Coordinates follow the NFL Big Data Bowl convention, scaled to a flag field:
x runs along the field from 0 to 70 yd (back of one end zone to the back of the
other) and y runs across it from 0 to 25 yd. The IFAF/LA28 field is 50 yd of
play plus two 10 yd end zones.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

FIELD_LENGTH = 70.0
FIELD_WIDTH = 25.0
ENDZONE = 10.0
MIDFIELD = FIELD_LENGTH / 2


def field_lines() -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Painted lines as segments in field yards (sidelines, end lines,
    goal lines, midfield and the no-run-zone lines 5 yd before each goal line
    and midfield)."""
    L, W = FIELD_LENGTH, FIELD_WIDTH
    xs = [0, ENDZONE, ENDZONE + 5, MIDFIELD - 5, MIDFIELD, MIDFIELD + 5,
          L - ENDZONE - 5, L - ENDZONE, L]
    segs = [((x, 0.0), (x, W)) for x in xs]
    segs += [((0.0, 0.0), (L, 0.0)), ((0.0, W), (L, W))]
    return segs


def landmark_points() -> dict[str, tuple[float, float]]:
    """Named line/sideline intersections that are easy to click on video."""
    pts = {}
    for name, x in [("end_line_L", 0), ("goal_line_L", ENDZONE),
                    ("nrz_L", ENDZONE + 5), ("nrz_mid_L", MIDFIELD - 5),
                    ("midfield", MIDFIELD), ("nrz_mid_R", MIDFIELD + 5),
                    ("nrz_R", FIELD_LENGTH - ENDZONE - 5),
                    ("goal_line_R", FIELD_LENGTH - ENDZONE), ("end_line_R", FIELD_LENGTH)]:
        pts[f"{name}_near"] = (float(x), 0.0)
        pts[f"{name}_far"] = (float(x), FIELD_WIDTH)
    return pts


@dataclass
class Calibration:
    """Homography mapping image pixels of a reference frame to field yards."""
    H_img2field: np.ndarray
    ref_frame: int = 0
    reproj_error_yd: float = float("nan")

    @classmethod
    def from_correspondences(cls, pixels, field_xy, ref_frame: int = 0) -> "Calibration":
        px = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        fx = np.asarray(field_xy, dtype=np.float64).reshape(-1, 2)
        if len(px) < 4:
            raise ValueError("Need at least 4 landmark correspondences for a homography")
        H, _ = cv2.findHomography(px, fx, method=0 if len(px) == 4 else cv2.RANSAC,
                                  ransacReprojThreshold=0.5)
        if H is None:
            raise ValueError("Homography failed: are the landmarks collinear?")
        err = np.linalg.norm(apply_h(H, px) - fx, axis=1).mean()
        return cls(H_img2field=H, ref_frame=ref_frame, reproj_error_yd=float(err))

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        cfg = json.loads(Path(path).read_text())
        names = landmark_points()
        pix, fld = [], []
        for lm in cfg["landmarks"]:
            pix.append(lm["pixel"])
            fld.append(lm["field"] if "field" in lm else names[lm["name"]])
        return cls.from_correspondences(pix, fld, ref_frame=cfg.get("frame", 0))


def apply_h(H: np.ndarray, pts) -> np.ndarray:
    """Apply a 3x3 homography to an (N, 2) array of points."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(p) == 0:
        return p
    return cv2.perspectiveTransform(p[None], H)[0]
