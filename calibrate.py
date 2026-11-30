"""Click field landmarks on one frame to build the pixel -> yard homography.

    python calibrate.py --video data/raw/claddagh_final.mp4 --frame 5400 --out config/play1.json
    python calibrate.py --check config/play1.json --video data/raw/claddagh_final.mp4

Click where a painted line meets a sideline (at least 4 points, 6+ is better,
spread across the image, from both sidelines). After each click, type the
landmark name in the terminal, e.g. `midfield_far`, or raw yards like `35,25`.
The near sideline is y=0 and the far sideline is y=25; x runs 0 to 70 from the
left end line. Press q in the image window to finish.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from flagtrack.field import Calibration, apply_h, field_lines, landmark_points


def grab(video: str, frame: int) -> np.ndarray:
    cap = cv2.VideoCapture(video); cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, img = cap.read(); cap.release()
    if not ok:
        raise SystemExit(f"Could not read frame {frame} of {video}")
    return img


def overlay(img: np.ndarray, calib: Calibration) -> np.ndarray:
    out = img.copy(); F2I = np.linalg.inv(calib.H_img2field)
    for (x0, y0), (x1, y1) in field_lines():
        pts = apply_h(F2I, np.c_[np.linspace(x0, x1, 40), np.linspace(y0, y1, 40)])
        cv2.polylines(out, [np.round(pts).astype(np.int32)], False, (0, 255, 255), 2, cv2.LINE_AA)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True); ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--out", default="config/calibration.json"); ap.add_argument("--check")
    a = ap.parse_args()
    names = landmark_points()

    if a.check:
        cfg = json.loads(Path(a.check).read_text()); cal = Calibration.load(a.check)
        img = overlay(grab(a.video, cfg["frame"]), cal)
        path = Path(a.check).with_suffix(".check.png"); cv2.imwrite(str(path), img)
        print(f"Reprojection error {cal.reproj_error_yd:.2f} yd. Overlay saved to {path}")
        return

    img = grab(a.video, a.frame); shown = img.copy(); clicks = []
    print("Landmark names:", ", ".join(names))

    def on_click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            cv2.circle(shown, (x, y), 5, (0, 0, 255), -1); cv2.imshow("calibrate", shown); cv2.waitKey(1)
            name = input(f"({x},{y}) landmark name or x,y yards: ").strip()
            if "," in name:
                fx, fy = map(float, name.split(","))
                clicks.append({"name": f"custom_{fx}_{fy}", "pixel": [x, y], "field": [fx, fy]})
            elif name in names:
                clicks.append({"name": name, "pixel": [x, y]})
            else:
                print("  unknown name, ignored")

    cv2.namedWindow("calibrate", cv2.WINDOW_NORMAL); cv2.setMouseCallback("calibrate", on_click)
    cv2.imshow("calibrate", shown)
    while cv2.waitKey(50) & 0xFF != ord("q"):
        pass
    cv2.destroyAllWindows()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"frame": a.frame, "landmarks": clicks}, indent=2))
    cal = Calibration.load(a.out)
    cv2.imwrite(str(Path(a.out).with_suffix(".check.png")), overlay(img, cal))
    print(f"Saved {len(clicks)} landmarks to {a.out}; reprojection error {cal.reproj_error_yd:.2f} yd")


if __name__ == "__main__":
    main()
