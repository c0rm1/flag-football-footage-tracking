"""Carry a calibration to an earlier/later frame by chaining camera motion (no new clicks)."""
import json, sys, cv2, numpy as np
from flagtrack.camera import CameraTracker
from flagtrack.field import Calibration, apply_h
src, dst_frame, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
cfg = json.load(open(src)); cal = Calibration.load(src); f0 = cfg["frame"]
cap = cv2.VideoCapture("data/raw/claddagh.mp4")
step = -1 if dst_frame < f0 else 1
frames = range(f0, dst_frame + step, step)
cam, H = CameraTracker(), cal.H_img2field.copy()
for f in frames:
    cap.set(1, f); ok, fr = cap.read()
    M = cam.step(fr); H = H @ M if f != f0 else H
print("camera failures", cam.fail_count)
F2I = np.linalg.inv(H); lms = []
from flagtrack.field import landmark_points
named = landmark_points()
for l in cfg["landmarks"]:
    fxy = l.get("field") or named[l["name"]]
    px = apply_h(F2I, np.array([fxy]))[0]
    lms.append({"name": f"custom_{fxy[0]}_{fxy[1]}", "pixel": [float(px[0]), float(px[1])], "field": list(map(float, fxy))})
json.dump({"frame": dst_frame, "landmarks": lms, "carried_from": src}, open(out, "w"), indent=2)
print("wrote", out)
