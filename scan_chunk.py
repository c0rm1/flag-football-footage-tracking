"""Resumable scan: each call processes up to ~150 s of wall time, appending motion energy to outputs/claddagh/energy.npy."""
import sys, time, cv2, numpy as np
from pathlib import Path
RAW = Path("data/raw/claddagh.mp4"); OUT = Path("outputs/claddagh"); OUT.mkdir(parents=True, exist_ok=True)
E = OUT / "energy.npy"
done = np.load(E) if E.exists() else np.zeros((0, 2))
cap = cv2.VideoCapture(str(RAW)); fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
step = max(1, int(fps / 4)); f = int(done[-1, 0]) + step if len(done) else 0
cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, f - step)); ok, fr = cap.read()
prev = cv2.cvtColor(cv2.resize(fr, (320, 180)), cv2.COLOR_BGR2GRAY).astype(np.int16) if ok and f else None
cur = f - 1 if f else -1
cap.set(cv2.CAP_PROP_POS_FRAMES, cur + 1)
rows, t0 = [], time.time()
while time.time() - t0 < float(sys.argv[1] if len(sys.argv) > 1 else 150):
    cur += 1
    if not cap.grab(): cur = n; break
    if cur % step: continue
    ok, fr = cap.retrieve()
    if not ok: cur = n; break
    g = cv2.resize(fr, (320, 180)); hsv = cv2.cvtColor(g, cv2.COLOR_BGR2HSV)
    field = cv2.inRange(hsv, (30, 40, 40), (90, 255, 255)) > 0
    gray = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY).astype(np.int16)
    rows.append((cur, 0.0 if prev is None or field.mean() < .25 else float(np.abs(gray - prev)[field].mean())))
    prev = gray
if rows: done = np.vstack([done, np.array(rows)])
np.save(E, done)
print(f"{int(done[-1,0]) if len(done) else 0}/{n} frames ({100*(done[-1,0] if len(done) else 0)/n:.1f}%)", "DONE" if cur >= n else "")
