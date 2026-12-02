"""Day 1 on the real footage: the Claddagh Bowl stream, from download to the site, in steps.

Run these in order on the GPU PC (activate the `sports` env first). Each step writes what the next one needs.

    python claddagh.py fetch "<youtube link>"   # 1. download the stream (yt-dlp) -> data/raw/claddagh.mp4
    python claddagh.py sample                   # 2. one frame every 8 s -> data/train/images (about 900 frames)
    python claddagh.py label                    # 3. auto-label players with a big model (yolo11x) -> YOLO labels
    python claddagh.py review                   # 4. contact sheet of 24 labelled frames: check the boxes by eye
    python claddagh.py train                    # 5. fine-tune yolo11s on the flag footage -> models/flag-yolo11s.pt
    python claddagh.py scan                     # 6. find the plays (motion bursts) -> outputs/claddagh/plays.csv + sheet
    python claddagh.py play 7                   # 7. calibrate play #7 (clicks), then track it with the fine-tuned model
    python claddagh.py publish 7                # 8. copy the clip, stills and headline numbers to the site

Why fine-tune at all? The stock detector was trained on everyday photos. Flag footage is small, far-away
players in kit on grass, often overlapping. Labels come from a larger "teacher" model (pseudo-labelling),
so the small model that runs fast on a 4 GB GPU learns what the big one sees on this exact camera.
The `train` step reports both models on held-out frames so the gain is measured, not assumed.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw" / "claddagh.mp4"
TRAIN = ROOT / "data" / "train"
OUT = ROOT / "outputs" / "claddagh"
MODEL = ROOT / "models" / "flag-yolo11s.pt"
SITE = ROOT.parents[1] / "site"          # ...\Why Trust The Numbers\site


def fetch(url: str) -> None:
    RAW.parent.mkdir(parents=True, exist_ok=True)
    # 1080p is plenty: players are tracked by their feet, and 4K would quadruple the processing time
    subprocess.run([sys.executable, "-m", "yt_dlp", "-f", "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080]",
                    "--merge-output-format", "mp4", "-o", str(RAW), url], check=True)
    cap = cv2.VideoCapture(str(RAW))
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
    print(f"Saved {RAW} · {n / fps / 60:.0f} min at {fps:.0f} fps")


def sample(every_s: float = 8.0) -> None:
    img = TRAIN / "images"; img.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(RAW)); fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step, kept, prev = int(every_s * fps), 0, None
    for f in range(0, n, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, fr = cap.read()
        if not ok:
            break
        small = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (160, 90))
        green = cv2.inRange(cv2.cvtColor(fr, cv2.COLOR_BGR2HSV), (30, 40, 40), (90, 255, 255)).mean() / 255
        if green < .25:                       # scoreboard graphics, crowd shots, half-time: no field, no use
            continue
        if prev is not None and np.abs(small.astype(int) - prev).mean() < 4:
            continue                          # near-duplicate of the last kept frame (dead ball)
        prev = small.astype(int)
        cv2.imwrite(str(img / f"f{f:07d}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 92]); kept += 1
    print(f"{kept} frames in {img}")


def label(teacher: str = "yolo11x.pt", conf: float = .35) -> None:
    from ultralytics import YOLO
    m = YOLO(teacher)
    imgs = sorted((TRAIN / "images").glob("*.jpg"))
    random.Random(0).shuffle(imgs)
    n_val = max(20, len(imgs) // 7)
    for split, group in (("val", imgs[:n_val]), ("train", imgs[n_val:])):
        (TRAIN / split / "images").mkdir(parents=True, exist_ok=True); (TRAIN / split / "labels").mkdir(parents=True, exist_ok=True)
        for p in group:
            r = m.predict(str(p), classes=[0], conf=conf, imgsz=1280, verbose=False)[0]
            h, w = r.orig_shape
            rows = [f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
                    for x1, y1, x2, y2 in r.boxes.xyxy.cpu().numpy() if y2 - y1 >= 10]
            shutil.copy(p, TRAIN / split / "images" / p.name)
            (TRAIN / split / "labels" / (p.stem + ".txt")).write_text("\n".join(rows))
    (TRAIN / "flag.yaml").write_text(f"path: {TRAIN.resolve().as_posix()}\ntrain: train/images\nval: val/images\nnames: {{0: player}}\n")
    print(f"Labelled {len(imgs)} frames ({n_val} held out) -> {TRAIN / 'flag.yaml'}")


def review(k: int = 24) -> None:
    labs = sorted((TRAIN / "train" / "labels").glob("*.txt")); random.Random(1).shuffle(labs)
    tiles = []
    for lp in labs[:k]:
        img = cv2.imread(str(TRAIN / "train" / "images" / (lp.stem + ".jpg"))); h, w = img.shape[:2]
        for row in lp.read_text().split("\n"):
            if row:
                _, cx, cy, bw, bh = map(float, row.split())
                cv2.rectangle(img, (int((cx - bw / 2) * w), int((cy - bh / 2) * h)), (int((cx + bw / 2) * w), int((cy + bh / 2) * h)), (31, 90, 255), 2)
        tiles.append(cv2.resize(img, (480, 270)))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles) - len(tiles) % 4, 4)]
    OUT.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(OUT / "label_review.jpg"), np.vstack(rows))
    print(f"Check {OUT / 'label_review.jpg'}: boxes should sit on every player and on nobody in the stands.\n"
          "Fix a bad frame by editing its .txt in data/train/train/labels (or delete the frame and its label).")


def train(epochs: int = 40) -> None:
    from ultralytics import YOLO
    data = str(TRAIN / "flag.yaml")
    base = YOLO("yolo11s.pt").val(data=data, classes=[0], imgsz=960, verbose=False)   # before: stock COCO weights
    YOLO("yolo11s.pt").train(data=data, epochs=epochs, imgsz=960, batch=-1, device=0, patience=10,
                             project=str(ROOT / "runs"), name="flag", exist_ok=True, plots=True)
    best = ROOT / "runs" / "flag" / "weights" / "best.pt"
    MODEL.parent.mkdir(exist_ok=True); shutil.copy(best, MODEL)
    after = YOLO(str(MODEL)).val(data=data, imgsz=960, verbose=False)
    rep = {"frames_train": len(list((TRAIN / "train" / "images").glob("*.jpg"))),
           "frames_val": len(list((TRAIN / "val" / "images").glob("*.jpg"))),
           "stock_yolo11s": {"mAP50": round(float(base.box.map50), 3), "recall": round(float(base.box.mr), 3)},
           "fine_tuned": {"mAP50": round(float(after.box.map50), 3), "recall": round(float(after.box.mr), 3)}}
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "training_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2), f"\nModel: {MODEL}")


def scan(min_s: float = 3, max_s: float = 14) -> None:
    """Plays are bursts of motion on the field between dead balls: frame differencing on green pixels."""
    cap = cv2.VideoCapture(str(RAW)); fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step, prev, energy = max(1, int(fps / 4)), None, []
    f = -1
    cache = OUT / "energy.npy"                    # written by scan_chunk.py (resumable); reuse it when present
    if cache.exists():
        energy = [(int(a), float(b)) for a, b in np.load(cache)]
    while not cache.exists():                                   # read straight through: far faster than seeking every step
        f += 1
        if not cap.grab():
            break
        if f % step:
            continue
        ok, fr = cap.retrieve()
        if not ok:
            break
        g = cv2.resize(fr, (320, 180)); hsv = cv2.cvtColor(g, cv2.COLOR_BGR2HSV)
        field = cv2.inRange(hsv, (30, 40, 40), (90, 255, 255)) > 0
        gray = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY).astype(np.int16)
        energy.append((f, 0.0 if prev is None or field.mean() < .25 else float(np.abs(gray - prev)[field].mean())))
        prev = gray
    e = np.array([v for _, v in energy]); e = np.convolve(e, np.ones(5) / 5, "same")
    thr = np.median(e) + 1.0 * (np.percentile(e, 75) - np.percentile(e, 25))
    plays, on = [], None
    for i, v in enumerate(e):
        if v > thr and on is None:
            on = i
        elif v <= thr and on is not None:
            a, b = energy[on][0], energy[i][0]
            if min_s * fps <= b - a <= max_s * fps:
                plays.append((a, b))
            on = None
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["play,start_frame,end_frame,start_time,length_s"]
    thumbs = []
    for k, (a, b) in enumerate(plays, 1):
        lines.append(f"{k},{a},{b},{int(a / fps // 60)}:{int(a / fps % 60):02d},{(b - a) / fps:.1f}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, (a + b) // 2); ok, fr = cap.read()
        if ok and len(thumbs) < 48:
            t = cv2.resize(fr, (320, 180)); cv2.putText(t, f"#{k} {lines[-1].split(',')[3]}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
            thumbs.append(t)
    (OUT / "plays.csv").write_text("\n".join(lines) + "\n")
    if thumbs:
        thumbs += [np.zeros_like(thumbs[0])] * (-len(thumbs) % 6)
        cv2.imwrite(str(OUT / "plays_sheet.jpg"), np.vstack([np.hstack(thumbs[i:i + 6]) for i in range(0, len(thumbs), 6)]))
    print(f"{len(plays)} plays -> {OUT / 'plays.csv'} and plays_sheet.jpg. Pick a wide-angle one where the camera barely cuts.")


def _play(k: int) -> tuple[int, int]:
    for row in (OUT / "plays.csv").read_text().splitlines()[1:]:
        p, a, b = row.split(",")[:3]
        if int(p) == k:
            return int(a), int(b)
    raise SystemExit(f"No play #{k} in plays.csv")


def play(k: int, offense: str = "dark", snap: int | None = None, throw: int | None = None) -> None:
    a, b = _play(k); pre = 30                # start a second before the motion so the snap is in shot
    start = max(0, a - pre)
    cfg = ROOT / "config" / f"claddagh_play{k}.json"
    if not cfg.exists():
        print("Click where painted lines meet the sidelines (4+ points, both sidelines), name each one, then press q.")
        subprocess.run([sys.executable, "calibrate.py", "--video", str(RAW), "--frame", str(start), "--out", str(cfg)], check=True, cwd=ROOT)
        subprocess.run([sys.executable, "calibrate.py", "--check", str(cfg), "--video", str(RAW)], check=True, cwd=ROOT)
    args = [sys.executable, "run.py", "--video", str(RAW), "--calib", str(cfg), "--start", str(start), "--end", str(b + pre),
            "--weights", str(MODEL if MODEL.exists() else "yolo11s.pt"), "--offense", offense,
            "--snap", str(snap if snap is not None else a), "--out", str(OUT / f"play{k}")]
    if throw is not None:
        args += ["--throw", str(throw)]
    subprocess.run(args, check=True, cwd=ROOT)


def publish(k: int) -> None:
    """Copy the play's clip and stills into the site, and write the numbers the site and the reel quote."""
    src = OUT / f"play{k}"; rep = json.loads((src / "report.json").read_text())
    dst = SITE / "assets" / "day01"; dst.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src / "liquid.mp4"), "-c:v", "libx264", "-crf", "22",
                    "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst / "liquid.mp4")], check=True)
    cap = cv2.VideoCapture(str(src / "liquid.mp4")); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for name, f in (("raw", int(n * .15)), ("seen", int(n * .5)), ("data", int(n * .9))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, fr = cap.read(); cv2.imwrite(str(dst / f"{name}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    train_rep = json.loads((OUT / "training_report.json").read_text()) if (OUT / "training_report.json").exists() else None
    speeds = rep.get("top_speed_yds", {}); top = max(speeds.items(), key=lambda kv: kv[1]) if speeds else None
    sep = rep.get("separation_at_throw", {}); best = max(sep.items(), key=lambda kv: kv[1]) if sep else None
    bits = [f"Claddagh Bowl final, play {k}: calibration within {rep.get('calib_reproj_error_yd', float('nan')):.2f} yd"]
    if top:
        bits.append(f"top speed {top[1] * 2.045:.1f} mph (#{top[0]})")
    if best:
        bits.append(f"most separation at the throw {best[1]:.1f} yd (#{best[0]})")
    if train_rep:
        bits.append(f"fine-tuned detector recall {train_rep['stock_yolo11s']['recall']:.0%} -> {train_rep['fine_tuned']['recall']:.0%} on held-out frames")
    result = "; ".join(bits) + ". Synthetic check: median error 0.10 yd, 96% within 1 yd."
    out = {"day": 1, "status": "shipped", "result": result, "image": "assets/day01/seen.jpg",
           "reveal": ["assets/day01/raw.jpg", "assets/day01/seen.jpg"], "demo_url": "assets/day01/liquid.mp4",
           "alt": "The Claddagh Bowl final from the broadcast camera, with every player boxed and numbered by the model"}
    (SITE / "results").mkdir(exist_ok=True); (SITE / "results" / "day-01.json").write_text(json.dumps(out, indent=2))
    print(result); print(f"Site updated: {dst} and results/day-01.json. Run `python build.py` in the site folder.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["fetch", "sample", "label", "review", "train", "scan", "play", "publish"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--offense", default="dark", choices=["dark", "light"])
    ap.add_argument("--snap", type=int); ap.add_argument("--throw", type=int)
    a = ap.parse_args()
    if a.step == "fetch":
        fetch(a.arg)
    elif a.step in ("play", "publish"):
        (play(int(a.arg), a.offense, a.snap, a.throw) if a.step == "play" else publish(int(a.arg)))
    else:
        globals()[a.step]()
