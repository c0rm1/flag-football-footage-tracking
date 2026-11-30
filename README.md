# Flag football: from footage to tracking data

**Advent 2026 · Day 1 · American flag football · Computer vision**

One broadcast camera in, NFL Big Data Bowl-style tracking data out: every player's position in yards, 10 times a second, plus speed, separation and route shapes. The pilot footage is the 2026 Claddagh League playoff finals, streamed by UCD American Football.

## What a club would do with this

Flag football makes its Olympic debut at LA28, but almost no team below the NFL has tracking data. National and club programmes film every game, and this turns that film into the numbers the NFL gets from chips in shoulder pads: how much separation a receiver creates, how fast a rusher closes on the quarterback, which routes a defence gives up. No sensors and no extra staff are needed, just the stream you already have.

## How it works

```
video ─▶ detect players (YOLO) ─▶ foot point of each box
      ─▶ camera-motion chain (ORB + RANSAC homography, players masked out)
      ─▶ pixel → yard homography, calibrated once from painted lines
      ─▶ track in yards (constant velocity + Hungarian assignment, occlusion guard)
      ─▶ team from jersey colour (k-means on torso Lab colour, from scratch)
      ─▶ clean: 10 Hz resample · gap interpolation · 1.5×IQR + physical speed cap · Savitzky-Golay
      ─▶ tracking.csv (BDB columns: x, y, s, a, dis, dir, club)
      ─▶ metrics: top speed, distance, separation at the throw, k-means route clusters
```

Three design choices matter:

1. **Track in yards, not pixels.** A 1 yd step is 10 px on a wide shot and 60 px zoomed in. Associating in field coordinates makes the tracker indifferent to pans and zooms.
2. **Chain the calibration.** You click the painted lines once. After that, each frame's homography is the previous one times the frame-to-frame camera motion, estimated from the crowd, boards and lines with the players masked out.
3. **Distrust merged boxes.** When two players overlap on screen their boxes fuse, and the "foot point" lands between them. The tracker skips those boxes and coasts on its prediction. On the test play this cut the 95th-percentile error from 3.4 yd to 0.34 yd.

## Validation on a synthetic play with known truth

`make_synthetic.py` renders a 6-second 5v5 play from a panning sideline camera, with painted lines, grass texture, a crowd band, occlusions and ±1.5 px clicking error. Because every player's true position is known, every stage can be checked:

| Check | Result |
| --- | --- |
| Calibration reprojection error | 0.09 yd |
| Camera-chain drift over a 12 yd pan | ≤ 0.37 yd |
| Position error, median / 95th pct | 0.10 yd / 0.34 yd |
| Positions within 1 yd of truth | 96% |
| Team assignment | 10/10 players |
| Separation at the throw vs truth | within 0.07 yd for all 5 receivers |
| Top speed (true 7.5 yd/s) | 7.53 yd/s |

`pytest` re-checks all of these (8 tests).

## Run it

**Synthetic demo (any machine, CPU):**
```
pip install uv
uv venv .venv --python 3.11 && .venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate
uv pip install -r requirements.txt
python run.py --synthetic --out outputs/synthetic
python -m pytest -q
```

**Real footage (GPU PC):**
```
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
uv pip install -r requirements.txt
python calibrate.py --video data/raw/claddagh_final.mp4 --frame 5400 --out config/play1.json
python calibrate.py --check config/play1.json --video data/raw/claddagh_final.mp4   # eyeball the yellow lines
python run.py --video data/raw/claddagh_final.mp4 --calib config/play1.json \
              --end 5700 --snap 5430 --throw 5480 --offense light --weights yolo11s.pt
```
On a CPU-only machine, add `--stride 2` and keep `yolo11n.pt`. If referees are on the field, use `--teams 3`.

**Docker (CPU):** `docker build -t flagtrack . && docker run --rm -v %cd%/outputs:/app/outputs flagtrack`

## Outputs

`tracking.csv` (BDB format) · `raw_detections.csv` · `player_summary.csv` · `separation.csv` · `report.json` · `side_by_side.mp4` (broadcast with IDs above, live top-down minimap below) · `separation.png` · `routes.png`

## Limitations

- **Planar assumption.** Positions come from where the feet touch the field. A diving or jumping player is off the plane for a few frames.
- **ID switches in crowds.** The tracker re-identifies by position only. Long occlusions can split one player into two IDs (11 tracks for 10 players on the test play). Appearance re-ID or tracklet stitching is the next step.
- **Camera cuts.** Replays and cutaways break the camera chain. Calibrate once per play, from a wide shot.
- **Synthetic ≠ real.** The test proves the geometry and the logic. Real accuracy also depends on the detector, motion blur and stream compression, so check it with the `--check` overlay and by spot-checking known distances (e.g. a 5 yd line-to-line run).

## Course link

COMP40370 Data Mining: spatiotemporal data (Ch 9), missing values and noise (Ch 2–3), the 1.5×IQR rule (Practical 1B), k-means (Ch 8). COMP47490 Machine Learning: k-means with k-means++ written from scratch. COMP30520 Cloud Computing: Dockerfile and build/tag/run (Practicals 1–2).

## Data attribution

Footage: 2026 Claddagh League playoff finals, streamed by UCD American Football. It's used here for non-commercial analysis; ask the club before republishing clips. Detector: Ultralytics YOLO11, pretrained on COCO.
