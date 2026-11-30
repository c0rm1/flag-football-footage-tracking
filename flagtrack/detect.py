"""Player detectors.

YoloDetector is the real one: COCO 'person' boxes from an Ultralytics YOLO
model (CPU friendly with yolo11n). ColourBlobDetector exists only to run the
synthetic end-to-end test without torch installed.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Detection:
    box: tuple[float, float, float, float]   # x1, y1, x2, y2 in pixels
    score: float

    @property
    def foot(self) -> tuple[float, float]:
        """Bottom-centre of the box: where the player touches the field plane."""
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2.0, y2)


class YoloDetector:
    def __init__(self, weights: str = "yolo11n.pt", conf: float = 0.3,
                 imgsz: int = 960, min_h: int = 12):
        from ultralytics import YOLO  # imported lazily: optional dependency
        try:
            import torch
            self.device = 0 if torch.cuda.is_available() else "cpu"
        except ImportError:
            self.device = "cpu"
        self.model = YOLO(weights)
        self.conf, self.imgsz, self.min_h = conf, imgsz, min_h

    def __call__(self, frame: np.ndarray, field_mask: np.ndarray | None = None) -> list[Detection]:
        res = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, device=self.device,
                                 classes=[0], verbose=False)[0]
        out = []
        for (x1, y1, x2, y2), s in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            if y2 - y1 < self.min_h:
                continue
            d = Detection((float(x1), float(y1), float(x2), float(y2)), float(s))
            if field_mask is not None:
                fx, fy = map(int, d.foot)
                h, w = field_mask.shape
                if not (0 <= fy < h and 0 <= fx < w) or field_mask[fy, fx] == 0:
                    continue   # spectators, coaches, bench: feet not on the field
            out.append(d)
        return out


class ColourBlobDetector:
    """Saturated-colour blobs (the synthetic players). Test use only."""
    def __init__(self, min_area: int = 60):
        self.min_area = min_area

    def __call__(self, frame: np.ndarray, field_mask: np.ndarray | None = None) -> list[Detection]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # players are saturated red/blue; grass is green, lines are white
        hue = hsv[..., 0]
        mask = ((hsv[..., 1] > 120) & (hsv[..., 2] > 60) &
                ((hue < 12) | (hue > 165) | ((hue > 100) & (hue < 130)))).astype(np.uint8) * 255
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        out = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area >= self.min_area:
                out.append(Detection((float(x), float(y), float(x + w), float(y + h)), 1.0))
        return out
