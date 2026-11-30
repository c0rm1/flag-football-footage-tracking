"""Camera-motion compensation for panning broadcast footage.

A broadcast camera pans and zooms from a fixed position. Pure rotation and zoom
about the optical centre make consecutive frames related by a homography M
(frame t pixels -> frame t-1 pixels), so the field calibration can be chained:

    H_img2field(t) = H_img2field(t-1) @ M_t

Players move, so their boxes are masked out before matching features.
"""
from __future__ import annotations

import cv2
import numpy as np


class CameraTracker:
    def __init__(self, n_features: int = 3000, min_matches: int = 40,
                 ransac_px: float = 2.0):
        self.orb = cv2.ORB_create(nfeatures=n_features, fastThreshold=7)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.min_matches = min_matches
        self.ransac_px = ransac_px
        self.prev_kp = None
        self.prev_des = None
        self.fail_count = 0

    @staticmethod
    def _mask(shape, boxes, pad: int = 6) -> np.ndarray:
        mask = np.full(shape[:2], 255, np.uint8)
        h, w = shape[:2]
        for x1, y1, x2, y2 in boxes:
            mask[max(0, int(y1) - pad):min(h, int(y2) + pad),
                 max(0, int(x1) - pad):min(w, int(x2) + pad)] = 0
        return mask

    def step(self, frame: np.ndarray, boxes=()) -> np.ndarray:
        """Return M mapping this frame's pixels to the previous frame's pixels.
        The first call (or a failed match) returns the identity."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        kp, des = self.orb.detectAndCompute(gray, self._mask(gray.shape, boxes))
        M = np.eye(3)
        if self.prev_des is not None and des is not None and len(kp) >= self.min_matches:
            matches = self.matcher.match(des, self.prev_des)
            if len(matches) >= self.min_matches:
                src = np.float32([kp[m.queryIdx].pt for m in matches])
                dst = np.float32([self.prev_kp[m.trainIdx].pt for m in matches])
                H, inl = cv2.findHomography(src, dst, cv2.RANSAC, self.ransac_px)
                if H is not None and inl is not None and inl.sum() >= self.min_matches:
                    M = H
                else:
                    self.fail_count += 1
            else:
                self.fail_count += 1
        self.prev_kp, self.prev_des = kp, des
        return M
