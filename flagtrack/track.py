"""Multi-object tracking in field coordinates (yards), not pixels.

Tracking on the field plane makes association independent of camera pans and
zoom: a player 10 px away on a wide shot and 60 px away on a tight shot is the
same 1 yd. Constant-velocity prediction + Hungarian assignment (SORT-style).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class Track:
    tid: int
    pos: np.ndarray            # yards (2,)
    vel: np.ndarray            # yards per frame (2,)
    last_frame: int
    hits: int = 1
    history: list = field(default_factory=list)   # (frame, x, y, box, colour)


class FieldTracker:
    def __init__(self, gate_yd: float = 2.5, max_age: int = 15, min_hits: int = 5,
                 vel_alpha: float = 0.5):
        self.gate, self.max_age, self.min_hits, self.alpha = gate_yd, max_age, min_hits, vel_alpha
        self.active: list[Track] = []
        self.finished: list[Track] = []
        self._next = 1

    def update(self, frame_idx: int, field_xy: np.ndarray, boxes, colours) -> None:
        preds = np.array([t.pos + t.vel * (frame_idx - t.last_frame) for t in self.active]).reshape(-1, 2)
        dets = np.asarray(field_xy, float).reshape(-1, 2)
        matched_t, matched_d = set(), set()
        if len(preds) and len(dets):
            cost = np.linalg.norm(preds[:, None] - dets[None], axis=2)
            # allow a larger gate for tracks that have been missing for a while
            gaps = np.array([frame_idx - t.last_frame for t in self.active])[:, None]
            gate = self.gate * (1 + 0.15 * (gaps - 1))
            cost = np.where(cost <= gate, cost, 1e6)
            r, c = linear_sum_assignment(cost)
            for i, j in zip(r, c):
                if cost[i, j] < 1e6:
                    t = self.active[i]
                    dt = frame_idx - t.last_frame
                    v_new = (dets[j] - t.pos) / max(dt, 1)
                    t.vel = self.alpha * v_new + (1 - self.alpha) * t.vel
                    t.pos = dets[j].copy()
                    t.last_frame = frame_idx
                    t.hits += 1
                    t.history.append((frame_idx, *dets[j], boxes[j], colours[j]))
                    matched_t.add(i)
                    matched_d.add(j)
        for j in range(len(dets)):
            if j not in matched_d:
                t = Track(self._next, dets[j].copy(), np.zeros(2), frame_idx)
                t.history.append((frame_idx, *dets[j], boxes[j], colours[j]))
                self.active.append(t)
                self._next += 1
        keep = []
        for t in self.active:
            (keep if frame_idx - t.last_frame <= self.max_age else self.finished).append(t)
        self.active = keep

    def tracks(self) -> list[Track]:
        """All confirmed tracks (enough detections to be a real player)."""
        return [t for t in self.finished + self.active if t.hits >= self.min_hits]
