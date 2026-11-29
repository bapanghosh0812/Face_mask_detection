"""Lightweight multi-face tracker with temporal smoothing and hysteresis.

Why: per-frame predictions flicker. Tracking each face across frames lets us
* smooth the mask probability (EMA) so labels stay stable,
* count *unique people* instead of frames,
* raise one alert per person instead of one per frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .detector import Face

MASK, NO_MASK, UNCERTAIN = "mask", "no_mask", "uncertain"


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def classify(p_mask: float, threshold: float, band: float) -> str:
    if p_mask >= threshold + band:
        return MASK
    if p_mask <= threshold - band:
        return NO_MASK
    return UNCERTAIN


@dataclass
class Track:
    id: int
    box: list[float]
    p_mask: float
    first_seen: float
    last_seen: float
    face_score: float = 0.0
    landmarks: np.ndarray | None = None
    hits: int = 1
    misses: int = 0
    label: str = UNCERTAIN
    raw_p: float = 0.0
    votes: dict = field(default_factory=lambda: {MASK: 0, NO_MASK: 0, UNCERTAIN: 0})
    alerted: bool = False

    @property
    def confirmed(self) -> bool:
        return self.hits >= 3

    @property
    def dominant(self) -> str:
        return max(self.votes, key=self.votes.get)


class Tracker:
    def __init__(self, max_misses: int = 12, smoothing: float = 0.35,
                 threshold: float = 0.5, band: float = 0.15):
        self.max_misses = max_misses
        self.alpha = smoothing
        self.threshold = threshold
        self.band = band
        self.tracks: list[Track] = []
        self.next_id = 1
        self.finished: list[Track] = []

    def reset(self):
        self.tracks.clear()
        self.finished.clear()
        self.next_id = 1

    def _match_cost(self, t: Track, f: Face) -> float:
        box = [f.x1, f.y1, f.x2, f.y2]
        o = iou(t.box, box)
        if o > 0:
            return o
        # fall back to centre distance for fast motion
        tcx, tcy = (t.box[0] + t.box[2]) / 2, (t.box[1] + t.box[3]) / 2
        fcx, fcy = f.center
        size = max(t.box[2] - t.box[0], f.w, 1)
        d = ((tcx - fcx) ** 2 + (tcy - fcy) ** 2) ** 0.5 / size
        return max(0.0, 0.2 - d * 0.2) if d < 0.8 else 0.0

    def update(self, faces: list[Face], p_mask: np.ndarray, now: float) -> list[Track]:
        pairs = []
        for ti, t in enumerate(self.tracks):
            for fi, f in enumerate(faces):
                c = self._match_cost(t, f)
                if c > 0:
                    pairs.append((c, ti, fi))
        pairs.sort(reverse=True)
        used_t, used_f, active = set(), set(), []
        for c, ti, fi in pairs:
            if ti in used_t or fi in used_f or c < 0.03:
                continue
            used_t.add(ti)
            used_f.add(fi)
            t, f = self.tracks[ti], faces[fi]
            t.box = [f.x1, f.y1, f.x2, f.y2]
            t.raw_p = float(p_mask[fi])
            t.p_mask = (1 - self.alpha) * t.p_mask + self.alpha * t.raw_p
            t.face_score, t.landmarks = f.score, f.landmarks
            t.hits += 1
            t.misses = 0
            t.last_seen = now
            active.append(t)
        for fi, f in enumerate(faces):
            if fi in used_f:
                continue
            t = Track(self.next_id, [f.x1, f.y1, f.x2, f.y2], float(p_mask[fi]), now, now,
                      f.score, f.landmarks, raw_p=float(p_mask[fi]))
            self.next_id += 1
            self.tracks.append(t)
            active.append(t)
        for t in self.tracks:
            if t not in active:
                t.misses += 1
        for t in active:
            t.label = classify(t.p_mask, self.threshold, self.band)
            t.votes[t.label] += 1
        alive = []
        for t in self.tracks:
            if t.misses > self.max_misses:
                if t.confirmed:
                    self.finished.append(t)
            else:
                alive.append(t)
        self.tracks = alive
        return active
