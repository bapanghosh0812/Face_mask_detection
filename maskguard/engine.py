"""MaskGuard engine: detect faces -> classify mask -> track -> analytics."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .analytics import Session
from .classifier import MaskClassifier
from .detector import Face, FaceDetector
from .runtime import pick_providers
from .tracker import Tracker, classify

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"


@dataclass
class Settings:
    detector_model: str = str(MODELS / "face_detector.onnx")
    classifier_model: str = str(MODELS / "mask_classifier.onnx")
    device: str = "auto"              # auto | cpu | gpu
    face_confidence: float = 0.6      # min face detection score
    mask_threshold: float = 0.5       # P(mask) decision point
    uncertain_band: float = 0.15      # +- band shown as "uncertain"
    detector_max_side: int = 640      # lower = faster, higher = finds smaller faces
    min_face_size: int = 24           # ignore tiny faces (px)
    crop_margin: float = 0.3
    smoothing: float = 0.35           # EMA weight of the newest frame
    track: bool = True


@dataclass
class Detection:
    box: list[float]
    face_score: float
    p_mask: float
    label: str
    track_id: int | None = None
    landmarks: list[list[float]] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["p_mask"] = round(float(self.p_mask), 4)
        d["face_score"] = round(float(self.face_score), 4)
        return d


@dataclass
class FrameResult:
    detections: list[Detection]
    width: int
    height: int
    timings_ms: dict

    @property
    def counts(self) -> dict:
        c = {"mask": 0, "no_mask": 0, "uncertain": 0}
        for d in self.detections:
            c[d.label] += 1
        return c

    def to_dict(self) -> dict:
        return {"width": self.width, "height": self.height, "counts": self.counts,
                "timings_ms": self.timings_ms, "faces": [d.to_dict() for d in self.detections]}


class MaskGuard:
    def __init__(self, settings: Settings | None = None):
        self.settings = s = settings or Settings()
        providers = pick_providers(s.device)
        self.providers = providers
        self.detector = FaceDetector(s.detector_model, s.face_confidence, max_side=s.detector_max_side,
                                     providers=providers)
        self.classifier = MaskClassifier(s.classifier_model, providers)
        self.tracker = Tracker(smoothing=s.smoothing, threshold=s.mask_threshold, band=s.uncertain_band)
        self.session = Session()

    def reset(self):
        self.tracker.reset()
        self.session = Session()

    def process(self, bgr: np.ndarray, now: float | None = None, track: bool | None = None) -> FrameResult:
        s = self.settings
        track = s.track if track is None else track
        now = time.time() if now is None else now
        t0 = time.perf_counter()
        faces: list[Face] = [f for f in self.detector.detect(bgr)
                             if min(f.w, f.h) >= s.min_face_size]
        t1 = time.perf_counter()
        crops = np.stack([self.classifier.crop(bgr, f, s.crop_margin) for f in faces]) if faces else []
        p_mask = self.classifier.predict(np.asarray(crops)) if faces else np.zeros(0)
        t2 = time.perf_counter()

        dets: list[Detection] = []
        if track:
            for t in self.tracker.update(faces, p_mask, now):
                dets.append(Detection([round(v, 1) for v in t.box], t.face_score, t.p_mask, t.label, t.id,
                                      np.round(t.landmarks.astype(float), 1).tolist() if t.landmarks is not None else []))
            self.session.observe(now, self.tracker, dets, bgr)
        else:
            for f, p in zip(faces, p_mask):
                dets.append(Detection(f.as_list(), f.score, float(p),
                                      classify(float(p), s.mask_threshold, s.uncertain_band), None,
                                      np.round(f.landmarks.astype(float), 1).tolist()))
        timings = {"detect": round((t1 - t0) * 1000, 1), "classify": round((t2 - t1) * 1000, 1),
                   "total": round((time.perf_counter() - t0) * 1000, 1)}
        return FrameResult(dets, bgr.shape[1], bgr.shape[0], timings)
