"""Mask / no-mask classifier (MobileNetV2, ONNX, preprocessing baked into the graph)."""

from __future__ import annotations

import json

import numpy as np

from .detector import Face
from .runtime import create_session


class MaskClassifier:
    def __init__(self, model_path: str, providers: list[str] | None = None):
        self.session = create_session(model_path, providers)
        meta = self.session.get_modelmeta().custom_metadata_map
        self.labels: list[str] = json.loads(meta.get("labels", '["mask", "no_mask"]'))
        self.size = tuple(json.loads(meta.get("input_size", "[224, 224]")))
        self.default_margin = float(meta.get("crop_margin", 0.3))
        self.mask_index = self.labels.index("mask")
        self.input_name = self.session.get_inputs()[0].name

    def crop(self, bgr: np.ndarray, face: Face, margin: float | None = None) -> np.ndarray:
        """Square crop around the face (with context margin), resized, returned as RGB uint8."""
        import cv2

        margin = self.default_margin if margin is None else margin
        cx, cy = face.center
        side = max(face.w, face.h) * (1 + margin)
        h, w = self.size
        s = w / max(side, 1.0)
        m = np.array([[s, 0, w / 2 - cx * s], [0, s, h / 2 - cy * s]], np.float32)
        crop = cv2.warpAffine(bgr, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    def predict(self, rgb_crops: np.ndarray) -> np.ndarray:
        """Returns P(mask) for each crop (N,)."""
        if len(rgb_crops) == 0:
            return np.zeros((0,), np.float32)
        probs = self.session.run(None, {self.input_name: rgb_crops.astype(np.float32)})[0]
        return probs[:, self.mask_index]
