"""Clean, modern overlays for OpenCV frames (desktop app, video export, API previews)."""

from __future__ import annotations

import cv2
import numpy as np

# BGR colours
COLORS = {"mask": (94, 197, 34), "no_mask": (68, 68, 239), "uncertain": (11, 158, 245)}
TEXT = {"mask": "Mask", "no_mask": "No mask", "uncertain": "Check mask"}
FONT = cv2.FONT_HERSHEY_DUPLEX


def _corners(img, x1, y1, x2, y2, color, t=3):
    L = int(max(10, min(x2 - x1, y2 - y1) * 0.22))
    for (px, py, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(img, (px, py), (px + dx * L, py), color, t, cv2.LINE_AA)
        cv2.line(img, (px, py), (px, py + dy * L), color, t, cv2.LINE_AA)


def _pill(img, x, y, text, color, scale=0.55):
    (tw, th), base = cv2.getTextSize(text, FONT, scale, 1)
    pad = 6
    x2, y2 = x + tw + pad * 2, y + th + pad * 2
    if y < 0:
        y, y2 = 0, th + pad * 2
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x2, y2), color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)
    cv2.putText(img, text, (x + pad, y2 - pad - 1), FONT, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return y2


def blur_region(img, box, strength=25):
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    roi = img[y1:y2, x1:x2]
    if roi.size:
        small = cv2.resize(roi, (max(1, roi.shape[1] // strength), max(1, roi.shape[0] // strength)),
                           interpolation=cv2.INTER_LINEAR)
        img[y1:y2, x1:x2] = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)


def draw(frame: np.ndarray, result, privacy: str = "off", show_landmarks: bool = False,
         hud: dict | None = None) -> np.ndarray:
    """privacy: off | all | unmasked — pixelates faces before drawing."""
    img = frame
    for d in result.detections:
        if privacy == "all" or (privacy == "unmasked" and d.label == "no_mask"):
            blur_region(img, d.box)
    for d in result.detections:
        x1, y1, x2, y2 = [int(v) for v in d.box]
        c = COLORS[d.label]
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 1, cv2.LINE_AA)
        _corners(img, x1, y1, x2, y2, c)
        conf = d.p_mask if d.label == "mask" else 1 - d.p_mask
        tag = f"{TEXT[d.label]} {conf * 100:.0f}%"
        if d.track_id is not None:
            tag = f"#{d.track_id}  " + tag
        _pill(img, x1, y1 - 30, tag, c)
        bar_w = x2 - x1
        cv2.rectangle(img, (x1, y2 + 4), (x2, y2 + 8), (60, 60, 60), -1)
        cv2.rectangle(img, (x1, y2 + 4), (x1 + int(bar_w * d.p_mask), y2 + 8), COLORS["mask"], -1)
        if show_landmarks:
            for (lx, ly) in d.landmarks:
                cv2.circle(img, (int(lx), int(ly)), 2, (255, 255, 255), -1, cv2.LINE_AA)
    if hud:
        _hud(img, hud)
    return img


def _hud(img, hud: dict):
    lines = [f"{k}: {v}" for k, v in hud.items()]
    scale = 0.5
    h = 22 * len(lines) + 14
    w = max(cv2.getTextSize(l, FONT, scale, 1)[0][0] for l in lines) + 24
    overlay = img.copy()
    cv2.rectangle(overlay, (10, 10), (10 + w, 10 + h), (20, 20, 24), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
    for i, l in enumerate(lines):
        cv2.putText(img, l, (22, 34 + i * 22), FONT, scale, (235, 235, 235), 1, cv2.LINE_AA)


def banner(img, text: str, color):
    h, w = img.shape[:2]
    overlay = img.copy()
    cv2.rectangle(overlay, (0, h - 54), (w, h), color, -1)
    cv2.addWeighted(overlay, 0.8, img, 0.2, 0, img)
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.8, 2)
    cv2.putText(img, text, ((w - tw) // 2, h - 18), FONT, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
