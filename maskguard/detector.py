"""YuNet face detector running on ONNX Runtime (no OpenCV DNN / TensorFlow needed)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .runtime import create_session

STRIDES = (8, 16, 32)


@dataclass
class Face:
    """A detected face in original-image pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    # 5 landmarks: right eye, left eye, nose tip, right mouth corner, left mouth corner
    landmarks: np.ndarray = field(default_factory=lambda: np.zeros((5, 2), np.float32))

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2

    def as_list(self) -> list[float]:
        return [round(float(v), 1) for v in (self.x1, self.y1, self.x2, self.y2)]


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    order = scores.argsort()[::-1]
    keep: list[int] = []
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


class FaceDetector:
    """Detects faces (also masked ones) with the lightweight YuNet model (~230 KB)."""

    def __init__(self, model_path: str, score_threshold: float = 0.6, nms_threshold: float = 0.3,
                 max_side: int = 640, providers: list[str] | None = None):
        self.session = create_session(model_path, providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.max_side = max_side

    def _prepare(self, bgr: np.ndarray):
        import cv2

        h, w = bgr.shape[:2]
        scale = min(1.0, self.max_side / max(h, w))
        nh, nw = max(32, round(h * scale)), max(32, round(w * scale))
        img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA) if scale < 1 else bgr
        ph, pw = -(-nh // 32) * 32, -(-nw // 32) * 32
        canvas = np.zeros((ph, pw, 3), np.float32)
        canvas[:nh, :nw] = img
        blob = canvas.transpose(2, 0, 1)[None]
        return np.ascontiguousarray(blob), scale, ph, pw

    def detect(self, bgr: np.ndarray) -> list[Face]:
        blob, scale, ph, pw = self._prepare(bgr)
        outs = dict(zip(self.output_names, self.session.run(None, {self.input_name: blob})))
        all_boxes, all_scores, all_kps = [], [], []
        for s in STRIDES:
            cols, rows = pw // s, ph // s
            cls = np.clip(outs[f"cls_{s}"][0, :, 0], 0, 1)
            obj = np.clip(outs[f"obj_{s}"][0, :, 0], 0, 1)
            score = np.sqrt(cls * obj)
            idx = np.where(score >= self.score_threshold)[0]
            if idx.size == 0:
                continue
            r, c = idx // cols, idx % cols
            bb = outs[f"bbox_{s}"][0, idx]
            cx, cy = (c + bb[:, 0]) * s, (r + bb[:, 1]) * s
            bw, bh = np.exp(bb[:, 2]) * s, np.exp(bb[:, 3]) * s
            all_boxes.append(np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1))
            all_scores.append(score[idx])
            kp = outs[f"kps_{s}"][0, idx].reshape(-1, 5, 2)
            kp[..., 0] = (kp[..., 0] + c[:, None]) * s
            kp[..., 1] = (kp[..., 1] + r[:, None]) * s
            all_kps.append(kp)
        if not all_boxes:
            return []
        boxes = np.concatenate(all_boxes) / scale
        scores = np.concatenate(all_scores)
        kps = np.concatenate(all_kps) / scale
        H, W = bgr.shape[:2]
        faces = []
        for i in nms(boxes, scores, self.nms_threshold):
            x1, y1, x2, y2 = boxes[i]
            faces.append(Face(max(0.0, x1), max(0.0, y1), min(W - 1.0, x2), min(H - 1.0, y2),
                              float(scores[i]), kps[i].astype(np.float32)))
        return faces
