"""Core tests: model conversion, detection, classification, tracking, analytics and the REST API.

Run:  python -m pytest -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
SAMPLES = ROOT / "web" / "public" / "samples"

cv2 = pytest.importorskip("cv2")


@pytest.fixture(scope="module")
def engine():
    from maskguard.engine import MaskGuard, Settings

    return MaskGuard(Settings(device="cpu"))


def read(name):
    img = cv2.imread(str(SAMPLES / name))
    assert img is not None, f"missing sample {name}"
    return img


# --------------------------------------------------------------- converter
@pytest.mark.parametrize("fp16,tol", [(False, 1e-4), (True, 2e-2)])
def test_converter_matches_keras_reference(tmp_path, fp16, tol):
    pytest.importorskip("h5py")
    pytest.importorskip("onnx")
    import onnxruntime as ort
    from keras_reference import forward

    sys.path.insert(0, str(ROOT / "tools"))
    from keras_to_onnx import Converter
    import onnx

    h5 = ROOT / "legacy" / "mask_detector_best.h5"
    if not h5.exists():
        pytest.skip("legacy Keras model not present")
    model = Converter(str(h5), fp16=fp16).convert(["mask", "no_mask"], {})
    out = tmp_path / "m.onnx"
    onnx.save(model, out)
    rng = np.random.default_rng(1)
    x = rng.integers(0, 256, (2, 224, 224, 3)).astype(np.float32)
    ref = forward(str(h5), x / 127.5 - 1)[:, 0]
    got = ort.InferenceSession(str(out)).run(None, {"pixels": x})[0][:, 1]
    assert np.abs(got - ref).max() < tol


# ------------------------------------------------------- detection + masks
def test_detects_face_without_mask(engine):
    r = engine.process(read("no-mask.jpg"), track=False)
    assert len(r.detections) == 1
    assert r.detections[0].label == "no_mask"
    assert r.detections[0].p_mask < 0.2


def test_detects_face_with_mask(engine):
    r = engine.process(read("mask.jpg"), track=False)
    assert len(r.detections) == 1
    assert r.detections[0].label == "mask"
    assert r.detections[0].p_mask > 0.8


def test_group_photo(engine):
    r = engine.process(read("group.jpg"), track=False)
    assert r.counts == {"mask": 2, "no_mask": 1, "uncertain": 0}


def test_empty_frame_has_no_faces(engine):
    r = engine.process(np.full((480, 640, 3), 200, np.uint8), track=False)
    assert r.detections == []


# --------------------------------------------------- tracking + analytics
def test_tracker_counts_unique_people_and_alerts_once(engine):
    engine.reset()
    img = read("no-mask.jpg")
    for i in range(10):
        engine.process(img, now=1000 + i * 0.2)
    s = engine.session.summary()
    assert s["unique_people"] == 1
    assert s["unmasked"] == 1
    assert s["violations"] == 1  # one alert per person, not per frame
    report = json.loads(engine.session.to_json())
    assert report["insights"]


def test_person_who_puts_mask_on_is_counted_as_corrected(engine):
    engine.reset()
    a, b = read("no-mask.jpg"), read("mask.jpg")
    for i in range(30):
        engine.process(a if i < 8 else b, now=2000 + i * 0.2)
    s = engine.session.summary()
    assert s["violations"] == 1
    assert s["corrected"] == 1
    assert s["compliance"] == 100.0


# -------------------------------------------------------------------- API
def test_api_detect_and_report():
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from maskguard.server import app

    c = TestClient(app)
    assert c.get("/api/health").json()["status"] == "ok"
    with open(SAMPLES / "group.jpg", "rb") as f:
        r = c.post("/api/detect?annotate=true", files={"image": ("group.jpg", f, "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["counts"]["mask"] == 2 and body["counts"]["no_mask"] == 1
    assert body["annotated"].startswith("data:image/jpeg;base64,")
    bad = c.post("/api/detect", files={"image": ("x.jpg", b"not an image", "image/jpeg")})
    assert bad.status_code == 415
    rep = c.post("/api/ai/report", json={"stats": {"summary": {"unique_people": 2, "masked": 1, "unmasked": 1,
                                                               "compliance": 50, "violations": 1}, "timeline": []}})
    assert rep.status_code in (200, 502)
