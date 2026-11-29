"""MaskGuard web server: serves the web app + a REST API for integrations.

    python -m maskguard serve          ->  http://localhost:8000
    API docs (Swagger UI)              ->  http://localhost:8000/docs
"""

from __future__ import annotations

import base64
import threading
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__, ai
from .analytics import insights
from .engine import MaskGuard, Settings
from .render import draw

ROOT = Path(__file__).resolve().parent.parent
WEB_DIST = ROOT / "web" / "dist"
MAX_UPLOAD = 15 * 1024 * 1024

app = FastAPI(
    title="MaskGuard",
    version=__version__,
    description="On-device face-mask detection. All inference runs locally with ONNX Runtime.",
)

app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=5)

_engine: MaskGuard | None = None
_engine_lock = threading.Lock()


def engine() -> MaskGuard:
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = MaskGuard(Settings(track=False))
        return _engine


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    # Cross-origin isolation lets the browser use multi-threaded WebAssembly (faster inference).
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Cross-Origin-Embedder-Policy"] = "credentialless"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "camera=(self), microphone=()"
    return response


# ----------------------------------------------------------------------- API
@app.get("/api/health", tags=["system"])
def health():
    e = engine()
    return {"status": "ok", "version": __version__, "providers": e.providers,
            "labels": e.classifier.labels}


@app.get("/api/config", tags=["system"])
def config():
    return {"version": __version__, "ai_enabled": ai.enabled(), "ai_model": ai.MODEL if ai.enabled() else None,
            "server": True}


@app.post("/api/detect", tags=["detection"])
async def detect(
    image: UploadFile = File(..., description="JPEG/PNG/WebP image"),
    annotate: bool = Query(False, description="Also return an annotated JPEG (base64)"),
    privacy: Literal["off", "all", "unmasked"] = Query("off", description="Blur faces in the annotated image"),
    face_confidence: float = Query(0.6, ge=0.1, le=0.99),
    mask_threshold: float = Query(0.5, ge=0.05, le=0.95),
):
    """Detect faces in an image and classify each as mask / no_mask / uncertain."""
    data = await image.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Image too large (max 15 MB)")
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(415, "Could not decode image. Use JPEG, PNG or WebP.")
    e = engine()
    e.detector.score_threshold = face_confidence
    e.settings.mask_threshold = mask_threshold
    result = e.process(bgr, track=False)
    out = result.to_dict()
    c = out["counts"]
    decided = c["mask"] + c["no_mask"]
    out["compliance"] = round(c["mask"] / decided * 100, 1) if decided else None
    if annotate:
        ok, buf = cv2.imencode(".jpg", draw(bgr.copy(), result, privacy=privacy), [cv2.IMWRITE_JPEG_QUALITY, 88])
        out["annotated"] = "data:image/jpeg;base64," + base64.b64encode(buf).decode() if ok else None
    return out


class AIRequest(BaseModel):
    stats: dict = Field(..., description="Session export from the web app (summary, timeline, events)")
    question: str | None = Field(None, max_length=500)


@app.post("/api/ai/report", tags=["ai"])
def ai_report(req: AIRequest):
    """Write a compliance report (or answer a question). Falls back to on-device insights."""
    if not ai.enabled():
        return {"source": "on-device", "text": "\n".join(
            f"- {s}" for s in insights(req.stats.get("summary", {}), req.stats.get("timeline", [])))}
    try:
        return {"source": "api", "text": ai.ask(req.stats, req.question)}
    except ai.AIError as err:
        raise HTTPException(502, str(err)) from err


# -------------------------------------------------------------------- web app
if WEB_DIST.exists():
    app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        f = (WEB_DIST / path).resolve()
        if path and f.is_file() and WEB_DIST.resolve() in f.parents:
            return FileResponse(f)
        return FileResponse(WEB_DIST / "index.html")
else:
    @app.get("/", include_in_schema=False)
    def no_ui():
        return HTMLResponse("<h2>MaskGuard API is running.</h2><p>The web UI is not built yet — "
                            "run <code>npm run build</code> inside the <code>web</code> folder. "
                            "API docs: <a href='/docs'>/docs</a></p>")


@app.exception_handler(Exception)
async def unhandled(_: Request, exc: Exception):
    return JSONResponse({"detail": f"Internal error: {type(exc).__name__}"}, status_code=500)
