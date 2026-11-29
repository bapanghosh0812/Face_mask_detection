"""MaskGuard command line.

    python -m maskguard serve                 # web app + API  (recommended)
    python -m maskguard webcam                # desktop window, live camera
    python -m maskguard image photo.jpg dir/  # annotate photos
    python -m maskguard video in.mp4          # annotate a video + report
    python -m maskguard info                  # system / model info
    python -m maskguard benchmark             # speed test
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _settings(a):
    from .engine import Settings

    return Settings(device=a.device, face_confidence=a.face_confidence, mask_threshold=a.mask_threshold,
                    detector_max_side=a.detector_size)


def _beep():
    def run():
        try:
            import winsound

            winsound.Beep(1100, 140)
            winsound.Beep(800, 200)
        except Exception:
            sys.stdout.write("\a")
            sys.stdout.flush()

    threading.Thread(target=run, daemon=True).start()


# ---------------------------------------------------------------- commands
def cmd_serve(a):
    import uvicorn

    url = f"http://{'localhost' if a.host in ('0.0.0.0', '127.0.0.1') else a.host}:{a.port}"
    print(f"\n  MaskGuard is starting...\n  Open  {url}   (API docs: {url}/docs)\n  Press Ctrl+C to stop.\n")
    if not a.no_browser:
        import webbrowser

        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run("maskguard.server:app", host=a.host, port=a.port, log_level="warning")


def cmd_webcam(a):
    import cv2

    from .engine import MaskGuard
    from .render import COLORS, banner, draw

    mg = MaskGuard(_settings(a))
    source = int(a.camera) if str(a.camera).isdigit() else a.camera  # webcam index or IP-camera URL
    if isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    else:
        cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {a.camera}. Try --camera 1, check the stream URL, "
                 "or close other apps that are using the camera.")
    writer = None
    privacy_modes = ["off", "unmasked", "all"]
    privacy = a.privacy
    paused, last_alert, fps, frame = False, 0.0, 0.0, None
    out_dir = Path(a.snapshots)
    print("Keys:  Q quit | S snapshot | P privacy blur | L landmarks | SPACE pause | R reset stats")
    landmarks = False
    win = "MaskGuard"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            if a.mirror and isinstance(source, int):
                frame = cv2.flip(frame, 1)
            t = time.perf_counter()
            res = mg.process(frame)
            fps = 0.9 * fps + 0.1 * (1 / max(time.perf_counter() - t, 1e-3))
            s = mg.session.summary()
            hud = {"FPS": f"{fps:.0f}", "Faces": len(res.detections),
                   "People": s["unique_people"],
                   "Compliance": f"{s['compliance']:.0f}%" if s["compliance"] is not None else "-",
                   "Privacy": privacy}
            view = draw(frame.copy(), res, privacy=privacy, show_landmarks=landmarks, hud=hud)
            unmasked = [d for d in res.detections if d.label == "no_mask"]
            if unmasked:
                banner(view, "Please wear a mask", COLORS["no_mask"])
                if a.alert and time.time() - last_alert > a.alert_cooldown:
                    last_alert = time.time()
                    _beep()
            elif res.detections and all(d.label == "mask" for d in res.detections):
                banner(view, "Thank you for wearing a mask", COLORS["mask"])
            if a.record:
                if writer is None:
                    h, w = view.shape[:2]
                    writer = cv2.VideoWriter(a.record, cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
                writer.write(view)
            cv2.imshow(win, view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("s") and frame is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            p = out_dir / f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(str(p), view)
            print("saved", p)
        elif key == ord("p"):
            privacy = privacy_modes[(privacy_modes.index(privacy) + 1) % 3]
        elif key == ord("l"):
            landmarks = not landmarks
        elif key == ord(" "):
            paused = not paused
        elif key == ord("r"):
            mg.reset()
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(json.dumps(mg.session.summary(), indent=2))
    if a.report:
        Path(a.report).write_text(mg.session.to_json(), encoding="utf-8")
        print("report saved to", a.report)


def _collect(paths):
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(f for f in p.rglob("*") if f.suffix.lower() in IMAGE_EXT)
        elif p.suffix.lower() in IMAGE_EXT and p.exists():
            yield p
        else:
            print(f"skip: {p}")


def cmd_image(a):
    import cv2

    from .engine import MaskGuard
    from .render import draw

    mg = MaskGuard(_settings(a))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for p in _collect(a.paths):
        img = cv2.imdecode(__import__("numpy").fromfile(str(p), dtype="uint8"), cv2.IMREAD_COLOR)
        if img is None:
            print(f"cannot read {p}")
            continue
        r = mg.process(img, track=False)
        c = r.counts
        print(f"{p.name:40s} faces={len(r.detections):2d}  mask={c['mask']}  no_mask={c['no_mask']}  "
              f"uncertain={c['uncertain']}  ({r.timings_ms['total']:.0f} ms)")
        cv2.imwrite(str(out / f"{p.stem}_maskguard.jpg"), draw(img, r, privacy=a.privacy))
        results.append({"file": str(p), **r.to_dict()})
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nAnnotated images + results.json saved in {out.resolve()}")


def cmd_video(a):
    import cv2

    from .engine import MaskGuard
    from .render import draw

    mg = MaskGuard(_settings(a))
    cap = cv2.VideoCapture(a.input)
    if not cap.isOpened():
        sys.exit(f"Cannot open video {a.input}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    out_path = a.out or str(Path(a.input).with_name(Path(a.input).stem + "_maskguard.mp4"))
    writer, i, t0 = None, 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = mg.process(frame, now=t0 + i / fps)
        view = draw(frame, r, privacy=a.privacy)
        if writer is None:
            h, w = view.shape[:2]
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(view)
        i += 1
        if i % 15 == 0 or i == total:
            pct = f"{i / total * 100:5.1f}%" if total else f"{i} frames"
            print(f"\r  processing {pct}  ({i / max(time.time() - t0, 1e-3):.1f} fps)", end="", flush=True)
    cap.release()
    if writer:
        writer.release()
    report = Path(out_path).with_suffix(".report.json")
    report.write_text(mg.session.to_json(), encoding="utf-8")
    print(f"\n\nSaved video:  {out_path}\nSaved report: {report}")
    print(json.dumps(mg.session.summary(), indent=2))


def cmd_info(a):
    import onnxruntime as ort

    from . import __version__, ai
    from .engine import MaskGuard

    mg = MaskGuard(_settings(a))
    print(f"MaskGuard {__version__}")
    print(f"ONNX Runtime {ort.__version__}  providers in use: {mg.providers}")
    print(f"Classifier labels: {mg.classifier.labels}  input {mg.classifier.size}")
    print(f"Written AI reports: {'enabled' if ai.enabled() else 'disabled (no ANTHROPIC_API_KEY)'}")


def cmd_benchmark(a):
    import numpy as np

    from .engine import MaskGuard

    mg = MaskGuard(_settings(a))
    try:
        from skimage import data

        import cv2

        img = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
        img = cv2.resize(img, (1280, 720))
    except Exception:
        img = (np.random.rand(720, 1280, 3) * 255).astype(np.uint8)
    for _ in range(3):
        mg.process(img, track=False)
    n, t = 30, time.perf_counter()
    for _ in range(n):
        r = mg.process(img, track=False)
    dt = (time.perf_counter() - t) / n * 1000
    print(f"{n} frames 1280x720: {dt:.1f} ms/frame  ->  {1000 / dt:.0f} FPS  "
          f"(detect {r.timings_ms['detect']} ms, classify {r.timings_ms['classify']} ms, "
          f"{len(r.detections)} faces)  providers={mg.providers}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="maskguard", description="MaskGuard — face-mask detection")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
    common.add_argument("--face-confidence", type=float, default=0.6)
    common.add_argument("--mask-threshold", type=float, default=0.5)
    common.add_argument("--detector-size", type=int, default=640, help="max side for face detection")
    common.add_argument("--privacy", choices=["off", "unmasked", "all"], default="off")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("serve", help="start web app + REST API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true")
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("webcam", parents=[common], help="live camera window")
    p.add_argument("--camera", default="0", help="webcam index (0, 1, ...) or an IP camera URL (rtsp://..., http://...)")
    p.add_argument("--no-mirror", dest="mirror", action="store_false")
    p.add_argument("--no-alert", dest="alert", action="store_false")
    p.add_argument("--alert-cooldown", type=float, default=4.0)
    p.add_argument("--record", help="save annotated video to this .mp4 file")
    p.add_argument("--report", help="save session report JSON on exit")
    p.add_argument("--snapshots", default="snapshots")
    p.set_defaults(fn=cmd_webcam)

    p = sub.add_parser("image", parents=[common], help="annotate images or folders")
    p.add_argument("paths", nargs="+")
    p.add_argument("--out", default="output")
    p.set_defaults(fn=cmd_image)

    p = sub.add_parser("video", parents=[common], help="annotate a video file")
    p.add_argument("input")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_video)

    p = sub.add_parser("info", parents=[common], help="show system info")
    p.set_defaults(fn=cmd_info)
    p = sub.add_parser("benchmark", parents=[common], help="measure speed")
    p.set_defaults(fn=cmd_benchmark)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
