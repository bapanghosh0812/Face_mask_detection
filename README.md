<div align="center">

<img src="web/public/favicon.svg" width="76" alt="MaskGuard logo">

# MaskGuard

**Real-time face mask detection that runs entirely on your device.**<br>
Point a webcam at a doorway, play CCTV footage or drop in a group photo. MaskGuard finds every face,<br>checks for a mask, counts unique people and gives a polite reminder when someone isn't wearing one.

<br>

<a href="https://face-mask-detection-by-bapanghosh.netlify.app">
  <img src="https://img.shields.io/badge/Open%20the%20live%20app-12A29B?style=for-the-badge&logo=googlechrome&logoColor=white" height="46" alt="Open the live app">
</a>

<br><br>

<a href="https://face-mask-detection-by-bapanghosh.netlify.app"><b>face-mask-detection-by-bapanghosh.netlify.app</b></a>
&nbsp;&nbsp;|&nbsp;&nbsp;No install, no sign-up. Works on laptops and phones.

<br><br>

![License: MIT](https://img.shields.io/badge/license-MIT-1c1f23?style=flat-square)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-1c1f23?style=flat-square&logo=python&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-Preact-1c1f23?style=flat-square&logo=typescript&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-WebAssembly-1c1f23?style=flat-square&logo=onnx&logoColor=white)
![Tests](https://img.shields.io/badge/tests-9%20passing-12A29B?style=flat-square)
![Deployed on Netlify](https://img.shields.io/badge/deployed%20on-Netlify-1c1f23?style=flat-square&logo=netlify&logoColor=white)

<br>

<img src="docs/screenshots/demo.gif" width="900" alt="A person without a mask triggers a red alert, then puts a mask on and the status turns green">

<sub>Live monitor: person #1 has no mask (red), the AI hesitates while the mask goes on (amber), then everyone is masked (teal).</sub>

</div>

---

## Contents

- [Try it in 30 seconds](#try-it-in-30-seconds)
- [Features](#features)
- [Screenshots](#screenshots)
- [How it works](#how-it-works)
- [Architecture](#architecture)
- [Engineering decisions](#engineering-decisions)
- [Challenges and how I solved them](#challenges-and-how-i-solved-them)
- [Performance](#performance)
- [Version 1 vs version 2](#version-1-vs-version-2)
- [Run it on your computer](#run-it-on-your-computer)
- [Command line and REST API](#command-line-and-rest-api)
- [Train your own model](#train-your-own-model)
- [Testing](#testing)
- [Deployment](#deployment)
- [Privacy and security](#privacy-and-security)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Project structure](#project-structure)
- [Tech stack](#tech-stack)
- [Credits](#credits)
- [Author](#author)

---

## Try it in 30 seconds

1. Open **[the live app](https://face-mask-detection-by-bapanghosh.netlify.app)**.
2. Go to **Photos** and press **Try sample photos**. Three test photos are checked right away.
3. Go to **Live**, press **Start camera** and allow camera access. Try it with and without a mask.
4. Press **Entrance mode** to see the full-screen sign meant for a shop door.

The first visit downloads about 8 MB (the AI models). After that the app opens instantly and keeps working offline.

---

## Features

**Detection**
- Finds many faces at once, including faces that are already covered by a mask.
- Three clear states: **Mask** (teal), **No mask** (red) and **Check mask** (amber) when the AI isn't sure, for example when the mask is below the nose.
- Every person gets a stable ID, so the app counts *people*, not video frames.

**Ways to use it**
- **Live monitor**: webcam, a video file, or a shared screen (a CCTV app or a video call).
- **Entrance mode**: a full-screen sign for a door or reception desk. It turns green with *"Thank you for wearing a mask"* or red with *"Please wear your mask"*, in English, Hindi or both.
- **Photo check**: drag in, browse or paste (Ctrl+V) many photos and get annotated results with face crops.
- **Desktop tool**: a Python window for webcams and IP/RTSP cameras, plus batch processing of images and videos.
- **REST API**: send an image, get JSON back. Useful for connecting other systems.

**Alerts and reports**
- Voice reminder, chime, screen flash and desktop notification. One alert per person, with a cool-down.
- Insights page: compliance %, unique people, a timeline of faces in view, alert snapshots, and how many people put a mask on *after* being reminded.
- Export alerts as CSV, the whole session as JSON, or print a report to PDF.
- **AI analyst**: plain-language findings generated on the device. With an optional API key (Python server), it writes a full compliance report and answers questions like *"when were most violations?"*

**Comfort**
- Privacy blur for everyone or only people without a mask, applied to the screen, snapshots and recordings.
- Snapshot and video recording of the annotated view.
- Day, Night and Device themes. Works on phones. Installable as an app (PWA). Keyboard shortcuts.
- Three speed presets so it runs smoothly on older laptops too.

---

## Screenshots

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/live-monitor.jpg" alt="Live monitor with two people, one without a mask"><br><sub><b>Live monitor.</b> Each face has an ID, a label, a confidence score and a mask-probability bar.</sub></td>
    <td width="50%"><img src="docs/screenshots/insights.jpg" alt="Insights dashboard"><br><sub><b>Insights.</b> Compliance, unique people, timeline, alert snapshots and the AI analyst.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/screenshots/entrance-mask.jpg" alt="Entrance mode, everyone masked"><br><sub><b>Entrance mode</b> when everyone is masked.</sub></td>
    <td><img src="docs/screenshots/entrance-no-mask.jpg" alt="Entrance mode, someone without a mask"><br><sub><b>Entrance mode</b> when someone isn't.</sub></td>
  </tr>
  <tr>
    <td><img src="docs/screenshots/photo-check.jpg" alt="Photo check with a group photo"><br><sub><b>Photo check.</b> A group photo with three faces, sorted left to right.</sub></td>
    <td><img src="docs/screenshots/live-night.jpg" alt="Night theme with an uncertain face"><br><sub><b>Night theme.</b> The amber "Check mask" state while a mask is being put on.</sub></td>
  </tr>
</table>

<p align="center">
  <img src="docs/screenshots/phone-live.jpg" width="260" alt="Live monitor on a phone">
  &nbsp;&nbsp;
  <img src="docs/screenshots/phone-entrance.jpg" width="260" alt="Entrance mode on a phone">
  &nbsp;&nbsp;
  <img src="docs/screenshots/settings-night.jpg" width="430" alt="Settings page in the night theme">
</p>

---

## How it works

Every frame goes through three steps:

1. **Find faces.** [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), a 230 KB face detector, returns a box and five landmarks (eyes, nose, mouth corners) for each face. Unlike the classic Haar cascade, it still finds a face when the nose and mouth are covered.
2. **Check for a mask.** Each face is cropped as a square with 30 % extra context, resized to 224×224 and passed to a MobileNetV2 classifier, which returns the probability that the person is wearing a mask. All faces in a frame go through the model in one batch.
3. **Track and decide.** A tracker matches faces across frames, smooths each person's probability and applies a decision band:

| Smoothed P(mask) | Shown as | Why |
|---|---|---|
| ≥ 0.65 | **Mask** | confident |
| ≤ 0.35 | **No mask** | confident |
| between | **Check mask** | borderline: mask below the nose, poor light, turned head |

A person is confirmed after three matched frames. Only then do they count towards the statistics and, if unmasked, trigger a single alert.

---

## Architecture

### In the browser

```mermaid
flowchart LR
    subgraph Sources
        CAM[Webcam]
        VID[Video file]
        SCR[Shared screen]
        IMG[Photos]
    end

    subgraph Main["Main thread (UI)"]
        GRAB["Grab frame as ImageBitmap"]
        TRK["Tracker: IDs, smoothing, decision band"]
        SES["Session analytics"]
        UI["Canvas overlay, Insights, Entrance mode"]
        ALR["Alerts: voice, chime, flash, notification"]
    end

    subgraph Worker["Web Worker (ONNX Runtime, WebAssembly, multi-threaded)"]
        DET["YuNet face detector"]
        CROP["Square crops, 224x224"]
        CLS["MobileNetV2 mask classifier"]
    end

    CAM --> GRAB
    VID --> GRAB
    SCR --> GRAB
    IMG --> GRAB
    GRAB -- "zero-copy transfer" --> DET --> CROP --> CLS
    CLS -- "boxes, landmarks, P(mask)" --> TRK --> SES --> UI
    SES --> ALR
```

### The whole project

```mermaid
flowchart TB
    subgraph Training["Training (Google Colab, GPU)"]
        DS["Face mask dataset"] --> TR["Keras 3: MobileNetV2, 2-phase fine-tuning"]
        TR --> H5["mask_classifier.h5"]
    end

    H5 --> CONV["tools/keras_to_onnx.py<br/>no TensorFlow needed"]
    CONV --> ONNX["models/*.onnx<br/>classifier 4.8 MB + detector 230 KB"]

    ONNX --> WEB["Web app (Preact + TypeScript)<br/>runs fully in the browser"]
    ONNX --> PY["Python package (ONNX Runtime)"]

    WEB --> NET["Netlify: static hosting, HTTPS, headers"]
    PY --> CLI["Desktop tool: webcam, IP camera, images, videos"]
    PY --> API["FastAPI server: REST API, serves the web app, optional AI reports"]
```

### One frame, step by step

```mermaid
sequenceDiagram
    participant V as Video element
    participant M as Main thread
    participant W as Worker (ONNX Runtime)
    loop every animation frame
        M->>M: draw video + last results on canvas
        alt worker idle and frame budget reached
            M->>W: ImageBitmap (transferred, not copied)
            W->>W: detect faces, crop, classify in one batch
            W-->>M: boxes, landmarks, P(mask), timings
            M->>M: tracker, session stats, alerts
        end
    end
```

The main thread never waits for the model. If the worker is still busy, the next frame is simply skipped. This keeps the video smooth on slow machines and stops a queue of stale frames from building up.

---

## Engineering decisions

Each choice below came with alternatives and a trade-off.

**ONNX Runtime instead of TensorFlow or TensorFlow.js.**
One model format runs both in the browser (WebAssembly) and in Python. ONNX Runtime is a single ~50 MB package, signed by Microsoft, and has wheels for the newest Python versions, while TensorFlow is a much heavier install that often lags behind new Python releases. TensorFlow.js was the other option, but it would have meant a second model format and a second preprocessing path to keep in sync.

**YuNet instead of the Haar cascade or MediaPipe.**
Haar cascades rely on the nose and mouth, which is exactly what a mask hides. MediaPipe is accurate but adds its own ~10 MB WebAssembly runtime. YuNet is 230 KB, MIT-licensed, finds masked faces and runs on the same ONNX Runtime that the classifier already uses.

**My own Keras-to-ONNX converter.**
The standard tools (`tf2onnx`, the TensorFlow.js converter) need TensorFlow installed, and TensorFlow can't run on my development laptop (see challenges). `tools/keras_to_onnx.py` reads the `.h5` file with h5py and builds the ONNX graph directly. While converting it:
- folds all 52 BatchNorm layers into the convolutions before them,
- folds ZeroPadding layers into convolution padding,
- builds the MobileNetV2 preprocessing (`x / 127.5 - 1`) and the layout change into the graph, so apps pass raw RGB pixels,
- stores weights as float16, so the download is half the size, and casts them back to float32 at load time, so inference runs in full precision,
- writes the class labels into the model's metadata so no app can read them the wrong way round again.

**Inference in a Web Worker, frames as transferable ImageBitmaps.**
Running two neural networks takes 40 to 60 ms per frame, which would block clicks, scrolling and the video on the main thread. In the worker, the UI stays smooth no matter how slow the model is. Transferring an `ImageBitmap` hands the frame over without copying pixels.

**Multi-threaded WebAssembly through cross-origin isolation.**
ONNX Runtime can use several CPU cores only when the page is cross-origin isolated (`SharedArrayBuffer`). The Python server and Netlify send the `Cross-Origin-Opener-Policy` and `Cross-Origin-Embedder-Policy` headers. For hosts that can't set headers, the service worker adds them itself.

**Tracking with smoothing and an "uncertain" band.**
Per-frame predictions flicker, and one frame-level mistake would raise a false alarm. An exponential moving average per person, plus a ±0.15 band around the threshold, makes labels stable. It also gives a useful answer for borderline cases instead of switching between "Mask" and "No mask".

**Preact, hand-written CSS and SVG charts.**
The whole UI, charts included, is about 38 KB gzipped (JavaScript and CSS). React plus a charting library would have been several times that, and on a phone over mobile data every kilobyte delays the moment the camera starts.

**Hash routing and a static build.**
The web app needs no server at all. Hash-based routes work on any static host without rewrite rules, and the Python server serves the very same build.

**Accessibility as a requirement.**
The typeface is Atkinson Hyperlegible Next, designed for low-vision readers, because Entrance mode has to be readable from a few metres away. The three status colours were checked with a colour-vision-deficiency validator, and every status also has an icon and text, so colour is never the only signal. Focus is visible, motion respects *reduced motion*, and live status changes are announced to screen readers.

---

## Challenges and how I solved them

**1. The original project reported masks the wrong way round.**
*Symptom:* people without a mask were labelled "Mask".
*Cause:* Keras sorts class folders alphabetically (`with_mask` = 0, `without_mask` = 1), so the sigmoid output is P(no mask). The 2023 script treated it as P(mask) with `if prob >= 0.5: "Mask"`.
*Fix:* I tested the model on the same face with and without a mask (99.9 % vs. 1–5 % "no mask") to confirm the real meaning. The converter now stores the labels inside the model file, and every app reads them from there.

**2. TensorFlow was blocked on my laptop.**
*Symptom:* `DLL load failed: An Application Control policy has blocked this file`.
*Cause:* Windows Smart App Control refuses TensorFlow's native libraries.
*Fix:* I made the runtime TensorFlow-free (ONNX Runtime, signed by Microsoft) and moved training to Google Colab. This is also why I wrote the converter.

**3. Proving the converter was correct without TensorFlow.**
I couldn't compare against Keras directly, so I wrote a second, independent forward pass in plain NumPy that follows Keras semantics (TF-style "same" padding, depthwise convolutions, ReLU6). The ONNX output matches it to within **0.000002** in float32 and within **0.01** with float16 weights. This comparison runs in the test suite.

**4. Masked faces disappeared.**
The old Haar cascade looks for nose and mouth patterns, so it often misses a face once a mask covers them. Switching to YuNet fixed it. YuNet's ONNX file had a fixed 640×640 input, so I made the input shape dynamic (any size that is a multiple of 32) and wrote its anchor-free decoding and non-maximum suppression in both Python and TypeScript.

**5. Flickering labels and alert spam.**
Frame-by-frame results jumped between states, and a person standing in view raised an alert every frame. The tracker, the smoothing, the uncertain band and the "confirmed after three frames, alert once" rule fixed both problems. The same idea made a new metric possible: people who put a mask on *after* the reminder.

**6. A 34 MB build.**
Vite bundled a second copy of ONNX Runtime's 15 MB WebAssembly file next to the one I serve myself. Switching to the package's external-WASM build removed the duplicate (34 MB → 20 MB, of which the user downloads about 8 MB compressed, once).

**7. Background tabs stopped monitoring.**
Browsers pause `requestAnimationFrame` in hidden tabs, which would silently stop monitoring as soon as someone switched tabs. The loop falls back to a timer while the tab is hidden, so alerts and desktop notifications keep working.

**8. Same results in Python and in the browser.**
Detection decoding, cropping, tracking and the analytics are implemented twice. I kept them structurally identical and use the same thresholds, so a session analysed in the desktop tool and in the browser gives the same numbers.

---

## Performance

Measured on my laptop: Intel Core i7-13620H, CPU only (no GPU acceleration), Windows 11, Microsoft Edge.

| | |
|---|---|
| Python, 1280×720 frame, 1 face | **26 ms** per frame (about 38 fps) |
| Browser, 960×540 webcam, 2 faces, 4 threads | **43–57 ms** per frame |
| Browser, group photo with 3 faces | **50–63 ms** |
| Face detector model | 230 KB |
| Mask classifier model | 4.8 MB (float16 weights) |
| App code (JS + CSS, gzipped) | about 38 KB |
| First visit download, all included | about 8 MB, then cached for offline use |

The live view is capped at 8, 15 or 30 checks per second depending on the speed preset. The video itself always plays at full frame rate.

---

## Version 1 vs version 2

| | 2023 version | MaskGuard (2026) |
|---|---|---|
| Result correctness | labels inverted | fixed, labels stored in the model |
| Face detector | Haar cascade (misses masked faces) | YuNet |
| Runtime dependency | TensorFlow (heavy, blocked by Windows Smart App Control here) | ONNX Runtime (~50 MB, signed) |
| Model files | 2 × 11.5 MB `.h5` | 4.8 MB + 230 KB `.onnx` |
| Interface | one OpenCV window | web app, entrance mode, desktop tool, REST API |
| Counting | none | unique people, compliance, timeline |
| Alerts | none | voice (EN/HI), sound, flash, notification |
| Privacy | none | on-device only, face blur |
| Tests | none | 9 automated tests |
| Availability | run a script locally | live link, works on phones |

The original scripts and models are kept in [`legacy/`](legacy).

---

## Run it on your computer

### Windows (two double-clicks)

1. Install [Python 3.10 or newer](https://www.python.org/downloads/) and tick **Add python.exe to PATH**.
2. Double-click **`setup.bat`**. It creates a private `.venv` folder and installs everything (one time, 1 to 3 minutes).
3. Double-click **`start.bat`**. The app opens at <http://localhost:8000>.

`webcam.bat` opens the desktop camera window instead.

### macOS / Linux

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m maskguard serve
```

### Working on the web app

```bash
cd web
npm install
npm run dev        # http://localhost:5173, API calls go to the Python server on :8000
npm run build      # writes web/dist
```

---

## Command line and REST API

```bash
python -m maskguard serve                       # web app + REST API on http://localhost:8000
python -m maskguard webcam                      # desktop window
python -m maskguard webcam --camera rtsp://user:pass@192.168.1.20/stream   # IP camera
python -m maskguard image photos/ --out output  # annotate a folder of images (+ results.json)
python -m maskguard video entrance.mp4          # annotated video + JSON report
python -m maskguard benchmark                   # speed test
python -m maskguard info                        # versions and hardware acceleration
```

Useful options: `--face-confidence 0.6`, `--mask-threshold 0.5`, `--privacy unmasked`, `--device gpu`.

Desktop window keys: `Q` quit, `S` snapshot, `P` privacy blur, `L` landmarks, `Space` pause, `R` reset counts.

### REST API

While the server runs, interactive docs are at <http://localhost:8000/docs>.

```bash
curl -F "image=@group.jpg" "http://localhost:8000/api/detect?annotate=true"
```

```json
{
  "width": 1080,
  "height": 420,
  "counts": { "mask": 2, "no_mask": 1, "uncertain": 0 },
  "compliance": 66.7,
  "faces": [
    { "box": [479.0, 63.6, 569.9, 172.4], "face_score": 0.933, "p_mask": 0.0031, "label": "no_mask" }
  ],
  "annotated": "data:image/jpeg;base64,..."
}
```

| Endpoint | What it does |
|---|---|
| `POST /api/detect` | Detects faces and classifies each one. Options: `annotate`, `privacy`, `face_confidence`, `mask_threshold`. |
| `POST /api/ai/report` | Writes a report or answers a question about a session export. Uses on-device findings when no API key is set. |
| `GET /api/health` | Status, version and hardware providers. |
| `GET /api/config` | Tells the web app which server features are available. |

### Written AI reports (optional)

Copy `.env.example` to `.env`, add an Anthropic API key (`ANTHROPIC_API_KEY`) and restart the server. The Insights page then shows **Write report** and a question box. The prompt contains only numbers (counts, timeline, event times); images and faces are never sent.

---

## Train your own model

Open [`training/MaskGuard_Training.ipynb`](training/MaskGuard_Training.ipynb) in Google Colab, select a T4 GPU and run all cells. It:

1. downloads the public Face Mask Dataset (about 7,500 photos),
2. trains MobileNetV2 in two phases: first the new head, then the top 40 backbone layers with BatchNorm kept frozen,
3. uses data augmentation (flip, rotation, zoom, shift, contrast, brightness) and class weights,
4. prints a classification report and confusion matrix and saves a training plot,
5. exports `mask_classifier.onnx` with the converter.

Put the new file in `models/` and restart. With TensorFlow installed locally: `python training/train.py --data dataset --epochs 12`.

---

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest
```

| Test | Checks |
|---|---|
| Converter accuracy (float32 and float16) | ONNX output equals an independent NumPy implementation of the Keras model |
| Face without a mask | 1 face found, labelled `no_mask` |
| Face with a mask | 1 face found, labelled `mask` |
| Group photo | exactly 2 masked and 1 unmasked |
| Empty frame | no false faces |
| Tracking | 10 frames of one person give 1 person and exactly 1 alert |
| Correction | a person who puts a mask on is counted as corrected and compliant |
| REST API | detection, annotated image, invalid uploads rejected, report endpoint |

---

## Deployment

The live app is hosted on **Netlify**. [`netlify.toml`](netlify.toml) builds the web app (`npm run build` in `web/`), and [`web/public/_headers`](web/public/_headers) sets the security headers, the cross-origin isolation headers and long-term caching for the hashed assets. Every push to `main` redeploys automatically.

Because everything runs in the browser, any static host works (GitHub Pages, Vercel, Cloudflare Pages), and the service worker supplies the isolation headers where the host can't.

---

## Privacy and security

- **Video never leaves the device.** Detection runs in the browser or on the local machine. No frames, faces or photos are uploaded, and the hosted site has no backend.
- **Face blur** for everyone or only unmasked people, applied to the display, snapshots and recordings. While blur is on, alert thumbnails are not stored.
- **Security headers:** `X-Content-Type-Options`, `Referrer-Policy: no-referrer`, a `Permissions-Policy` that allows only the camera, and cross-origin isolation.
- **API hardening:** a 15 MB upload limit, image decoding checks (bad files get a clear 415 error) and generic error messages.
- **Secrets** stay in `.env`, which is git-ignored. AI output is rendered through an escaping Markdown renderer, never as raw HTML.

---

## Limitations

I want to be clear about what this does and doesn't do:

- The classifier works best on front-facing faces in reasonable light. Strong side profiles, very dark scenes and very small faces (under about 20 px) are less reliable.
- It answers "mask or no mask". It doesn't tell mask types apart (N95, surgical, cloth). The "Check mask" state catches many cases of a mask below the nose, but there is no dedicated "worn incorrectly" class yet.
- The included model was trained in 2023 (MobileNetV2, 5 epochs). It has been checked on test images, but it hasn't been benchmarked on a large independent test set yet. The Colab notebook trains a stronger version.
- Safari doesn't support the `credentialless` isolation mode, so it runs single-threaded (slower, still usable).
- It is a reminder and analytics tool, not a certified safety or medical system.

---

## Roadmap

- [ ] "Mask worn incorrectly" as its own class, trained on a dedicated dataset
- [ ] WebGPU acceleration as an optional speed boost
- [ ] Benchmark on a public held-out test set and publish precision and recall
- [ ] Multi-camera dashboard for larger buildings
- [ ] int8 quantisation for an even smaller model
- [ ] Docker image for the API server

---

## Project structure

```
maskguard/            Python package
  detector.py           YuNet face detector (decoding + NMS)
  classifier.py         MobileNetV2 mask classifier
  tracker.py            multi-face tracking, smoothing, decision band
  analytics.py          session statistics, alerts, on-device insights
  engine.py             the full pipeline
  render.py             OpenCV overlays for the desktop tool and API
  server.py             FastAPI server: REST API + web app
  ai.py                 optional written reports
  cli.py                command line (serve, webcam, image, video, info, benchmark)
web/                  Web app (Preact + TypeScript + Vite)
  src/engine/           worker, inference client, tracker, session, live pipeline
  src/views/            Live, Entrance mode, Photos, Insights, Settings
  src/components/       UI controls and SVG charts
  public/               icons, sample photos, service worker, Netlify headers
  dist/                 production build (served by the Python server)
models/               face_detector.onnx, mask_classifier.onnx, manifest.json
tools/keras_to_onnx.py  Keras .h5 to ONNX converter (no TensorFlow)
training/             train.py and the Colab notebook
tests/                pytest suite and the NumPy reference model
legacy/               the original 2023 scripts and Keras models
docs/screenshots/     images used in this README
```

---

## Tech stack

| Area | Tools |
|---|---|
| Machine learning | MobileNetV2 (transfer learning), YuNet, Keras 3, ONNX, ONNX Runtime (WebAssembly + native) |
| Web app | Preact, Preact Signals, TypeScript, Vite, Web Workers, Canvas 2D, MediaRecorder, Web Speech API, Service Worker (PWA) |
| Python | NumPy, OpenCV, FastAPI, Uvicorn, pytest |
| Design | hand-written CSS with design tokens, Atkinson Hyperlegible Next, Lucide icons, SVG charts |
| Hosting | Netlify |

---

## Credits

- **YuNet** face detector from the [OpenCV Zoo](https://github.com/opencv/opencv_zoo) (MIT License).
- **ONNX Runtime** by Microsoft (MIT License).
- **Preact** (MIT) and **Lucide** icons (ISC).
- **Atkinson Hyperlegible Next** by the Braille Institute and **Noto Sans Devanagari** by Google (SIL Open Font License).
- Sample photo: NASA portrait of astronaut Eileen Collins (public domain). The masks in the samples are drawn on for testing.
- Training data for the notebook: *Face Mask Dataset* by Omkar Gurav on Kaggle.

---

## Author

**Bapan Ghosh**
GitHub: [@bapanghosh0812](https://github.com/bapanghosh0812)

If this project helped you, a star on the repository is appreciated.

## License

[MIT](LICENSE) © 2026 Bapan Ghosh
