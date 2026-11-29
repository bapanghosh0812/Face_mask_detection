# MaskGuard

Real-time face mask detection that runs on your own device. Point a webcam at a doorway, play CCTV footage or drop in a group photo: MaskGuard finds every face, checks whether it is wearing a mask, counts unique people and raises a polite reminder when someone isn't.

Built by **Bapan Ghosh**.

![Live monitor](docs/screenshots/live-monitor.jpg)

## What it does

| | |
|---|---|
| **Live monitor** | Webcam, video file or a shared screen (a CCTV app or a video call). Multiple faces at once, each with a stable ID and a confidence meter. |
| **Entrance mode** | Full-screen sign for a shop door or reception: turns green with "Thank you for wearing a mask", red with "Please wear your mask". English, Hindi or both. |
| **Smart alerts** | Voice reminder, chime, screen flash and desktop notification. One alert per person, not one per frame. |
| **Photo check** | Drag and drop or paste many photos. Annotated results, face crops and a JSON export. |
| **Insights** | Unique people, compliance %, a timeline of faces in view, alert snapshots, CSV/JSON export and a printable report. |
| **AI analyst** | Plain-language findings generated on the device. With an API key, it writes a full compliance report and answers questions about the session. |
| **Privacy first** | Video never leaves the device. Optional face pixelation for everyone or only people without a mask. Works offline after the first visit. |
| **Desktop and API** | A Python command-line tool (webcam, IP camera, images, videos) and a REST API for other apps. |

![Photo check](docs/screenshots/photo-check.jpg)

## Quick start (Windows)

1. Install [Python 3.10 or newer](https://www.python.org/downloads/) and tick **Add python.exe to PATH**.
2. Double-click **`setup.bat`** (one time, installs everything into a local `.venv` folder).
3. Double-click **`start.bat`**. The app opens at <http://localhost:8000>.

### macOS / Linux

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m maskguard serve
```

## How it works

```
 camera / video / screen / photo
        │
        ▼
 ┌──────────────────────┐   ┌───────────────────────────┐   ┌──────────────────────┐
 │ Face detector        │──▶│ Mask classifier           │──▶│ Tracker + analytics  │
 │ YuNet, 230 KB        │   │ MobileNetV2, 4.8 MB       │   │ stable IDs, smoothing│
 │ finds masked faces   │   │ P(mask) for each face     │   │ unique people, alerts│
 └──────────────────────┘   └───────────────────────────┘   └──────────────────────┘
```

* Both models run on **ONNX Runtime**: WebAssembly in the browser (multi-threaded, in a Web Worker so the UI stays smooth) and native code in Python. TensorFlow is only needed for training.
* The classifier was trained with Keras and converted by [`tools/keras_to_onnx.py`](tools/keras_to_onnx.py), a small converter that needs no TensorFlow. It folds BatchNorm into convolutions, bakes the image preprocessing into the graph and stores weights as float16, so the model downloads at half the size with the same predictions (verified by tests).
* Each face is tracked across frames. Its mask probability is smoothed, and scores close to the threshold show as **Check mask** (often a mask below the nose) instead of flickering between answers.

Performance on a laptop CPU (720p, one face): about 26 ms per frame in Python, about 60 ms in the browser.

## Command line

```bash
python -m maskguard serve                     # web app + REST API on http://localhost:8000
python -m maskguard webcam                    # desktop window (Q quit, S snapshot, P blur, Space pause)
python -m maskguard webcam --camera rtsp://user:pass@192.168.1.20/stream   # IP camera
python -m maskguard image photos/ --out output    # annotate a folder of images
python -m maskguard video entrance.mp4        # annotated video + JSON report
python -m maskguard benchmark                 # speed test
python -m maskguard info                      # versions, hardware acceleration
```

Common options: `--face-confidence 0.6`, `--mask-threshold 0.5`, `--privacy unmasked`, `--device gpu`.

## REST API

Interactive docs are at <http://localhost:8000/docs> while the server runs.

```bash
curl -F "image=@group.jpg" "http://localhost:8000/api/detect?annotate=true"
```

```json
{
  "width": 1080, "height": 420,
  "counts": { "mask": 2, "no_mask": 1, "uncertain": 0 },
  "compliance": 66.7,
  "faces": [ { "box": [479, 64, 570, 172], "p_mask": 0.003, "label": "no_mask", "face_score": 0.93 } ],
  "annotated": "data:image/jpeg;base64,..."
}
```

| Endpoint | Purpose |
|---|---|
| `POST /api/detect` | Detect and classify faces in an image |
| `POST /api/ai/report` | Written report or answer about a session export |
| `GET /api/health` | Status, version, hardware providers |

## Written AI reports (optional)

Copy `.env.example` to `.env` and add an Anthropic API key (`ANTHROPIC_API_KEY`). The Insights page then shows **Write report** and a question box. Without a key, everything else works and the findings are generated on the device.

## Train your own model

Open [`training/MaskGuard_Training.ipynb`](training/MaskGuard_Training.ipynb) in Google Colab, choose a T4 GPU and run all cells. It downloads a public dataset of about 7,500 photos, fine-tunes MobileNetV2 in two phases, prints a classification report and gives you `mask_classifier.onnx`. Put that file in `models/` and restart.

Locally (with TensorFlow installed): `python training/train.py --data dataset --epochs 12`.

## Deploy the web app (Netlify)

The web app is a static site: every model runs in the visitor's browser, so no server is needed.

[![Deploy to Netlify](https://www.netlify.com/img/deploy/button.svg)](https://app.netlify.com/start/deploy?repository=https://github.com/bapanghosh0812/Face_mask_detection)

`netlify.toml` already holds the settings (base `web`, build `npm run build`, publish `dist`), and `web/public/_headers` sets the security, caching and cross-origin isolation headers. Every push to `main` redeploys the site.

No account linking? Drag the `web/dist` folder onto <https://app.netlify.com/drop>.

To rebuild locally after changing the code: `cd web && npm install && npm run build`. Written AI reports need the Python server; on a static host the Insights page uses the on-device findings.

## Project structure

```
maskguard/        Python package: detector, classifier, tracker, analytics, CLI, server
web/              Web app (Preact + TypeScript + Vite); web/dist is the built site
models/           face_detector.onnx, mask_classifier.onnx, manifest.json
tools/            keras_to_onnx.py converter
training/         train.py and the Colab notebook
tests/            pytest suite (converter accuracy, detection, tracking, API)
legacy/           the original 2023 scripts and Keras models
```

Run the tests with `pip install -r requirements-dev.txt` and then `python -m pytest`.

## Credits

* Face detector: YuNet from the OpenCV Zoo (MIT License).
* Inference: ONNX Runtime (MIT License).
* Sample photo: NASA portrait of astronaut Eileen Collins (public domain); masks are drawn on for testing.
* Typeface: Atkinson Hyperlegible Next by the Braille Institute (SIL Open Font License).

## License

MIT © 2026 Bapan Ghosh
