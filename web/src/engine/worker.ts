/// <reference lib="webworker" />
// Inference worker: face detection (YuNet) + mask classification (MobileNetV2),
// both running on ONNX Runtime WebAssembly. Runs off the main thread so the UI stays smooth.
import * as ort from "onnxruntime-web/wasm";
import type { InferenceOptions, RawFace, WorkerRequest, WorkerResponse } from "./types";

const STRIDES = [8, 16, 32];
let det: ort.InferenceSession | null = null;
let cls: ort.InferenceSession | null = null;
let labels = ["mask", "no_mask"];
let maskIndex = 0;
let size = 224;

const frame = new OffscreenCanvas(32, 32);
const fctx = frame.getContext("2d", { willReadFrequently: true })!;
const crop = new OffscreenCanvas(224, 224);
const cctx = crop.getContext("2d", { willReadFrequently: true })!;
let detBuffer = new Float32Array(0);

const post = (m: WorkerResponse) => (self as unknown as Worker).postMessage(m);

async function fetchWithProgress(urls: string[]): Promise<ArrayBuffer[]> {
  const responses = await Promise.all(urls.map((u) => fetch(u)));
  for (const r of responses) if (!r.ok) throw new Error(`Could not download ${r.url} (${r.status})`);
  const total = responses.reduce((s, r) => s + Number(r.headers.get("content-length") || 0), 0);
  let loaded = 0;
  return Promise.all(
    responses.map(async (r) => {
      if (!r.body) return r.arrayBuffer();
      const reader = r.body.getReader();
      const chunks: Uint8Array[] = [];
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        loaded += value.length;
        post({ type: "progress", loaded, total });
      }
      const out = new Uint8Array(chunks.reduce((s, c) => s + c.length, 0));
      let o = 0;
      for (const c of chunks) {
        out.set(c, o);
        o += c.length;
      }
      return out.buffer;
    }),
  );
}

async function init(base: string, threads: number) {
  const t0 = performance.now();
  ort.env.wasm.wasmPaths = base + "ort/";
  ort.env.wasm.numThreads = threads;
  ort.env.logLevel = "error";
  const manifest = await fetch(base + "models/manifest.json").then((r) => r.json());
  labels = manifest.classifier.labels;
  size = manifest.classifier.input_size;
  maskIndex = labels.indexOf("mask");
  const [d, c] = await fetchWithProgress([
    base + "models/" + manifest.detector.file,
    base + "models/" + manifest.classifier.file,
  ]);
  const opts: ort.InferenceSession.SessionOptions = {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  };
  det = await ort.InferenceSession.create(new Uint8Array(d), opts);
  cls = await ort.InferenceSession.create(new Uint8Array(c), opts);
  crop.width = crop.height = size;
  post({
    type: "ready",
    info: { backend: "WebAssembly", threads, loadMs: Math.round(performance.now() - t0), labels },
  });
}

function iou(a: number[], b: number[]) {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return u > 0 ? inter / u : 0;
}

async function detect(bitmap: ImageBitmap, opts: InferenceOptions) {
  const W = bitmap.width, H = bitmap.height;
  const scale = Math.min(1, opts.maxSide / Math.max(W, H));
  const nw = Math.max(32, Math.round(W * scale)), nh = Math.max(32, Math.round(H * scale));
  const pw = Math.ceil(nw / 32) * 32, ph = Math.ceil(nh / 32) * 32;
  if (frame.width !== pw || frame.height !== ph) {
    frame.width = pw;
    frame.height = ph;
  }
  fctx.fillStyle = "#000";
  fctx.fillRect(0, 0, pw, ph);
  fctx.drawImage(bitmap, 0, 0, nw, nh);
  const px = fctx.getImageData(0, 0, pw, ph).data;
  const n = pw * ph;
  if (detBuffer.length !== 3 * n) detBuffer = new Float32Array(3 * n);
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    detBuffer[i] = px[j + 2]; // B
    detBuffer[n + i] = px[j + 1]; // G
    detBuffer[2 * n + i] = px[j]; // R
  }
  const out = await det!.run({ input: new ort.Tensor("float32", detBuffer, [1, 3, ph, pw]) });

  const cand: { box: number[]; score: number; lm: [number, number][] }[] = [];
  for (const s of STRIDES) {
    const cols = pw / s;
    const clsD = out[`cls_${s}`].data as Float32Array;
    const objD = out[`obj_${s}`].data as Float32Array;
    const bb = out[`bbox_${s}`].data as Float32Array;
    const kp = out[`kps_${s}`].data as Float32Array;
    for (let i = 0; i < clsD.length; i++) {
      const score = Math.sqrt(Math.min(Math.max(clsD[i], 0), 1) * Math.min(Math.max(objD[i], 0), 1));
      if (score < opts.faceConfidence) continue;
      const r = Math.floor(i / cols), c = i % cols;
      const cx = (c + bb[i * 4]) * s, cy = (r + bb[i * 4 + 1]) * s;
      const w = Math.exp(bb[i * 4 + 2]) * s, h = Math.exp(bb[i * 4 + 3]) * s;
      const lm: [number, number][] = [];
      for (let k = 0; k < 5; k++) lm.push([((kp[i * 10 + 2 * k] + c) * s) / scale, ((kp[i * 10 + 2 * k + 1] + r) * s) / scale]);
      cand.push({ box: [(cx - w / 2) / scale, (cy - h / 2) / scale, (cx + w / 2) / scale, (cy + h / 2) / scale], score, lm });
    }
  }
  cand.sort((a, b) => b.score - a.score);
  const keep: typeof cand = [];
  for (const c of cand) if (keep.every((k) => iou(k.box, c.box) <= 0.3)) keep.push(c);
  return keep.map((k) => ({
    box: [Math.max(0, k.box[0]), Math.max(0, k.box[1]), Math.min(W - 1, k.box[2]), Math.min(H - 1, k.box[3])] as [number, number, number, number],
    score: k.score,
    landmarks: k.lm,
  }));
}

async function classify(bitmap: ImageBitmap, faces: { box: number[] }[], margin: number): Promise<number[]> {
  if (!faces.length) return [];
  const batch = new Float32Array(faces.length * size * size * 3);
  faces.forEach((f, idx) => {
    const [x1, y1, x2, y2] = f.box;
    const side = Math.max(x2 - x1, y2 - y1) * (1 + margin);
    const cx = (x1 + x2) / 2, cy = (y1 + y2) / 2;
    cctx.fillStyle = "rgb(128,128,128)";
    cctx.fillRect(0, 0, size, size);
    cctx.drawImage(bitmap, cx - side / 2, cy - side / 2, side, side, 0, 0, size, size);
    const px = cctx.getImageData(0, 0, size, size).data;
    const off = idx * size * size * 3;
    for (let i = 0, j = 0; j < px.length; i += 3, j += 4) {
      batch[off + i] = px[j];
      batch[off + i + 1] = px[j + 1];
      batch[off + i + 2] = px[j + 2];
    }
  });
  const out = await cls!.run({ pixels: new ort.Tensor("float32", batch, [faces.length, size, size, 3]) });
  const probs = out.probs.data as Float32Array;
  const k = labels.length;
  return faces.map((_, i) => probs[i * k + maskIndex]);
}

self.onmessage = async (e: MessageEvent<WorkerRequest>) => {
  const m = e.data;
  try {
    if (m.type === "init") {
      await init(m.base, m.threads);
    } else if (m.type === "run") {
      const t0 = performance.now();
      const raw = await detect(m.bitmap, m.opts);
      const t1 = performance.now();
      const p = await classify(m.bitmap, raw, m.opts.cropMargin);
      const t2 = performance.now();
      const faces: RawFace[] = raw.map((f, i) => ({ ...f, pMask: p[i] }));
      const result = {
        faces,
        width: m.bitmap.width,
        height: m.bitmap.height,
        timings: { detect: t1 - t0, classify: t2 - t1, total: t2 - t0 },
      };
      m.bitmap.close();
      post({ type: "result", id: m.id, result });
    }
  } catch (err) {
    if (m.type === "run") m.bitmap.close();
    post({ type: "error", id: m.type === "run" ? m.id : undefined, message: String((err as Error)?.message || err) });
  }
};
