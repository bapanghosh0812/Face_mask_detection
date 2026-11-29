// Live pipeline: camera / video file / screen  ->  inference worker  ->  tracker  ->  session  ->  canvas.
import { computed, signal } from "@preact/signals";
import { alertViolation } from "../lib/alerts";
import { drawMarks, faceThumb, pixelate, type Mark } from "../lib/draw";
import { PERF, settings } from "../lib/settings";
import { download, stamp, toast } from "../lib/util";
import { infer, loadEngine } from "./client";
import { Session, type Summary } from "./session";
import { Tracker, type Track } from "./tracker";
import type { Label } from "./types";

export type SourceKind = "camera" | "file" | "screen";

export const running = signal(false);
export const starting = signal(false);
export const sourceKind = signal<SourceKind>("camera");
export const sourceName = signal("");
export const liveTracks = signal<Track[]>([]);
export const fps = signal(0);
export const latency = signal(0);
export const summary = signal<Summary>(new Session().summary());
export const recording = signal(false);
export const liveError = signal("");
export const cameras = signal<MediaDeviceInfo[]>([]);
export const fileProgress = signal(0);
export const sessionVersion = signal(0); // bumps when the session changes (events, reset)

export type Overall = "empty" | Label;
export const overall = computed<Overall>(() => {
  const t = liveTracks.value;
  if (!t.length) return "empty";
  if (t.some((x) => x.label === "no_mask")) return "no_mask";
  if (t.some((x) => x.label === "uncertain")) return "uncertain";
  return "mask";
});

class Pipeline {
  readonly video = Object.assign(document.createElement("video"), { muted: true, playsInline: true });
  readonly canvas = document.createElement("canvas");
  private ctx = this.canvas.getContext("2d")!;
  private stream: MediaStream | null = null;
  private fileUrl = "";
  tracker = new Tracker();
  session = new Session();
  private busy = false;
  private lastInfer = 0;
  private lastSummary = 0;
  private fileEpoch = 0;
  private raf = 0;
  private timer = 0;
  private recorder: MediaRecorder | null = null;
  private chunks: Blob[] = [];

  constructor() {
    this.canvas.className = "stage-canvas";
    this.canvas.width = 1280;
    this.canvas.height = 720;
    document.addEventListener("visibilitychange", () => {
      if (!running.value) return;
      this.stopLoop();
      this.loop();
    });
    this.video.addEventListener("ended", () => {
      if (sourceKind.value === "file") {
        this.stopLoop();
        running.value = false;
        this.publish(true);
        toast("Video finished. The report is ready in Insights.", "good");
      }
    });
  }

  get mirrored() {
    return sourceKind.value === "camera" && settings.value.mirror;
  }

  // ------------------------------------------------------------- sources
  async startCamera(deviceId = settings.value.cameraId) {
    await this.open("camera", async () => {
      const video: MediaTrackConstraints = { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" };
      if (deviceId) video.deviceId = { exact: deviceId };
      let s: MediaStream;
      try {
        s = await navigator.mediaDevices.getUserMedia({ video, audio: false });
      } catch (e) {
        if (deviceId && (e as DOMException).name === "OverconstrainedError")
          s = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        else throw e;
      }
      this.stream = s;
      this.video.srcObject = s;
      sourceName.value = s.getVideoTracks()[0]?.label || "Camera";
      cameras.value = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
    });
  }

  async startScreen() {
    await this.open("screen", async () => {
      const s = await navigator.mediaDevices.getDisplayMedia({ video: { frameRate: 15 }, audio: false });
      this.stream = s;
      this.video.srcObject = s;
      sourceName.value = s.getVideoTracks()[0]?.label || "Shared screen";
      s.getVideoTracks()[0].addEventListener("ended", () => this.stop());
    });
  }

  async startFile(file: File) {
    await this.open("file", async () => {
      this.fileUrl = URL.createObjectURL(file);
      this.video.srcObject = null;
      this.video.src = this.fileUrl;
      this.video.loop = false;
      sourceName.value = file.name;
      this.fileEpoch = Math.floor(Date.now() / 1000);
    });
  }

  private async open(kind: SourceKind, attach: () => Promise<void>) {
    this.stop();
    liveError.value = "";
    starting.value = true;
    try {
      const engine = loadEngine();
      await attach();
      await this.video.play();
      await engine;
      sourceKind.value = kind;
      this.resetSession();
      this.session.source = kind === "file" ? `video: ${sourceName.value}` : kind;
      running.value = true;
      this.loop();
    } catch (e) {
      this.release();
      liveError.value = friendlyError(e as DOMException, kind);
    } finally {
      starting.value = false;
    }
  }

  stop() {
    if (this.recorder) this.toggleRecording();
    this.stopLoop();
    this.release();
    running.value = false;
    liveTracks.value = [];
    fileProgress.value = 0;
  }

  private release() {
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.video.pause();
    this.video.srcObject = null;
    if (this.fileUrl) {
      this.video.removeAttribute("src");
      this.video.load();
      URL.revokeObjectURL(this.fileUrl);
      this.fileUrl = "";
    }
  }

  resetSession() {
    this.tracker.reset();
    this.session = new Session();
    this.session.source = sourceKind.value;
    this.publish(true);
  }

  // ----------------------------------------------------------------- loop
  private loop = () => {
    this.render();
    this.schedule();
    if (document.hidden) this.timer = window.setTimeout(this.loop, 500);
    else this.raf = requestAnimationFrame(this.loop);
  };

  private stopLoop() {
    cancelAnimationFrame(this.raf);
    clearTimeout(this.timer);
  }

  private now() {
    return sourceKind.value === "file" ? this.fileEpoch + this.video.currentTime : Date.now() / 1000;
  }

  private schedule() {
    const v = this.video;
    if (this.busy || !v.videoWidth || v.paused) return;
    const perf = PERF[settings.value.performance];
    const t = performance.now();
    if (t - this.lastInfer < 1000 / perf.fps) return;
    this.lastInfer = t;
    this.busy = true;
    const s = settings.value;
    const now = this.now();
    createImageBitmap(v)
      .then((bmp) => infer(bmp, { maxSide: perf.maxSide, faceConfidence: s.faceConfidence, cropMargin: s.cropMargin }))
      .then((res) => {
        const W = res.width;
        const faces = res.faces
          .filter((f) => Math.min(f.box[2] - f.box[0], f.box[3] - f.box[1]) >= 18)
          .map((f) =>
            this.mirrored
              ? {
                  ...f,
                  box: [W - f.box[2], f.box[1], W - f.box[0], f.box[3]] as [number, number, number, number],
                  landmarks: f.landmarks.map(([x, y]) => [W - x, y] as [number, number]),
                }
              : f,
          );
        const tr = this.tracker;
        tr.threshold = s.maskThreshold;
        tr.band = s.uncertainBand;
        tr.smoothing = s.smoothing;
        const active = tr.update(faces, now);
        const thumb = (t: Track) =>
          s.privacy === "off" ? faceThumb(v, t.box, 112, this.mirrored ? v.videoWidth : 0) : "";
        const fresh = this.session.observe(now, tr, active, thumb);
        for (const t of fresh) alertViolation(t.id);
        liveTracks.value = active.map((t) => ({ ...t }));
        const dt = performance.now() - t;
        fps.value = fps.value ? fps.value * 0.85 + (1000 / Math.max(dt, 1000 / perf.fps)) * 0.15 : 1000 / dt;
        latency.value = res.timings.total;
        if (fresh.length) this.publish(true);
        else this.publish(false);
        if (sourceKind.value === "file" && v.duration) fileProgress.value = v.currentTime / v.duration;
      })
      .catch((e) => {
        liveError.value = `Analysis failed: ${(e as Error).message}`;
      })
      .finally(() => (this.busy = false));
  }

  private publish(force: boolean) {
    const t = performance.now();
    if (!force && t - this.lastSummary < 500) return;
    this.lastSummary = t;
    summary.value = this.session.summary();
    sessionVersion.value++;
  }

  private render() {
    const v = this.video;
    const w = v.videoWidth, h = v.videoHeight;
    if (!w || !h) return;
    const c = this.canvas, ctx = this.ctx;
    if (c.width !== w || c.height !== h) {
      c.width = w;
      c.height = h;
    }
    ctx.save();
    if (this.mirrored) {
      ctx.translate(w, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(v, 0, 0, w, h);
    ctx.restore();
    const s = settings.value;
    const visible = this.tracker.tracks.filter((t) => t.misses <= 2);
    if (s.privacy !== "off")
      for (const t of visible) if (s.privacy === "all" || t.label === "no_mask") pixelate(ctx, t.box);
    const marks: Mark[] = visible.map((t) => ({ box: t.box, label: t.label, pMask: t.pMask, id: t.id, landmarks: t.landmarks }));
    drawMarks(ctx, marks, { ids: s.showIds, landmarks: s.showLandmarks });
  }

  // -------------------------------------------------------------- capture
  snapshot() {
    this.canvas.toBlob((b) => b && download(b, `maskguard-snapshot-${stamp()}.jpg`), "image/jpeg", 0.92);
    toast("Snapshot saved to Downloads", "good");
  }

  toggleRecording() {
    if (this.recorder) {
      this.recorder.stop();
      this.recorder = null;
      recording.value = false;
      return;
    }
    const types = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm", "video/mp4"];
    const mimeType = types.find((t) => MediaRecorder.isTypeSupported(t)) || "";
    const rec = new MediaRecorder(this.canvas.captureStream(30), mimeType ? { mimeType, videoBitsPerSecond: 4e6 } : undefined);
    this.chunks = [];
    rec.ondataavailable = (e) => e.data.size && this.chunks.push(e.data);
    rec.onstop = () => {
      const ext = rec.mimeType.includes("mp4") ? "mp4" : "webm";
      download(new Blob(this.chunks, { type: rec.mimeType }), `maskguard-recording-${stamp()}.${ext}`);
      toast("Recording saved to Downloads", "good");
    };
    rec.start(1000);
    this.recorder = rec;
    recording.value = true;
  }
}

function friendlyError(e: DOMException, kind: SourceKind): string {
  switch (e?.name) {
    case "NotAllowedError":
      return "Camera access is blocked. Click the camera icon in the address bar, choose Allow, then try again.";
    case "NotFoundError":
    case "OverconstrainedError":
      return "No camera was found. Connect a webcam, or analyze a video file instead.";
    case "NotReadableError":
      return "The camera is being used by another app (Zoom, Teams, Camera). Close that app and try again.";
    case "AbortError":
      return kind === "screen" ? "Screen sharing was cancelled." : "Playback was interrupted. Keep this tab visible and try again.";
    case "NotSupportedError":
      return "This video format can't be played by your browser. Try an MP4 (H.264) or WebM file.";
    default:
      return e?.message || "Something went wrong while starting the source.";
  }
}

export const pipeline = new Pipeline();
