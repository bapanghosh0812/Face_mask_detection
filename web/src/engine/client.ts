// Main-thread handle to the inference worker.
import { signal } from "@preact/signals";
import type { EngineInfo, InferenceOptions, InferenceResult, WorkerResponse } from "./types";

export type EngineStatus = "idle" | "loading" | "ready" | "error";

export const engineStatus = signal<EngineStatus>("idle");
export const engineProgress = signal(0);
export const engineInfo = signal<EngineInfo | null>(null);
export const engineError = signal("");

let worker: Worker | null = null;
let ready: Promise<void> | null = null;
let nextId = 1;
const pending = new Map<number, { resolve: (r: InferenceResult) => void; reject: (e: Error) => void }>();

export function loadEngine(): Promise<void> {
  if (ready) return ready;
  engineStatus.value = "loading";
  worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
  const threads = self.crossOriginIsolated ? Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) >> 1)) : 1;
  ready = new Promise<void>((resolve, reject) => {
    worker!.onmessage = (e: MessageEvent<WorkerResponse>) => {
      const m = e.data;
      if (m.type === "progress") engineProgress.value = m.total ? m.loaded / m.total : 0;
      else if (m.type === "ready") {
        engineInfo.value = m.info;
        engineStatus.value = "ready";
        engineProgress.value = 1;
        resolve();
      } else if (m.type === "result") {
        pending.get(m.id)?.resolve(m.result);
        pending.delete(m.id);
      } else if (m.type === "error") {
        if (m.id !== undefined) {
          pending.get(m.id)?.reject(new Error(m.message));
          pending.delete(m.id);
        } else {
          engineStatus.value = "error";
          engineError.value = m.message;
          ready = null;
          reject(new Error(m.message));
        }
      }
    };
    worker!.onerror = (e) => {
      engineStatus.value = "error";
      engineError.value = e.message || "The AI engine could not start.";
      ready = null;
      reject(new Error(engineError.value));
    };
  });
  const base = new URL(import.meta.env.BASE_URL, location.href).href;
  worker.postMessage({ type: "init", base, threads });
  return ready;
}

/** Runs detection + classification. The bitmap is transferred (and closed) by the worker. */
export async function infer(bitmap: ImageBitmap, opts: InferenceOptions): Promise<InferenceResult> {
  await loadEngine();
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    worker!.postMessage({ type: "run", id, bitmap, opts }, [bitmap]);
  });
}
