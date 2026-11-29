export type Label = "mask" | "no_mask" | "uncertain";

/** A face found in one frame, in source-pixel coordinates. */
export interface RawFace {
  box: [number, number, number, number]; // x1, y1, x2, y2
  score: number; // face detection confidence
  landmarks: [number, number][]; // eyes, nose, mouth corners
  pMask: number; // probability the person wears a mask
}

export interface InferenceOptions {
  maxSide: number;
  faceConfidence: number;
  cropMargin: number;
}

export interface InferenceResult {
  faces: RawFace[];
  width: number;
  height: number;
  timings: { detect: number; classify: number; total: number };
}

export interface EngineInfo {
  backend: string;
  threads: number;
  loadMs: number;
  labels: string[];
}

export type WorkerRequest =
  | { type: "init"; base: string; threads: number }
  | { type: "run"; id: number; bitmap: ImageBitmap; opts: InferenceOptions };

export type WorkerResponse =
  | { type: "progress"; loaded: number; total: number }
  | { type: "ready"; info: EngineInfo }
  | { type: "result"; id: number; result: InferenceResult }
  | { type: "error"; id?: number; message: string };
