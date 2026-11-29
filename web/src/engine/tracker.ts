// Multi-face tracker: stable IDs across frames, smoothed mask probability, hysteresis.
// Mirrors maskguard/tracker.py so the browser and Python behave the same.
import type { Label, RawFace } from "./types";

export interface Track {
  id: number;
  box: [number, number, number, number];
  pMask: number; // smoothed
  rawP: number;
  faceScore: number;
  landmarks: [number, number][];
  firstSeen: number;
  lastSeen: number;
  hits: number;
  misses: number;
  label: Label;
  votes: Record<Label, number>;
  alerted: boolean;
}

export function classify(p: number, threshold: number, band: number): Label {
  if (p >= threshold + band) return "mask";
  if (p <= threshold - band) return "no_mask";
  return "uncertain";
}

export const confirmed = (t: Track) => t.hits >= 3;
export const dominant = (t: Track): Label =>
  (Object.entries(t.votes) as [Label, number][]).sort((a, b) => b[1] - a[1])[0][0];

function overlap(a: number[], b: number[]) {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  if (inter > 0) return inter / u;
  const d = Math.hypot((a[0] + a[2]) / 2 - (b[0] + b[2]) / 2, (a[1] + a[3]) / 2 - (b[1] + b[3]) / 2);
  const size = Math.max(a[2] - a[0], b[2] - b[0], 1);
  const r = d / size;
  return r < 0.8 ? Math.max(0, 0.2 - r * 0.2) : 0;
}

export class Tracker {
  tracks: Track[] = [];
  finished: Track[] = [];
  private nextId = 1;
  constructor(
    public smoothing = 0.35,
    public threshold = 0.5,
    public band = 0.15,
    public maxMisses = 12,
  ) {}

  reset() {
    this.tracks = [];
    this.finished = [];
    this.nextId = 1;
  }

  update(faces: RawFace[], now: number): Track[] {
    const pairs: [number, number, number][] = [];
    this.tracks.forEach((t, ti) =>
      faces.forEach((f, fi) => {
        const c = overlap(t.box, f.box);
        if (c > 0.03) pairs.push([c, ti, fi]);
      }),
    );
    pairs.sort((a, b) => b[0] - a[0]);
    const usedT = new Set<number>(), usedF = new Set<number>();
    const active: Track[] = [];
    for (const [, ti, fi] of pairs) {
      if (usedT.has(ti) || usedF.has(fi)) continue;
      usedT.add(ti);
      usedF.add(fi);
      const t = this.tracks[ti], f = faces[fi];
      t.box = f.box;
      t.rawP = f.pMask;
      t.pMask = (1 - this.smoothing) * t.pMask + this.smoothing * f.pMask;
      t.faceScore = f.score;
      t.landmarks = f.landmarks;
      t.hits++;
      t.misses = 0;
      t.lastSeen = now;
      active.push(t);
    }
    faces.forEach((f, fi) => {
      if (usedF.has(fi)) return;
      const t: Track = {
        id: this.nextId++, box: f.box, pMask: f.pMask, rawP: f.pMask, faceScore: f.score,
        landmarks: f.landmarks, firstSeen: now, lastSeen: now, hits: 1, misses: 0,
        label: "uncertain", votes: { mask: 0, no_mask: 0, uncertain: 0 }, alerted: false,
      };
      this.tracks.push(t);
      active.push(t);
    });
    for (const t of this.tracks) if (!active.includes(t)) t.misses++;
    for (const t of active) {
      t.label = classify(t.pMask, this.threshold, this.band);
      t.votes[t.label]++;
    }
    const alive: Track[] = [];
    for (const t of this.tracks) {
      if (t.misses > this.maxMisses) {
        if (confirmed(t)) this.finished.push(t);
      } else alive.push(t);
    }
    this.tracks = alive;
    return active;
  }
}
