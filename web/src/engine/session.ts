// Session analytics: unique people, compliance, per-second timeline, violation events, insights.
import type { Label } from "./types";
import { confirmed, dominant, type Track, type Tracker } from "./tracker";

export interface Sample {
  t: number; // unix seconds
  faces: number;
  mask: number;
  no_mask: number;
}

export interface SessionEvent {
  time: number;
  trackId: number;
  kind: "violation";
  pMask: number;
  thumbnail: string;
}

export interface Summary {
  durationS: number;
  frames: number;
  uniquePeople: number;
  masked: number;
  unmasked: number;
  uncertain: number;
  corrected: number; // got an alert, then put a mask on
  compliance: number | null;
  violations: number;
  peakFaces: number;
}

export class Session {
  started = Date.now() / 1000;
  frames = 0;
  timeline: Sample[] = [];
  events: SessionEvent[] = [];
  people = new Map<number, Label>();
  private alerted = new Set<number>();
  source = "camera";
  private bucket: { sec: number; n: number; faces: number; mask: number; no_mask: number } | null = null;

  /** Returns tracks that just became a confirmed violation (alert once per person). */
  observe(now: number, tracker: Tracker, active: Track[], thumb?: (t: Track) => string): Track[] {
    this.frames++;
    for (const t of [...tracker.tracks, ...tracker.finished]) if (confirmed(t)) this.people.set(t.id, dominant(t));
    const fresh: Track[] = [];
    for (const t of tracker.tracks) {
      if (confirmed(t) && t.label === "no_mask" && !t.alerted && t.misses === 0) {
        t.alerted = true;
        this.alerted.add(t.id);
        fresh.push(t);
        this.events.push({ time: now, trackId: t.id, kind: "violation", pMask: t.pMask, thumbnail: thumb?.(t) ?? "" });
        if (this.events.length > 500) this.events.shift();
      }
    }
    const sec = Math.floor(now);
    if (!this.bucket || this.bucket.sec !== sec) {
      if (this.bucket) this.timeline.push(this.flush(this.bucket));
      if (this.timeline.length > 7200) this.timeline.shift();
      this.bucket = { sec, n: 0, faces: 0, mask: 0, no_mask: 0 };
    }
    const b = this.bucket;
    b.n++;
    b.faces += active.length;
    b.mask += active.filter((t) => t.label === "mask").length;
    b.no_mask += active.filter((t) => t.label === "no_mask").length;
    return fresh;
  }

  private flush(b: NonNullable<Session["bucket"]>): Sample {
    const n = Math.max(b.n, 1);
    return { t: b.sec, faces: b.faces / n, mask: b.mask / n, no_mask: b.no_mask / n };
  }

  samples(): Sample[] {
    return this.bucket ? [...this.timeline, this.flush(this.bucket)] : [...this.timeline];
  }

  summary(): Summary {
    const vals = [...this.people.values()];
    const masked = vals.filter((v) => v === "mask").length;
    const unmasked = vals.filter((v) => v === "no_mask").length;
    const decided = masked + unmasked;
    const tl = this.samples();
    return {
      durationS: tl.length ? tl[tl.length - 1].t - tl[0].t + 1 : 0,
      frames: this.frames,
      uniquePeople: vals.length,
      masked,
      unmasked,
      uncertain: vals.filter((v) => v === "uncertain").length,
      corrected: [...this.alerted].filter((id) => this.people.get(id) === "mask").length,
      compliance: decided ? Math.round((masked / decided) * 1000) / 10 : null,
      violations: this.events.length,
      peakFaces: Math.round(Math.max(0, ...tl.map((s) => s.faces)) * 10) / 10,
    };
  }

  export(withThumbs = false) {
    const summary = this.summary();
    return {
      app: "MaskGuard",
      exported: new Date().toISOString(),
      source: this.source,
      summary,
      insights: insights(summary, this.samples()),
      timeline: this.samples(),
      events: this.events.map((e) => ({
        time: e.time, iso: new Date(e.time * 1000).toISOString(), track_id: e.trackId, kind: e.kind,
        p_mask: Math.round(e.pMask * 1000) / 1000, ...(withThumbs ? { thumbnail: e.thumbnail } : {}),
      })),
    };
  }

  eventsCsv(): string {
    const rows = [["time", "person", "event", "mask_probability"]];
    for (const e of this.events)
      rows.push([new Date(e.time * 1000).toLocaleString(), `#${e.trackId}`, "No mask", e.pMask.toFixed(3)]);
    return rows.map((r) => r.map((c) => `"${String(c).replace(/"/g, '""')}"`).join(",")).join("\n");
  }
}

const fmtTime = (t: number) => new Date(t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });

/** Plain-language findings, computed on-device. */
export function insights(s: Summary, tl: Sample[]): string[] {
  const out: string[] = [];
  if (!s.uniquePeople) return ["No people detected yet. Start the camera or play a video to build a report."];
  if (s.compliance !== null) {
    const grade = s.compliance >= 95 ? "excellent" : s.compliance >= 80 ? "good" : s.compliance >= 50 ? "needs attention" : "critical";
    out.push(`Mask compliance is ${Math.round(s.compliance)}% across ${s.uniquePeople} ${s.uniquePeople === 1 ? "person" : "people"}: ${grade}.`);
  }
  if (s.unmasked)
    out.push(`${s.unmasked} ${s.unmasked === 1 ? "person was" : "people were"} seen without a mask, and ${s.violations} alert${s.violations === 1 ? " was" : "s were"} raised.`);
  if (s.corrected)
    out.push(`${s.corrected} ${s.corrected === 1 ? "person" : "people"} put a mask on after the reminder.`);
  if (s.uncertain)
    out.push(`${s.uncertain} ${s.uncertain === 1 ? "face was" : "faces were"} uncertain. That usually means a mask below the nose, poor lighting or a turned head.`);
  if (tl.length >= 10) {
    const rates = tl.filter((x) => x.faces > 0).map((x) => x.no_mask / x.faces);
    if (rates.length >= 6) {
      const h = rates.length >> 1;
      const avg = (a: number[]) => a.reduce((p, c) => p + c, 0) / a.length;
      const a = avg(rates.slice(0, h)), b = avg(rates.slice(h));
      if (b - a > 0.15) out.push("Violations rose in the second half of the session. A reminder sign at the entrance may help.");
      else if (a - b > 0.15) out.push("Compliance improved as the session went on.");
    }
    const busiest = tl.reduce((m, x) => (x.faces > m.faces ? x : m), tl[0]);
    if (busiest.faces >= 2) out.push(`Busiest moment: about ${Math.round(busiest.faces)} faces in view at ${fmtTime(busiest.t)}.`);
  }
  if (s.compliance !== null && s.compliance < 80) out.push("Turn on voice alerts and Entrance mode so people get an instant reminder.");
  return out;
}
