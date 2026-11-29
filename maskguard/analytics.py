"""Session analytics: unique people, compliance, timeline, violation events and insights."""

from __future__ import annotations

import base64
import csv
import io
import json
import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Event:
    time: float
    track_id: int
    kind: str             # "violation" | "uncertain"
    p_mask: float
    thumbnail: str = ""   # data URL (JPEG)

    def to_dict(self, with_thumb: bool = False) -> dict:
        d = {"time": round(self.time, 3), "iso": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.time)),
             "track_id": self.track_id, "kind": self.kind, "p_mask": round(self.p_mask, 4)}
        if with_thumb and self.thumbnail:
            d["thumbnail"] = self.thumbnail
        return d


@dataclass
class Session:
    started: float = field(default_factory=time.time)
    frames: int = 0
    timeline: list[dict] = field(default_factory=list)  # one sample per second
    events: list[Event] = field(default_factory=list)
    people: dict = field(default_factory=dict)          # track_id -> final label
    alerted: set = field(default_factory=set)            # track ids that triggered an alert
    _bucket: dict = field(default_factory=dict)

    def observe(self, now: float, tracker, dets, bgr: np.ndarray | None = None):
        self.frames += 1
        for t in tracker.tracks + tracker.finished:
            if t.confirmed:
                self.people[t.id] = t.dominant
        for t in tracker.tracks:
            if t.confirmed and t.label == "no_mask" and not t.alerted and t.misses == 0:
                t.alerted = True
                self.alerted.add(t.id)
                self.events.append(Event(now, t.id, "violation", t.p_mask,
                                         _thumb(bgr, t.box) if bgr is not None else ""))
        sec = int(now)
        b = self._bucket
        if b.get("sec") != sec:
            if b:
                self.timeline.append({"t": b["sec"], "faces": b["faces"] / max(b["n"], 1),
                                      "mask": b["mask"] / max(b["n"], 1),
                                      "no_mask": b["no_mask"] / max(b["n"], 1)})
            self._bucket = b = {"sec": sec, "n": 0, "faces": 0, "mask": 0, "no_mask": 0}
        b["n"] += 1
        b["faces"] += len(dets)
        b["mask"] += sum(d.label == "mask" for d in dets)
        b["no_mask"] += sum(d.label == "no_mask" for d in dets)

    # ------------------------------------------------------------------ report
    def samples(self) -> list[dict]:
        """Timeline including the (still open) current second."""
        b = self._bucket
        if not b:
            return list(self.timeline)
        n = max(b["n"], 1)
        return self.timeline + [{"t": b["sec"], "faces": b["faces"] / n, "mask": b["mask"] / n,
                                 "no_mask": b["no_mask"] / n}]

    def summary(self) -> dict:
        tl = self.samples()
        vals = list(self.people.values())
        masked, unmasked = vals.count("mask"), vals.count("no_mask")
        decided = masked + unmasked
        dur = (tl[-1]["t"] - tl[0]["t"] + 1) if tl else 0.0
        peak = max((s["faces"] for s in tl), default=0)
        return {
            "duration_s": round(dur, 1),
            "frames": self.frames,
            "unique_people": len(vals),
            "masked": masked,
            "unmasked": unmasked,
            "uncertain": vals.count("uncertain"),
            "corrected": sum(1 for i in self.alerted if self.people.get(i) == "mask"),
            "compliance": round(masked / decided * 100, 1) if decided else None,
            "violations": len(self.events),
            "peak_faces": round(peak, 1),
        }

    def to_json(self, with_thumbs: bool = False) -> str:
        tl = self.samples()
        return json.dumps({"summary": self.summary(), "insights": insights(self.summary(), tl),
                           "timeline": tl,
                           "events": [e.to_dict(with_thumbs) for e in self.events]}, indent=2)

    def events_csv(self) -> str:
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["time", "track_id", "kind", "p_mask"])
        for e in self.events:
            d = e.to_dict()
            w.writerow([d["iso"], d["track_id"], d["kind"], d["p_mask"]])
        return buf.getvalue()


def _thumb(bgr: np.ndarray, box, size: int = 112) -> str:
    import cv2

    x1, y1, x2, y2 = [int(v) for v in box]
    pad = int(0.25 * max(x2 - x1, y2 - y1))
    h, w = bgr.shape[:2]
    crop = bgr[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
    if crop.size == 0:
        return ""
    s = size / max(crop.shape[:2])
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))))
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode() if ok else ""


def insights(summary: dict, timeline: list[dict]) -> list[str]:
    """Plain-language findings generated on-device (no internet / API key needed)."""
    out: list[str] = []
    n = summary.get("unique_people", 0)
    if not n:
        return ["No people detected yet. Start the camera or play a video to build a report."]
    comp = summary.get("compliance")
    if comp is not None:
        grade = ("excellent" if comp >= 95 else "good" if comp >= 80 else
                 "needs attention" if comp >= 50 else "critical")
        out.append(f"Mask compliance is {comp:.0f}% across {n} {'person' if n == 1 else 'people'}: {grade}.")
    if summary.get("unmasked"):
        v = summary["violations"]
        out.append(f"{summary['unmasked']} {'person was' if summary['unmasked'] == 1 else 'people were'} seen without a mask, "
                   f"and {v} alert{' was' if v == 1 else 's were'} raised.")
    if summary.get("corrected"):
        out.append(f"{summary['corrected']} {'person' if summary['corrected'] == 1 else 'people'} put a mask on after the reminder.")
    if summary.get("uncertain"):
        u = summary["uncertain"]
        out.append(f"{u} {'face was' if u == 1 else 'faces were'} uncertain. That usually means a mask below the nose, "
                   "poor lighting or a turned head.")
    if len(timeline) >= 10:
        rates = [s["no_mask"] / s["faces"] for s in timeline if s["faces"] > 0]
        if rates:
            half = len(rates) // 2
            a, b = (np.mean(rates[:half]) if half else 0), np.mean(rates[half:])
            if b - a > 0.15:
                out.append("Violations rose in the second half of the session. A reminder sign at the entrance may help.")
            elif a - b > 0.15:
                out.append("Compliance improved as the session went on.")
        busiest = max(timeline, key=lambda s: s["faces"])
        if busiest["faces"] >= 2:
            out.append(f"Busiest moment: about {busiest['faces']:.0f} faces in view at "
                       f"{time.strftime('%H:%M:%S', time.localtime(busiest['t']))}.")
    if comp is not None and comp < 80:
        out.append("Turn on voice alerts and Entrance mode so people get an instant reminder.")
    return out
