// Hand-written SVG charts (no chart library = smaller download).
import { useMemo, useRef, useState } from "preact/hooks";
import type { Sample } from "../engine/session";
import { clockTime } from "../lib/util";

export const SERIES = {
  mask: { name: "Masked", color: "var(--mask)" },
  no_mask: { name: "Without mask", color: "var(--nomask)" },
  uncertain: { name: "Uncertain", color: "var(--unsure)" },
} as const;

/** One whole split into parts (people by status). */
export function SegmentBar({ parts, tall = false, label }: { parts: { key: keyof typeof SERIES; value: number }[]; tall?: boolean; label: string }) {
  const total = parts.reduce((s, p) => s + p.value, 0);
  const desc = parts.map((p) => `${SERIES[p.key].name} ${p.value}`).join(", ");
  return (
    <div>
      <div class={`segbar${tall ? " tall" : ""}`} role="img" aria-label={`${label}: ${desc}`}>
        {total > 0 &&
          parts.filter((p) => p.value > 0).map((p) => {
            const share = p.value / total;
            return (
              <i key={p.key} style={{ width: `${share * 100}%`, background: SERIES[p.key].color }} title={`${SERIES[p.key].name}: ${p.value} (${Math.round(share * 100)}%)`}>
                {tall && share >= 0.12 ? `${Math.round(share * 100)}%` : null}
              </i>
            );
          })}
      </div>
      <div class="legend">
        {parts.map((p) => (
          <span key={p.key}>
            <i style={{ background: SERIES[p.key].color }} />
            {SERIES[p.key].name} <b class="num">{p.value}</b>
          </span>
        ))}
      </div>
    </div>
  );
}

const W = 720, H = 240, PAD = { l: 34, r: 14, t: 12, b: 26 };

/** Faces in view over time: masked vs without mask (two lines + light area wash). */
export function TimelineChart({ data }: { data: Sample[] }) {
  const ref = useRef<SVGSVGElement>(null);
  const [hover, setHover] = useState<number | null>(null);
  const pts = useMemo(() => (data.length > 600 ? bucket(data, 600) : data), [data]);

  if (pts.length < 2) return <p class="empty-note">The timeline appears after a few seconds of monitoring.</p>;
  const t0 = pts[0].t, t1 = pts[pts.length - 1].t;
  const maxY = Math.max(1, Math.ceil(Math.max(...pts.map((p) => Math.max(p.mask, p.no_mask)))));
  const x = (t: number) => PAD.l + ((t - t0) / Math.max(1, t1 - t0)) * (W - PAD.l - PAD.r);
  const y = (v: number) => H - PAD.b - (v / maxY) * (H - PAD.t - PAD.b);
  const line = (k: "mask" | "no_mask") => pts.map((p, i) => `${i ? "L" : "M"}${x(p.t).toFixed(1)},${y(p[k]).toFixed(1)}`).join("");
  const area = (k: "mask" | "no_mask") => `${line(k)}L${x(t1)},${y(0)}L${x(t0)},${y(0)}Z`;
  const ticks = Array.from(new Set([0, Math.round(maxY / 2), maxY]));
  const xticks = [t0, t0 + (t1 - t0) / 2, t1];

  const onMove = (e: PointerEvent) => {
    const r = ref.current!.getBoundingClientRect();
    const sx = ((e.clientX - r.left) / r.width) * W;
    const t = t0 + ((sx - PAD.l) / (W - PAD.l - PAD.r)) * (t1 - t0);
    let best = 0;
    for (let i = 1; i < pts.length; i++) if (Math.abs(pts[i].t - t) < Math.abs(pts[best].t - t)) best = i;
    setHover(best);
  };
  const hp = hover !== null ? pts[hover] : null;

  return (
    <div class="chart-wrap">
      <svg ref={ref} viewBox={`0 0 ${W} ${H}`} width="100%" role="img"
        aria-label={`Faces in view over ${Math.round(t1 - t0)} seconds. Peak masked ${Math.max(...pts.map((p) => p.mask)).toFixed(1)}, peak without mask ${Math.max(...pts.map((p) => p.no_mask)).toFixed(1)}.`}
        onPointerMove={onMove} onPointerLeave={() => setHover(null)} style={{ touchAction: "none" }}>
        {ticks.map((v) => (
          <g key={v}>
            <line x1={PAD.l} x2={W - PAD.r} y1={y(v)} y2={y(v)} stroke="var(--line)" stroke-width="1" />
            <text x={PAD.l - 8} y={y(v) + 4} text-anchor="end" font-size="11" fill="var(--ink-3)" class="num">{v}</text>
          </g>
        ))}
        {xticks.map((t, i) => (
          <text key={i} x={x(t)} y={H - 6} text-anchor={i === 0 ? "start" : i === 2 ? "end" : "middle"} font-size="11" fill="var(--ink-3)">{clockTime(t)}</text>
        ))}
        <path d={area("mask")} fill="var(--mask)" opacity="0.1" />
        <path d={area("no_mask")} fill="var(--nomask)" opacity="0.1" />
        <path d={line("mask")} fill="none" stroke="var(--mask)" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" />
        <path d={line("no_mask")} fill="none" stroke="var(--nomask)" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" />
        {hp && (
          <g>
            <line x1={x(hp.t)} x2={x(hp.t)} y1={PAD.t} y2={H - PAD.b} stroke="var(--ink-3)" stroke-width="1" />
            <circle cx={x(hp.t)} cy={y(hp.mask)} r="5" fill="var(--mask)" stroke="var(--surface)" stroke-width="2" />
            <circle cx={x(hp.t)} cy={y(hp.no_mask)} r="5" fill="var(--nomask)" stroke="var(--surface)" stroke-width="2" />
          </g>
        )}
      </svg>
      {hp && (
        <div class="chart-tip" style={{ left: `clamp(0px, calc(${(x(hp.t) / W) * 100}% - 75px), calc(100% - 160px))`, top: "8px" }}>
          <div class="muted small">{clockTime(hp.t)}</div>
          <div class="row"><span><i class="swatch" style={{ background: "var(--mask)" }} />Masked</span><b class="num">{hp.mask.toFixed(1)}</b></div>
          <div class="row"><span><i class="swatch" style={{ background: "var(--nomask)" }} />Without mask</span><b class="num">{hp.no_mask.toFixed(1)}</b></div>
          <div class="row"><span>All faces</span><b class="num">{hp.faces.toFixed(1)}</b></div>
        </div>
      )}
      <div class="legend">
        <span><i style={{ background: "var(--mask)" }} />Masked faces in view</span>
        <span><i style={{ background: "var(--nomask)" }} />Faces without a mask</span>
      </div>
    </div>
  );
}

function bucket(data: Sample[], n: number): Sample[] {
  const step = data.length / n;
  const out: Sample[] = [];
  for (let i = 0; i < n; i++) {
    const slice = data.slice(Math.floor(i * step), Math.floor((i + 1) * step));
    if (!slice.length) continue;
    const avg = (k: keyof Sample) => slice.reduce((s, x) => s + x[k], 0) / slice.length;
    out.push({ t: slice[0].t, faces: avg("faces"), mask: avg("mask"), no_mask: avg("no_mask") });
  }
  return out;
}
