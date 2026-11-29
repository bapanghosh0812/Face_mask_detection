// Canvas overlay rendering shared by the live monitor, kiosk and photo analyzer.
import type { Label } from "../engine/types";

export const COLOR: Record<Label, string> = { mask: "#1FA39C", no_mask: "#E5536F", uncertain: "#C2861C" };
// Deeper steps behind white label text (>= 4.5:1 contrast).
export const PILL: Record<Label, string> = { mask: "#0B7F79", no_mask: "#C23452", uncertain: "#9A6700" };
export const TEXT: Record<Label, string> = { mask: "Mask", no_mask: "No mask", uncertain: "Check mask" };
const FONT = '"Atkinson Hyperlegible Next Variable", system-ui, sans-serif';

export interface Mark {
  box: [number, number, number, number];
  label: Label;
  pMask: number;
  id?: number;
  landmarks?: [number, number][];
}

const scratch = document.createElement("canvas");
const sctx = scratch.getContext("2d")!;

/** Pixelate a region in place (works in every browser, unlike ctx.filter blur). */
export function pixelate(ctx: CanvasRenderingContext2D, box: number[], pad = 0.15) {
  const [x1, y1, x2, y2] = box;
  const w = x2 - x1, h = y2 - y1;
  const x = Math.max(0, x1 - w * pad), y = Math.max(0, y1 - h * pad);
  const W = Math.min(ctx.canvas.width - x, w * (1 + 2 * pad)), H = Math.min(ctx.canvas.height - y, h * (1 + 2 * pad));
  if (W < 2 || H < 2) return;
  const sw = Math.max(2, Math.round(W / 14)), sh = Math.max(2, Math.round(H / 14));
  scratch.width = sw;
  scratch.height = sh;
  sctx.imageSmoothingEnabled = true;
  sctx.drawImage(ctx.canvas, x, y, W, H, 0, 0, sw, sh);
  ctx.save();
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(scratch, 0, 0, sw, sh, x, y, W, H);
  ctx.restore();
}

export function drawMarks(ctx: CanvasRenderingContext2D, marks: Mark[], opts: { ids?: boolean; landmarks?: boolean } = {}) {
  const u = Math.max(1, Math.max(ctx.canvas.width, ctx.canvas.height) / 900);
  for (const m of marks) {
    const [x1, y1, x2, y2] = m.box;
    const w = x2 - x1, h = y2 - y1;
    const c = COLOR[m.label];
    ctx.save();
    // soft frame
    ctx.strokeStyle = c;
    ctx.globalAlpha = 0.45;
    ctx.lineWidth = 1.5 * u;
    ctx.beginPath();
    ctx.roundRect(x1, y1, w, h, 6 * u);
    ctx.stroke();
    // corner brackets
    ctx.globalAlpha = 1;
    ctx.lineWidth = 3.5 * u;
    ctx.lineCap = "round";
    const L = Math.max(10 * u, Math.min(w, h) * 0.24);
    for (const [px, py, dx, dy] of [[x1, y1, 1, 1], [x2, y1, -1, 1], [x1, y2, 1, -1], [x2, y2, -1, -1]]) {
      ctx.beginPath();
      ctx.moveTo(px + dx * L, py);
      ctx.lineTo(px, py);
      ctx.lineTo(px, py + dy * L);
      ctx.stroke();
    }
    // label pill
    const conf = m.label === "mask" ? m.pMask : m.label === "no_mask" ? 1 - m.pMask : Math.max(m.pMask, 1 - m.pMask);
    const text = `${opts.ids && m.id ? `#${m.id}  ` : ""}${TEXT[m.label]}  ${Math.round(conf * 100)}%`;
    const fs = Math.round(15 * u);
    ctx.font = `650 ${fs}px ${FONT}`;
    const tw = ctx.measureText(text).width;
    const ph = fs + 12 * u, pw = tw + 20 * u;
    let py = y1 - ph - 6 * u;
    if (py < 2) py = y2 + 6 * u + 8 * u;
    ctx.fillStyle = PILL[m.label];
    ctx.beginPath();
    ctx.roundRect(x1, py, pw, ph, ph / 2);
    ctx.fill();
    ctx.fillStyle = "#fff";
    ctx.textBaseline = "middle";
    ctx.fillText(text, x1 + 10 * u, py + ph / 2 + 1);
    // mask-probability meter under the box
    const my = y2 + 6 * u;
    if (py < y2) {
      ctx.globalAlpha = 0.35;
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.roundRect(x1, my, w, 4 * u, 2 * u);
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.fillStyle = COLOR.mask;
      ctx.beginPath();
      ctx.roundRect(x1, my, Math.max(4 * u, w * m.pMask), 4 * u, 2 * u);
      ctx.fill();
    }
    if (opts.landmarks && m.landmarks) {
      ctx.fillStyle = "#fff";
      for (const [lx, ly] of m.landmarks) {
        ctx.beginPath();
        ctx.arc(lx, ly, 2.5 * u, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();
  }
}

/** Square face crop as a small JPEG data URL (for event thumbnails / face chips). */
export function faceThumb(src: CanvasImageSource, box: number[], size = 112, mirrorWidth = 0): string {
  const [x1, y1, x2, y2] = box;
  const side = Math.max(x2 - x1, y2 - y1) * 1.5;
  let cx = (x1 + x2) / 2;
  const cy = (y1 + y2) / 2;
  const c = document.createElement("canvas");
  c.width = c.height = size;
  const g = c.getContext("2d")!;
  g.fillStyle = "#f1f2f4";
  g.fillRect(0, 0, size, size);
  if (mirrorWidth) {
    g.translate(size, 0);
    g.scale(-1, 1);
    cx = mirrorWidth - cx;
  }
  g.drawImage(src, cx - side / 2, cy - side / 2, side, side, 0, 0, size, size);
  return c.toDataURL("image/jpeg", 0.8);
}
