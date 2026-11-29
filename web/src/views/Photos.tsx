import { useEffect, useRef, useState } from "preact/hooks";
import { Download, ImagePlus, Images, Trash2 } from "lucide-preact";
import { infer } from "../engine/client";
import { classify } from "../engine/tracker";
import type { Label, RawFace } from "../engine/types";
import { COLOR, TEXT, drawMarks, faceThumb, pixelate } from "../lib/draw";
import { PERF, settings } from "../lib/settings";
import { download, pct, stamp, toast } from "../lib/util";
import { SegmentBar } from "../components/charts";

interface PhotoResult {
  id: number;
  name: string;
  bitmap: ImageBitmap;
  faces: (RawFace & { label: Label; thumb: string })[];
  ms: number;
}

let pid = 0;
const SAMPLES = ["samples/no-mask.jpg", "samples/mask.jpg", "samples/group.jpg"];

async function analyze(blob: Blob, name: string): Promise<PhotoResult> {
  const bitmap = await createImageBitmap(blob);
  const s = settings.value;
  const copy = await createImageBitmap(bitmap); // the worker takes ownership of its copy
  const res = await infer(copy, { maxSide: Math.max(PERF.quality.maxSide, 960), faceConfidence: s.faceConfidence, cropMargin: s.cropMargin });
  const faces = [...res.faces].sort((a, b) => a.box[0] - b.box[0]).map((f) => ({
    ...f,
    label: classify(f.pMask, s.maskThreshold, s.uncertainBand),
    thumb: faceThumb(bitmap, f.box, 160),
  }));
  return { id: ++pid, name, bitmap, faces, ms: res.timings.total };
}

function ResultCard({ r, onRemove }: { r: PhotoResult; onRemove: () => void }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const privacy = settings.value.privacy;
  useEffect(() => {
    const c = ref.current!;
    const scale = Math.min(1, 1600 / Math.max(r.bitmap.width, r.bitmap.height));
    c.width = Math.round(r.bitmap.width * scale);
    c.height = Math.round(r.bitmap.height * scale);
    const ctx = c.getContext("2d")!;
    ctx.drawImage(r.bitmap, 0, 0, c.width, c.height);
    const marks = r.faces.map((f, i) => ({
      box: f.box.map((v) => v * scale) as [number, number, number, number], label: f.label, pMask: f.pMask, id: i + 1,
    }));
    for (const m of marks) if (privacy === "all" || (privacy === "unmasked" && m.label === "no_mask")) pixelate(ctx, m.box);
    drawMarks(ctx, marks, { ids: true });
  }, [r, privacy]);

  const count = (l: Label) => r.faces.filter((f) => f.label === l).length;
  const save = () => ref.current!.toBlob((b) => b && download(b, `${r.name.replace(/\.[^.]+$/, "")}-maskguard.jpg`), "image/jpeg", 0.92);

  return (
    <article class="result">
      <div class="result-img"><canvas ref={ref} role="img" aria-label={`${r.name}: ${r.faces.length} faces`} /></div>
      <div class="result-side">
        <div>
          <h3 style={{ wordBreak: "break-all" }}>{r.name}</h3>
          <p class="muted small">{r.faces.length} {r.faces.length === 1 ? "face" : "faces"} found in {Math.round(r.ms)} ms</p>
        </div>
        {r.faces.length ? (
          <>
            <SegmentBar label="Faces" parts={[
              { key: "mask", value: count("mask") }, { key: "no_mask", value: count("no_mask") }, { key: "uncertain", value: count("uncertain") },
            ]} />
            <div class="faces">
              {r.faces.map((f, i) => (
                <div class="face" key={i}>
                  {privacy === "off" ? (
                    <img src={f.thumb} alt={`Face ${i + 1}: ${TEXT[f.label]}`} style={{ borderColor: COLOR[f.label] }} />
                  ) : (
                    <div aria-hidden="true" style={{ aspectRatio: "1", borderRadius: "10px", border: `3px solid ${COLOR[f.label]}`, background: "var(--surface-2)" }} />
                  )}
                  <b><i class="swatch" style={{ background: COLOR[f.label] }} />#{i + 1} {TEXT[f.label]}</b>
                  <span class="muted num">Mask {Math.round(f.pMask * 100)}%</span>
                </div>
              ))}
            </div>
          </>
        ) : (
          <p class="empty-note">No faces found. Try a clearer, front-facing photo, or lower the face confidence in Settings.</p>
        )}
        <div style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}>
          <button class="btn sm" onClick={save}><Download size={15} />Save image</button>
          <button class="btn sm ghost" onClick={onRemove}><Trash2 size={15} />Remove</button>
        </div>
      </div>
    </article>
  );
}

export function Photos() {
  const [results, setResults] = useState<PhotoResult[]>([]);
  const [busy, setBusy] = useState(0);
  const [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  const add = async (items: { blob: Blob; name: string }[]) => {
    const imgs = items.filter((i) => i.blob.type.startsWith("image/"));
    if (!imgs.length) return toast("Those files aren't images. Use JPG, PNG or WebP.", "bad");
    setBusy((b) => b + imgs.length);
    for (const it of imgs) {
      try {
        const r = await analyze(it.blob, it.name);
        setResults((rs) => [r, ...rs]);
      } catch (e) {
        toast(`Couldn't read ${it.name}: ${(e as Error).message}`, "bad");
      } finally {
        setBusy((b) => b - 1);
      }
    }
  };

  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const files = [...(e.clipboardData?.files || [])];
      if (files.length) add(files.map((f, i) => ({ blob: f, name: f.name || `pasted-${i + 1}.png` })));
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, []);

  const samples = async () => {
    const items = await Promise.all(SAMPLES.map(async (u) => ({ blob: await fetch(u).then((r) => r.blob()), name: u.split("/").pop()! })));
    add(items);
  };

  const all = results.flatMap((r) => r.faces);
  const masked = all.filter((f) => f.label === "mask").length;
  const unmasked = all.filter((f) => f.label === "no_mask").length;
  const exportJson = () => download(JSON.stringify(results.map((r) => ({
    file: r.name, faces: r.faces.map(({ thumb: _t, ...f }) => ({ ...f, pMask: Math.round(f.pMask * 1000) / 1000 })),
  })), null, 2), `maskguard-photos-${stamp()}.json`, "application/json");

  return (
    <>
      <div class="page-head">
        <div>
          <h1>Photo check</h1>
          <p class="page-sub">Check group photos, ID pictures or CCTV stills. Nothing is uploaded.</p>
        </div>
        <div class="actions" style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}>
          <button class="btn" onClick={samples}><Images size={17} />Try sample photos</button>
          {results.length > 0 && <button class="btn" onClick={exportJson}><Download size={17} />Export results</button>}
          {results.length > 0 && <button class="btn ghost" onClick={() => setResults([])}><Trash2 size={17} />Clear</button>}
        </div>
      </div>

      <div class={`drop${over ? " over" : ""}${results.length ? " compact" : ""}`} role="button" tabIndex={0}
        onClick={() => input.current?.click()}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); add([...(e.dataTransfer?.files || [])].map((f) => ({ blob: f, name: f.name }))); }}>
        <div class="ico"><ImagePlus size={26} /></div>
        <div>
          <h2>{busy ? `Checking ${busy} ${busy === 1 ? "photo" : "photos"}…` : "Drop photos here"}</h2>
          {!results.length && <p class="muted">or click to choose files. You can also paste an image with Ctrl+V.</p>}
        </div>
      </div>
      <input ref={input} type="file" accept="image/*" multiple hidden
        onChange={(e) => { const fs = [...((e.target as HTMLInputElement).files || [])]; add(fs.map((f) => ({ blob: f, name: f.name }))); (e.target as HTMLInputElement).value = ""; }} />

      {results.length > 0 && (
        <section class="panel" style={{ marginTop: "18px", display: "flex", flexWrap: "wrap", gap: "12px 32px", alignItems: "center" }}>
          <div><Images size={18} style={{ display: "inline", verticalAlign: "-3px", marginRight: "6px" }} /><b class="num">{results.length}</b> photos</div>
          <div><b class="num">{all.length}</b> faces</div>
          <div><b class="num">{masked}</b> with a mask</div>
          <div><b class="num">{unmasked}</b> without</div>
          <div>Compliance <b class="num">{pct(masked + unmasked ? (masked / (masked + unmasked)) * 100 : null)}</b></div>
        </section>
      )}
      <div class="results">
        {results.map((r) => <ResultCard key={r.id} r={r} onRemove={() => setResults((rs) => rs.filter((x) => x.id !== r.id))} />)}
      </div>
    </>
  );
}
