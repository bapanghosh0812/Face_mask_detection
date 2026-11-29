import type { ComponentChildren } from "preact";
import { toasts } from "../lib/util";

export function Logo({ size = 34 }: { size?: number }) {
  // A surgical mask: body, three pleats, ear loops.
  return (
    <svg width={size} height={size} viewBox="0 0 48 48" fill="none" aria-hidden="true">
      <path d="M9 17c-4 0-6 3-6 7s2 7 6 7M39 17c4 0 6 3 6 7s-2 7-6 7" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" />
      <path d="M9 15.5c5-2.5 10-3.5 15-3.5s10 1 15 3.5v15.5c-4 4-9.5 6-15 6s-11-2-15-6z" fill="currentColor" />
      <path d="M14 20.5h20M13.5 25.5h21M15 30.5h18" stroke="var(--bg)" stroke-width="2.2" stroke-linecap="round" opacity=".85" />
    </svg>
  );
}

export function Switch({ checked, onChange, label }: { checked: boolean; onChange: (v: boolean) => void; label: string }) {
  return (
    <label class="switch">
      <input type="checkbox" role="switch" checked={checked} aria-label={label} onChange={(e) => onChange((e.target as HTMLInputElement).checked)} />
      <i />
    </label>
  );
}

export function Range(p: { value: number; min: number; max: number; step: number; label: string; format?: (v: number) => string; onChange: (v: number) => void }) {
  return (
    <div class="range">
      <input type="range" min={p.min} max={p.max} step={p.step} value={p.value} aria-label={p.label}
        onInput={(e) => p.onChange(Number((e.target as HTMLInputElement).value))} />
      <output>{p.format ? p.format(p.value) : p.value}</output>
    </div>
  );
}

export function Seg<T extends string>(p: { value: T; options: { value: T; label: ComponentChildren; title?: string }[]; onChange: (v: T) => void; label: string }) {
  return (
    <div class="seg" role="group" aria-label={p.label}>
      {p.options.map((o) => (
        <button type="button" aria-pressed={o.value === p.value} title={o.title} onClick={() => p.onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Toasts() {
  return (
    <div class="toasts" role="status" aria-live="polite">
      {toasts.value.map((t) => (
        <div key={t.id} class={`toast ${t.tone}`}>
          <i />
          {t.text}
        </div>
      ))}
    </div>
  );
}

/** Minimal, safe Markdown (headings, bold, bullets, paragraphs) for AI output. */
export function Markdown({ text }: { text: string }) {
  const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const inline = (s: string) => esc(s).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/`(.+?)`/g, "<code>$1</code>");
  const html: string[] = [];
  let list = false;
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trimEnd();
    const bullet = /^\s*[-*•]\s+(.*)$/.exec(line);
    if (bullet) {
      if (!list) html.push("<ul>");
      list = true;
      html.push(`<li>${inline(bullet[1])}</li>`);
      continue;
    }
    if (list) {
      html.push("</ul>");
      list = false;
    }
    const h = /^#{1,4}\s+(.*)$/.exec(line);
    if (h) html.push(`<h4>${inline(h[1])}</h4>`);
    else if (/^\*\*[^*]+\*\*:?$/.test(line.trim())) html.push(`<h4>${inline(line.replace(/\*\*/g, "").replace(/:$/, ""))}</h4>`);
    else if (line.trim()) html.push(`<p>${inline(line)}</p>`);
  }
  if (list) html.push("</ul>");
  return <div class="ai-out" dangerouslySetInnerHTML={{ __html: html.join("") }} />;
}
