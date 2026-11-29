import { signal } from "@preact/signals";

export function download(data: Blob | string, filename: string, type = "application/octet-stream") {
  const blob = typeof data === "string" ? new Blob([data], { type }) : data;
  const url = URL.createObjectURL(blob);
  const a = Object.assign(document.createElement("a"), { href: url, download: filename });
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

export const stamp = () => new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");

export function duration(s: number) {
  s = Math.max(0, Math.round(s));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return h ? `${h}h ${m}m` : m ? `${m}m ${sec}s` : `${sec}s`;
}

export const clockTime = (t: number) =>
  new Date(t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });

export const SOURCE_URL = "https://github.com/bapanghosh0812/Face_mask_detection";

export const pct = (v: number | null | undefined) => (v === null || v === undefined ? "–" : `${Math.round(v)}%`);

// ------------------------------------------------------------------ toasts
export interface Toast {
  id: number;
  text: string;
  tone: "info" | "good" | "bad";
}
export const toasts = signal<Toast[]>([]);
let tid = 0;
export function toast(text: string, tone: Toast["tone"] = "info") {
  const id = ++tid;
  toasts.value = [...toasts.value.slice(-3), { id, text, tone }];
  setTimeout(() => (toasts.value = toasts.value.filter((t) => t.id !== id)), 3600);
}

// ------------------------------------------------------------------ router
export type Route = "live" | "photos" | "insights" | "settings" | "kiosk";
const ROUTES: Route[] = ["live", "photos", "insights", "settings", "kiosk"];
const parse = (): Route => {
  const r = location.hash.replace(/^#\/?/, "") as Route;
  return ROUTES.includes(r) ? r : "live";
};
export const route = signal<Route>(parse());
window.addEventListener("hashchange", () => (route.value = parse()));
export const go = (r: Route) => (location.hash = `/${r}`);

// ------------------------------------------------------------ server probe
export interface ServerConfig {
  server: boolean;
  ai_enabled: boolean;
  ai_model?: string | null;
  version?: string;
}
export const serverConfig = signal<ServerConfig>({ server: false, ai_enabled: false });
export async function probeServer() {
  try {
    const r = await fetch("api/config", { headers: { accept: "application/json" } });
    if (r.ok && r.headers.get("content-type")?.includes("json")) serverConfig.value = await r.json();
  } catch {
    /* static hosting: no server, everything runs in the browser */
  }
}
