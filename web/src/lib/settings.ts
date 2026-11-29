import { effect, signal } from "@preact/signals";

export type Privacy = "off" | "unmasked" | "all";
export type Performance = "eco" | "balanced" | "quality";
export type VoiceLang = "en" | "hi" | "both";

export interface Settings {
  theme: "system" | "light" | "dark";
  performance: Performance;
  faceConfidence: number;
  maskThreshold: number;
  uncertainBand: number;
  smoothing: number;
  cropMargin: number;
  mirror: boolean;
  privacy: Privacy;
  showLandmarks: boolean;
  showIds: boolean;
  voice: boolean;
  voiceLang: VoiceLang;
  chime: boolean;
  flash: boolean;
  notify: boolean;
  alertCooldown: number;
  kioskTitle: string;
  kioskThanks: boolean;
  cameraId: string;
}

export const DEFAULTS: Settings = {
  theme: "system",
  performance: "balanced",
  faceConfidence: 0.6,
  maskThreshold: 0.5,
  uncertainBand: 0.15,
  smoothing: 0.35,
  cropMargin: 0.3,
  mirror: true,
  privacy: "off",
  showLandmarks: false,
  showIds: true,
  voice: true,
  voiceLang: "en",
  chime: true,
  flash: true,
  notify: false,
  alertCooldown: 6,
  kioskTitle: "Welcome",
  kioskThanks: true,
  cameraId: "",
};

export const PERF: Record<Performance, { maxSide: number; fps: number; label: string; hint: string }> = {
  eco: { maxSide: 320, fps: 8, label: "Battery saver", hint: "Lowest CPU use. Best for faces close to the camera." },
  balanced: { maxSide: 480, fps: 15, label: "Balanced", hint: "Smooth on most laptops." },
  quality: { maxSide: 640, fps: 30, label: "Best accuracy", hint: "Finds smaller faces further away. Uses more CPU." },
};

const KEY = "maskguard.settings.v2";

function load(): Settings {
  try {
    const raw = localStorage.getItem(KEY);
    if (raw) {
      const s = { ...DEFAULTS, ...JSON.parse(raw) };
      if (!["system", "light", "dark"].includes(s.theme)) s.theme = "system";
      return s;
    }
  } catch {
    /* storage unavailable (private mode) */
  }
  return { ...DEFAULTS };
}

export const settings = signal<Settings>(load());

/** True when the night palette is showing (explicit, or Device mode on a dark system). */
const darkQuery = matchMedia("(prefers-color-scheme: dark)");
export const systemDark = signal(darkQuery.matches);
darkQuery.addEventListener("change", (e) => (systemDark.value = e.matches));
export const isDark = () => settings.value.theme === "dark" || (settings.value.theme === "system" && systemDark.value);

export function update(patch: Partial<Settings>) {
  settings.value = { ...settings.value, ...patch };
}

export function resetSettings() {
  settings.value = { ...DEFAULTS };
}

effect(() => {
  const s = settings.value;
  try {
    localStorage.setItem(KEY, JSON.stringify(s));
  } catch {
    /* ignore */
  }
  const root = document.documentElement;
  root.setAttribute("data-theme", s.theme);
});
