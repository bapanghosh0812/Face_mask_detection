// Voice, sound, flash and desktop-notification alerts.
import { signal } from "@preact/signals";
import { settings, type VoiceLang } from "./settings";

export const MESSAGES = {
  noMask: { en: "Please wear your mask.", hi: "कृपया अपना मास्क पहनें।" },
  uncertain: { en: "Please cover your nose and mouth with your mask.", hi: "कृपया मास्क से नाक और मुँह ढकें।" },
  thanks: { en: "Thank you for wearing a mask.", hi: "मास्क पहनने के लिए धन्यवाद।" },
};

export type MessageKey = keyof typeof MESSAGES;

/** Increments on every visual alert so the UI can play a flash. */
export const flashTick = signal(0);

let audio: AudioContext | null = null;
let lastAlert = 0;

function pickVoice(lang: "en" | "hi") {
  const voices = speechSynthesis.getVoices();
  const want = lang === "hi" ? ["hi-IN", "hi"] : ["en-IN", "en-GB", "en-US", "en"];
  for (const w of want) {
    const v = voices.find((x) => x.lang.toLowerCase().startsWith(w.toLowerCase()));
    if (v) return v;
  }
  return undefined;
}

export function speak(key: MessageKey, lang: VoiceLang = settings.value.voiceLang) {
  if (!("speechSynthesis" in window)) return;
  if (speechSynthesis.speaking || speechSynthesis.pending) speechSynthesis.cancel();
  const langs: ("en" | "hi")[] = lang === "both" ? ["en", "hi"] : [lang];
  for (const l of langs) {
    const u = new SpeechSynthesisUtterance(MESSAGES[key][l]);
    const v = pickVoice(l);
    if (v) u.voice = v;
    u.lang = l === "hi" ? "hi-IN" : "en-IN";
    u.rate = 1;
    speechSynthesis.speak(u);
  }
}

export function chime(kind: "alert" | "ok" = "alert") {
  try {
    audio ??= new AudioContext();
    const notes = kind === "alert" ? [880, 660] : [660, 990];
    notes.forEach((f, i) => {
      const o = audio!.createOscillator();
      const g = audio!.createGain();
      const t = audio!.currentTime + i * 0.16;
      o.type = "sine";
      o.frequency.value = f;
      g.gain.setValueAtTime(0.0001, t);
      g.gain.exponentialRampToValueAtTime(0.25, t + 0.02);
      g.gain.exponentialRampToValueAtTime(0.0001, t + 0.15);
      o.connect(g).connect(audio!.destination);
      o.start(t);
      o.stop(t + 0.16);
    });
  } catch {
    /* audio blocked until the user interacts */
  }
}

export async function enableNotifications(): Promise<boolean> {
  if (!("Notification" in window)) return false;
  if (Notification.permission === "granted") return true;
  return (await Notification.requestPermission()) === "granted";
}

/** Fire the configured alert channels for a person without a mask (rate limited). */
export function alertViolation(personId: number) {
  const s = settings.value;
  const now = performance.now();
  if (now - lastAlert < s.alertCooldown * 1000) return;
  lastAlert = now;
  if (s.flash) flashTick.value++;
  if (s.chime) chime("alert");
  if (s.voice) setTimeout(() => speak("noMask"), s.chime ? 350 : 0);
  if (s.notify && document.hidden && "Notification" in window && Notification.permission === "granted") {
    new Notification("Mask not detected", { body: `Person #${personId} is not wearing a mask.`, tag: "maskguard" });
  }
}
