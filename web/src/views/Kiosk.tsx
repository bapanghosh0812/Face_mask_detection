// Entrance mode: a full-screen sign for a shop door, office lobby or clinic reception.
import { useEffect, useRef } from "preact/hooks";
import { CircleHelp, ScanFace, ShieldCheck, ShieldAlert, X } from "lucide-preact";
import { liveError, liveTracks, overall, pipeline, running, starting, summary } from "../engine/pipeline";
import { MESSAGES, chime, speak } from "../lib/alerts";
import { settings } from "../lib/settings";
import { go, pct } from "../lib/util";
import { Logo } from "../components/ui";
import { Stage } from "./Live";

const COPY = {
  empty: { en: "Please step in front of the camera", hi: "कृपया कैमरे के सामने आएँ" },
  mask: { en: MESSAGES.thanks.en.replace(".", ""), hi: MESSAGES.thanks.hi },
  no_mask: { en: MESSAGES.noMask.en.replace(".", ""), hi: MESSAGES.noMask.hi },
  uncertain: { en: "Please cover your nose and mouth", hi: MESSAGES.uncertain.hi },
};

export function Kiosk() {
  const s = overall.value;
  const lang = settings.value.voiceLang;
  const thanked = useRef(new Set<number>());

  useEffect(() => {
    if (!running.value && !starting.value) pipeline.startCamera();
    document.documentElement.requestFullscreen?.().catch(() => {});
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && exit();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // Thank each newly confirmed masked person once.
  useEffect(() => {
    if (!settings.value.kioskThanks || s !== "mask") return;
    const fresh = liveTracks.value.filter((t) => t.label === "mask" && t.hits >= 4 && !thanked.current.has(t.id));
    if (!fresh.length) return;
    fresh.forEach((t) => thanked.current.add(t.id));
    if (settings.value.chime) chime("ok");
    if (settings.value.voice) setTimeout(() => speak("thanks"), 300);
  }, [s, liveTracks.value]);

  const exit = () => {
    if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
    go("live");
  };

  const Icon = s === "mask" ? ShieldCheck : s === "no_mask" ? ShieldAlert : s === "uncertain" ? CircleHelp : ScanFace;
  const text = COPY[s];
  const primary = lang === "hi" ? text.hi : text.en;
  const secondary = lang === "both" ? text.hi : lang === "hi" ? text.en : null;
  const sum = summary.value;

  return (
    <div class="kiosk" data-s={s}>
      <div class="kiosk-top">
        <div class="title"><Logo size={40} />{settings.value.kioskTitle}</div>
        <button class="btn" onClick={exit} aria-label="Exit entrance mode"><X size={18} />Exit</button>
      </div>
      <div class="kiosk-body">
        <div class="kiosk-msg" role="status" aria-live="assertive">
          <div class="kiosk-icon"><Icon size={64} /></div>
          <p class={`big${lang === "hi" ? " deva" : ""}`}>{primary}</p>
          {secondary && <p class={lang === "hi" ? "alt" : "alt deva"} style={lang === "hi" ? { fontFamily: "var(--font)" } : undefined}>{secondary}</p>}
          {liveError.value && (
            <div class="kiosk-err" role="alert">
              <span>{liveError.value}</span>
              <button class="btn sm" onClick={() => pipeline.startCamera()}>Try the camera again</button>
            </div>
          )}
        </div>
        <div class="kiosk-cam"><Stage compact /></div>
      </div>
      <div class="kiosk-foot">
        <div><b>{sum.uniquePeople}</b>visitors checked</div>
        <div><b>{pct(sum.compliance)}</b>wore a mask</div>
        <div style={{ marginLeft: "auto", opacity: 0.8, alignSelf: "end" }}>Video is processed on this device and never uploaded.</div>
      </div>
    </div>
  );
}
