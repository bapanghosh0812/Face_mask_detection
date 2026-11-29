import { useEffect } from "preact/hooks";
import { BarChart3, Code2, Images, Moon, ScanFace, Settings as Cog, Sun } from "lucide-preact";
import { pipeline, running } from "./engine/pipeline";
import { isDark, settings, update, type Privacy } from "./lib/settings";
import { go, route, SOURCE_URL, type Route } from "./lib/util";
import { Logo, Toasts } from "./components/ui";
import { Live } from "./views/Live";
import { Kiosk } from "./views/Kiosk";
import { Photos } from "./views/Photos";
import { Insights } from "./views/Insights";
import { Settings } from "./views/Settings";

const NAV: { id: Route; label: string; Icon: typeof ScanFace }[] = [
  { id: "live", label: "Live", Icon: ScanFace },
  { id: "photos", label: "Photos", Icon: Images },
  { id: "insights", label: "Insights", Icon: BarChart3 },
  { id: "settings", label: "Settings", Icon: Cog },
];

const PRIVACY: Privacy[] = ["off", "unmasked", "all"];

function useShortcuts() {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement;
      if (e.ctrlKey || e.metaKey || e.altKey || /input|textarea|select/i.test(el.tagName) || el.isContentEditable) return;
      const k = e.key.toLowerCase();
      const n = Number(k);
      if (n >= 1 && n <= NAV.length) return go(NAV[n - 1].id);
      if (k === "k") return go("kiosk");
      if (k === "m") return update({ mirror: !settings.value.mirror });
      if (k === "b") return update({ privacy: PRIVACY[(PRIVACY.indexOf(settings.value.privacy) + 1) % 3] });
      if (route.value !== "live") return;
      if (k === " " && el.tagName !== "BUTTON") {
        e.preventDefault();
        running.value ? pipeline.stop() : pipeline.startCamera();
      } else if (k === "s" && running.value) pipeline.snapshot();
      else if (k === "r" && running.value) pipeline.toggleRecording();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
}

export function App() {
  useShortcuts();
  const r = route.value;
  if (r === "kiosk") return (<><Kiosk /><Toasts /></>);
  const dark = isDark();
  const View = { live: Live, photos: Photos, insights: Insights, settings: Settings }[r];
  return (
    <div class="shell">
      <nav class="rail" aria-label="Main">
        <a class="brand" href="#/live" aria-label="MaskGuard home"><Logo size={40} /></a>
        {NAV.map(({ id, label, Icon }) => (
          <a key={id} class="nav-btn" href={`#/${id}`} aria-current={r === id ? "page" : undefined}>
            <Icon size={22} />
            {label}
          </a>
        ))}
        <div class="rail-foot">
          <a class="btn icon ghost" href={SOURCE_URL} target="_blank" rel="noopener" aria-label="Source code on GitHub" title="Source code on GitHub"><Code2 size={19} /></a>
          <button class="btn icon ghost" aria-label={dark ? "Switch to day theme" : "Switch to night theme"} title={dark ? "Day theme" : "Night theme"} onClick={() => update({ theme: dark ? "light" : "dark" })}>
            {dark ? <Sun size={19} /> : <Moon size={19} />}
          </button>
        </div>
      </nav>
      <main class="main" id="main">
        <View />
      </main>
      <Toasts />
    </div>
  );
}
