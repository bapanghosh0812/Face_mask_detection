import { Volume2 } from "lucide-preact";
import { engineInfo, engineStatus } from "../engine/client";
import { enableNotifications, speak } from "../lib/alerts";
import { PERF, resetSettings, settings, update, type Performance, type Privacy, type VoiceLang } from "../lib/settings";
import { serverConfig, SOURCE_URL, toast } from "../lib/util";
import { Range, Seg, Switch } from "../components/ui";

function Row({ title, desc, children }: { title: string; desc?: string; children: preact.ComponentChildren }) {
  return (
    <div class="row-set">
      <div>
        <div style={{ fontWeight: 650 }}>{title}</div>
        {desc && <div class="desc">{desc}</div>}
      </div>
      <div>{children}</div>
    </div>
  );
}

const pctFmt = (v: number) => `${Math.round(v * 100)}%`;

export function Settings() {
  const s = settings.value;
  const info = engineInfo.value;
  const cfg = serverConfig.value;
  return (
    <>
      <div class="page-head">
        <div>
          <h1>Settings</h1>
          <p class="page-sub">Saved on this device automatically.</p>
        </div>
        <button class="btn ghost" onClick={() => { resetSettings(); toast("Settings restored to defaults"); }}>Restore defaults</button>
      </div>
      <div class="settings">
        <section class="group" aria-labelledby="g-speed">
          <header><h2 id="g-speed">Speed and accuracy</h2><p>Pick what suits your computer. You can change it while the camera runs.</p></header>
          <div class="perf-cards">
            {(Object.keys(PERF) as Performance[]).map((k) => (
              <button class="perf-card" aria-pressed={s.performance === k} onClick={() => update({ performance: k })}>
                <b>{PERF[k].label}</b>
                <span>{PERF[k].hint}</span>
                <span class="num">Up to {PERF[k].fps} checks per second</span>
              </button>
            ))}
          </div>
        </section>

        <section class="group" aria-labelledby="g-ai">
          <header><h2 id="g-ai">Detection</h2><p>Fine-tune how strict the AI is.</p></header>
          <Row title="Face detection confidence" desc="Lower finds more faces (including far or turned ones) but may pick up false faces.">
            <Range label="Face detection confidence" value={s.faceConfidence} min={0.3} max={0.95} step={0.05} format={pctFmt} onChange={(v) => update({ faceConfidence: v })} />
          </Row>
          <Row title="Mask decision point" desc="Mask probability needed to count as wearing a mask. Raise it to be stricter.">
            <Range label="Mask decision point" value={s.maskThreshold} min={0.2} max={0.8} step={0.05} format={pctFmt} onChange={(v) => update({ maskThreshold: v })} />
          </Row>
          <Row title="Uncertain zone" desc="Scores this close to the decision point show as 'Check mask' instead of a firm answer.">
            <Range label="Uncertain zone" value={s.uncertainBand} min={0} max={0.3} step={0.05} format={(v) => `±${Math.round(v * 100)}%`} onChange={(v) => update({ uncertainBand: v })} />
          </Row>
          <Row title="Stability" desc="Higher values react faster; lower values flicker less.">
            <Range label="Stability" value={s.smoothing} min={0.1} max={1} step={0.05} format={pctFmt} onChange={(v) => update({ smoothing: v })} />
          </Row>
        </section>

        <section class="group" aria-labelledby="g-alerts">
          <header><h2 id="g-alerts">Alerts</h2><p>What happens when someone without a mask is seen. Each person triggers one alert.</p></header>
          <Row title="Voice reminder" desc="Speaks a polite reminder through the speakers.">
            <div style={{ display: "flex", gap: "10px", alignItems: "center" }}>
              <button class="btn sm ghost" onClick={() => speak("noMask")}><Volume2 size={15} />Test</button>
              <Switch label="Voice reminder" checked={s.voice} onChange={(v) => update({ voice: v })} />
            </div>
          </Row>
          <Row title="Language" desc="Used for voice reminders and Entrance mode.">
            <Seg<VoiceLang> label="Language" value={s.voiceLang} onChange={(v) => update({ voiceLang: v })} options={[
              { value: "en", label: "English" }, { value: "hi", label: <span class="deva">हिन्दी</span> }, { value: "both", label: "Both" },
            ]} />
          </Row>
          <Row title="Sound"><Switch label="Sound" checked={s.chime} onChange={(v) => update({ chime: v })} /></Row>
          <Row title="Flash the video border"><Switch label="Flash the video border" checked={s.flash} onChange={(v) => update({ flash: v })} /></Row>
          <Row title="Desktop notification" desc="Shows a notification when this tab is in the background.">
            <Switch label="Desktop notification" checked={s.notify} onChange={async (v) => {
              if (v && !(await enableNotifications())) return toast("Notifications are blocked in your browser settings.", "bad");
              update({ notify: v });
            }} />
          </Row>
          <Row title="Minimum time between alerts">
            <Range label="Minimum time between alerts" value={s.alertCooldown} min={2} max={30} step={1} format={(v) => `${v}s`} onChange={(v) => update({ alertCooldown: v })} />
          </Row>
        </section>

        <section class="group" aria-labelledby="g-privacy">
          <header><h2 id="g-privacy">Privacy and display</h2></header>
          <Row title="Blur faces" desc="Pixelates faces on screen, in snapshots and in recordings. Alert thumbnails are skipped while blur is on.">
            <Seg<Privacy> label="Blur faces" value={s.privacy} onChange={(v) => update({ privacy: v })} options={[
              { value: "off", label: "Off" }, { value: "unmasked", label: "Unmasked only" }, { value: "all", label: "Everyone" },
            ]} />
          </Row>
          <Row title="Mirror the camera" desc="Feels natural when people see themselves."><Switch label="Mirror the camera" checked={s.mirror} onChange={(v) => update({ mirror: v })} /></Row>
          <Row title="Show person numbers"><Switch label="Show person numbers" checked={s.showIds} onChange={(v) => update({ showIds: v })} /></Row>
          <Row title="Show face landmarks" desc="Eyes, nose and mouth points the AI found."><Switch label="Show face landmarks" checked={s.showLandmarks} onChange={(v) => update({ showLandmarks: v })} /></Row>
          <Row title="Theme" desc="Device follows your computer or phone setting.">
            <Seg label="Theme" value={s.theme} onChange={(v) => update({ theme: v })} options={[
              { value: "system", label: "Device" }, { value: "light", label: "Day" }, { value: "dark", label: "Night" },
            ]} />
          </Row>
        </section>

        <section class="group" aria-labelledby="g-kiosk">
          <header><h2 id="g-kiosk">Entrance mode</h2><p>A full-screen sign for a door or reception desk.</p></header>
          <Row title="Heading" desc="For example, your shop or office name.">
            <input class="text-in" value={s.kioskTitle} maxLength={40} aria-label="Entrance mode heading" onInput={(e) => update({ kioskTitle: (e.target as HTMLInputElement).value })} />
          </Row>
          <Row title="Thank people who wear a mask" desc="Plays a short thank-you when a masked person arrives.">
            <Switch label="Thank people who wear a mask" checked={s.kioskThanks} onChange={(v) => update({ kioskThanks: v })} />
          </Row>
        </section>

        <section class="group" aria-labelledby="g-sys">
          <header><h2 id="g-sys">About this device</h2></header>
          <Row title="AI engine" desc="ONNX Runtime WebAssembly. Face finder: YuNet. Mask checker: MobileNetV2.">
            <span class="pill"><i class="dot" />{engineStatus.value === "ready" ? `Ready in ${info?.loadMs} ms, ${info?.threads} ${info?.threads === 1 ? "thread" : "threads"}` : engineStatus.value}</span>
          </Row>
          <Row title="Multi-threading" desc="Needs the page to be served with isolation headers (the included server does this).">
            <span class="pill">{self.crossOriginIsolated ? "On" : "Off"}</span>
          </Row>
          <Row title="Python server" desc={cfg.server ? `Connected, version ${cfg.version}.` : "Not connected. The app runs fully in the browser."}>
            <span class={`pill ${cfg.server ? "ok" : ""}`}><i class="dot" />{cfg.server ? "Connected" : "Browser only"}</span>
          </Row>
          <Row title="Written AI reports" desc={cfg.ai_enabled ? `Using ${cfg.ai_model}.` : "Add an API key to the .env file and restart the server."}>
            <span class={`pill ${cfg.ai_enabled ? "ok" : ""}`}><i class="dot" />{cfg.ai_enabled ? "On" : "Off"}</span>
          </Row>
          <Row title="Made by Bapan Ghosh" desc="Open source under the MIT License.">
            <a class="btn sm" href={SOURCE_URL} target="_blank" rel="noopener">Source code on GitHub</a>
          </Row>
          <div class="keys" aria-label="Keyboard shortcuts">
            <kbd>Space</kbd><span>Start or stop the camera</span>
            <kbd>S</kbd><span>Save a snapshot</span>
            <kbd>R</kbd><span>Start or stop recording</span>
            <kbd>B</kbd><span>Change face blur</span>
            <kbd>M</kbd><span>Mirror the camera</span>
            <kbd>K</kbd><span>Entrance mode (Esc to exit)</span>
            <kbd>1</kbd><span>to <kbd>4</kbd> switch pages</span>
          </div>
        </section>
      </div>
    </>
  );
}
