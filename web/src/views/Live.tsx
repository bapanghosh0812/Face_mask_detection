import { useEffect, useRef, useState } from "preact/hooks";
import {
  Camera, CircleDot, DoorOpen, FileVideo, FlipHorizontal2, Maximize, MonitorUp, Play, RotateCcw, ShieldCheck, Square,
  UserCheck, UserX, Users, CircleHelp, ScanFace,
} from "lucide-preact";
import { engineInfo, engineProgress, engineStatus } from "../engine/client";
import {
  cameras, fileProgress, fps, latency, liveError, liveTracks, overall, pipeline, recording, running, sourceKind,
  sourceName, starting, summary, sessionVersion, type SourceKind,
} from "../engine/pipeline";
import { flashTick } from "../lib/alerts";
import { COLOR, TEXT } from "../lib/draw";
import { settings, update, type Privacy } from "../lib/settings";
import { go, pct } from "../lib/util";
import { SegmentBar } from "../components/charts";
import { Seg } from "../components/ui";

export function Stage({ compact = false }: { compact?: boolean }) {
  const host = useRef<HTMLDivElement>(null);
  useEffect(() => {
    host.current?.prepend(pipeline.canvas);
  }, []);
  return <div ref={host} class="stage-view" style={compact ? { aspectRatio: "auto", height: "100%" } : undefined} />;
}

function EmptyStage() {
  const fileInput = useRef<HTMLInputElement>(null);
  const loading = starting.value || engineStatus.value === "loading";
  return (
    <div class="stage-empty pleats">
      <div class="inner">
        {loading ? (
          <>
            <ScanFace size={44} />
            <h2>{engineStatus.value === "loading" ? "Loading the AI models" : "Starting"}</h2>
            <div class="progress" role="progressbar" aria-valuenow={Math.round(engineProgress.value * 100)}>
              <i style={{ width: `${Math.round(engineProgress.value * 100)}%` }} />
            </div>
            <p class="small">About 8 MB on the first visit. After that it loads instantly, even offline.</p>
          </>
        ) : (
          <>
            <ShieldCheck size={44} color="var(--brand)" />
            <h2>Check masks in real time</h2>
            <p>Video stays on this device. Faces are detected and checked right here in your browser.</p>
            {liveError.value && <p class="err" role="alert">{liveError.value}</p>}
            <div class="row">
              <button class="btn primary" onClick={() => pipeline.startCamera()}><Camera size={18} />Start camera</button>
              <button class="btn" onClick={() => fileInput.current?.click()}><FileVideo size={18} />Analyze a video</button>
              {"getDisplayMedia" in (navigator.mediaDevices || {}) && (
                <button class="btn" onClick={() => pipeline.startScreen()} title="Analyze a CCTV app, video call or any window"><MonitorUp size={18} />Share a screen</button>
              )}
            </div>
            <input ref={fileInput} type="file" accept="video/*" hidden
              onChange={(e) => { const f = (e.target as HTMLInputElement).files?.[0]; if (f) pipeline.startFile(f); }} />
          </>
        )}
      </div>
    </div>
  );
}

function StatusBlock() {
  const s = overall.value;
  const tracks = liveTracks.value;
  const n = tracks.length;
  const bad = tracks.filter((t) => t.label === "no_mask").length;
  const copy: Record<typeof s, [string, string]> = {
    empty: ["No one in view", running.value ? "Waiting for a face" : "Start a source to begin"],
    mask: [n === 1 ? "Mask on" : "Everyone is masked", `${n} ${n === 1 ? "person" : "people"} in view`],
    no_mask: [bad === 1 ? "1 person without a mask" : `${bad} people without a mask`, `${n} in view`],
    uncertain: ["Check mask position", "A mask may be below the nose"],
  };
  const Icon = s === "mask" ? UserCheck : s === "no_mask" ? UserX : s === "uncertain" ? CircleHelp : Users;
  return (
    <div class="status" data-s={s} role="status" aria-live="polite">
      <div class="ico"><Icon size={26} /></div>
      <strong>{copy[s][0]}</strong>
      <span>{copy[s][1]}</span>
    </div>
  );
}

function Inspector() {
  sessionVersion.value; // re-render on session changes
  const sum = summary.value;
  const events = pipeline.session.events.slice(-8).reverse();
  return (
    <aside class="inspector">
      <StatusBlock />
      <section class="panel">
        <div class="panel-head"><h3>In view now</h3><span class="muted small num">{liveTracks.value.length}</span></div>
        {liveTracks.value.length ? (
          <ul class="people">
            {liveTracks.value.map((t) => (
              <li key={t.id}>
                <i class="swatch" style={{ background: COLOR[t.label] }} />
                <span>{settings.value.showIds ? `#${t.id}` : ""}</span>
                <span>
                  {TEXT[t.label]}
                  <div class="meter" style={{ marginTop: "5px" }} title={`Mask probability ${Math.round(t.pMask * 100)}%`}>
                    <i style={{ width: `${t.pMask * 100}%`, background: "var(--mask)" }} />
                  </div>
                </span>
                <b class="num" title="How sure the AI is">{Math.round((t.label === "no_mask" ? 1 - t.pMask : t.label === "mask" ? t.pMask : Math.max(t.pMask, 1 - t.pMask)) * 100)}%</b>
              </li>
            ))}
          </ul>
        ) : (
          <p class="empty-note">Faces appear here with their mask probability.</p>
        )}
      </section>
      <section class="panel">
        <div class="panel-head">
          <h3>This session</h3>
          <button class="btn sm ghost" onClick={() => go("insights")}>Open insights</button>
        </div>
        <SegmentBar label="People seen" parts={[
          { key: "mask", value: sum.masked }, { key: "no_mask", value: sum.unmasked }, { key: "uncertain", value: sum.uncertain },
        ]} />
        <dl class="kv" style={{ marginTop: "14px" }}>
          <dt>People seen</dt><dd>{sum.uniquePeople}</dd>
          <dt>Compliance</dt><dd>{pct(sum.compliance)}</dd>
          <dt>Alerts raised</dt><dd>{sum.violations}</dd>
        </dl>
      </section>
      {events.length > 0 && (
        <section class="panel">
          <div class="panel-head"><h3>Recent alerts</h3></div>
          <div class="thumbs">
            {events.map((e) => (
              <div class="thumb" key={e.time + "-" + e.trackId}>
                {e.thumbnail ? <img src={e.thumbnail} alt={`Person ${e.trackId} without a mask`} /> : null}
                <span>#{e.trackId}</span>
              </div>
            ))}
          </div>
        </section>
      )}
    </aside>
  );
}

export function Live() {
  const [flash, setFlash] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!flashTick.value) return;
    setFlash(false);
    const r = requestAnimationFrame(() => setFlash(true));
    const t = setTimeout(() => setFlash(false), 900);
    return () => { cancelAnimationFrame(r); clearTimeout(t); };
  }, [flashTick.value]);

  const s = settings.value;
  const isOn = running.value;
  const switchSource = (k: SourceKind) => {
    if (k === "camera") pipeline.startCamera();
    else if (k === "screen") pipeline.startScreen();
    else fileInput.current?.click();
  };

  return (
    <>
      <div class="page-head">
        <div>
          <h1>Live monitor</h1>
          <p class="page-sub">{isOn ? sourceName.value : "Camera, video file or a shared screen"}</p>
        </div>
        <div class="pills">
          <span class={`pill ${engineStatus.value === "ready" ? "ok" : engineStatus.value === "error" ? "bad" : ""}`}>
            <i class="dot" />
            {engineStatus.value === "ready" ? `On-device AI ready${engineInfo.value && engineInfo.value.threads > 1 ? ", multi-threaded" : ""}` : engineStatus.value === "loading" ? "Loading AI" : engineStatus.value === "error" ? "AI failed to load" : "AI loads when you start"}
          </span>
          {isOn && <span class="pill num">{Math.round(fps.value)} fps</span>}
          {isOn && <span class="pill num">{Math.round(latency.value)} ms</span>}
        </div>
        <button class="btn" onClick={() => go("kiosk")} title="Full-screen entrance display (K)"><DoorOpen size={18} />Entrance mode</button>
      </div>

      <div class="live-grid">
        <section class="stage" ref={stageRef}>
          <div style={{ position: "relative" }}>
            <Stage />
            {!isOn && <EmptyStage />}
            {isOn && (
              <div class="stage-overlay">
                <div class="stage-chips">
                  {recording.value && <span class="chip rec"><i class="dot" />Recording</span>}
                  {s.privacy !== "off" && <span class="chip">Privacy blur: {s.privacy === "all" ? "everyone" : "unmasked"}</span>}
                </div>
              </div>
            )}
            <div class={`flash${flash ? " go" : ""}`} />
          </div>
          {sourceKind.value === "file" && isOn && <div class="file-bar"><i style={{ width: `${fileProgress.value * 100}%` }} /></div>}
          <div class="controls">
            {isOn ? (
              <button class="btn danger" onClick={() => pipeline.stop()}><Square size={16} />Stop</button>
            ) : (
              <button class="btn primary" disabled={starting.value} onClick={() => pipeline.startCamera()}><Play size={16} />Start</button>
            )}
            <Seg label="Source" value={sourceKind.value} onChange={switchSource} options={[
              { value: "camera", label: <><Camera size={15} />Camera</> },
              { value: "file", label: <><FileVideo size={15} />Video</> },
              { value: "screen", label: <><MonitorUp size={15} />Screen</>, title: "Analyze a CCTV app, video call or any window" },
            ]} />
            {sourceKind.value === "camera" && cameras.value.length > 1 && (
              <select aria-label="Camera" value={s.cameraId} onChange={(e) => {
                const id = (e.target as HTMLSelectElement).value;
                update({ cameraId: id });
                pipeline.startCamera(id);
              }}>
                <option value="">Default camera</option>
                {cameras.value.map((c, i) => <option value={c.deviceId}>{c.label || `Camera ${i + 1}`}</option>)}
              </select>
            )}
            <span class="spacer" />
            <span class="seg-label" aria-hidden="true">Blur</span>
            <Seg<Privacy> label="Blur faces" value={s.privacy} onChange={(v) => update({ privacy: v })} options={[
              { value: "off", label: "Off" }, { value: "unmasked", label: "Unmasked", title: "Blur only people without a mask" }, { value: "all", label: "All", title: "Blur every face" },
            ]} />
            <button class={`btn icon${s.mirror ? " on" : ""}`} title="Mirror camera (M)" aria-label="Mirror camera" aria-pressed={s.mirror} onClick={() => update({ mirror: !s.mirror })}><FlipHorizontal2 size={18} /></button>
            <button class="btn icon" title="Save snapshot (S)" aria-label="Save snapshot" disabled={!isOn} onClick={() => pipeline.snapshot()}><Camera size={18} /></button>
            <button class={`btn icon${recording.value ? " on" : ""}`} title="Record clip (R)" aria-label={recording.value ? "Stop recording" : "Record clip"} disabled={!isOn} onClick={() => pipeline.toggleRecording()}><CircleDot size={18} color={recording.value ? "var(--nomask)" : undefined} /></button>
            <button class="btn icon" title="Reset session counts" aria-label="Reset session counts" disabled={!isOn} onClick={() => pipeline.resetSession()}><RotateCcw size={18} /></button>
            <button class="btn icon" title="Full screen (F)" aria-label="Full screen" onClick={() => stageRef.current?.requestFullscreen?.()}><Maximize size={18} /></button>
          </div>
          <input ref={fileInput} type="file" accept="video/*" hidden
            onChange={(e) => { const f = (e.target as HTMLInputElement).files?.[0]; if (f) pipeline.startFile(f); (e.target as HTMLInputElement).value = ""; }} />
        </section>
        <Inspector />
      </div>
    </>
  );
}
