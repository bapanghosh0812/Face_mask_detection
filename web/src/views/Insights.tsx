import { useState } from "preact/hooks";
import { FileJson, FileSpreadsheet, FileText, Lightbulb, Printer, RotateCcw, Send } from "lucide-preact";
import { insights } from "../engine/session";
import { pipeline, sessionVersion, summary } from "../engine/pipeline";
import { download, duration, clockTime, go, pct, serverConfig, stamp, toast } from "../lib/util";
import { SegmentBar, TimelineChart } from "../components/charts";
import { Markdown } from "../components/ui";

function AIPanel() {
  const cfg = serverConfig.value;
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [q, setQ] = useState("");
  const sum = summary.value;
  const local = insights(sum, pipeline.session.samples());

  const ask = async (question?: string) => {
    setBusy(true);
    try {
      const r = await fetch("api/ai/report", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ stats: pipeline.session.export(false), question: question || null }),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || `Error ${r.status}`);
      setText(data.text);
    } catch (e) {
      toast((e as Error).message, "bad");
    } finally {
      setBusy(false);
    }
  };

  return (
    <section class="panel">
      <div class="panel-head">
        <h2>AI analyst</h2>
        {cfg.ai_enabled && (
          <button class="btn sm primary no-print" disabled={busy || !sum.uniquePeople} onClick={() => ask()}>
            <FileText size={15} />{busy ? "Writing…" : text ? "Rewrite report" : "Write report"}
          </button>
        )}
      </div>
      <ul class="insight-list">
        {local.map((l) => <li key={l}><Lightbulb size={16} /><span>{l}</span></li>)}
      </ul>
      {text && <Markdown text={text} />}
      {cfg.ai_enabled ? (
        <form class="ask" onSubmit={(e) => { e.preventDefault(); if (q.trim()) ask(q.trim()); }}>
          <input value={q} maxLength={300} placeholder="Ask about this session, e.g. when were most violations?" aria-label="Ask the AI analyst"
            onInput={(e) => setQ((e.target as HTMLInputElement).value)} />
          <button class="btn icon" disabled={busy || !q.trim() || !sum.uniquePeople} aria-label="Ask"><Send size={17} /></button>
        </form>
      ) : (
        <p class="muted small no-print" style={{ marginTop: "14px" }}>
          {cfg.server
            ? "Add an API key to the .env file to get written reports and answers to questions."
            : "Findings above are generated on this device. Run the Python server to unlock written AI reports."}
        </p>
      )}
    </section>
  );
}

export function Insights() {
  sessionVersion.value;
  const sum = summary.value;
  const sess = pipeline.session;
  const tl = sess.samples();
  const [showTable, setShowTable] = useState(false);

  return (
    <>
      <div class="page-head">
        <div>
          <h1>Insights</h1>
          <p class="page-sub">
            {sum.frames ? `Source: ${sess.source}. Started ${clockTime(tl[0]?.t ?? sess.started)}, ${duration(sum.durationS)} of footage.` : "Start the live monitor or play a video to build a report."}
          </p>
        </div>
        <div class="actions" style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}>
          <button class="btn" disabled={!sess.events.length} onClick={() => download(sess.eventsCsv(), `maskguard-alerts-${stamp()}.csv`, "text/csv")}><FileSpreadsheet size={17} />Alerts CSV</button>
          <button class="btn" disabled={!sum.frames} onClick={() => download(JSON.stringify(sess.export(true), null, 2), `maskguard-session-${stamp()}.json`, "application/json")}><FileJson size={17} />Session JSON</button>
          <button class="btn" disabled={!sum.frames} onClick={() => print()}><Printer size={17} />Print or PDF</button>
          <button class="btn ghost" disabled={!sum.frames} onClick={() => { pipeline.resetSession(); toast("Session cleared"); }}><RotateCcw size={17} />Reset</button>
        </div>
      </div>

      {!sum.frames ? (
        <section class="panel" style={{ textAlign: "center", padding: "48px 20px" }}>
          <h2>No session yet</h2>
          <p class="muted" style={{ margin: "8px auto 18px", maxWidth: "46ch" }}>Insights fill in as the live monitor runs: people seen, compliance over time, alerts with snapshots and an AI summary.</p>
          <button class="btn primary" onClick={() => go("live")}>Open live monitor</button>
        </section>
      ) : (
        <>
          <div class="ins-top">
            <section class="panel" style={{ display: "grid", gap: "14px", alignContent: "start" }}>
              <div>
                <div class="hero-fig">{pct(sum.compliance)}</div>
                <p class="muted">of people wore a mask</p>
              </div>
              <SegmentBar tall label="People seen" parts={[
                { key: "mask", value: sum.masked }, { key: "no_mask", value: sum.unmasked }, { key: "uncertain", value: sum.uncertain },
              ]} />
            </section>
            <div class="tiles">
              <div class="tile"><span class="label">People seen</span><span class="value">{sum.uniquePeople}</span></div>
              <div class="tile"><span class="label">Without a mask</span><span class="value">{sum.unmasked}</span></div>
              <div class="tile"><span class="label">Alerts raised</span><span class="value">{sum.violations}</span></div>
              <div class="tile"><span class="label">Most faces at once</span><span class="value">{Math.round(sum.peakFaces)}</span></div>
              <div class="tile"><span class="label">Footage analysed</span><span class="value">{duration(sum.durationS)}</span></div>
              <div class="tile"><span class="label">Frames checked</span><span class="value">{sum.frames.toLocaleString()}</span></div>
            </div>
          </div>

          <div class="ins-grid">
            <div style={{ display: "grid", gap: "20px", alignContent: "start" }}>
              <section class="panel">
                <div class="panel-head">
                  <h2>Faces in view over time</h2>
                  <button class="btn sm ghost no-print" onClick={() => setShowTable(!showTable)}>{showTable ? "Show chart" : "Show table"}</button>
                </div>
                {showTable ? (
                  <div style={{ maxHeight: "320px", overflow: "auto" }}>
                    <table class="data-table">
                      <thead><tr><th>Time</th><th>Faces</th><th>Masked</th><th>Without mask</th></tr></thead>
                      <tbody>
                        {tl.slice(-300).map((s) => (
                          <tr key={s.t}><td>{clockTime(s.t)}</td><td>{s.faces.toFixed(1)}</td><td>{s.mask.toFixed(1)}</td><td>{s.no_mask.toFixed(1)}</td></tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <TimelineChart data={tl} />
                )}
              </section>
              <section class="panel">
                <div class="panel-head"><h2>Alerts</h2><span class="muted small">{sess.events.length} {sess.events.length === 1 ? "person" : "people"} seen without a mask</span></div>
                {sess.events.length ? (
                  <div class="thumbs" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(96px, 1fr))" }}>
                    {[...sess.events].reverse().map((e) => (
                      <figure class="thumb" key={e.time + "-" + e.trackId} style={{ margin: 0 }} title={`Person #${e.trackId} at ${clockTime(e.time)}`}>
                        {e.thumbnail ? <img src={e.thumbnail} alt={`Person ${e.trackId} without a mask at ${clockTime(e.time)}`} /> : null}
                        <span>#{e.trackId} {clockTime(e.time)}</span>
                      </figure>
                    ))}
                  </div>
                ) : (
                  <p class="empty-note">No alerts. Everyone seen so far wore a mask.</p>
                )}
              </section>
            </div>
            <AIPanel />
          </div>
        </>
      )}
    </>
  );
}
