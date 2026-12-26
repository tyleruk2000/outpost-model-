/**
 * What each wake measured and the totals over the agent's life: time to start a process
 * and to build the first request, time awake against time asleep, processor time against
 * wall time, peak memory, calls sent against replayed, Ollama's counts, and the duration
 * Cloudflare's Durable Objects pricing page would count for the time awake. Every figure
 * says how it was got: measured, reported by Ollama, worked out, or not known. Awake,
 * asleep and not known are the server's totals (actor_host.py `_totals`).
 */
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Empty } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { formatBytes, formatCount, formatDate, formatDuration, formatNumber, formatPercent } from "../../components/format";
import type { ActorView } from "./actorApi";
import { DURABLE_OBJECT_GB, gbSeconds, sleepIntervals, wakeRows, wakeTotals } from "./actorMeasures";
import { DURATION_BASIS } from "./actorSources";
import { endedWords, TRIGGER_WORDS } from "./actorWords";

export const KILLED = "not known: the process was killed before it could report";
const MIB = 1024 * 1024;
const secs = (s: number) => `${formatNumber(s, { digits: 3 })} s`;
/** The four labels every figure on this panel carries. */
export const LABEL = { measured: "measured", ollama: "reported by Ollama", worked: "worked out", unknown: "not known" } as const;

function Label({ kind }: { kind: keyof typeof LABEL }) {
  return <span className="ag-actor-label">{LABEL[kind]}</span>;
}

/** The share of the agent's life it was awake and asleep, drawn to scale, with the same intervals as a table. */
function AwakeAsleep({ view, where }: { view: ActorView; where: string }) {
  const totals = wakeTotals(view);
  const intervals = sleepIntervals(view);
  const life = totals.awake_s + totals.asleep_s + totals.unknown_s;
  if (life <= 0) return null;
  const share = (s: number) => s / life;
  const awakeShare = share(totals.awake_s), unknownShare = share(totals.unknown_s);
  return <figure className="ag-figure">
    <figcaption><strong>Awake against asleep since the agent was made</strong> (worked out from the start and end of each wake, as the lab’s
      server recorded them in <code>wakes.json</code>)</figcaption>
    <svg className="ag-actor-life" viewBox="0 0 100 6" preserveAspectRatio="none" role="img"
      aria-label={`Awake ${formatPercent(awakeShare, { significant: 2 })} of the time, asleep ${formatPercent(share(totals.asleep_s), { significant: 3 })}${totals.unknown_s ? `, not known ${formatPercent(unknownShare, { significant: 2 })}` : ""}.`}>
      <rect className="ag-actor-life__asleep" x={0} y={0} width={100} height={6} />
      <rect className="ag-actor-life__awake" x={0} y={0} width={Math.max(0.6, awakeShare * 100)} height={6} />
      {unknownShare > 0 && <rect className="ag-actor-life__unknown" x={Math.max(0.6, awakeShare * 100)} y={0} width={unknownShare * 100} height={6} />}
    </svg>
    <ul className="ag-legend">
      <li><span className="ag-swatch ag-actor-swatch--awake" aria-hidden="true" /> Awake: {secs(totals.awake_s)} ({formatPercent(awakeShare, { significant: 2 })})</li>
      <li><span className="ag-swatch ag-actor-swatch--asleep" aria-hidden="true" /> Asleep: {secs(totals.asleep_s)} ({formatPercent(share(totals.asleep_s), { significant: 3 })})</li>
      {totals.unknown_s > 0 && <li><span className="ag-swatch ag-actor-swatch--unknown" aria-hidden="true" /> Not known: {secs(totals.unknown_s)}</li>}
    </ul>
    {awakeShare < 0.006 && <p className="ag-note">The awake part is drawn at least as wide as a sliver so it can be seen; to scale it would be narrower.</p>}
    {totals.end_unknown > 0 && <p className="ag-note">{totals.end_unknown === 1 ? "One wake has" : `${totals.end_unknown} wakes have`} no recorded end: the lab
      stopped while {totals.end_unknown === 1 ? "it" : "they"} ran, so when the process ended is not known. That time, from the wake’s start until the lab next
      started and found its process gone (or the next wake, or now), is left out of both awake and asleep.</p>}
    <details className="ag-block">
      <summary>The same intervals as a table</summary>
      <TableScroll label={`Awake and asleep, interval by interval${where}`}>
        <table className="data-table teaching-table ag-table">
          <caption>Each interval since the agent was made (server’s clock, UTC; worked out)</caption>
          <thead><tr><th scope="col">From</th><th scope="col">To</th><th scope="col">State</th><th scope="col">Seconds</th></tr></thead>
          <tbody>{intervals.map((i, n) => <tr key={n}><td>{formatDate(i.from)}</td><td>{i.to === view.now ? "now (this read)" : formatDate(i.to)}</td>
            <th scope="row">{i.kind === "asleep" ? "Asleep: no process" : i.kind === "awake" ? `Awake: wake ${i.wake}` : `Wake ${i.wake}: end not known`}</th>
            <td className="data-table__num">{formatNumber(i.seconds, { digits: 3, minDigits: 3 })}</td></tr>)}</tbody>
        </table>
      </TableScroll>
    </details>
  </figure>;
}

/** `recorded`: the view is a saved recording (actorEvidence.json), so its crash points were chosen by whoever ran it, not by the reader. */
export function ActorWakes({ view, recorded = false }: { view: ActorView; recorded?: boolean }) {
  if (!view.wakes.length) return <Empty title="No wakes yet" hint="The agent has not been woken. Send a message and wake it to see its first wake measured here." />;
  // The recorded wakes sit on the same tab as the person's own: their regions are named apart.
  const where = recorded ? " on the owner’s Mac" : "";
  const rows = wakeRows(view);
  const totals = wakeTotals(view);
  const t = view.totals;
  return <div className="ag-stack">
    <TableScroll label={`Each wake, measured${where}`}>
      <table className="data-table teaching-table ag-table ag-actor-wakes">
        <caption>Each wake: one process’s life, from start to exit</caption>
        <thead><tr>
          <th scope="col">Wake</th><th scope="col">Started by</th><th scope="col">How it ended</th>
          <th scope="col"><GlossaryTerm term="Cold start">Cold start</GlossaryTerm> (<Label kind="measured" />)</th>
          <th scope="col">Time to wake (<Label kind="measured" />)</th>
          <th scope="col">Awake (<Label kind="worked" />)</th>
          <th scope="col"><GlossaryTerm term="Processor time">Processor time</GlossaryTerm> (<Label kind="measured" />)</th>
          <th scope="col">Processor ÷ <GlossaryTerm term="Wall time">wall time</GlossaryTerm> (<Label kind="worked" />)</th>
          <th scope="col">Peak memory (<Label kind="measured" />)</th>
          <th scope="col">State at start (<Label kind="measured" />)</th>
          <th scope="col">Model calls sent, replayed (counted)</th>
        </tr></thead>
        <tbody>{rows.map(r => {
          const w = r.wake, killed = !w.report && w.outcome != null && w.outcome !== "locked";
          const none = killed ? KILLED : w.outcome == null ? "not yet: the wake is running" : "not reported";
          return <tr key={w.id}>
            <th scope="row">{w.n}{w.pid ? <span className="ag-note"> (process {w.pid})</span> : ""}</th>
            <td>{TRIGGER_WORDS[w.trigger]}</td>
            <td className="ag-wrap">{endedWords(w, { recorded })}</td>
            <td className="data-table__num">{w.cold_start_ms != null ? formatDuration(w.cold_start_ms, "ms", { digits: 1 }) : "not known"}</td>
            <td className="data-table__num">{r.first_request_ms != null ? <>{formatDuration(r.first_request_ms, "ms", { digits: 1 })}<br />
              <span className="ag-note">first request {r.first_request === "replayed" ? "replayed from the journal" : "sent"}</span></> : none}</td>
            <td className="data-table__num">{r.awake_s != null ? secs(r.awake_s) : "not known: no recorded end"}</td>
            <td className="data-table__num">{r.cpu_s != null ? secs(r.cpu_s) : none}</td>
            <td className="data-table__num">{r.cpu_share != null ? <>{formatPercent(r.cpu_share, { significant: 2 })}<br />
              <span className="ag-note">of {formatDuration(r.wall_ms!, "ms", { digits: 1 })}</span></> : none}</td>
            <td className="data-table__num">{r.maxrss_bytes != null ? `${formatNumber(r.maxrss_bytes / MIB, { digits: 1, minDigits: 1 })} MiB` : none}</td>
            <td className="data-table__num">{r.state_bytes_start != null ? formatBytes(r.state_bytes_start) : none}</td>
            <td className="data-table__num">{r.sent != null ? `${r.sent}, ${r.replayed}` : none}</td>
          </tr>;
        })}</tbody>
      </table>
    </TableScroll>
    <details className="ag-block">
      <summary>What each column measures</summary>
      <dl className="ag-defs">
        <div><dt>Cold start</dt><dd>From just before the lab starts the process to the process saying it is ready: Python started and the lab’s agents
          code imported, before any file is read. The lab’s server times it.</dd></div>
        <div><dt>Time to wake</dt><dd>Inside the process, from the start of its work (after it said it was ready and took the agent’s lock) to the
          first request to the model being built: the files read and checked and the prompt put together. When that first request was found in a journal it was replayed, not sent.</dd></div>
        <div><dt>Awake</dt><dd>The wake’s start and end as the lab’s server recorded them in <code>wakes.json</code>, subtracted.</dd></div>
        <div><dt>Processor time and the share</dt><dd>The process’s own processor time when it finished (Python’s <code>time.process_time()</code>,
          including its start), divided by the lab’s wall-clock time of the whole wake. It does not include Ollama’s work, which runs in Ollama’s own process:
          the time the process spends waiting for Ollama’s reply counts in the wall time, and the processor time counts only the process’s own work.</dd></div>
        <div><dt>Peak memory</dt><dd>The process’s largest resident memory (<code>getrusage</code>’s <code>ru_maxrss</code>), in MiB.</dd></div>
        <div><dt>State at start</dt><dd>The bytes of every file in the agent’s folder when the wake began, as the process counted them.</dd></div>
        <div><dt>A killed wake</dt><dd>A process ended by SIGKILL writes no report, so its processor time, memory and counts are {KILLED}.</dd></div>
      </dl>
    </details>

    <h3>Totals over the agent’s life</h3>
    <dl className="ag-pair ag-actor-totals">
      <div><dt>Wakes</dt><dd>{formatCount(t.wakes)}</dd></div>
      <div><dt>Awake (<Label kind="worked" />)</dt><dd>{secs(totals.awake_s)}</dd></div>
      <div><dt>Asleep (<Label kind="worked" />)</dt><dd>{secs(totals.asleep_s)}</dd></div>
      {totals.unknown_s > 0 && <div><dt>Not known: a wake with no recorded end (<Label kind="worked" />)</dt><dd>{secs(totals.unknown_s)}</dd></div>}
      <div><dt>Processor time, {totals.cpu_wakes} of {t.wakes} wakes (<Label kind="measured" />)</dt><dd>{secs(totals.cpu_s)}</dd></div>
      <div><dt>Processor ÷ wall time, those wakes (<Label kind="worked" />)</dt><dd>{totals.cpu_share != null ? formatPercent(totals.cpu_share, { significant: 2 }) : "not known"}</dd></div>
      <div><dt>Model calls sent (counted)</dt><dd>{formatCount(t.calls_sent)}</dd></div>
      <div><dt>Replayed from a journal (counted)</dt><dd>{formatCount(t.calls_replayed)}</dd></div>
      <div><dt>Tokens read, written (<Label kind="ollama" />)</dt><dd>{formatCount(t.prompt_tokens)}, {formatCount(t.output_tokens)}</dd></div>
      <div><dt>State now (<Label kind="measured" />)</dt><dd>{formatBytes(view.sizes.total ?? 0)}</dd></div>
    </dl>
    <p className="ag-note">Calls and <GlossaryTerm term="Token">tokens</GlossaryTerm> are counted from every turn’s saved record, so they include the calls a killed wake had saved before it was killed; a killed wake’s
      processor time is not known and is left out of the processor total.</p>
    <AwakeAsleep view={view} where={where} />
    <p className="ag-actor-gbs"><strong>Duration as Cloudflare’s Durable Objects pricing page counts it (<Label kind="worked" />):</strong>{" "}
      {secs(totals.awake_s)} awake × 128 MB / 1 GB = {formatNumber(gbSeconds(totals.awake_s), { digits: 3, minDigits: 3 })}{" "}
      <GlossaryTerm term="GB-second">GB-s</GlossaryTerm>, beside {secs(totals.cpu_s)} of processor time.</p>
    <p className="ag-note">Worked out the way the <a href={DURATION_BASIS.href}>pricing page</a>’s own examples do (“{DURATION_BASIS.example}”, read
      {" "}{DURATION_BASIS.read}), which counts 128 MB as {formatNumber(DURABLE_OBJECT_GB, { digits: 3 })} GB; 128 MB is the memory the page says each object is billed for, whatever it
      uses. Worked out from the seconds awake measured here. It is not a
      bill and has no price. The page says an object is billed for duration only while it is running or cannot hibernate, and the lab’s awake time is how long
      its process lived. The lab’s wake is a Python process on this computer, which starts differently from a Cloudflare isolate; the lab did not measure one.</p>
  </div>;
}
