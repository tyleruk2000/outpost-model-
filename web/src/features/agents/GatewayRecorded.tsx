/**
 * Measured on a busy computer: the real runs of every experiment the design names, read
 * from gatewayEvidence.json (made by `python -m modellab.agents.gateway.evidence` through a
 * lab started for it, against the real local Ollama). Every figure comes from that file's
 * rows through gatewayEvidence.ts, which its test recomputes; the words say only what the
 * runs show, with the load beside the figures. Nothing here is read from this lab: the
 * page's own experiments are above, and this section never changes when they run.
 */
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { TableScroll } from "../../components/TableScroll";
import { formatCount, formatDuration } from "../../components/format";
import { burstRuns, cacheRuns, curlStep, EVIDENCE, type Evidence, fallbackRuns, loadWords, stepNamed, timeLimitRuns } from "./gatewayEvidence";

const ms = (value: number | null | undefined) => value == null ? "not reported" : formatDuration(value, "ms");
const ns = (value: number | null | undefined) => value == null ? "not reported" : formatDuration(value, "ns");
const yes = (value: boolean | null | undefined) => value == null ? "not compared" : value ? "yes" : "no";
/** Short row names, so a row's name is not squeezed to a word a line at 390 px; the step's whole label is its title. */
const SHORT: Record<string, string> = {
  "cache-1": "First run", "cache-2": "Second run", "same-again": "The same again", "one-space": "One space added",
  curl: "curl, from a terminal", "fallback-time-1": "1 s first attempt", "fallback-time-2": "1 s first attempt, again",
  "fallback-injected-1": "Refused by the lab", "fallback-injected-2": "Refused by the lab, again",
};
const short = (step: { name: string; label: string }) => SHORT[step.name] ?? step.label;

export function GatewayRecorded({ evidence = EVIDENCE }: { evidence?: Evidence }) {
  const about = evidence.about;
  const caches = cacheRuns(evidence), bursts = burstRuns(evidence), fallbacks = fallbackRuns(evidence), limits = timeLimitRuns(evidence);
  const same = stepNamed("same-again", evidence), space = stepNamed("one-space", evidence), curl = curlStep(evidence);
  const sends = [same, space].filter((s): s is NonNullable<typeof s> & { kind: "send" } => s?.kind === "send");
  const base = evidence.steps[0]?.settings;
  if (!evidence.steps.length) return <p>No real run has been recorded yet.</p>;

  return <div className="ag-stack">
    <p>Everything above runs on your computer when you press it. This section is different: it shows real runs of the same experiments, made once
      on {about.date} on one machine ({about.machine}) against Ollama {about.ollama.version} with{" "}
      {about.models.map((m, i) => <span key={m.name}>{i ? " and " : ""}<code>{m.name}</code> (digest <code>{m.digest.slice(0, 12)}</code>)</span>)}, through
      a copy of the lab started for them with its own port and data folder. They are fixed: nothing you do here changes them.</p>
    <p className="note" role="note"><strong>The machine was busy.</strong> Other work was running on it all through these runs: its 1-minute{" "}
      <GlossaryTerm term="Load average">load average</GlossaryTerm>, read before and after every step, was between {about.load.lowest} and{" "}
      {about.load.highest}. Every time below is of a busy machine, not a best case, and each step’s load is shown beside its figures. The system
      updates that reading only every few seconds, so steps that ran close together share one.</p>
    {base && <p className="ag-note">Settings, unless a row says otherwise: the gateway’s defaults (cache on for {base.cache.ttl_seconds / 60} minutes;
      a bucket of {base.limit.capacity} permits, one more every {base.limit.refill_seconds} s; each attempt {base.limits.attempt_seconds} s and the whole
      request {base.limits.overall_seconds} s), first model {base.route.first.name}, fallback {base.route.fallback?.name ?? "none"}.</p>}

    <h3>The cache: what a hit saves</h3>
    <TableScroll label="Cache runs">
      <table className="data-table teaching-table ag-table">
        <caption>One miss, then four hits of the worked example: the gateway’s time for each, and how many requests reached the model</caption>
        <thead><tr><th scope="col">Run</th><th scope="col">Miss</th><th scope="col">Model loading in the miss</th><th scope="col">Each hit</th>
          <th scope="col">Requests</th><th scope="col">Reached the model</th><th scope="col">Load (1 min)</th></tr></thead>
        <tbody>{caches.map(run => <tr key={run.step.name}><th scope="row" title={run.step.label}>{short(run.step)}</th>
          <td className="data-table__num">{ms(run.missMs)}</td><td className="data-table__num">{ns(run.missLoadNs)}</td>
          <td>{run.hitMs.map(v => ms(v)).join(", ")}</td><td className="data-table__num">{formatCount(run.requests)}</td>
          <td className="data-table__num">{formatCount(run.reachedModel)}</td><td>{loadWords(run.step)}</td></tr>)}</tbody>
      </table>
    </TableScroll>
    <p>{caches.map(run => `${formatCount(run.reachedModel)} of ${formatCount(run.requests)}`).join(" and ")} requests reached the model; the
      hits were answered from the kept copy in the times shown. The loading column is Ollama’s own figure for loading the model during the miss
      ({caches.map(run => ns(run.missLoadNs)).join(", then ")}), which is part of the miss’s time. A hit skipped the model entirely, so it also
      returned the first reply again, whatever the model might have written the second time.</p>
    {(sends.length > 0 || curl) && <TableScroll label="Sends from a program">
      <table className="data-table teaching-table ag-table">
        <caption>Straight after: requests sent to the front door as a program sends them</caption>
        <thead><tr><th scope="col">Request</th><th scope="col">Cache</th><th scope="col">Gateway’s time</th><th scope="col">Load (1 min)</th></tr></thead>
        <tbody>
          {sends.map(s => <tr key={s.name}><th scope="row" title={s.label}>{short(s)}</th><td>{s.line.cache}</td><td className="data-table__num">{ms(s.line.gateway_ms)}</td>
            <td>{loadWords(s)}</td></tr>)}
          {curl && <tr><th scope="row" title={curl.label}>{short(curl)}</th><td>{curl.line?.cache ?? curl.headers["x-gateway-cache"]}</td>
            <td className="data-table__num">{ms(curl.line?.gateway_ms)}; curl measured {curl.time_total_s == null ? "nothing" : formatDuration(curl.time_total_s, "s", { as: "ms" })} in all</td>
            <td>{loadWords(curl)}</td></tr>}
        </tbody>
      </table>
    </TableScroll>}
    <p className="ag-note">{space?.kind === "send" && space.line.cache === "miss" && same?.kind === "send" && same.line.cache === "hit"
      && "The same request again was a hit; one space added made a different key, so it was a miss and went to the model. "}Two pairs were sent with the cache skipped,
      to see whether the model repeats itself: with seed 1 the two replies’ text was the same: {yes(evidence.seed.seeded?.same_text)}; with no seed
      it was the same: {yes(evidence.seed.unseeded?.same_text)}. That is one pair each, of a reply of a few words, on this machine and this
      Ollama. {evidence.seed.seeded?.same_text && evidence.seed.unseeded?.same_text
        ? "Because the pair with no seed matched as well, this check shows nothing about what the seed did: it does not show that a seed makes a reply repeat, nor that a model with no seed always repeats itself."
        : "One pair each cannot show what the seed does on its own."}</p>

    <h3>A burst: what the rate limit refuses</h3>
    <TableScroll label="Burst runs">
      <table className="data-table teaching-table ag-table">
        <caption>Eight different questions released together from one caller, the cache skipped</caption>
        <thead><tr><th scope="col">Bucket</th><th scope="col">Admitted</th><th scope="col">Refused (429)</th><th scope="col">Reached the model</th>
          <th scope="col">Slowest admitted</th><th scope="col">Refusals took</th><th scope="col">First call sent to last reply</th>
          <th scope="col">Calls’ times added up</th><th scope="col">Ollama’s working time added up</th><th scope="col">Load (1 min)</th></tr></thead>
        <tbody>{bursts.map(run => <tr key={run.step.name}><th scope="row">{run.capacity} permits</th>
          <td className="data-table__num">{formatCount(run.admitted)}</td><td className="data-table__num">{formatCount(run.refused)}</td>
          <td className="data-table__num">{formatCount(run.reachedModel)}</td><td className="data-table__num">{ms(run.slowestAdmittedMs)}</td>
          <td>{run.refusedMs.length ? `${ms(Math.min(...run.refusedMs))} to ${ms(Math.max(...run.refusedMs))}` : "none refused"}</td>
          <td className="data-table__num">{ms(run.spanMs)}</td><td className="data-table__num">{ms(run.attemptMsAdded)}</td>
          <td className="data-table__num">{ns(run.workingNsAdded)}</td><td>{loadWords(run.step)}</td></tr>)}</tbody>
      </table>
    </TableScroll>
    <ul className="ag-list">
      {bursts.map(run => <li key={run.step.name}>With {run.capacity} permits, {formatCount(run.reachedModel)} of {formatCount(run.size)} requests
        reached the model{run.refused ? `; the other ${formatCount(run.refused)} were refused without waiting for a permit, in the times the table gives` : ""}.
        {run.spanMs != null && run.attemptMsAdded > run.spanMs && ` The calls’ times added up (${ms(run.attemptMsAdded)}) were more than the time from the first call sent to the last reply (${ms(run.spanMs)}), so calls were in flight at the same time.`}
        {run.spanMs != null && run.workingNsAdded / 1e6 < run.spanMs && ` Ollama’s own working time added up (${ns(run.workingNsAdded)}) was less than that span, so much of each call’s time was spent outside Ollama’s work on it, which includes any waiting in its queue.`}</li>)}
    </ul>
    <p className="ag-note">The lab does not know how many requests this Ollama works on at once (its <code>OLLAMA_NUM_PARALLEL</code> setting), so
      these figures say only what the times show.</p>

    <h3>Fallback: what the second model costs</h3>
    <TableScroll label="Fallback runs">
      <table className="data-table teaching-table ag-table">
        <caption>The example sent straight to the fallback model, then through the route with the first attempt made to fail</caption>
        <thead><tr><th scope="col">Run</th><th scope="col">Straight to the fallback</th><th scope="col">First attempt ended</th>
          <th scope="col">Through the fallback, in all</th><th scope="col">Fallback model’s loading</th><th scope="col">Answers passed the check</th>
          <th scope="col">Reached the model</th><th scope="col">Load (1 min)</th></tr></thead>
        <tbody>{fallbacks.map(run => <tr key={run.step.name}><th scope="row" title={run.step.label}>{short(run.step)}</th>
          <td className="data-table__num">{ms(run.baselineMs)}</td>
          <td>{run.firstEnded === "injected" ? "refused by the lab, before it was sent" : run.firstEnded === "timed_out" ? `at its limit, ${ms(run.firstEndedMs)}` : run.firstEnded ?? "not recorded"}</td>
          <td className="data-table__num">{run.fellBack ? ms(run.withFallbackMs) : `no fallback: ${ms(run.withFallbackMs)}`}</td>
          <td className="data-table__num">{ns(run.fallbackLoadNs)}</td><td>{run.checksPassed ? "both" : "not both"}</td>
          <td className="data-table__num">{formatCount(run.reachedModel)}</td><td>{loadWords(run.step)}</td></tr>)}</tbody>
      </table>
    </TableScroll>
    <p>A fallback after a timed-out attempt cost the time that attempt was given, then the second model’s whole answer; the fallback model’s
      loading time is in the table, as Ollama reported it. Ollama decides which models stay in memory and the lab does not ask it, so the loading
      column is the only sign of that here. The lab refusing the first attempt itself sent nothing to the first model: it shows the fallback’s
      own cost without a timeout, and it is not a real failure. A timed-out attempt reports no tokens, so what it spent is not known.</p>

    <h3>A time limit: what it ends</h3>
    {limits.map(run => <p key={run.step.name}>A long answer (up to 512 tokens) was given {run.limitS} s: the attempt ended at {ms(run.endedMs)}
      {run.timedOut ? ", timed out, and the gateway answered 504" : ", without timing out"}. A one-token request to the same model straight after
      took {ms(run.probeMs)} in all, of which Ollama’s own time was {ns(run.probeTotalNs)} and its loading {ns(run.probeLoadNs)}. Ollama does not
      report whether it stopped writing the long answer when the gateway closed the connection; the probe’s time is all this shows.
      Load (1 min): {loadWords(run.step)}.</p>)}

    <h3>What was measured and what was not</h3>
    <ul className="ag-list">
      <li>Measured: the gateway’s own times, in the lab’s server; how many requests reached the model; the bucket’s decisions; Ollama’s own
        counts and durations for each attempt it finished; curl’s own time once.</li>
      <li>Not measured: the same runs on a quiet machine, more than one or two runs of each, the browser’s time, and any hosted gateway or
        provider. These are one machine’s figures on one day.</li>
      <li>Not known: the tokens of an attempt that ended at its time limit, and how many requests this Ollama works on at once.</li>
      {/* The command's dotted module name is one long word: it may break anywhere rather than widen the page at 390 px. */}
      <li className="ag-gw-details">How it was made: {about.made_by}</li>
    </ul>
  </div>;
}
