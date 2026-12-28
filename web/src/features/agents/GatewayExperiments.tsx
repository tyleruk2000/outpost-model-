/**
 * The gateway's four experiments (`server/modellab/agents/gateway/experiments.py`): their
 * buttons, the one running, the kept records, and each record's own view: the cache's miss
 * beside its hits, a burst's table and the bucket's level over it, the fallback's attempts
 * beside the direct call, and the time limit with its probe.
 *
 * Every figure is read from the experiment's record, whose summary the server worked out
 * from the steps' log lines; Ollama's own prompt-cache count, which the summary does not
 * hold, is read from the cache experiment's log lines (a file) when its record is shown.
 * Opening the section reads the kept records (files); only a
 * Start button contacts Ollama. While one runs its record is read again every 0.7 s; nothing
 * is read on a timer otherwise.
 */
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { ApiError } from "../../api/client";
import { Explained, type ExplainedControl } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { LineChart } from "../../components/LineChart";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { formatCount, formatDuration, formatNumber } from "../../components/format";
import type { Active, Connection } from "./api";
import {
  type ExperimentKind, type ExperimentRecord, type Failure, gatewayExperimentKey, gatewayKey, type GatewayOverview, isActive,
  startExperiment, stopExperiment, type SummaryAttempt, type SummaryRow, useGatewayExperiment, useGatewayExperiments, useGatewayRequest,
} from "./gatewayApi";
import { bucketSteps, medianShown, parallelReading } from "./gatewayMeasures";
import { ATTEMPT_WORDS, CACHE_WORDS, EXPERIMENT_WORDS, FAILURE_WORDS, OUTCOME_WORDS, ROLE_WORDS, STATE_WORDS } from "./gatewayWords";

const ms = (value: number | null | undefined) => value == null ? "—" : `${formatNumber(value, { digits: 1 })} ms`;
const ns = (value: number | null | undefined) => value == null ? "Not reported" : formatDuration(value, "ns", { as: "ms", digits: 1 });
const when = (iso: string) => new Date(iso).toLocaleString("en-GB", { timeZone: "UTC", hour12: false }) + " UTC";
const outcomeWords = (row: SummaryRow) => row.outcome == null ? "—" : row.outcome === "paused" ? "Not answered: the gateway was paused" : OUTCOME_WORDS[row.outcome];
const checkWords = (row: SummaryRow) => row.check ? `${row.check.passed ? "Passed" : "Failed"} (must contain ${formatNumber(row.check.rule.number, { digits: 1 })})` : "Not checked";
/** How many requests each experiment sends (`experiments.py`): the burst's is its size. */
const planned = (record: ExperimentRecord) => record.kind === "cache" ? 5 : record.kind === "burst" ? record.options.size ?? 8 : 2;

function optionsWords(record: ExperimentRecord): string {
  if (record.kind === "burst") return `${record.options.size ?? 8} questions at once`;
  if (record.kind === "fallback") return FAILURE_WORDS[record.options.failure ?? "time"];
  return "—";
}

/** Why each experiment cannot start now, or null when it can; the server refuses the same cases. */
export function startBlocks(gateway: GatewayOverview, connection: Connection | undefined, agents: Active | null): Record<ExperimentKind, string | null> & { all: string | null } {
  const running = agents && ["running", "stopping"].includes(agents.state);
  const all = !gateway.settings.route ? "Save a first model in the gateway’s settings first: with no route there is nothing to send to."
    : gateway.experiment ? "An experiment is running: one at a time."
      : running ? "An agents run is going: its model calls would share Ollama with this experiment’s, so the times would mix."
        : connection && !connection.local_only_attested ? "The lab has not been told that Ollama’s cloud features are off (the steps are under Connect), so the gateway would refuse every attempt."
          : null;
  return {
    all,
    cache: !gateway.settings.cache.on ? "The cache is off, so there is nothing to show: turn it on in the settings and save."
      : gateway.damage.cache ? "The cache’s index is damaged, so it keeps nothing: Delete the gateway’s records clears it." : null,
    burst: null,
    fallback: gateway.settings.route && !gateway.settings.route.fallback ? "No fallback model is chosen: choose one in the settings and save." : null,
    time_limit: null,
  };
}

function AttemptRows({ rows, label }: { rows: SummaryRow[]; label: string }) {
  const outside = (a: SummaryAttempt) => {
    if (a.wall_ms == null || a.total_duration == null) return "—";
    const left = a.wall_ms - a.total_duration / 1e6;
    return left < 0 ? "Not worked out: Ollama reported more time than the attempt took" : ms(left);
  };
  return <TableScroll label={label}>
    <table className="data-table teaching-table ag-table ag-gw-wider">
      <caption>{label}: times measured by the gateway, counts and durations reported by Ollama</caption>
      <thead><tr><th scope="col">Request</th><th scope="col">What it sent</th><th scope="col">Attempt</th><th scope="col">Model</th><th scope="col">Limit</th>
        <th scope="col">Ended at</th><th scope="col">How it ended</th><th scope="col">Tokens read</th><th scope="col">Tokens written</th>
        <th scope="col">Ollama’s total</th><th scope="col">Loading the model</th><th scope="col">Outside the model (worked out)</th></tr></thead>
      <tbody>{rows.flatMap(row => row.attempts.length ? row.attempts.map(a => <tr key={`${row.request}-${a.n}`}>
        <th scope="row">{row.request ?? "—"}</th><td>{ROLE_WORDS[row.role] ?? row.role}</td><td className="data-table__num">{a.n}</td><td>{a.model}</td>
        <td className="data-table__num">{formatNumber(a.limit_s, { digits: 1 })} s</td><td className="data-table__num">{ms(a.ended_ms)}</td>
        <td>{ATTEMPT_WORDS[a.ended]}{a.status != null ? ` (HTTP ${a.status})` : ""}</td>
        <td className="data-table__num">{a.prompt_eval_count == null ? "Not known" : formatCount(a.prompt_eval_count)}</td>
        <td className="data-table__num">{a.eval_count == null ? "Not known" : formatCount(a.eval_count)}</td>
        <td className="data-table__num">{ns(a.total_duration)}</td><td className="data-table__num">{ns(a.load_duration)}</td><td>{outside(a)}</td>
      </tr>) : [<tr key={`${row.request}-none`}><th scope="row">{row.request ?? "—"}</th><td>{ROLE_WORDS[row.role] ?? row.role}</td>
        <td colSpan={10}>No attempt: {outcomeWords(row).toLowerCase()}</td></tr>])}</tbody>
    </table>
  </TableScroll>;
}

/** Ollama's own prompt cache for one request that reached a model, read from its log line (the summary does not hold it). */
function OllamaCacheLine({ id }: { id: string }) {
  const query = useGatewayRequest(id, true);
  if (query.isPending) return <li><Loading label={`Reading request ${id} from the log`} /></li>;
  if (query.isError) {
    return <li>{query.error instanceof ApiError && query.error.status === 404
      ? `${id}: no longer in the log, so Ollama's counts for it cannot be read.`
      : <ErrorState error={query.error} retry={() => void query.refetch()} />}</li>;
  }
  return <>{query.data.request.attempts.map(a => {
    const read = a.usage?.prompt_eval_count;
    const cached = a.usage?.prompt_eval_cached_count;
    return <li key={a.n}>{id}, attempt {a.n} ({a.model}): {read == null ? "Ollama reported no tokens read"
      : cached == null ? `${formatCount(read)} tokens read; Ollama did not report how many came from its own cache`
        : `${formatCount(cached)} of the ${formatCount(read)} tokens read came from Ollama’s own cache`}.</li>;
  })}</>;
}

function CacheView({ record }: { record: ExperimentRecord }) {
  const s = record.summary!;
  const hits = s.hit_ms ?? [];
  const median = medianShown(hits);
  const e = s.estimated_not_spent;
  const reached = s.rows.filter(r => r.attempts.length && r.request);
  return <div className="ag-stack">
    <p>The worked example was sent five times, one after another, as caller experiment (which takes no permit, so the limit cannot hide what this
      measures). {record.removed_first ? "Its kept reply was removed first, so the first was a miss." : "No reply was kept for it, so the first was a miss."}</p>
    <TableScroll label="The cache experiment’s requests">
      <table className="data-table teaching-table ag-table ag-gw-wide">
        <caption>The cache experiment’s requests, in the order sent: times measured in the lab’s server</caption>
        <thead><tr><th scope="col">Request</th><th scope="col">What it sent</th><th scope="col">Cache</th><th scope="col">Outcome</th>
          <th scope="col">In the gateway</th><th scope="col">Cache lookup</th><th scope="col">Code check</th></tr></thead>
        <tbody>{s.rows.map(r => <tr key={r.request ?? r.role}>
          <th scope="row">{r.request ?? "—"}</th><td>{ROLE_WORDS[r.role] ?? r.role}</td><td>{r.cache ? CACHE_WORDS[r.cache] : "—"}</td><td>{outcomeWords(r)}</td>
          <td className="data-table__num">{ms(r.gateway_ms)}</td><td className="data-table__num">{ms(r.lookup_ms)}</td><td>{checkWords(r)}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
    <dl className="ag-defs ag-gw-facts">
      <div><dt>The miss, in the gateway (measured)</dt><dd>{ms(s.miss_ms)}</dd></div>
      <div><dt>Each hit, in the gateway (measured)</dt><dd>{hits.length ? hits.map(h => ms(h)).join(", ") : "None"}
        {median != null ? `; median ${ms(median)}` : hits.length ? ` (no median of ${hits.length === 1 ? "one value" : `${hits.length} values`}: the lab gives one only from 5)` : ""}</dd></div>
      {e && <div><dt>What the {formatCount(e.hits)} {e.hits === 1 ? "hit" : "hits"} did not spend (estimated)</dt>
        <dd>{e.prompt_eval_count == null ? "Not known: the miss reported no counts" : `${formatCount(e.prompt_eval_count)} tokens read, ${e.eval_count == null ? "tokens written not reported" : `${formatCount(e.eval_count)} written`}, ${ns(e.total_duration)} of model time`}.
          {" "}Estimated: it assumes each hit would have cost what the miss did.</dd></div>}
    </dl>
    <div className="ag-stack">
      <h4>Ollama’s own cache, on the requests that reached it (reported by Ollama)</h4>
      <p>A second cache sits inside Ollama: it can reuse its work on the start of a prompt it read before
        (<GlossaryTerm term="Prompt caching">prompt caching</GlossaryTerm>). It saves reading, not writing: a request it helps still goes to
        the model. A hit in the gateway never reaches Ollama, so it has no line here.</p>
      {reached.length
        ? <ul className="ag-list">{reached.map(r => <OllamaCacheLine key={r.request} id={r.request!} />)}</ul>
        : <p>No request of this experiment reached a model.</p>}
    </div>
    <p className="ag-note">A hit skipped the model: no tokens read or written, no model time. It returned the first reply again, byte for byte; a model
      sampling at random might have written another. The hit’s time is the gateway’s own work in the lab’s server; a browser or a program adds its own
      time on top.</p>
  </div>;
}

function BucketChart({ rows, capacity }: { rows: SummaryRow[]; capacity: number }) {
  const points = bucketSteps(rows);
  const ordered = [...rows].filter(r => r.bucket && r.offset_ms != null).sort((a, b) => a.offset_ms! - b.offset_ms!);
  return <figure className="ag-figure">
    <figcaption><strong>Caller burst’s permits as the requests were released</strong> (measured: the bucket’s own level before and after each
      request, drawn at the moment its thread was released, after the first; the table below is the same data). The lab records when each request
      was released, not when it reached the bucket, so two released almost together may have reached it in the other order. A step up of about one
      permit is that, not a refill: in a few milliseconds the bucket gains only a small part of a permit.</figcaption>
    <LineChart series={[{ name: "Permits in caller burst’s bucket", points, dots: true }]} references={[{ y: capacity, label: `Holds ${capacity}` }]}
      xLabel="Released after the first request (ms)" yLabel="Permits" formatY={v => formatNumber(v, { digits: 2 })}
      formatX={v => formatNumber(v, { digits: 3 })} height={200} emptyText="No request of this burst took a permit." />
    <TableScroll label="The bucket’s level, as a table">
      <table className="data-table teaching-table ag-table">
        <caption>The bucket’s level, as a table</caption>
        <thead><tr><th scope="col">Question</th><th scope="col">Released at</th><th scope="col">Permits before</th><th scope="col">Permits after</th></tr></thead>
        <tbody>{ordered.map(r => <tr key={r.request ?? r.k}>
          <th scope="row">{r.k ?? "—"}</th><td className="data-table__num">{formatNumber(r.offset_ms!, { digits: 3 })} ms</td>
          <td className="data-table__num">{formatNumber(r.bucket!.before, { digits: 3 })}</td><td className="data-table__num">{formatNumber(r.bucket!.after, { digits: 3 })}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
  </figure>;
}

function BurstView({ record }: { record: ExperimentRecord }) {
  const s = record.summary!;
  const rows = [...s.rows].sort((a, b) => (a.offset_ms ?? 0) - (b.offset_ms ?? 0));
  const capacity = rows.find(r => r.bucket)?.bucket?.capacity ?? record.settings.limit.capacity;
  const p = s.parallel;
  const working = p?.ollama_working_ns_added == null ? null : p.ollama_working_ns_added / 1e6;
  const together = parallelReading(p?.span_ms ?? null, working);
  // The reading needs two requests or more with Ollama's times: one request alone cannot overlap another.
  const timed = s.rows.filter(r => r.attempts.some(a => a.prompt_eval_duration != null || a.eval_duration != null)).length;
  return <div className="ag-stack">
    <p>{formatCount(s.size ?? rows.length)} different questions (48 + k plants, k = 1 to {formatCount(s.size ?? rows.length)}) were released together
      from one caller, burst, whose bucket started full: {formatCount(capacity)} {capacity === 1 ? "permit" : "permits"}, one added every{" "}
      {record.settings.limit.refill_seconds} s. Each request skipped the cache, so every one let through went to the model.{" "}
      <strong>{formatCount(s.admitted ?? 0)} let through, {formatCount(s.limited ?? 0)} refused</strong> with 429 and a Retry-After time (counted from
      the log).</p>
    <TableScroll label="The burst’s requests">
      <table className="data-table teaching-table ag-table ag-gw-wide">
        <caption>The burst’s requests, in the order they were released: times measured in the lab’s server</caption>
        <thead><tr><th scope="col">Question</th><th scope="col">Request</th><th scope="col">Released at</th><th scope="col">Permits before, after</th>
          <th scope="col">Outcome</th><th scope="col">Retry-After</th><th scope="col">In the gateway</th><th scope="col">The attempt</th><th scope="col">Code check</th></tr></thead>
        <tbody>{rows.map(r => <tr key={r.request ?? r.k}>
          <th scope="row">{r.k ?? "—"}</th><td>{r.request ?? "—"}</td><td className="data-table__num">{r.offset_ms == null ? "—" : `${formatNumber(r.offset_ms, { digits: 3 })} ms`}</td>
          <td className="data-table__num">{r.bucket ? `${formatNumber(r.bucket.before, { digits: 2 })}, ${formatNumber(r.bucket.after, { digits: 2 })}` : "—"}</td>
          <td>{outcomeWords(r)}</td><td className="data-table__num">{r.retry_after == null ? "—" : `${r.retry_after} s`}</td>
          <td className="data-table__num">{ms(r.gateway_ms)}</td><td className="data-table__num">{ms(r.attempts[0]?.wall_ms)}</td><td>{checkWords(r)}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
    <BucketChart rows={rows} capacity={capacity} />
    <dl className="ag-defs ag-gw-facts">
      <div><dt>First attempt sent to last reply (lab’s clock)</dt><dd>{ms(p?.span_ms)}</dd></div>
      <div><dt>Each attempt’s time added up (lab’s clock, includes waiting)</dt><dd>{ms(p?.attempt_ms_added)}</dd></div>
      <div><dt>Ollama’s working time added up (its own report)</dt><dd>{working == null ? "Not reported" : ms(working)}</dd></div>
    </dl>
    <p className="ag-note">{working == null || p?.span_ms == null || timed < 2 ? "Fewer than two requests reached the model with Ollama’s times, so whether it worked on them at once is not known."
      : together ? "Ollama’s working time added up is longer than the span, so it must have computed some of these requests at the same time."
        : together === false ? "Ollama’s working time fits inside the span, so these numbers do not show Ollama computing the requests at the same time: they may have waited for each other in Ollama’s queue, and if so, later replies were slower for a reason that is not the gateway’s."
          : "Ollama’s working time added up is only slightly longer than the span (by less than a tenth), too close to the lab’s own timing to say."}
      {" "}Ollama decides how many requests one model works on at once (its <code>OLLAMA_NUM_PARALLEL</code> setting); the lab does not know or change it.
      A refused request asked no model and took only the gateway’s own time.</p>
  </div>;
}

function FallbackView({ record }: { record: ExperimentRecord }) {
  const s = record.summary!;
  const main = s.rows.find(r => r.role === "fallback");
  const baseline = s.rows.find(r => r.role === "direct_to_fallback");
  const fallbackName = record.settings.route?.fallback?.name ?? "the fallback";
  const firstName = record.settings.route?.first.name ?? "the first model";
  return <div className="ag-stack">
    <p>First the worked example went straight to {fallbackName}, as a baseline. Then it went through the route with{" "}
      {s.failure === "injected" ? "its first attempt refused by the lab itself" : `the first model’s attempt given 1 s (the fallback keeps the settings’ ${record.settings.limits.attempt_seconds} s)`}.
      Both skipped the cache and took no permit.</p>
    {s.injected && <p className="note">{s.injected} This is not a real failure: it measures what the fallback itself costs without waiting for a time limit.</p>}
    <p role="note"><strong>{s.fell_back ? `It fell back: ${fallbackName} answered.`
      : s.first_answered_in_time ? `${firstName} answered in time, so there was no fallback.` : "No model answered."}</strong>
      {s.first_answered_in_time && s.failure === "time" && " It finished inside the 1 s limit (the example lets it write at most 64 tokens). Start the fallback again with the first attempt refused by the lab to see what a fallback costs."}</p>
    {main && <AttemptRows rows={[baseline, main].filter((r): r is SummaryRow => !!r)} label="The fallback experiment’s attempts" />}
    <dl className="ag-defs ag-gw-facts">
      <div><dt>Time lost on the first attempt (measured)</dt><dd>{s.time_lost_ms == null ? "None: there was no second attempt" : ms(s.time_lost_ms)}</dd></div>
      <div><dt>{fallbackName} loading for the fallback attempt (Ollama’s load time)</dt><dd>{s.fallback_load_duration == null ? "—" : ns(s.fallback_load_duration)}</dd></div>
      <div><dt>Straight to {fallbackName}, in the gateway (measured)</dt><dd>{ms(s.baseline_ms)}</dd></div>
      <div><dt>Through the route with the failure, in the gateway (measured)</dt><dd>{ms(s.with_fallback_ms)}</dd></div>
      <div><dt>Code check, straight to {fallbackName}</dt><dd>{baseline ? checkWords(baseline) : "—"}</dd></div>
      <div><dt>Code check, through the route ({main?.model_answered ?? "no model"} answered)</dt><dd>{main ? checkWords(main) : "—"}</dd></div>
    </dl>
    <p className="ag-note">Tokens spent by an attempt that ended at its time limit are not known: Ollama sends no counts for a request it did not finish.
      Loading {fallbackName} may push {firstName} out of memory, which is Ollama’s choice; the next request to {firstName} (Send one request, above)
      shows its own load time in its attempts table.</p>
  </div>;
}

function TimeLimitView({ record }: { record: ExperimentRecord }) {
  const s = record.summary!;
  const outside = s.probe_wall_ms != null && s.probe_total_duration != null ? s.probe_wall_ms - s.probe_total_duration / 1e6 : null;
  return <div className="ag-stack">
    <p>A long answer (up to 512 tokens) was sent with a 3 s attempt and overall limit and no fallback; straight after it, a one-token probe to the
      same model. Both skipped the cache and took no permit.</p>
    <dl className="ag-defs ag-gw-facts">
      <div><dt>The long answer’s limit</dt><dd>{s.limit_s == null ? "—" : `${formatNumber(s.limit_s, { digits: 1 })} s`}</dd></div>
      <div><dt>When it ended (measured, from the request’s start)</dt><dd>{s.ended_ms == null ? "—" : formatDuration(s.ended_ms, "ms")}</dd></div>
      <div><dt>How it ended</dt><dd>{s.ended ? ATTEMPT_WORDS[s.ended] : "—"}{s.timed_out ? "; the gateway answered 504" : ""}</dd></div>
      <div><dt>Its tokens</dt><dd>{s.timed_out ? "Not known: Ollama sends no counts for a request it did not finish" : "As in the table below"}</dd></div>
      <div><dt>The probe’s attempt (measured)</dt><dd>{ms(s.probe_wall_ms)}</dd></div>
      <div><dt>The probe inside Ollama (Ollama’s total, of which loading)</dt><dd>{ns(s.probe_total_duration)}, {ns(s.probe_load_duration)}</dd></div>
    </dl>
    <AttemptRows rows={s.rows} label="The time-limit experiment’s attempts" />
    <p className="ag-note">{s.timed_out ? <>The gateway closed its connection at the limit. Whether Ollama then stopped writing the long answer is not reported;
      the probe is the lab’s way to ask. Its time outside the model (its attempt less Ollama’s total) was {outside == null ? "not worked out" : ms(outside)}.
      If Ollama had still been writing the long answer and worked on one request at a time, the probe would have waited for it, and that time would be
      long. This is an inference from two measured values, not a reading of Ollama’s state.</>
      : "The long answer finished inside its limit, so this run does not show what a time limit leaves behind."}</p>
  </div>;
}

function ExperimentView({ record }: { record: ExperimentRecord }) {
  const active = isActive(record.state);
  const s = record.settings;
  return <article className="ag-block ag-gw-card" aria-labelledby={`ag-gw-exp-${record.id}`}>
    <h3 id={`ag-gw-exp-${record.id}`} tabIndex={-1}>{EXPERIMENT_WORDS[record.kind]}, {record.id}: {STATE_WORDS[record.state].toLowerCase()}</h3>
    <dl className="ag-defs ag-gw-facts">
      <div><dt>Started</dt><dd>{when(record.started_at)}{record.ended_at ? `; ended ${when(record.ended_at)}` : ""}</dd></div>
      {record.kind !== "cache" && record.kind !== "time_limit" && <div><dt>Chosen</dt><dd>{optionsWords(record)}</dd></div>}
      <div><dt>The gateway’s settings when it started</dt><dd>Route {s.route ? `${s.route.first.name}${s.route.fallback ? ` then ${s.route.fallback.name}` : ""}` : "none"};
        attempts {s.limits.attempt_seconds} s, overall {s.limits.overall_seconds} s; bucket {s.limit.capacity}, one every {s.limit.refill_seconds} s</dd></div>
      <div><dt>Requests sent</dt><dd>{formatCount(record.steps.length)} of {formatCount(planned(record))}</dd></div>
    </dl>
    {record.error && <ErrorState error={new ApiError({ status: 0, code: record.error.code, message: record.error.message, hint: null })} />}
    {active ? <Loading label={`Running: ${formatCount(record.steps.length)} of ${formatCount(planned(record))} requests sent`} />
      : !record.summary ? <p className="note">This record holds no summary{record.state === "interrupted" ? ": the lab stopped while it ran" : ""}. Its requests are in the request log.</p>
        : !record.summary.rows.length ? <Empty title="No request was sent" hint="It was stopped before its first request." />
          : record.kind === "cache" ? <CacheView record={record} />
            : record.kind === "burst" ? <BurstView record={record} />
              : record.kind === "fallback" ? <FallbackView record={record} />
                : <TimeLimitView record={record} />}
  </article>;
}

function useEndRead(record: ExperimentRecord | undefined, client: ReturnType<typeof useQueryClient>) {
  const was = useRef<{ id: string; state: ExperimentRecord["state"] } | null>(null);
  useEffect(() => {
    const before = was.current;
    if (before && record && before.id === record.id && isActive(before.state) && !isActive(record.state)) void client.invalidateQueries({ queryKey: gatewayKey });
    was.current = record ? { id: record.id, state: record.state } : null;
  }, [record, client]);
}

export function GatewayExperiments({ gateway, connection, agents }: { gateway: GatewayOverview; connection: Connection | undefined; agents: Active | null }) {
  const client = useQueryClient();
  const list = useGatewayExperiments();
  const [chosen, setChosen] = useState<string | null>(null);
  const [size, setSize] = useState<number>(8);
  const [failure, setFailure] = useState<Failure>("time");
  const runningId = gateway.experiment?.id ?? list.data?.running?.id ?? null;
  const shownId = chosen ?? runningId ?? list.data?.experiments[0]?.id ?? null;
  const shown = useGatewayExperiment(shownId);
  // The running experiment is read while it runs even when another record is shown, so its end is seen and Stop stays offered.
  const live = useGatewayExperiment(runningId);
  const record = shown.data;
  const heading = useRef<HTMLDivElement>(null);

  // When an experiment stops running, everything it changed is read again: the log, the cache, the overview's lock.
  useEndRead(record, client);
  useEndRead(live.data, client);

  const start = useMutation({
    mutationFn: startExperiment,
    onSuccess: started => {
      client.setQueryData(gatewayExperimentKey(started.id), started);
      setChosen(started.id);
      void client.invalidateQueries({ queryKey: gatewayKey, predicate: q => q.queryKey[2] !== "experiment" });
      heading.current?.focus();
    },
  });
  // Stop's button is disabled once pressed and goes when the experiment ends, so focus moves to the record shown, as after Start.
  const stop = useMutation({ mutationFn: stopExperiment, onSuccess: stopped => { client.setQueryData(gatewayExperimentKey(stopped.id), stopped); heading.current?.focus(); } });
  const blocks = startBlocks(gateway, connection, agents);
  const busy = start.isPending || !!blocks.all;
  const running = live.data && isActive(live.data.state) ? live.data : record && isActive(record.state) ? record : null;
  const go = (kind: ExperimentKind) => {
    stop.reset();
    start.mutate(kind === "burst" ? { kind, size } : kind === "fallback" ? { kind, failure } : { kind });
  };
  const announce = start.isPending ? "Starting the experiment." : running ? `${EXPERIMENT_WORDS[running.kind]}: ${formatCount(running.steps.length)} of ${formatCount(planned(running))} requests sent.`
    : record ? `${EXPERIMENT_WORDS[record.kind]}: ${STATE_WORDS[record.state].toLowerCase()}.` : "";
  const startProps = (kind: ExperimentKind, control: ExplainedControl) => ({ type: "button" as const, className: "button",
    disabled: busy || !!blocks[kind], "aria-describedby": `ag-gw-exp-sends ${control["aria-describedby"] ?? ""}`.trim(), onClick: () => go(kind) });

  return <div className="ag-stack">
    <p>Each experiment sends the worked example’s requests through the same gateway code, one experiment at a time, and keeps a record whose figures
      the server works out from the requests’ own log lines. Only the burst takes permits; the others pass the rate limit by, so it cannot hide what they
      measure. Each refuses to start while an agents run is going, because its model calls would share Ollama with this one’s.</p>
    <ul className="ag-list">
      <li><strong>{EXPERIMENT_WORDS.cache}</strong>: the example five times, one after another: one miss, then four hits (the cache must be on).</li>
      <li><strong>{EXPERIMENT_WORDS.burst}</strong>: a <GlossaryTerm term="Burst">burst</GlossaryTerm> of 4, 8 or 12 different questions at once from one
        caller, to see the bucket let some through and refuse the rest.</li>
      <li><strong>{EXPERIMENT_WORDS.fallback}</strong>: the first model made to fail, by a 1 s attempt limit or by the lab refusing the attempt itself, so
        the fallback model answers; beside it, the example sent straight to the fallback.</li>
      <li><strong>{EXPERIMENT_WORDS.time_limit}</strong>: a long answer with a 3 s limit and no fallback, then a one-token probe to see what the limit left
        behind in Ollama.</li>
    </ul>
    <div className="ag-fields">
      <Explained id="agents.gateway.burst_size">
        {control => <label className="field"><span className="field__label">Questions in the burst</span>
          <select {...control} value={size} disabled={start.isPending} onChange={event => setSize(Number(event.target.value))}>
            {gateway.limits.burst_sizes.map(n => <option key={n} value={n}>{n}</option>)}
          </select></label>}
      </Explained>
      <Explained id="agents.gateway.failure">
        {control => <label className="field"><span className="field__label">How the first model fails</span>
          <select {...control} value={failure} disabled={start.isPending} onChange={event => setFailure(event.target.value as Failure)}>
            <option value="time">{FAILURE_WORDS.time}</option>
            <option value="injected">{FAILURE_WORDS.injected}</option>
          </select></label>}
      </Explained>
    </div>
    <p className="ag-note" id="ag-gw-exp-sends">Each Start sends its requests to the gateway as caller experiment (the burst as caller burst); the gateway sends
      them to {gateway.settings.route ? gateway.settings.route.first.name : "the route’s first model"}{gateway.settings.route?.fallback ? ` and ${gateway.settings.route.fallback.name}` : ""} in Ollama on this computer.</p>
    <div className="ag-choices">
      <Explained action="agents.gateway.experiment_cache">
        {control => <button {...control} {...startProps("cache", control)}>Start: cache: one miss, then hits</button>}
      </Explained>
      <Explained action="agents.gateway.experiment_burst">
        {control => <button {...control} {...startProps("burst", control)}>Start: a burst</button>}
      </Explained>
      <Explained action="agents.gateway.experiment_fallback">
        {control => <button {...control} {...startProps("fallback", control)}>Start: fallback</button>}
      </Explained>
      <Explained action="agents.gateway.experiment_time_limit">
        {control => <button {...control} {...startProps("time_limit", control)}>Start: a time limit</button>}
      </Explained>
      {running && <Explained action="agents.gateway.experiment_stop">
        {control => <button {...control} type="button" className="button" disabled={running.state !== "running" || stop.isPending}
          onClick={() => stop.mutate(running.id)}>Stop the experiment</button>}
      </Explained>}
    </div>
    {blocks.all ? <p className="note">{blocks.all}</p>
      : (["cache", "fallback"] as const).map(k => blocks[k] && <p key={k} className="ag-note">{EXPERIMENT_WORDS[k]}: {blocks[k]}</p>)}
    <p className="visually-hidden" role="status" aria-live="polite">{announce}</p>
    {start.isError && <ErrorState error={start.error} />}
    {stop.isError && <ErrorState error={stop.error} />}
    <div ref={heading} tabIndex={-1} className="ag-stack" role="group" aria-label="The experiment shown">
      {!shownId ? (list.isPending ? <Loading label="Reading the kept experiments" />
        : list.isError ? <ErrorState error={list.error} retry={() => void list.refetch()} />
          : <Empty title="No experiment yet" hint="Press one of the Start buttons. Its requests, tables and chart appear here, and its record is kept." />)
        : shown.isPending ? <Loading label="Reading the experiment’s record" />
          : shown.isError ? <ErrorState error={shown.error} retry={() => void shown.refetch()} />
            : <ExperimentView key={shown.data.id} record={shown.data} />}
    </div>
    {list.data && list.data.experiments.length > 0 && <TableScroll label="The kept experiments">
      <table className="data-table teaching-table ag-table ag-gw-wide">
        <caption>The kept experiments, newest first (at most {formatCount(gateway.limits.experiments_kept)})</caption>
        <thead><tr><th scope="col">Experiment</th><th scope="col">Started</th><th scope="col">Chosen</th><th scope="col">State</th><th scope="col">Requests</th><th scope="col">Show</th></tr></thead>
        <tbody>{list.data.experiments.map(e => <tr key={e.id} aria-selected={e.id === shownId}>
          <th scope="row">{EXPERIMENT_WORDS[e.kind]}</th><td>{when(e.started_at)}</td><td>{optionsWords(e)}</td><td>{STATE_WORDS[e.state]}</td>
          <td className="data-table__num">{formatCount(e.steps.length)}</td>
          <td><button type="button" className="button button--small" data-no-explain="view" aria-pressed={e.id === shownId}
            onClick={() => { setChosen(e.id); heading.current?.focus(); }}>{e.id === shownId ? `Shown: ${e.id}` : `Show ${e.id}`}</button></td>
        </tr>)}</tbody>
      </table>
    </TableScroll>}
  </div>;
}
