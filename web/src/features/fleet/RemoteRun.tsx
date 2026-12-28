/**
 * The copy of a run sent to another machine (`/machines/:machine/runs/:run`; task 11 of
 * the fleet plan; server `fleet/remote_runs.py`).
 *
 * The run trains on the machine; this lab keeps its record of the send and a copy of the
 * rows it fetched. The page says so first, names the machine and when it was last heard,
 * and captions every number the machine reported ("Reported by <machine> at <time>").
 * Everything the machine reported (its status, step and total, names, device, versions,
 * every row value) is a claim: it is shown as text or numbers only, cleaned and cut, and
 * never trusted for layout. A step or total that is not a whole number from 0 is said to
 * be one this lab cannot show, and a bar is drawn only for two such counts. Rows reach
 * the loss chart only through `remoteRows.ts`, which checks every value's type.
 *
 * Following is driven by this page (`pageDriven.ts`): one `progress` every 2 seconds while
 * the page is in view and the run unsettled, at once again while the machine has more
 * rows, every 10 seconds after three failures, never while hidden or after leaving, and
 * not at all once the machine was removed or the answer is one only the person can change
 * (key refused, identity changed, run deleted there, not this lab's run). Fetch the
 * latest now makes one exchange on a press.
 *
 * Stop asks first and relays the machine's answer, or says the run continues there when
 * the machine could not be reached. Forget this copy is the shared deletion preview; the
 * run on the machine is not stopped. A copy offers nothing that needs the run's weights.
 * While the run here that it was sent from still exists, the page links the comparison
 * of the two (`/runs/compare?ids=<local>,m:<machine>:<run>`).
 */

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { type KeyboardEvent, type ReactNode, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router";
import { ApiError } from "../../api/client";
import { ConfirmDeletion, serverDeletion } from "../../components/ConfirmDeletion";
import { Explained } from "../../components/ControlHelp";
import { formatBytes, formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { LossChart } from "../runs/RunCharts";
import { comparePath, formatLoss, RUN_STATUS_LABELS, runQuery } from "../../api/runQueries";
import { RunStatusWord } from "../runs/RunStatusWord";
import { fetchCopy, followRemoteRun, type RemoteRunView, remoteRunQuery, remoteRunsQuery, stopRemoteRun } from "./api";
import { usePageVisible } from "./autoCheck";
import { stateWords, type StateWords } from "./fleetWords";
import { shown, when } from "./MachineCard";
import { type Step, usePageDriven } from "./pageDriven";
import { evalRows, reportedCount, stepRows, stepText } from "./remoteRows";
import "./fleet.css";

const NAME = 80;
const TEXT = 200;
const ID = /^[0-9a-f]{32}$/;
const RUN = /^[0-9a-f]{12}$/;
/** Pages of the copy read on opening: at most this many (2,000 rows each). */
export const COPY_PAGES = 25;
const ACTIVE = new Set(["queued", "running", "paused"]);

/** Answers after which asking again cannot help until the person acts. */
const STOPS: ReadonlySet<string> = new Set([
  "fleet_machine_unknown", "fleet_identity_changed", "fleet_key_rejected", "fleet_run_deleted", "fleet_not_yours",
  "unsafe_fleet_store", "fleet_remote_run_unknown",
]);

type Fields = Record<string, unknown>;
const object = (value: unknown): Fields | null => typeof value === "object" && value !== null && !Array.isArray(value) ? value as Fields : null;
const finite = (value: unknown): number | null => typeof value === "number" && Number.isFinite(value) ? value : null;
const sentence = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);
const rows = (count: number, noun: string) => `${formatCount(count)} ${noun}${count === 1 ? "" : "s"}`;

/** The state an error stands for: a machine's refusal of this run is its own code. */
function stateCode(error: Fields | null): string | null {
  if (!error) return null;
  const code = typeof error.code === "string" ? error.code : null;
  const machineCode = typeof error.machine_code === "string" ? error.machine_code : null;
  if (code === "fleet_refused" && (machineCode === "fleet_run_deleted" || machineCode === "fleet_not_yours")) return machineCode;
  return code;
}

/** The time now, refreshed every 5 seconds while the page is in view (for "last heard"). */
function useNow(): number {
  const visible = usePageVisible();
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!visible) return;
    setNow(Date.now());
    const timer = window.setInterval(() => setNow(Date.now()), 5_000);
    return () => window.clearInterval(timer);
  }, [visible]);
  return now;
}

function ago(seconds: number): string {
  if (seconds < 60) return `${Math.max(0, Math.round(seconds))} s ago`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)} min ago`;
  if (seconds < 86_400) return `${Math.floor(seconds / 3600)} h ago`;
  return `${Math.floor(seconds / 86_400)} days ago`;
}

/** The copy's rows as kept here, read page by page on opening, with the rows each follow added. */
function useCopyRows(machine: string, run: string, enabled: boolean) {
  const [rows, setRows] = useState<unknown[]>([]);
  const [state, setState] = useState<{ at: "loading" | "ready" | "error"; error?: unknown; capped?: boolean; damaged?: boolean }>({ at: "loading" });
  const [generation, setGeneration] = useState(0);

  useEffect(() => {
    if (!enabled) return;
    const abort = new AbortController();
    setState({ at: "loading" });
    (async () => {
      const found: unknown[] = [];
      let after = 0;
      let damaged = false;
      for (let page = 0; page < COPY_PAGES; page += 1) {
        const answer = await fetchCopy(machine, run, after, 0, abort.signal);
        const added = Array.isArray(answer.rows) ? answer.rows.map(item => object(item)?.row) : [];
        found.push(...added);
        damaged ||= answer.damaged === true;
        if (answer.more?.metrics !== true || added.length === 0) {
          setRows(found);
          setState({ at: "ready", damaged });
          return;
        }
        after += added.length;
      }
      setRows(found);
      setState({ at: "ready", capped: true, damaged });
    })().catch((error: unknown) => {
      if (!abort.signal.aborted) setState({ at: "error", error });
    });
    return () => abort.abort();
  }, [machine, run, enabled, generation]);

  const append = useCallback((added: unknown[]) => {
    if (added.length > 0) setRows(current => [...current, ...added]);
  }, []);
  const reload = useCallback(() => setGeneration(value => value + 1), []);
  return { rows, state, append, reload };
}

function Fact({ name, children }: { name: string; children: ReactNode }) {
  return <div className="fleet-card__fact"><dt>{name}</dt><dd>{children ?? "Not reported"}</dd></div>;
}

function Words({ words, machineName, alert = false }: { words: StateWords; machineName: string; alert?: boolean }) {
  return (
    <div className={`fleet-card__words fleet-card__words--${words.tone === "danger" ? "danger" : "warn"}`} role={alert ? "alert" : undefined}>
      <p><strong>{words.title}.</strong> {words.what}</p>
      {words.quote ? (
        <blockquote className="fleet-card__quote">
          {sentence(machineName)} said: “{shown(words.quote.message, 300) ?? ""}”{shown(words.quote.hint, 300) ? ` and suggested: “${shown(words.quote.hint, 300)}”` : ""}
        </blockquote>
      ) : null}
      {words.next ? <p>{words.next}</p> : null}
    </div>
  );
}

function Progress({ step, total }: { step: unknown; total: unknown }) {
  const done = reportedCount(step);
  const of = reportedCount(total);
  const text = stepText(step, total);
  if (done === null || of === null || of === 0) return <span className="progress__text fleet-remote__step">{text}</span>;
  const fraction = Math.min(1, done / of);
  return (
    <span className="progress">
      <span className="progress__bar" role="progressbar" aria-label="Steps taken, as reported" aria-valuemin={0} aria-valuemax={of} aria-valuenow={Math.min(done, of)}>
        <span className="progress__fill" style={{ inlineSize: `${fraction * 100}%` }} />
      </span>
      <span className="progress__text fleet-remote__step">{text}</span>
    </span>
  );
}

/** Stop, offered while the machine reports the run active; its answer stays shown after the status changes. */
function StopRun({ view, machineName, offered }: { view: RemoteRunView; machineName: string; offered: boolean }) {
  const client = useQueryClient();
  const [asking, setAsking] = useState(false);
  const [result, setResult] = useState<{ text: string; words: StateWords | null; key: number } | null>(null);
  const opener = useRef<HTMLButtonElement>(null);
  const question = useRef<HTMLHeadingElement>(null);
  const resultLine = useRef<HTMLDivElement>(null);
  const pending = useRef(false);
  const [waiting, setWaiting] = useState(false);

  useLayoutEffect(() => { if (asking) question.current?.focus(); }, [asking]);
  useLayoutEffect(() => { if (result) resultLine.current?.focus(); }, [result]);

  const keep = () => {
    // The opener stays drawn, so focus can move before the question goes.
    opener.current?.focus();
    setAsking(false);
  };
  const stop = () => {
    if (pending.current) return;
    pending.current = true;
    setWaiting(true);
    stopRemoteRun(view.machine, view.run_id).then(answer => {
      client.setQueryData(remoteRunQuery(view.machine, view.run_id).queryKey, answer.run);
      void client.invalidateQueries({ queryKey: remoteRunsQuery.queryKey, exact: true });
      const at = when(reportedCount(answer.run.stop_asked_at)) ?? "now";
      if (answer.error) {
        const words = stateWords(stateCode(answer.error) ?? "", answer.error, { machineName });
        setResult(previous => ({ text: shown(answer.outcome, 300) ?? `${sentence(machineName)} did not confirm the stop.`, words, key: (previous?.key ?? 0) + 1 }));
      } else {
        const status = typeof answer.run.status === "string" ? RUN_STATUS_LABELS[answer.run.status] ?? "not a status this lab knows" : "not reported";
        setResult(previous => ({ text: `Asked ${machineName} to stop at ${at}. It answered: ${status}.`, words: null, key: (previous?.key ?? 0) + 1 }));
      }
    }, (error: unknown) => {
      const code = error instanceof ApiError ? error.code : "server_unreachable";
      setResult(previous => ({ text: `This lab could not ask ${machineName}; the run continues there.`,
        words: stateWords(code, error instanceof ApiError ? error.fields : {}, { machineName, serverWords: error instanceof ApiError
          ? { message: error.message, hint: error.hint ?? "" } : { message: "The lab's server did not answer.", hint: "Check that it is running." } }),
        key: (previous?.key ?? 0) + 1 }));
    }).finally(() => {
      pending.current = false;
      setWaiting(false);
      setAsking(false);
    });
  };
  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key === "Escape" && !pending.current) {
      event.preventDefault();
      keep();
    }
  };

  return <>
    {offered ? <Explained action="fleet.remote.stop_ask">
      {control => <button {...control} ref={opener} type="button" className="button" aria-expanded={asking} onClick={() => setAsking(true)}>Stop</button>}
    </Explained> : null}
    {asking && offered ? (
      <section className="fleet-card__words" aria-labelledby="fleet-remote-stop" onKeyDown={onKeyDown}>
        <h3 id="fleet-remote-stop" ref={question} tabIndex={-1}>Stop this run on {machineName}?</h3>
        <p>
          {sentence(machineName)} stops it as its own Stop does: a running run saves a <GlossaryTerm term="Checkpoint">checkpoint</GlossaryTerm> there
          when it can, then stops; a queued one leaves the queue. The copy here keeps what was fetched.
        </p>
        <div className="fleet-card__actions">
          <Explained action="fleet.remote.stop">
            {control => <button {...control} type="button" className="button button--danger" aria-disabled={waiting} onClick={stop}>Stop the run there</button>}
          </Explained>
          <button type="button" className="button" data-no-explain="disclosure" onClick={keep}>Keep it running</button>
        </div>
      </section>
    ) : null}
    {result ? (
      <div key={result.key} ref={resultLine} tabIndex={-1} role="status">
        <p>{result.text}</p>
        {result.words ? <Words words={result.words} machineName={machineName} /> : null}
      </div>
    ) : null}
  </>;
}

export function RemoteRun() {
  const { machine = "", run = "" } = useParams();
  const valid = ID.test(machine) && RUN.test(run);
  const client = useQueryClient();
  const navigate = useNavigate();
  const query = useQuery({ ...remoteRunQuery(machine, run), enabled: valid });
  const view = query.data;
  // The run here it was sent from, asked of this lab only (never the machine), so the
  // comparison is offered only while that run still exists.
  const sentFrom = typeof view?.from_run === "string" && RUN.test(view.from_run) ? view.from_run : null;
  const sentFromRun = useQuery({ ...runQuery(sentFrom ?? ""), enabled: sentFrom !== null, retry: false });
  const copy = useCopyRows(machine, run, valid && query.isSuccess);
  const [followError, setFollowError] = useState<Fields | null>(null);
  // Rows still on the machine (a full page, or a copy to fetch again) when the last answer
  // came: followed on even after the run settled there, until the copy has them.
  const [catchingUp, setCatchingUp] = useState(false);
  const now = useNow();

  const machineName = shown(view?.machine_name, NAME) ?? "the machine";
  const lastState = typeof view?.last_state === "string" ? view.last_state : null;
  const stopped = !view || view.machine_removed || (lastState !== null && STOPS.has(lastState));

  const step = useCallback(async (): Promise<Step> => {
    try {
      const answer = await followRemoteRun(machine, run);
      client.setQueryData(remoteRunQuery(machine, run).queryKey, answer.run);
      if (answer.diverged) copy.reload();
      else copy.append(Array.isArray(answer.rows) ? answer.rows : []);
      setFollowError(object(answer.error));
      const code = stateCode(object(answer.error));
      const left = !code && (answer.diverged === true || answer.more?.metrics === true || answer.more?.hardware === true);
      setCatchingUp(left);
      if (code) return STOPS.has(code) ? "stop" : "failed";
      if (left) return "more";
      return answer.run.settled ? "stop" : "ok";
    } catch (error) {
      if (error instanceof ApiError && error.code === "fleet_remote_run_busy") return "ok";
      setFollowError(error instanceof ApiError ? { ...error.fields, code: error.code, message: error.message, hint: error.hint }
        : { code: "server_unreachable", message: "The lab's server did not answer.", hint: "Check that it is running." });
      return error instanceof ApiError && STOPS.has(error.code) ? "stop" : "failed";
    }
  }, [client, copy, machine, run]);

  const { now: fetchNow, failures } = usePageDriven({ step, enabled: valid && !!view && (!view.settled || catchingUp) && !stopped });

  const steps = useMemo(() => stepRows(copy.rows, run), [copy.rows, run]);
  const evals = useMemo(() => evalRows(copy.rows, run), [copy.rows, run]);

  const title = valid ? `Copy of run ${run}${view ? ` from ${machineName}` : ""}` : "Copy of a run";
  if (!valid) {
    return <Page title={title}><Empty title="No copy at this address" hint={<Link to="/runs">Back to Runs</Link>} /></Page>;
  }
  if (query.isPending) return <Page title={title}><Loading label="Loading the copy" /></Page>;
  if (query.isError || !view) {
    const error = query.error;
    const words = stateWords(error instanceof ApiError ? error.code : "server_unreachable", error instanceof ApiError ? error.fields : {},
      { serverWords: error instanceof ApiError ? { message: error.message, hint: error.hint ?? "" } : { message: "The lab's server did not answer.", hint: "Try again." } });
    return <Page title={title}>
      <div className="state state--error" role="alert"><p className="state__message">{words.what}</p><p className="state__hint">{words.next}</p></div>
      <p><Link to="/runs">Back to Runs</Link></p>
    </Page>;
  }

  const heardAt = reportedCount(view.heard_at);
  const heard = when(heardAt) === null ? null : heardAt;
  const heardWords = heard === null ? "not heard from since it was sent" : `last heard ${ago(now / 1000 - heard)}, at ${when(heard)}`;
  const reported = heard === null ? null : `Reported by ${machineName} at ${when(heard)}`;
  const status = typeof view.status === "string" && view.status in RUN_STATUS_LABELS ? view.status : null;
  const environment = object(view.environment) ?? {};
  const summary = object(view.summary) ?? {};
  const losses = object(view.losses) ?? {};
  const runError = object(view.error);
  const settings = object(view.settings) ?? {};
  const data = object(view.data) ?? {};
  const copyFacts = object(view.copy) ?? {};
  const fromRun = sentFrom;
  const compareHref = fromRun && sentFromRun.isSuccess ? comparePath([fromRun, `m:${machine}:${run}`]) : null;
  const devices = Array.isArray(environment.devices) ? environment.devices.slice(0, 16).map(item => shown(item, 40)).filter(Boolean).join(", ") : null;
  const state = view.machine_removed ? stateWords("fleet_machine_removed", {}, { machineName })
    : followError ? stateWords(stateCode(followError) ?? "", followError, { machineName, serverWords: { message: shown(followError.message, 300) ?? "", hint: shown(followError.hint, 300) ?? "" } })
    : lastState && lastState !== "reachable" ? stateWords(lastState, object(view.last_error) ?? {}, { machineName,
      serverWords: { message: shown(object(view.last_error)?.message, 300) ?? "The last request did not work.", hint: "Fetch the latest again." } })
    : null;
  const diverged = reportedCount(copyFacts.diverged_at);
  const refetches = reportedCount(copyFacts.refetches) ?? 0;
  const stopAsked = reportedCount(view.stop_asked_at);
  const peak = reportedCount(summary.peak_rss_bytes);
  const peakGpu = reportedCount(summary.peak_gpu_bytes);
  const speed = finite(summary.mean_tokens_per_s);
  const duration = finite(summary.duration_s);
  const valLoss = finite(losses.val_loss);
  const trainLoss = finite(losses.train_loss);

  const lede = <>
    A copy, kept in this lab, of a run that trains on {machineName}: the settings and data identities this lab sent, and
    the rows it fetched from {machineName}. The run itself, with its weights and saves, is on {machineName}.
  </>;

  return (
    <Page title={title} lede={lede}>
      <section className="fleet-remote" aria-label="The run on the machine">
        <div className="run-header__status">
          {status ? <RunStatusWord status={status} /> : <span className="status">Status not reported</span>}
          <Progress step={view.step} total={view.total_steps} />
        </div>
        <p className="fleet-card__hint">
          {sentence(machineName)}{view.machine_removed ? " (removed from this lab)" : ""}: {heardWords}.
          {reported ? ` ${reported}: the status, step and every figure below are what ${machineName} said, shown as it said them.` : ""}
        </p>
        {state ? <Words words={state} machineName={machineName} /> : null}
        {!view.machine_removed && !view.settled && !stopped
          ? <p className="fleet-card__hint">This page asks {machineName} for new rows every {failures >= 3 ? 10 : 2} seconds while it is open and in view, and nothing while it is hidden or closed.</p>
          : null}
        {stopAsked !== null && when(stopAsked) ? (object(view.stop_error)
          ? status !== null && ACTIVE.has(status) && <p>This lab tried to ask {machineName} to stop at {when(stopAsked)}, but the request did not get an answer, so the run may still be running there. Stop asks again.</p>
          : <p>Asked {machineName} to stop at {when(stopAsked)}; the status follows from what it reports.</p>) : null}
        {runError ? (
          <Words machineName={machineName} words={{ title: "The run failed there", tone: "warn", what: `${sentence(machineName)} reported that the run failed.`,
            next: "Its full record is on that machine's run page.", quote: { code: shown(runError.code, 64) ?? "", message: shown(runError.message, 300) ?? "", hint: shown(runError.hint, 300) ?? "" } }} />
        ) : null}
        <div className="fleet-card__actions">
          {!view.machine_removed ? <Explained action="fleet.remote.fetch">
            {control => <button {...control} type="button" className="button" onClick={() => { void fetchNow(); }}>Fetch the latest now</button>}
          </Explained> : null}
          {!view.machine_removed ? <StopRun view={view} machineName={machineName} offered={status !== null && ACTIVE.has(status)} /> : null}
          {compareHref ? <Link className="button" to={compareHref}>Compare with the run it was sent from</Link> : null}
        </div>
      </section>

      <section className="fleet-remote" aria-labelledby="fleet-remote-reported">
        <h2 className="section__title" id="fleet-remote-reported">{reported ?? `Not yet reported by ${machineName}`}</h2>
        <dl className="fleet-card__facts">
          <Fact name="Device">{shown(view.device, 40)}</Fact>
          <Fact name="Lab version (when the run was queued)">{shown(view.lab_version, 80)}</Fact>
          <Fact name="PyTorch">{shown(environment.torch_version, 80)}</Fact>
          <Fact name="Python">{shown(environment.python_version, 80)}</Fact>
          <Fact name="Operating system">{shown(environment.operating_system, TEXT)}</Fact>
          <Fact name="Processor kind">{shown(environment.machine, 40)}</Fact>
          <Fact name="Devices it has">{devices || null}</Fact>
          <Fact name="CPU threads">{reportedCount(environment.threads) === null ? null : formatCount(environment.threads as number)}</Fact>
          <Fact name="Last validation loss">{valLoss === null ? null : formatLoss(valLoss)}</Fact>
          <Fact name="Last training loss">{trainLoss === null ? null : formatLoss(trainLoss)}</Fact>
          <Fact name="Mean tokens per second">{speed === null ? null : formatCount(Math.round(speed))}</Fact>
          <Fact name="Training time">{duration === null ? null : `${formatCount(Math.round(duration))} s`}</Fact>
          <Fact name="Peak memory of its lab">{peak === null ? null : formatBytes(peak)}</Fact>
          <Fact name="Peak accelerator memory">{peakGpu === null ? null : formatBytes(peakGpu)}</Fact>
        </dl>
      </section>

      <section className="fleet-remote" aria-label="Loss, from the copy">
        {copy.state.at === "loading" && copy.rows.length === 0 ? <Loading label="Reading the copy" />
          : copy.state.at === "error" ? <ErrorState error={copy.state.error} retry={copy.reload} />
          : steps.length === 0 && evals.length === 0
            ? <Empty title="No rows copied yet" hint={view.settled ? `${sentence(machineName)} reported no training steps for this run.` : `Rows appear here as this page fetches them from ${machineName}.`} />
            : <LossChart steps={steps} evals={evals} checkpoints={[]} vocabSize={null} savedSteps={[]} foldDetail />}
        {copy.state.at === "ready" && copy.state.capped ? <p className="fleet-card__hint">This page read the first {formatCount(copy.rows.length)} rows of the copy.</p> : null}
        {copy.state.at === "ready" && copy.state.damaged ? <p className="note">The copy here has a damaged line; the rows after it are not shown.</p> : null}
      </section>

      <section className="fleet-remote" aria-labelledby="fleet-remote-copy">
        <h2 className="section__title" id="fleet-remote-copy">The <GlossaryTerm term="Copy as fetched">copy as fetched</GlossaryTerm></h2>
        <p>
          {rows(reportedCount(copyFacts.metrics_rows) ?? 0, "row")} of training steps and evaluations and{" "}
          {rows(reportedCount(copyFacts.hardware_rows) ?? 0, "hardware row")}, {formatBytes(reportedCount(copyFacts.bytes) ?? 0)}, each kept with
          the time this lab fetched it, so this page still shows them when {machineName} is off.
        </p>
        {copyFacts.full === true ? <p className="note">The copy is full; the run's full record stays on {machineName}.</p> : null}
        {diverged !== null ? (
          <p className="note">
            At {when(diverged)} the rows on {machineName} no longer matched the copy (the run may have been carried on there), so the
            copy was fetched again from the start ({formatCount(refetches)} {refetches === 1 ? "time" : "times"} so far).
          </p>
        ) : null}
        <p>
          Continue, samples from saved models, export, Explore and Chat are not offered for a copy: the run's weights and saves are
          on {machineName}, and this lab keeps only the rows it fetched.
        </p>
      </section>

      <section className="fleet-remote" aria-labelledby="fleet-remote-sent">
        <h2 className="section__title" id="fleet-remote-sent">What this lab sent</h2>
        <dl className="fleet-card__facts">
          <Fact name="Sent">{when(reportedCount(view.sent_at))}</Fact>
          <Fact name="Settings from">{!fromRun ? null
            : sentFromRun.error instanceof ApiError && sentFromRun.error.code === "run_not_found" ? `run ${fromRun}, since deleted from this lab`
            : <Link to={`/runs/${fromRun}`}>run {fromRun}</Link>}</Fact>
          <Fact name="Private data">{view.private ? "Yes: the dataset or its tokeniser is marked private" : "No"}</Fact>
          <Fact name="Training text fingerprint">{shown(data.train, 64)}</Fact>
          <Fact name="Validation text fingerprint">{shown(data.validation, 64)}</Fact>
          <Fact name="Tokeniser fingerprint">{shown(data.tokeniser, 64)}</Fact>
        </dl>
        <details className="fleet-details">
          <summary>Every setting sent</summary>
          <dl className="fleet-send__settings">
            {Object.entries(settings).sort(([a], [b]) => a.localeCompare(b)).map(([name, value]) => (
              <div key={name}><dt><code>{shown(name, 64)}</code></dt><dd><code>{shown(JSON.stringify(value) ?? "null", 4000)}</code></dd></div>
            ))}
          </dl>
        </details>
      </section>

      <section className="fleet-remote" aria-labelledby="fleet-remote-forget">
        <h2 className="section__title" id="fleet-remote-forget">Forget this copy</h2>
        <ConfirmDeletion title="Forget this copy?" level={3}
          load={serverDeletion("fleet-remote-run", `${machine}-${run}`).load}
          confirm={serverDeletion("fleet-remote-run", `${machine}-${run}`).confirm}
          describe={() => <p>
            This lab forgets its copy of run {run} as fetched from {machineName}. The run on {machineName} is not stopped and
            stays there, with its weights, saves and rows.
          </p>}
          opener={(open, busy) => <Explained action="fleet.remote.forget_ask">
            {control => <button {...control} type="button" className="button" aria-disabled={busy} onClick={() => { if (!busy) open(); }}>Forget this copy</button>}
          </Explained>}
          deleteButton={(remove, disabled, removing) => <Explained action="fleet.remote.forget">
            {control => <button {...control} type="button" className="button button--danger" aria-disabled={disabled}
              onClick={() => { if (!disabled) remove(); }}>{removing ? "Forgetting…" : "Forget the copy"}</button>}
          </Explained>}
          onDeleted={() => {
            void client.invalidateQueries({ queryKey: remoteRunsQuery.queryKey, exact: true });
            void navigate("/runs", { state: { forgottenCopy: `Forgot the copy of run ${run} from ${machineName}. The run on ${machineName} was not stopped.` } });
          }} />
      </section>
    </Page>
  );
}
