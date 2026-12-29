/**
 * Section 2 of the evaluation lesson: score one or more settings on the tuning cases by four
 * code scorers. The first look comes first (the design's spike: the same replies pass a
 * different number of times under each scorer); then Connect, the plan with its cost before
 * anything is sent, Start, Stop and Resume, the run's path as a flow, the results grid, the
 * scorer table with each setting's pass rate and interval, and the held-out check.
 *
 * A run going is read again every 2 seconds (`useRunPoll`); the report is read once the run
 * has ended, never while it goes, because the server works it out from every saved result.
 */
import { useMutation, useQuery, useQueryClient, type UseQueryResult } from "@tanstack/react-query";
import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router";
import { ApiError } from "../../api/client";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { OllamaLocalOnly } from "../../components/OllamaLocalOnly";
import { ProcessFlow } from "../../components/processFlow/ProcessFlow";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import {
  connect, isGoing, overviewQuery, plan as makePlan, resume, start, stop, useRunPoll,
  type CaseSet, type Connection, type Overview, type RunState, type SetSummary, type Spec,
} from "./evaluationApi";
import { ResultsGrid } from "./ResultsGrid";
import { planFlow, runFlow } from "./runFlow";
import { ScorerTable } from "./ScorerTable";
import { OUTCOME_WORDS, progressLine, runLabel, SCORER_NAMES, SCORER_RULES, SPIKE, SPIKE_ENDINGS, STATE_WORDS } from "./evaluationWords";

const minutes = (seconds: number) => seconds < 1 ? "under a second" : seconds < 90 ? `about ${Math.round(seconds)} seconds` : `about ${Math.round(seconds / 60)} minutes`;

/** The first look: the design's spike, measured once, before any run of your own. */
function FirstLook({ canUse, onUse }: { canUse: boolean; onUse: () => void }) {
  return <section className="ev-section" aria-labelledby="ev-first">
    <h2 id="ev-first">The scorer is part of the result</h2>
    <p>A <GlossaryTerm term="Scorer (code scorer)">scorer</GlossaryTerm> is the rule that turns a reply into right, wrong answer or no answer found. The lesson’s design measured this once, on {SPIKE.when}, on the owner’s Mac while it was very busy: 20 generated garden problems, two prompts, both models, seeds 1 and 2, <GlossaryTerm term="Temperature">temperature</GlossaryTerm> 0.7, so 40 replies a row, each scored by three code scorers.</p>
    <TableScroll label="The design's spike: right replies by each scorer">
      <table className="data-table teaching-table">
        <caption>Right replies of 40, by each scorer (the design’s spike, {SPIKE.when}; not this computer)</caption>
        <thead><tr><th scope="col">Model</th><th scope="col">Prompt</th><th scope="col">{SCORER_NAMES.strict}</th><th scope="col">{SCORER_NAMES.tolerant}</th><th scope="col">{SCORER_NAMES.anywhere}</th></tr></thead>
        <tbody>{SPIKE.rows.map(row => <tr key={`${row.model}-${row.prompt}`}>
          <th scope="row">{row.model}</th><td>{row.prompt}</td>
          <td className="ev-num">{row.strict} of {row.calls}</td><td className="ev-num">{row.tolerant} of {row.calls}</td><td className="ev-num">{row.anywhere} of {row.calls}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
    <p>The same 40 replies of qwen3:1.7b with the short prompt (“{SPIKE.prompts.short}”) pass 4, 12 or 40 times. The models often copied the angle brackets. Three reply endings from the spike, each scored on that last line alone:</p>
    <ul className="ev-endings">
      {SPIKE_ENDINGS.map(e => <li key={e.ending}><code>{e.ending}</code>, expected {e.expected}: {(["strict", "tolerant", "anywhere"] as const).map(id => `${SCORER_NAMES[id].toLowerCase()} ${OUTCOME_WORDS[e[id]]}`).join("; ")}.</li>)}
    </ul>
    <details className="ev-details">
      <summary>What each scorer counts as right</summary>
      <dl className="ev-defs">{(Object.keys(SCORER_RULES) as (keyof typeof SCORER_RULES)[]).map(id => <div key={id}><dt>{SCORER_NAMES[id]}</dt><dd>{SCORER_RULES[id]}</dd></div>)}</dl>
    </details>
    <p>Now on your own replies: the first 10 tuning cases with prompt template, seed 1, one model: 10 calls.</p>
    <div className="ev-actions">
      <Explained action="evaluation.score.first_look">{control => <button {...control} type="button" className="button" disabled={!canUse} onClick={onUse}>Plan the first look</button>}</Explained>
      {!canUse && <span className="ev-caption">Connect to Ollama and choose a set with a prompt named template first.</span>}
    </div>
  </section>;
}

function ConnectPanel({ overview, connection, pending, error, onConnect }: {
  overview: Overview; connection: Connection | undefined; pending: boolean; error: unknown; onConnect: () => void;
}) {
  const listed = connection?.models ?? overview.listed;
  return <section className="ev-section" aria-labelledby="ev-connect">
    <h2 id="ev-connect">Connect to the local model</h2>
    <p>Asks the Ollama service on this computer which models it has and each one’s digest. It sends no question. Plans are made with this list; Start asks for it again.</p>
    <div className="ev-actions">
      <Explained action="evaluation.score.connect">{control => <button {...control} type="button" className="button" disabled={pending} onClick={onConnect}>Connect to local Ollama</button>}</Explained>
    </div>
    {pending && <Loading label="Asking the local Ollama for its models" />}
    {error != null && <><ErrorState error={error} retry={onConnect} /><p className="ev-caption">If Ollama is not running, start it on this computer, then try again. The saved runs below can still be read.</p></>}
    {connection && <p className="ev-caption">Ollama {connection.version ?? "(version not reported)"} at <code>{connection.address}</code>.</p>}
    {connection && !connection.local_only_attested && <OllamaLocalOnly title="Scoring runs need one setting first"
      check="Reload this page and press Connect to local Ollama again: this box is gone and the installed models are listed to choose from." />}
    {listed && !listed.length && <Empty title="No installed local models" hint="This lesson needs a chat model in Ollama, such as qwen3:0.6b; install one from the Ollama terminal yourself, then connect again. The saved runs can still be read." />}
    {listed && listed.length > 0 && <p className="ev-caption">{connection ? "Listed now" : "Listed when you last pressed Connect"}: {listed.map(m => m.name).join(", ")}.</p>}
    {!listed && !connection && !pending && error == null && <p className="ev-caption">Nothing listed yet. Opening this page contacted nothing.</p>}
  </section>;
}

interface Form { models: string[]; prompts: string[]; seeds: number[]; temperature: number; num_predict: number; first: number | null }

function toggle<T>(list: T[], value: T, on: boolean, most: number): T[] {
  if (on) return list.includes(value) || list.length >= most ? list : [...list, value];
  return list.filter(entry => entry !== value);
}

/** The label of one of several alike checkboxes: the entry's label (a hidden span), then the value. */
const own = (group: string, value: string) => `${group}-${value.replace(/[^a-z0-9]/gi, "-")}`;
const alike = (group: string, value: string) => `${group}-name ${own(group, value)}`;

function PlanForm({ set, overview, models, form, setForm, disabled }: {
  set: CaseSet; overview: Overview; models: string[]; form: Form; setForm: (form: Form) => void; disabled: boolean;
}) {
  const model = useExplained("evaluation.score.model");
  const prompt = useExplained("evaluation.score.prompt");
  const seed = useExplained("evaluation.score.seed");
  const tuning = set.cases.filter(c => c.part === "tuning").length;
  const limits = overview.limits;
  return <div className="ev-part">
    <fieldset className="ev-group">
      <legend>Models (at most {limits.max_models})</legend>
      <span id="ev-model-name" hidden>Model</span>
      {models.length ? <div className="ev-choices">{models.map(name => <label key={name} className="ev-check">
        <input type="checkbox" data-explain="evaluation.score.model" aria-labelledby={alike("ev-model", name)} aria-describedby={model.help.describedId}
          checked={form.models.includes(name)} disabled={disabled} onChange={event => setForm({ ...form, models: toggle(form.models, name, event.target.checked, limits.max_models) })} />
        <span id={own("ev-model", name)}>{name}</span></label>)}</div>
        : <p className="ev-caption">Connect to list the models.</p>}
      <ControlHelp {...model.help} />
    </fieldset>
    <fieldset className="ev-group">
      <legend>Prompts of this set (at most {limits.max_prompts})</legend>
      <span id="ev-prompt-name" hidden>Prompt</span>
      <div className="ev-choices">{set.prompts.map(p => <label key={p.id} className="ev-check">
        <input type="checkbox" data-explain="evaluation.score.prompt" aria-labelledby={alike("ev-prompt", p.id)} aria-describedby={prompt.help.describedId}
          checked={form.prompts.includes(p.id)} disabled={disabled} onChange={event => setForm({ ...form, prompts: toggle(form.prompts, p.id, event.target.checked, limits.max_prompts) })} />
        <span id={own("ev-prompt", p.id)}>{p.id}</span></label>)}</div>
      <ControlHelp {...prompt.help} />
      <details className="ev-details">
        <summary>Each prompt’s system text</summary>
        <dl className="ev-defs">{set.prompts.map(p => <div key={p.id}><dt>{p.id}</dt><dd><q className="ev-quote">{p.system}</q>{p.examples.length ? ` With ${p.examples.length} worked ${p.examples.length === 1 ? "example" : "examples"} before the question.` : ""}</dd></div>)}</dl>
      </details>
    </fieldset>
    <fieldset className="ev-group">
      <legend>Seeds (at most {limits.max_seeds})</legend>
      <span id="ev-seed-name" hidden>Seed</span>
      <div className="ev-choices">{[1, 2, 3, 4, 5].map(n => <label key={n} className="ev-check">
        <input type="checkbox" data-explain="evaluation.score.seed" aria-labelledby={alike("ev-seed", String(n))} aria-describedby={seed.help.describedId}
          checked={form.seeds.includes(n)} disabled={disabled} onChange={event => setForm({ ...form, seeds: toggle(form.seeds, n, event.target.checked, limits.max_seeds).sort((a, b) => a - b) })} />
        <span id={own("ev-seed", String(n))}>{n}</span></label>)}</div>
      <ControlHelp {...seed.help} />
    </fieldset>
    <div className="ev-fields">
      <Explained id="evaluation.score.temperature">{control => <label>Temperature<select {...control} value={form.temperature} disabled={disabled} onChange={event => setForm({ ...form, temperature: Number(event.target.value) })}>
        {limits.temperatures.map(t => <option key={t} value={t}>{t}</option>)}
      </select></label>}</Explained>
      <Explained id="evaluation.score.num_predict">{control => <label>Reply limit (tokens)<select {...control} value={form.num_predict} disabled={disabled} onChange={event => setForm({ ...form, num_predict: Number(event.target.value) })}>
        {limits.num_predict.map(n => <option key={n} value={n}>{n}</option>)}
      </select></label>}</Explained>
      <Explained id="evaluation.score.first">{control => <label>Tuning cases, from the first<input {...control} type="number" min={1} max={tuning} value={form.first ?? tuning} disabled={disabled}
        onChange={event => { const n = Number(event.target.value); setForm({ ...form, first: n >= tuning || !n ? null : Math.max(1, n) }); }} /></label>}</Explained>
    </div>
    <p className="ev-caption">Thinking is off for every call. The held-out cases are not offered here: they are checked with one setting only, below.</p>
  </div>;
}

function PlanResult({ query, ready }: { query: UseQueryResult<Awaited<ReturnType<typeof makePlan>>>; ready: boolean }) {
  if (!ready) return <p className="ev-caption">Choose at least one model, prompt and seed to see the plan.</p>;
  if (query.isPending) return <Loading label="Making the plan" />;
  if (query.isError) return <ErrorState error={query.error} retry={() => void query.refetch()} />;
  const p = query.data;
  const estimate = p.estimate.known && p.estimate.seconds != null ? `${minutes(p.estimate.seconds)}, from the median time of this computer’s last calls of each model times the calls to send (an estimate, not a measurement)`
    : "not known until the first calls of each model finish";
  return <div className="ev-part" aria-live="polite">
    <p className="ev-summary">{formatCount(p.calls)} {p.calls === 1 ? "call" : "calls"} planned (at most {formatCount(p.max_calls)} a run){p.refusals.length
      ? "; refused, so nothing is looked up or sent."
      : <>: {formatCount(p.saved)} already in the saved replies, {formatCount(p.to_send)} to send. Time: {estimate}.</>}</p>
    {p.refusals.length > 0 && <div className="ev-refusals" role="alert">
      <p>This plan cannot start:</p>
      <ul>{p.refusals.map(r => <li key={`${r.field}-${r.message}`}><code>{r.field}</code>: {r.message}.</li>)}</ul>
    </div>}
  </div>;
}

/** The run's state, its progress line, Stop and Resume; the status line takes the focus after each press. */
export function RunStatus({ view, error, retry, stopping, onStop, onResume, resuming, actionError, line }: {
  view: ReturnType<typeof useRunPoll>["view"]; error: unknown; retry: () => void; stopping: boolean; onStop: () => void; onResume: () => void;
  resuming: boolean; actionError: unknown; line: React.RefObject<HTMLDivElement | null>;
}) {
  const stopHelp = useExplained("evaluation.score.stop", "action");
  const resumeHelp = useExplained("evaluation.score.resume", "action");
  const state: RunState | undefined = view?.state;
  return <div className="ev-part">
    <div className="ev-status" role="status" aria-live="polite" tabIndex={-1} ref={line}>
      {view ? <>{STATE_WORDS[view.state]}. {progressLine(view.summary)}{view.summary.held ? <progress value={view.summary.held} max={view.calls} aria-label="Calls held" /> : null}</> : null}
    </div>
    {view?.error && <ErrorState error={new ApiError({ status: 0, code: view.error.code, message: view.error.message, hint: view.error.hint ?? null })} />}
    {error != null && <ErrorState error={error} retry={retry} />}
    {actionError != null && <ErrorState error={actionError} />}
    <div className="ev-actions">
      {isGoing(state) && <><button type="button" className="button" data-action="evaluation.score.stop" aria-describedby={stopHelp.help.describedId}
        disabled={stopping || state === "stopping"} onClick={onStop}>Stop</button><ControlHelp {...stopHelp.help} /></>}
      {(state === "stopped" || state === "failed" || state === "interrupted") && <><button type="button" className="button" data-action="evaluation.score.resume"
        aria-describedby={resumeHelp.help.describedId} disabled={resuming} onClick={onResume}>Resume</button><ControlHelp {...resumeHelp.help} /></>}
    </div>
  </div>;
}

export function ScoreTab({ overview, chosen, set, cases, next, heldOut }: {
  overview: Overview; chosen: SetSummary | undefined; set: UseQueryResult<CaseSet>; cases: string; next: string; heldOut: string;
}) {
  const client = useQueryClient();
  const [search, setSearch] = useSearchParams();
  const link = useMutation({ mutationFn: connect, onSuccess: () => {
    void client.invalidateQueries({ queryKey: overviewQuery.queryKey });
    void client.invalidateQueries({ queryKey: ["evaluation", "plan"] });
  } });
  const value = set.data;
  const listed = (link.data?.models ?? overview.listed ?? []).map(m => m.name);
  const [form, setForm] = useState<Form>({ models: [], prompts: [], seeds: [1, 2], temperature: 0.7, num_predict: overview.limits.default_num_predict, first: null });
  // The first model listed and every prompt of the set, once they are known.
  useEffect(() => {
    if (!form.models.length && listed.length) setForm(f => ({ ...f, models: [listed[0]!] }));
  }, [listed.join(" ")]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (value) setForm(f => ({ ...f, prompts: value.prompts.slice(0, overview.limits.max_prompts).map(p => p.id), first: null }));
  }, [value?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const spec: Spec = { kind: "score", models: form.models, prompts: form.prompts, seeds: form.seeds, temperature: form.temperature,
    num_predict: form.num_predict, cases: "tuning", first: form.first };
  const ready = !!value && form.models.length > 0 && form.prompts.length > 0 && form.seeds.length > 0;
  const key = JSON.stringify(spec);
  const [settled, setSettled] = useState(key);
  useEffect(() => { const timer = setTimeout(() => setSettled(key), 300); return () => clearTimeout(timer); }, [key]);
  const planned = useQuery({
    queryKey: ["evaluation", "plan", value?.id, settled],
    queryFn: ({ signal }) => makePlan(value!.id, JSON.parse(settled) as Spec, signal),
    enabled: ready && settled === key,
  });

  // The run shown: the address's, else the one going on this set, else this set's newest scoring run.
  const runs = overview.runs.filter(r => r.set_id === value?.id && r.kind === "score");
  const goingHere = overview.running && overview.running.set_id === value?.id ? overview.running.id : null;
  const asked = search.get("run");
  const runId = (asked && runs.some(r => r.id === asked) ? asked : null) ?? goingHere ?? runs[0]?.id ?? null;
  const poll = useRunPoll(runId);
  const view = poll.view;
  const showRun = (id: string) => setSearch(previous => { const params = new URLSearchParams(previous); params.set("run", id); return params; }, { replace: true });

  // Once the run shown ends, read the overview, the plan (saved replies changed) and the report again.
  const lastState = useRef<RunState | undefined>(undefined);
  useEffect(() => {
    const was = lastState.current;
    lastState.current = view?.state;
    if (was && isGoing(was) && view && !isGoing(view.state)) void client.invalidateQueries({ queryKey: ["evaluation"] });
  }, [view, client]);

  const line = useRef<HTMLDivElement>(null);
  // After Start, Stop or Resume the run's status line takes the focus once it is drawn: the
  // wish is kept and tried after every render until the line is there, not in the next frame.
  const wantsFocus = useRef(false);
  useEffect(() => { if (wantsFocus.current && line.current) { line.current.focus(); wantsFocus.current = false; } });
  const [, redraw] = useState(0);
  const focusLine = () => { wantsFocus.current = true; redraw(n => n + 1); };
  const begin = useMutation({ mutationFn: () => start(value!.id, spec), onSuccess: record => {
    showRun(record.id);
    void client.invalidateQueries({ queryKey: overviewQuery.queryKey });
    focusLine();
  } });
  const halt = useMutation({ mutationFn: (id: string) => stop(id), onSuccess: () => { poll.retry(); focusLine(); } });
  const carryOn = useMutation({ mutationFn: (id: string) => resume(id), onSuccess: record => {
    showRun(record.id);
    void client.invalidateQueries({ queryKey: overviewQuery.queryKey });
    focusLine();
  } });
  const startHelp = useExplained("evaluation.score.start", "action");

  const going = overview.running && isGoing(overview.running.state) ? overview.running : null;
  const blocked = !planned.data || planned.data.refusals.length > 0 || planned.data.calls === 0 || begin.isPending || !!going || (view ? isGoing(view.state) : false);
  const flow = useMemo(() => view ? runFlow(view) : planned.data ? planFlow(planned.data) : undefined, [view, planned.data]);
  const firstLookReady = listed.length > 0 && !!value?.prompts.some(p => p.id === "template");

  if (!chosen) return <Empty title="No set yet" hint="Open the shipped garden set or make one on the Cases step first." action={<Link className="button" to={cases}>Open the cases</Link>} />;
  if (set.isPending) return <Loading label="Reading the set" />;
  if (set.isError || !value) return <ErrorState error={set.error} retry={() => void set.refetch()} />;

  return <div className="ev-stack">
    <FirstLook canUse={firstLookReady} onUse={() => setForm({ ...form, models: form.models.slice(0, 1).length ? form.models.slice(0, 1) : listed.slice(0, 1), prompts: ["template"], seeds: [1], first: 10 })} />
    <ConnectPanel overview={overview} connection={link.data} pending={link.isPending} error={link.error} onConnect={() => link.mutate()} />

    <section className="ev-section" aria-labelledby="ev-plan">
      <h2 id="ev-plan">Plan a run of {value.name}</h2>
      <p>Every model × prompt × seed on each chosen tuning case is one call, sent one at a time. A call whose request is already in the saved replies is not sent again: its saved reply is used. The plan says how many calls each part takes before anything is sent.</p>
      <PlanForm set={value} overview={overview} models={listed} form={form} setForm={setForm} disabled={false} />
      <PlanResult query={planned} ready={ready} />
      {going && going.set_id !== value.id && <p role="status">A run of set {going.set_id} is going; a new run starts when it has ended.</p>}
      {overview.others.length > 0 && <p role="status">Other lab work is using Ollama now ({overview.others.join(", ")}), so Start is refused until it ends: its calls would share Ollama with this run’s.</p>}
      <div className="ev-actions">
        <button type="button" className="button button--primary" data-action="evaluation.score.start" aria-describedby={startHelp.help.describedId} disabled={blocked} onClick={() => begin.mutate()}>Start</button>
        <ControlHelp {...startHelp.help} />
      </div>
      {begin.isError && <ErrorState error={begin.error} />}
    </section>

    <section className="ev-section" aria-labelledby="ev-run">
      <h2 id="ev-run">The run</h2>
      {runs.length > 0 && <div className="ev-fields">
        <Explained id="evaluation.score.run">{control => <label>Run shown<select {...control} value={runId ?? ""} onChange={event => showRun(event.target.value)}>
          {runs.map(r => <option key={r.id} value={r.id}>{runLabel(r)}: {STATE_WORDS[r.state].toLowerCase()}</option>)}
        </select></label>}</Explained>
      </div>}
      {!runs.length && <p>No run of this set yet. The flow below is the plan: press Start to send it.</p>}
      <RunStatus view={view} error={poll.error} retry={poll.retry} stopping={halt.isPending} onStop={() => runId && halt.mutate(runId)}
        onResume={() => runId && carryOn.mutate(runId)} resuming={carryOn.isPending} actionError={halt.error ?? carryOn.error} line={line} />
      <div className="ev-frame">
        {flow || poll.error != null || planned.isFetching || (!!runId && !view)
          ? <ProcessFlow label={view ? "This run’s path: the plan, the saved replies, the calls sent, the scorers and the report" : "The plan’s path, before anything is sent"}
            record={flow} loading={runId ? "Reading the run" : "Making the plan"}
            {...(poll.error != null && !view ? { error: poll.error, retry: poll.retry } : {})} />
          : <Empty title="No plan yet" hint="Choose a model, a prompt and a seed above to see the plan’s path." />}
      </div>
    </section>

    <section className="ev-section" aria-labelledby="ev-grid">
      <h2 id="ev-grid">Every reply’s outcome</h2>
      {!view ? <p>{runId ? "Reading the run…" : "The grid fills in as a run goes."}</p> : <ResultsGrid set={value} run={view} />}
    </section>

    <section className="ev-section" aria-labelledby="ev-scorers">
      <h2 id="ev-scorers">The scorers side by side</h2>
      <ScorerTable set={value} hasRuns={runs.length > 0} going={!!view && isGoing(view.state)} heldOutRuns={runs.filter(r => r.spec.cases === "held-out").map(r => r.id)} />
    </section>

    <section className="ev-section" aria-labelledby="ev-held-out-later">
      <h2 id="ev-held-out-later">The held-out cases</h2>
      <p>The held-out cases are not scored on this step. They are checked once, with the one setting chosen on the tuning cases, at the foot of the Prompts step, where each look is counted against every held-out case it covers. <Link to={heldOut}>Go to the held-out check</Link>.</p>
    </section>
    <p><Link className="button" to={next}>Next: is it noise?</Link></p>
  </div>;
}
