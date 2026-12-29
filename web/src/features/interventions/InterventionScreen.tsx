/**
 * Swap one activation (`/intervene`, lab-asr.5 phases 3 and 4): run a saved GPT on two prompts
 * that differ in one fact, then run the second again with one vector copied in from the first,
 * place by place, and see where the answer comes back. Sections 1 to 9 of the design
 * (`docs/superpowers/specs/2026-12-28-intervening-in-a-model-lesson-design.md`), with the
 * copying task as section 8 (`CopyingTask`) and the lab's own recorded runs in section 9
 * (`RecordedRuns`, from `interventionsEvidence.json`), with the outside work it cites (`OutsideSources`).
 *
 * Opening the screen reads the runs, the overview and the saved maps only. Choosing a saved
 * step reads its identity (the microscope's `model-state`); a check, a search and a map each
 * run only when their button is pressed, through the microscope's one saved-state slot. Every
 * number about the model comes from the server's runs of that saved step on this computer.
 */
import { useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router";
import { ApiError } from "../../api/client";
import { readOnlyRunsQuery } from "../../api/queries";
import { shortId } from "../../api/runQueries";
import type { RunInfo } from "../../api/types";
import { CodeExcerpt } from "../../components/CodeExcerpt";
import { ReproduceThis } from "../../components/ReproduceThis";
import { ConfirmDeletion, serverDeletion } from "../../components/ConfirmDeletion";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { formatBytes, formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Page } from "../../components/Page";
import { guideHref } from "../../content/guideSlugs";
import { runPrivacyWarning, usePrivateModelConsent } from "../../components/PrivateModelConsent";
import { runOptionLabel, useRecordNames } from "../../components/recordNames";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { BUSY_RETRY_DELAYS_MS, observeStep } from "../microscope/index.modelState";
import { savedChoices } from "../runs";
import { AblationCompare } from "./AblationCompare";
import { CopyingTask } from "./CopyingTask";
import { DiffersOrMatters } from "./DiffersOrMatters";
import {
  checkPair, hasMaps, isFinished, overviewQuery, recordPath, recordQuery, recordsQuery, suggestCorrupted, useMapJob,
  type CheckReply, type JobStatus, type MapResult, type Overview, type PairInput, type Pinned, type SavedSummary, type SuggestReply,
} from "./interventionsApi";
import { PairChecks } from "./PairChecks";
import { PatchMaps, visiblePiece } from "./PatchMaps";
import { patchRequest } from "./reproducePatch";
import { OutsideSources } from "./OutsideSources";
import { RecordedRuns } from "./RecordedRuns";
import { RunsFlow } from "./RunsFlow";
import { three } from "./sentences";
import type { Site } from "./threeRunsFlow";
import "./interventions.css";

const TITLE = "Swap one activation";
const LAST_PAIR = "modellab.interventions.last-pair";
const BLANK: PairInput = { clean: "", corrupted: "", clean_answer: "", corrupted_answer: "" };
const when = (iso: string) => iso.replace("T", " ").slice(0, 16);

const saves = (count: number) => `${formatCount(count)} ${count === 1 ? "save" : "saves"}`;

const isBusy = (error: unknown) => error instanceof ApiError && error.code === "model_state_busy";

/** What the server's stage names mean, said as the progress line says them. */
const STAGES: Record<string, string> = {
  "opening the saved step": "opening the saved step",
  "residual stream": "now the residual stream",
  "attention and MLP outputs": "residual stream done; now attention and MLP outputs",
  heads: "now the heads",
  "one head by position": "now one head by position",
};


/** Seconds as the page prints them: two decimals under 1 s, one above, and "under 0.01" below a hundredth. */
const shortSeconds = (seconds: number) => seconds < 0.01 ? "under 0.01" : seconds < 1 ? seconds.toFixed(2) : seconds.toFixed(1);

function readLastPair(): PairInput | null {
  try {
    const raw = window.sessionStorage.getItem(LAST_PAIR);
    const value = raw ? JSON.parse(raw) as Partial<PairInput> : null;
    return value && typeof value.clean === "string" && typeof value.corrupted === "string"
      ? { ...BLANK, ...value } as PairInput : null;
  } catch {
    return null;
  }
}

function keepLastPair(pair: PairInput) {
  try { window.sessionStorage.setItem(LAST_PAIR, JSON.stringify(pair)); } catch { /* the tab keeps nothing */ }
}

function BusyNote({ error }: { error: unknown }) {
  return isBusy(error)
    ? <p>The lab reads one saved model at a time. Another reading is using it now: a Model microscope view, a pair check, or a patching map, which holds it for up to its time limit. Try again in a moment.</p>
    : null;
}

/** Section 1: the run and its saved step, read exactly (its revision), a private run only after the person agrees. */
function ChooseSave({ runs, run, step, onRun, onStep, notice }: {
  runs: RunInfo[]; run: RunInfo; step: number | undefined; onRun: (id: string) => void; onStep: (step: number) => void; notice: React.ReactNode;
}) {
  const choices = savedChoices(run);
  const names = useRecordNames();
  const shape = (entry: RunInfo) => {
    const { n_layer: layers, n_embd: width } = entry.config;
    return typeof layers === "number" && typeof width === "number" ? `${layers} layers × ${width} wide` : "shape not recorded";
  };
  return <div className="intervene-fields">
    <Explained id="interventions.choose.run">{control => <label>Saved GPT<select {...control} value={run.id} onChange={event => onRun(event.target.value)}>
      {runs.map(entry => <option key={entry.id} value={entry.id}>{runOptionLabel(entry, names, [shape(entry), saves(savedChoices(entry).length)])}</option>)}
    </select></label>}</Explained>
    <Explained id="interventions.choose.step">{control => <label>Saved step<select {...control} value={step ?? ""} onChange={event => onStep(Number(event.target.value))}>
      {[...choices].reverse().map(choice => <option key={choice.step} value={choice.step}>Step {formatCount(choice.step)} · {choice.format === "checkpoint" ? "full checkpoint" : "snapshot"}</option>)}
    </select></label>}</Explained>
    {notice && <div className="intervene-wide">{notice}</div>}
  </div>;
}

/** Section 2: the two prompts and answers, and the check. */
function PairForm({ pinned, pair, setPair, overview, check, checking, onCheck }: {
  pinned: Pinned | null; pair: PairInput; setPair: (pair: PairInput) => void; overview: Overview | undefined;
  check: CheckReply | undefined; checking: boolean; onCheck: () => void;
}) {
  const last = useMemo(readLastPair, [check]);
  const [start, setStart] = useState("");
  const maxCharacters = overview?.limits.max_prompt_characters ?? 4000;
  const field = (name: keyof PairInput) => ({ value: pair[name], onChange: (event: { target: { value: string } }) => setPair({ ...pair, [name]: event.target.value }) });
  const canCheck = !!pinned && pair.clean.trim() !== "" && pair.corrupted.trim() !== "" && !checking;
  return <div className="intervene-part">
    <p>Write two prompts of the same <GlossaryTerm term="Token">token</GlossaryTerm> count that differ in one fact. The <dfn>clean</dfn> prompt gives the answer being studied; the <dfn>corrupted</dfn> one differs in that fact and gives another (<GlossaryTerm term="Clean and corrupted prompts">clean and corrupted prompts</GlossaryTerm>). Each answer is one token: leave it empty to take the model’s top token after that prompt.</p>
    <div className="intervene-fields">
      <Explained id="interventions.pair.start_from">{control => <label>Start from<select {...control} value={start} onChange={event => {
        setStart(event.target.value);
        if (event.target.value === "blank") setPair(BLANK);
        if (event.target.value === "last" && last) setPair(last);
      }}>
        <option value="">Keep what is written</option>
        <option value="blank">Blank</option>
        {last && <option value="last">The last pair you checked in this tab</option>}
      </select></label>}</Explained>
      <Explained id="interventions.pair.clean">{control => <label className="intervene-wide">Clean<textarea {...control} rows={2} maxLength={maxCharacters} {...field("clean")} /></label>}</Explained>
      <Explained id="interventions.pair.corrupted">{control => <label className="intervene-wide">Corrupted<textarea {...control} rows={2} maxLength={maxCharacters} {...field("corrupted")} /></label>}</Explained>
      <Explained id="interventions.pair.clean_answer">{control => <label>Clean answer<input {...control} type="text" maxLength={256} {...field("clean_answer")} /></label>}</Explained>
      <Explained id="interventions.pair.corrupted_answer">{control => <label>Corrupted answer<input {...control} type="text" maxLength={256} {...field("corrupted_answer")} /></label>}</Explained>
    </div>
    <div className="intervene-actions">
      <Explained action="interventions.pair.check">{control => <button {...control} type="button" className="button button--primary" disabled={!canCheck} onClick={onCheck}>Check the pair</button>}</Explained>
      {!pinned && <span className="intervene-caption">Choose a saved step first.</span>}
    </div>
  </div>;
}

/** Section 3: the check's result, and the search for a corrupted prompt when the pair is refused. */
function PairResult({ pinned, pair, setPair, check, checkError, checking, onCheck, stale }: {
  pinned: Pinned | null; pair: PairInput; setPair: (pair: PairInput) => void;
  check: CheckReply | undefined; checkError: unknown; checking: boolean; onCheck: () => void; stale: boolean;
}) {
  const suggest = useMutation({ mutationFn: (clean: string) => suggestCorrupted(pinned!, clean) });
  const suggestion = suggest.data?.suggestion;
  return <div className="intervene-part">
    <div aria-live="polite">{checking && <Loading label="Running the clean and the corrupted prompt once each" />}</div>
    {checkError != null && <><ErrorState error={checkError} retry={pinned ? onCheck : undefined} /><BusyNote error={checkError} /></>}
    {!check && !checking && checkError == null && <p>Check the pair runs the clean and the corrupted prompt once each and shows every check with its number. A map is drawn only for a pair that passes.</p>}
    {check && <>
      {stale && <p role="status">The prompts, the answers or the saved step changed after this check: check the pair again before patching.</p>}
      <PairChecks reply={check} />
      {!check.usable && pinned && <div className="intervene-part">
        <p>The lab can try one-token changes of your clean prompt as written: at each position, the tokens the model scores highest there, and offer the change with the largest gap between the margins. It looks only at the two answers’ margins, never at any map.</p>
        <div className="intervene-actions">
          <Explained action="interventions.pair.suggest">{control => <button {...control} type="button" className="button" disabled={suggest.isPending || pair.clean.trim() === ""} onClick={() => suggest.mutate(pair.clean)}>Suggest a corrupted prompt</button>}</Explained>
        </div>
        <div aria-live="polite">{suggest.isPending && <Loading label="Trying one-token changes of the clean prompt" />}</div>
        {suggest.isError && <><ErrorState error={suggest.error} retry={() => suggest.mutate(pair.clean)} /><BusyNote error={suggest.error} /></>}
        {suggest.data && <Suggestion reply={suggest.data} onUse={best => setPair({ ...pair, corrupted: best.text, clean_answer: best.answers.pieces[0] ?? "", corrupted_answer: best.answers.pieces[1] ?? "" })} />}
        {suggest.data && !suggestion && <p>The search did not run: {suggest.data.checks.filter(item => item.outcome === "failed").map(item => item.message).join(" ")}</p>}
      </div>}
    </>}
  </div>;
}

function Suggestion({ reply, onUse }: { reply: SuggestReply; onUse: (best: NonNullable<NonNullable<SuggestReply["suggestion"]>["best"]>) => void }) {
  const found = reply.suggestion;
  if (!found) return null;
  const counts = `The lab tried ${formatCount(found.tried)} one-token changes (up to the ${found.candidates} highest-scoring tokens at each position); ${formatCount(found.changed_top)} changed the top token`;
  if (!found.best) return <p role="status">{counts}{found.largest_gap === null ? "." : `; the largest gap was ${three(found.largest_gap)}, under the threshold of ${found.threshold}.`} No corrupted prompt is offered.</p>;
  const best = found.best;
  return <div className="intervene-part" role="status">
    <p>{counts}; the largest gap was {three(best.gap)}, found by changing position {best.position}. Corrupted prompt: <q className="intervene-quote">{visiblePiece(best.text)}</q> (␣ marks a space and ↵ a new line), answers “{visiblePiece(best.answers.pieces[0] ?? "")}” and “{visiblePiece(best.answers.pieces[1] ?? "")}”. Took {shortSeconds(found.seconds)} s with {found.threads} {found.threads === 1 ? "thread" : "threads"}.</p>
    <div className="intervene-actions">
      <Explained action="interventions.pair.use_suggestion">{control => <button {...control} type="button" className="button" onClick={() => onUse(best)}>Use this corrupted prompt</button>}</Explained>
    </div>
  </div>;
}

/** Section 5's start, progress, Stop and the finished job's words. */
function PatchJob({ job, check, checking, stale, overview, onStart }: {
  job: ReturnType<typeof useMapJob>; check: CheckReply | undefined; checking: boolean; stale: boolean; overview: Overview | undefined; onStart: () => void;
}) {
  const stop = useExplained("interventions.map.stop", "action");
  const line = useRef<HTMLDivElement>(null);
  const s = job.status;
  const plan = check?.usable ? check.plan : undefined;
  // A map with the probe beside it (a written-shape pair on a copying-task run) takes the average's limit.
  const deadline = plan?.probe ? overview?.limits.average_deadline_seconds ?? 240 : overview?.limits.deadline_seconds ?? s?.deadline_seconds ?? 75;
  // A check holds the saved-model slot, so a map started during one would be refused.
  const reason = checking ? "Wait for the check to finish." : !check ? "Check a pair first." : !check.usable ? "The pair did not pass its checks." : stale ? "Check the pair again: it changed after the check." : null;
  return <div className="intervene-part">
    {plan && <p>A map of this pair is {formatCount(plan.runs)} patched runs, about {formatCount(Math.round(plan.multiply_adds / 1e6))} million multiply-adds (at most {formatCount(plan.max_runs)} runs and {formatCount(Math.round(plan.max_multiply_adds / 1e6))} million are allowed){plan.probe ? "; then, because this run was trained on the copying text and this pair has the written pairs’ shape, a linear probe and its control are trained at every site for section 6, as Average over 50 pairs does" : ""}. It is stopped if it passes {deadline} seconds.{plan.estimate
      ? ` Estimate, not a measurement: ${plan.estimate.seconds < 0.01 ? "under 0.01" : `about ${shortSeconds(plan.estimate.seconds)}`} s, scaled from the last map this lab drew (${shortSeconds(plan.estimate.from_seconds)} s for ${formatCount(Math.round(plan.estimate.from_multiply_adds / 1e6))} million multiply-adds).`
      : " No map has been drawn in this lab since it started, so there is no estimate of the time yet."}</p>}
    <p>While a map runs it holds the lab’s one saved-model slot, so the Model microscope’s views wait and try again.</p>
    {overview?.busy && !job.running && <p role="status">A patching map or a pair check is running in this lab now, so a new map is refused until it ends.</p>}
    <div className="intervene-actions">
      <Explained action="interventions.map.start">{control => <button {...control} type="button" className="button button--primary" disabled={!!reason || job.running} onClick={onStart}>Patch every place</button>}</Explained>
      {job.running && s && <><button type="button" className="button" data-action="interventions.map.stop" aria-describedby={stop.help.describedId} disabled={s.state === "stopping"} onClick={() => {
        // The Stop button goes once the job ends: the line that says what happened keeps the focus.
        job.stop();
        line.current?.focus();
      }}>Stop</button><ControlHelp {...stop.help} /></>}
      {reason && <span className="intervene-caption">{reason}</span>}
    </div>
    <div role="status" aria-live="polite" className="intervene-status" tabIndex={-1} ref={line}>
      {job.starting && !s && "Starting the map…"}
      {s && (s.state === "running" || s.state === "stopping") && <>
        {s.state === "stopping" ? "Stopping at the next check. Nothing will be kept. " : ""}
        {s.stage === "probe"
          ? `Patched runs done; training the probe and its control: ${formatCount(s.done)} of ${formatCount(s.total ?? 0)} steps`
          : s.total ? `${formatCount(s.done)} of ${formatCount(s.total)} patched runs; ${STAGES[s.stage] ?? s.stage}` : STAGES[s.stage] ?? s.stage} · {s.elapsed_seconds.toFixed(1)} s of at most {s.deadline_seconds.toFixed(0)} s.
        {s.total ? <progress value={s.done} max={s.total} aria-label={s.stage === "probe" ? "Probe steps done" : "Patched runs done"} /> : null}
      </>}
      {s?.state === "stopped" && "Stopped. Nothing was kept."}
    </div>
    {s?.error && (s.state === "failed" || s.state === "timed_out") && <ErrorState error={new ApiError({ status: 409, ...s.error })} />}
    {job.error != null && <><ErrorState error={job.error} retry={job.running ? job.retry : undefined} /><BusyNote error={job.error} /></>}
  </div>;
}

/** What happens to a finished map: held for a while, saved only on request. */
function Keeping({ status, saving, onSave }: { status: JobStatus; saving: boolean; onSave: () => void }) {
  const until = useMemo(() => status.kept_seconds === undefined ? null : new Date(Date.now() + status.kept_seconds * 1000), [status]);
  const time = until?.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  const saved = useRef<HTMLParagraphElement>(null);
  const isSaved = status.state === "saved" && !!status.record;
  // The Save button goes once the map is saved: the line that says so takes the focus.
  useEffect(() => { if (isSaved) saved.current?.focus(); }, [isSaved]);
  if (isSaved && status.record) return <p role="status" tabIndex={-1} ref={saved}>Saved: {status.record.positions} positions, {formatBytes(status.record.disk_bytes)}. It is under Saved maps below and on <Link to="/storage">Storage</Link>, where it can be deleted.</p>;
  if (status.state !== "ready" || !hasMaps(status.result)) return null;
  return <div className="intervene-part">
    <p>This map is not saved. The lab holds it in memory for {Math.round((status.kept_seconds ?? 0) / 60) || 2} minutes from when it finished{time ? `, until about ${time} by this computer’s clock` : ""}, or until another map starts. Leaving or reloading this page loses it too, and no map survives a restart of the lab. After that the lab forgets it: Save then says the job is not kept, and you would patch again.</p>
    <div className="intervene-actions">
      <Explained action="interventions.map.save">{control => <button {...control} type="button" className="button button--primary" disabled={saving} onClick={onSave}>Save this map</button>}</Explained>
    </div>
  </div>;
}

/** The saved maps: open one into the sections above, delete one. */
function SavedMaps({ chosen, onOpen, runs }: { chosen: string | null; onOpen: (id: string | null) => void; runs: RunInfo[] }) {
  const client = useQueryClient();
  const records = useQuery(recordsQuery);
  const [deleted, setDeleted] = useState<string | null>(null);
  const line = useRef<HTMLParagraphElement>(null);
  useEffect(() => { if (deleted) line.current?.focus(); }, [deleted]);
  if (records.isPending) return <Loading label="Reading the saved maps" />;
  if (records.isError) return <ErrorState error={records.error} retry={() => void records.refetch()} />;
  const maps = records.data.maps;
  const current = maps.find(map => map.id === chosen);
  const label = (map: SavedSummary) => `${when(map.made_at)} · run ${shortId(map.run_id)} step ${formatCount(map.step)} · ${map.positions} positions${map.private ? " · private" : ""}`;
  return <div className="intervene-part">
    {deleted && <p className="note" role="status" tabIndex={-1} ref={line}>{deleted}</p>}
    {!maps.length ? <Empty title="No saved map yet" hint="Patch every place, then press Save this map: it is kept until you delete it." /> : <>
      <p>{formatCount(records.data.kept.maps)} of at most {formatCount(records.data.kept.max_maps)} maps kept, {formatBytes(records.data.kept.bytes)}.</p>
      <Explained id="interventions.saved.map">{control => <label className="intervene-picker">Saved map<select {...control} value={current?.id ?? ""} onChange={event => onOpen(event.target.value || null)}>
        <option value="">None open</option>
        {maps.map(map => <option key={map.id} value={map.id}>{label(map)}</option>)}
      </select></label>}</Explained>
      {current && !runs.some(run => run.id === current.run_id) && <p>Run {shortId(current.run_id)} is no longer in this lab; the saved map still opens.</p>}
      {current && <ConfirmDeletion key={current.id} label="Delete this saved map" title="Delete this saved map?"
        load={serverDeletion("intervention-map", current.id).load} confirm={serverDeletion("intervention-map", current.id).confirm}
        keeps={<p>The run and its saved steps are kept.</p>}
        onDeleted={preview => {
          setDeleted(`Deleted the saved map${preview.bytes == null ? "" : ` (${formatBytes(preview.bytes)})`}.`);
          onOpen(null);
          void client.invalidateQueries({ queryKey: recordsQuery.queryKey });
          void client.invalidateQueries({ queryKey: overviewQuery.queryKey });
          void client.invalidateQueries({ queryKey: ["storage"] });
        }} />}
    </>}
  </div>;
}

/** A saved map, opened: a private one only after the person agrees. */
function useSavedMap(summary: SavedSummary | undefined) {
  const [confirmed, setConfirmed] = useState(false);
  const scope = summary?.id;
  const [seen, setSeen] = useState(scope);
  if (seen !== scope) { setSeen(scope); setConfirmed(false); }
  const needs = !!summary?.private && !confirmed;
  const record = useQuery({ ...recordQuery(summary?.id ?? "", confirmed), enabled: !!summary && !needs });
  return { record, needs, confirmed, setConfirmed };
}

function Section({ id, number, title, children }: { id: string; number: number; title: string; children: React.ReactNode }) {
  return <section className="intervene-section" aria-labelledby={id}>
    <h2 id={id}><span className="intervene-number">{number}.</span> {title}</h2>
    {children}
  </section>;
}

export function InterventionScreen() {
  const [search, setSearch] = useSearchParams();
  const client = useQueryClient();
  const runsQuery = useQuery(readOnlyRunsQuery);
  const overview = useQuery(overviewQuery);
  const records = useQuery(recordsQuery);
  const gpts = useMemo(() => (runsQuery.data ?? []).filter(run => run.kind === "gpt" && savedChoices(run).length > 0), [runsQuery.data]);
  const asked = search.get("run");
  const run = gpts.find(entry => entry.id === asked) ?? gpts[0];
  const choices = run ? savedChoices(run) : [];
  const choice = choices.find(entry => String(entry.step) === search.get("step")) ?? choices.at(-1);
  const warning = run ? runPrivacyWarning(run) : undefined;
  const consent = usePrivateModelConsent(run?.id, warning);
  const pin = useQuery({
    queryKey: ["interventions", "pin", run?.id, choice?.step, choice?.format, consent.confirmed],
    queryFn: ({ signal }) => observeStep(run!.id, choice!.step, consent.confirmed, undefined, signal, undefined, choice!.format),
    enabled: !!run && !!choice && !consent.blocked,
    retry: (count, error) => isBusy(error) && count < BUSY_RETRY_DELAYS_MS.length,
    retryDelay: attempt => BUSY_RETRY_DELAYS_MS[attempt] ?? 4000,
    staleTime: Infinity,
  });
  const pinned: Pinned | null = pin.data && run && choice
    ? { run_id: run.id, step: choice.step, expected_revision: pin.data.manifest.revision, confirm_private: consent.confirmed } : null;

  const [pair, setPair] = useState<PairInput>(() => ({ ...BLANK, clean: search.get("clean") ?? "" }));
  const [checked, setChecked] = useState<{ key: string; reply: CheckReply } | null>(null);
  const keyOf = (p: Pinned | null, input: PairInput) => JSON.stringify([p, input]);
  const check = useMutation({
    mutationFn: async ({ p, input }: { p: Pinned; input: PairInput }) => ({ key: keyOf(p, input), reply: await checkPair(p, input) }),
    onSuccess: (done, { input }) => { setChecked(done); keepLastPair(input); },
  });
  const stale = !!checked && checked.key !== keyOf(pinned, pair);
  const job = useMapJob();
  const [jobKey, setJobKey] = useState<string | null>(null);
  const mapResult = hasMaps(job.status?.result) ? job.status.result : null;
  const ended = !!job.status && isFinished(job.status.state);
  // The overview says whether a map is running; read it again once this one has ended.
  useEffect(() => { if (ended) void client.invalidateQueries({ queryKey: overviewQuery.queryKey }); }, [ended, client]);

  const savedId = search.get("map");
  const savedSummary = records.data?.maps.find(map => map.id === savedId);
  const saved = useSavedMap(savedSummary);
  const [view, setView] = useState<"job" | "saved">(savedId ? "saved" : "job");
  useEffect(() => { if (mapResult) setView("job"); }, [mapResult]);
  const shown: MapResult | null = view === "saved" && saved.record.data ? saved.record.data : mapResult;
  const [site, setSite] = useState<Site>({ map: "resid", row: 0, col: 0 });
  useEffect(() => {
    if (!shown) return;
    setSite({ map: "resid", row: 0, col: shown.prompts.changed?.[0] ?? 0 });
  }, [shown]);

  function update(changes: Record<string, string | null>) {
    setSearch(previous => {
      const params = new URLSearchParams(previous);
      for (const [key, value] of Object.entries(changes)) {
        if (value === null) params.delete(key); else params.set(key, value);
      }
      return params;
    }, { replace: true });
  }
  function runCheck() {
    if (pinned) check.mutate({ p: pinned, input: pair });
  }
  function startMap() {
    if (!pinned || !checked || stale) return;
    setJobKey(checked.key);
    void job.start(pinned, pair).then(() => void client.invalidateQueries({ queryKey: overviewQuery.queryKey }));
  }
  function save() {
    void job.save().then(() => {
      void client.invalidateQueries({ queryKey: recordsQuery.queryKey });
      void client.invalidateQueries({ queryKey: overviewQuery.queryKey });
      void client.invalidateQueries({ queryKey: ["storage"] });
    });
  }

  const flowCheck: CheckReply | undefined = shown ?? checked?.reply;
  const source = shown
    ? `${view === "saved" && savedSummary ? `The saved map made ${when(savedSummary.made_at)}` : "The map just drawn"}: run ${shortId(shown.source.run_id)}, step ${formatCount(shown.source.step)}, the server's clean, corrupted and patched runs`
    : checked ? `The check of this pair: run ${shortId(checked.reply.source.run_id)}, step ${formatCount(checked.reply.source.step)}, one clean and one corrupted run` : "";

  return <Page title={TITLE} lede="Run your model on two prompts that differ in one fact. Then run the second prompt again, but copy in one number-vector from the first run, at one place. If the answer comes back, the model’s answer depended on what was at that place.">
    <div className="intervene">
      <p>This is <GlossaryTerm term="Activation patching">activation patching</GlossaryTerm>. Each place a <GlossaryTerm term="Vector">vector</GlossaryTerm> can be read or replaced is a <GlossaryTerm term="Site (in a model)">site</GlossaryTerm>; each map below shows, for every site, the <GlossaryTerm term="Restored share (fraction of the logit difference restored)">restored share</GlossaryTerm>: how much of the clean answer’s margin came back when only that one vector was copied.</p>

      <Section id="intervene-choose" number={1} title="Choose a saved model">
        <p>Every number in sections 2 to 8 comes from runs of this saved step on this computer’s processor; section 9 also shows the lab’s own recorded runs.</p>
        {runsQuery.isError ? <ErrorState error={runsQuery.error} retry={() => void runsQuery.refetch()} />
          : runsQuery.isPending ? <Loading label="Reading your saved GPT runs" />
          : !run ? <Empty title="No saved GPT yet" hint="Train one on Train: once it has saved a step, it can be patched here." action={<Link className="button" to="/train/lesson">Train a GPT</Link>} />
          : <>
            {asked && asked !== run.id && <p role="status">The address named run {asked}, which is not a saved GPT in this lab, so the newest one is chosen instead.</p>}
            <ChooseSave runs={gpts} run={run} step={choice?.step} notice={consent.notice}
              onRun={id => update({ run: id, step: null })} onStep={step => update({ step: String(step) })} />
            {consent.blocked ? <p>Confirm the private model above to read this saved step.</p>
              : pin.isPending ? <Loading label="Checking the saved step" />
              : pin.isError ? <><ErrorState error={pin.error} retry={() => void pin.refetch()} /><BusyNote error={pin.error} /></>
              : <p className="intervene-caption">Step {formatCount(pin.data.manifest.step)}, <GlossaryTerm term="Revision">revision</GlossaryTerm> {pin.data.manifest.revision.slice(0, 12)}: {pin.data.manifest.architecture.n_layer} layers, {pin.data.manifest.architecture.n_head} <GlossaryTerm term="Attention heads">heads</GlossaryTerm>, {pin.data.manifest.architecture.n_embd} wide, <GlossaryTerm term="Context length">context</GlossaryTerm> {pin.data.manifest.architecture.block_size}, a {pin.data.manifest.tokeniser.type} <GlossaryTerm term="Tokeniser">tokeniser</GlossaryTerm>.</p>}
          </>}
      </Section>

      <Section id="intervene-pair" number={2} title="Write two prompts">
        {overview.isError && <ErrorState error={overview.error} retry={() => void overview.refetch()} />}
        <PairForm pinned={pinned} pair={pair} setPair={setPair} overview={overview.data} check={checked?.reply}
          checking={check.isPending} onCheck={runCheck} />
      </Section>

      <Section id="intervene-usable" number={3} title="Is this pair usable?">
        <PairResult pinned={pinned} pair={pair} setPair={setPair} check={checked?.reply} checkError={check.error}
          checking={check.isPending} onCheck={runCheck} stale={stale} />
      </Section>

      <Section id="intervene-runs" number={4} title="Three runs">
        {flowCheck ? <RunsFlow check={flowCheck} result={shown} site={site} onSite={setSite} source={source} />
          : <p>Check a pair to see its clean and corrupted runs here; after a map, the patched run follows the cell you choose.</p>}
      </Section>

      <Section id="intervene-patch" number={5} title="Patch every place">
        <PatchJob job={job} check={checked?.reply} checking={check.isPending} stale={stale || (job.running && jobKey !== checked?.key)} overview={overview.data} onStart={startMap} />
        {job.status && <Keeping status={job.status} saving={job.saving} onSave={save} />}
        {view === "saved" && savedSummary && shown === saved.record.data && <p role="status">Showing the saved map made {when(savedSummary.made_at)}.{mapResult ? " " : ""}{mapResult && <button type="button" className="button button--small" data-no-explain="view" onClick={() => setView("job")}>Show the map just drawn</button>}</p>}
        {shown ? <PatchMaps result={shown} site={site} onSelect={setSite} /> : <p>No map yet. The maps appear here when one finishes, or when you open a saved map below.</p>}
        {shown && <ReproduceThis name="patch" label="Reproduce the chosen cell in Python" request={patchRequest(shown, site)}
          emptyReason="Choose a cell of a map above: the program copies that one vector and prints its margins and restored share." />}
      </Section>

      <Section id="intervene-differs" number={6} title="It differs here, but does it matter here?">
        {shown ? <DiffersOrMatters result={shown} /> : <p>Drawn from a finished map.</p>}
      </Section>

      <Section id="intervene-ablation" number={7} title="Switching off is a different question">
        {shown ? <AblationCompare result={shown} /> : <p>Drawn from a finished map.</p>}
      </Section>

      <Section id="intervene-copying" number={8} title="A task the lab writes: copying">
        <CopyingTask runId={run?.id} pinned={pinned} overview={overview.data} mapRunning={job.running}
          setPair={setPair} />
      </Section>

      <Section id="intervene-read" number={9} title="Read it">
        <h3>Saved maps</h3>
        <SavedMaps chosen={savedId} runs={runsQuery.data ?? []} onOpen={id => { update({ map: id }); setView(id ? "saved" : "job"); }} />
        {savedSummary && saved.needs && <Explained id="interventions.saved.confirm_private">{control => <label className="intervene-check"><input {...control} type="checkbox" checked={saved.confirmed} onChange={event => saved.setConfirmed(event.target.checked)} />Open this private map</label>}</Explained>}
        {savedSummary && saved.record.isPending && !saved.needs && <Loading label="Opening the saved map" />}
        {saved.record.isError && <ErrorState error={saved.record.error} retry={() => void saved.record.refetch()} />}
        {savedSummary && saved.record.data && <p><a href={recordPath(savedSummary.id, saved.confirmed)} target="_blank" rel="noreferrer">Open this saved map’s JSON</a>: every check, margin and share, with the raw margins each share was worked out from.</p>}
        <h3>The lab’s own runs</h3>
        <RecordedRuns />
        <h3>Where the method comes from</h3>
        <OutsideSources />
        <h3>The code</h3>
        <p><Link to={guideHref("docs/concepts/activation-patching.md")}>Read the guide: Activation patching</Link>, with the arithmetic and what these runs showed.</p>
        <CodeExcerpt name="pair_checks" disclosureTitle="Checking that a pair of prompts can be patched" />
        <CodeExcerpt name="patch_hooks" disclosureTitle="Copying one activation from one run into another" />
        <CodeExcerpt name="restored_share" disclosureTitle="How much of the clean answer a patch brings back" />
        <CodeExcerpt name="linear_probe" disclosureTitle="Training a linear probe to read a letter from activations" />
      </Section>
    </div>
  </Page>;
}
