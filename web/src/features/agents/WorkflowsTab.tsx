/**
 * Workflows (`/agents/workflows`): models and tools joined by code paths written in advance,
 * beside the agents on the same tasks. Each workflow is drawn as its real steps with the
 * person's run flowing through it; any step opens its exact input and output, and any model
 * call in it opens its context. Runs come from `server/modellab/agents/workflows.py`.
 */
import { LOCAL_ONLY_BLOCKED } from "../../components/OllamaLocalOnly";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router";
import { CodeExcerpt } from "../../components/CodeExcerpt";
import { Explained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { VisualReading } from "../../components/VisualReading";
import { formatCount } from "../../components/format";
import { guideHref } from "../../content/guideSlugs";
import { type Call, type Connection, decide, type InterruptPoint, type Overview, overviewKey, resumeRun, type RunRecord, type RunSummary,
  type Stage, startRuns, stopRuns, useNote, useNotes, useRun, type WorkflowId } from "./api";
import { ContextInspector } from "./ContextInspector";
import { count, DeleteRun, endWord, LiveProgress, ms, type RunSettings, SettingsFields } from "./shared";
import { WorkflowDiagram, diagramFor, nodeState, STATE_WORD } from "./WorkflowDiagram";
import { ANTHROPIC, ORCHESTRATOR_QUOTE, TEMPORAL, WORKFLOW_ORDER, WORKFLOW_TEXT } from "./workflowText";
import { shortId } from "../../components/recordNames";

export const workflowsGuide = guideHref("docs/concepts/agentic-workflows.md");

/** Workflow against agent, drawn side by side: who decides the next step. A drawing of the lab's code, not data. */
/** The idea behind durable execution, drawn as the journal between two attempts, with the real-world names. */
function DurableIdea() {
  return <div className="ag-block ag-stack">
    <figure className="ag-figure">
      <figcaption><strong>Interrupted, then resumed.</strong> A drawing of what the lab’s code does, not measured data.</figcaption>
      <svg className="ag-idea" viewBox="0 0 440 170" role="img" aria-label="Attempt 1 runs call 1 and call 2 and journals each, then is interrupted. Attempt 2 starts from the top: calls 1 and 2 are replayed from the journal without being sent, call 3 and the write run for real.">
        {[["Attempt 1", 10], ["Attempt 2", 96]].map(([t, y]) => <text key={t} className="ag-node__label" x={4} y={(y as number) + 22}>{t}</text>)}
        {["Call 1", "Call 2", "Call 3", "Write"].map((t, i) => {
          const first = i < 2, x = 84 + i * 88;
          return <g key={t}>
            <g className={first ? "ag-node--done" : "ag-node--skipped"}><rect className="ag-node__box" x={x} y={10} width={76} height={34} rx={4} /></g>
            <text className="ag-node__label" x={x + 8} y={31}>{first ? t : "—"}</text>
            <text className="ag-diagram__note" x={x + 4} y={60}>{first ? "journalled" : "not reached"}</text>
            <g className={first ? "ag-node--replayed" : "ag-node--done"}><rect className="ag-node__box" x={x} y={96} width={76} height={34} rx={4} /></g>
            <text className="ag-node__label" x={x + 8} y={117}>{t}</text>
            <text className="ag-diagram__note" x={x + 4} y={146}>{first ? "replayed" : "ran"}</text>
          </g>;
        })}
        <line className="ag-diagram__edge ag-diagram__edge--loop" x1={254} y1={4} x2={254} y2={66} />
        <text className="ag-diagram__note" x={176} y={82}>interrupted here</text>
      </svg>
    </figure>
    <p>Real systems that must survive a crash part-way through use <GlossaryTerm term="Durable execution">durable execution</GlossaryTerm>: the engine
      keeps a <GlossaryTerm term="Workflow history">history</GlossaryTerm> of every finished step (the lab’s is a small file it calls the journal), and to carry
      on it runs the workflow’s code again from the top, using the recorded result of each finished step instead of doing it again. That is called
      {" "}<GlossaryTerm term="Workflow replay">replay</GlossaryTerm>. It only works if the code asks for the same steps with the same inputs every time
      (<GlossaryTerm term="Deterministic replay">deterministic</GlossaryTerm>): Temporal says “A Workflow Definition must be deterministic to support replay.”</p>
    <p>An action that changes something can still be cut off between doing it and recording it. A step that may run again on a retry is run
      {" "}<GlossaryTerm term="At-least-once execution">at least once</GlossaryTerm>; to make its effect happen exactly once, the action carries an
      {" "}<GlossaryTerm term="Idempotency key">idempotency key</GlossaryTerm>, and whatever receives it ignores a key it has seen. Temporal recommends
      that such steps be idempotent, “so retries can be processed without duplicate side effects”.</p>
    <p className="ag-note">The lab’s journal is a small illustration. A real engine also keeps timers that survive a restart, retries failed steps with
      growing waits (back-off), lets workflow code change while runs are under way (versioning), and spreads work over many worker machines
      (<a href={TEMPORAL.href}>{TEMPORAL.label}</a>). None of that is here. How the lab interrupts: at the point you choose, the workflow raises an
      exception that ends its thread, and the run’s in-memory state is dropped. It is the lab’s own process, not a separate process being killed.
      If the lab itself is closed or killed during a durable run, the run is left saved as running; when the lab starts again it shows Resume for
      that run too, and the resume carries on from the journal in the same way.</p>
  </div>;
}

function WorkflowOrAgent() {
  return <figure className="ag-figure">
    <figcaption><strong>Who decides the next step?</strong> A drawing of the two shapes of code in this lab, not measured data.</figcaption>
    <div className="ag-versus">
      <section aria-labelledby="ag-vs-workflow"><h3 id="ag-vs-workflow">Workflow: the code decides</h3>
        <svg viewBox="0 0 220 150" role="img" aria-label="A workflow: the code runs step 1, then step 2, then step 3, in an order written in advance; a model call does one bounded job at each step.">
          {["Step 1 (code or call)", "Step 2 (code or call)", "Step 3 (code or call)"].map((t, i) => <g key={t}>
            <rect className="ag-node__box" x={20} y={8 + i * 48} width={180} height={34} rx={4} />
            <text className="ag-node__label" x={30} y={30 + i * 48}>{t}</text>
            {i < 2 && <line className="ag-diagram__edge ag-diagram__edge--taken" x1={110} y1={42 + i * 48} x2={110} y2={56 + i * 48} />}</g>)}
        </svg>
        <p className="ag-note">The path is fixed before the run. The model is called for one job at a time. Predictable, and each step can be checked.</p>
      </section>
      <section aria-labelledby="ag-vs-agent"><h3 id="ag-vs-agent">Agent: the model decides</h3>
        <svg viewBox="0 0 220 150" role="img" aria-label="An agent: the model chooses a tool, the host runs it, the result goes back to the model, and the loop repeats until the model answers.">
          <rect className="ag-node__box" x={20} y={8} width={180} height={34} rx={4} /><text className="ag-node__label" x={30} y={30}>Model chooses the next step</text>
          <rect className="ag-node__box" x={20} y={104} width={180} height={34} rx={4} /><text className="ag-node__label" x={30} y={126}>Host runs the tool it asked for</text>
          <path className="ag-diagram__edge ag-diagram__edge--taken" d="M 80 42 V 104" fill="none" />
          <path className="ag-diagram__edge ag-diagram__edge--loop" d="M 140 104 V 42" fill="none" />
          <text className="ag-diagram__note" x={146} y={78}>result back</text>
        </svg>
        <p className="ag-note">The number and order of steps are chosen by the model at run time. Flexible, and harder to predict and check.</p>
      </section>
    </div>
  </figure>;
}

const roleOf: Partial<Record<WorkflowId, string>> = { sections: "section", votes: "vote" };

/** For calls sent together: the stage's span, every call's lab-clock time added up, and Ollama's own working time added up. */
export function parallelTimes(calls: Call[], prefix: string) {
  const mine = calls.filter(c => c.role.startsWith(prefix) && c.ended_ms != null);
  if (mine.length < 2) return null;
  const span = Math.max(...mine.map(c => c.ended_ms!)) - Math.min(...mine.map(c => c.started_ms));
  const busy = mine.reduce((t, c) => t + (c.ended_ms! - c.started_ms), 0);
  const reported = mine.every(c => c.timings_ns?.prompt_eval_duration != null && c.timings_ns?.eval_duration != null);
  const working = reported ? mine.reduce((t, c) => t + (c.timings_ns!.prompt_eval_duration! + c.timings_ns!.eval_duration!) / 1e6, 0) : null;
  // Each call's working time lies inside its own request, which lies inside the span; so if the working times
  // added up exceed the span, at least two of them overlapped. Within a tenth of the span is too close to call.
  const together = working == null ? null : working > span * 1.1 ? true : working <= span ? false : null;
  return { calls: mine.length, span, busy, working, together };
}

function ParallelBars({ times }: { times: NonNullable<ReturnType<typeof parallelTimes>> }) {
  const rows: [string, number | null][] = [["The stage, first call sent to last reply (lab’s clock)", times.span],
    ["Each call’s time added up (lab’s clock, includes queueing)", times.busy], ["Ollama’s working time added up (its own report)", times.working]];
  const top = Math.max(...rows.map(r => r[1] ?? 0), 1);
  return <figure className="ag-figure">
    <figcaption><strong>Sent together; computed together?</strong> Three measurements of the same {times.calls} calls in this run.</figcaption>
    <dl className="ag-bars">
      {rows.map(([label, value], i) => <div key={label}>
        <dt>{label}</dt>
        <dd><svg viewBox="0 0 100 4" preserveAspectRatio="none" aria-hidden="true">
          <rect className={`ag-bars__bar ag-bars__bar--${i}`} x={0} y={0} height={4} width={Math.max(0.5, ((value ?? 0) / top) * 100)} /></svg>
          <span>{value == null ? "not reported" : ms(value)}</span></dd></div>)}
    </dl>
    <p className="ag-note">{times.working == null ? "Ollama did not report its working time for every call, so whether it computed them at once is not known."
      : times.together ? "Ollama’s working time added up is longer than the whole stage, so it must have computed some calls at the same time."
        : times.together === false ? "Ollama’s working time fits inside the stage, so these numbers do not show Ollama computing the calls at the same time: the lab sent them together, and they may have waited for each other in Ollama’s queue."
          : "Ollama’s working time added up is only slightly longer than the stage (by less than a tenth), too close to the lab’s own timing to say whether it computed any calls at the same time."}
      {" "}Ollama decides how many requests one model works on at once (its <code>OLLAMA_NUM_PARALLEL</code> setting); the lab does not change it.</p>
  </figure>;
}

function StageDetail({ stages, record, onInspect }: { stages: Stage[]; record: RunRecord; onInspect: (n: number) => void }) {
  const calls = new Map(record.calls.map(c => [c.n, c]));
  return <div className="ag-stack">{stages.map(stage => {
    const mine = stage.calls.map(n => calls.get(n)).filter((c): c is Call => !!c);
    const read = mine.reduce((t, c) => t + (c.usage?.prompt_eval_count ?? 0), 0), wrote = mine.reduce((t, c) => t + (c.usage?.eval_count ?? 0), 0);
    return <section key={stage.id} className="ag-step" aria-labelledby={`ag-stage-${stage.id}`}>
      <div className="ag-step__head"><h4 id={`ag-stage-${stage.id}`}>{stage.label}</h4>
        <span className={`ag-verdict ag-verdict--${stage.state === "done" ? "ok" : stage.state === "running" ? "warn" : "danger"}`}>
          {stage.state === "running" && record.state === "waiting" ? "Waiting for you" : STATE_WORD[stage.state === "done" ? "done" : stage.state === "running" ? "running" : stage.state === "stopped" ? "stopped" : "failed"]}</span></div>
      {stage.altered && <p className="note"><strong>Injected by the lab, wrong on purpose.</strong> {stage.altered}</p>}
      {stage.detail && <p className="ag-step__body">{stage.detail}</p>}
      <p className="ag-step__meta">{mine.length ? `${mine.length} model call${mine.length > 1 ? "s" : ""}: read ${formatCount(read)} tokens, wrote ${formatCount(wrote)} (Ollama’s counts)` : "No model call: code only"}
        {stage.started_ms != null && stage.ended_ms != null ? ` · ${ms(stage.ended_ms - stage.started_ms)} on the lab’s clock` : ""}</p>
      {stage.input && <><h5 className="ag-sub">Input</h5><pre className="ag-pre ag-pre--short" tabIndex={0} aria-label={`Input of ${stage.label}`}>{stage.input}</pre></>}
      {stage.output && <><h5 className="ag-sub">Output</h5><pre className="ag-pre ag-pre--short" tabIndex={0} aria-label={`Output of ${stage.label}`}>{stage.output}</pre></>}
      {mine.map(c => <p key={c.n} className="ag-step__head"><span className="ag-step__meta">Call {c.n} ({c.role}): {count(c.usage?.prompt_eval_count)} tokens read,
        {" "}{count(c.usage?.eval_count)} written, {ms(c.wall_ms)}{c.error ? ` · Ollama refused: ${c.error}` : ""}</span>
        <button type="button" className="button button--small" data-no-explain="view" aria-label={`Inspect the context of call ${c.n}`}
          onClick={() => onInspect(c.n)}>Inspect context</button></p>)}
    </section>;
  })}</div>;
}

function ApprovalPanel({ record }: { record: RunRecord }) {
  const client = useQueryClient();
  const act = useMutation({ mutationFn: decide, onSuccess: next => {
    client.setQueryData(["agents", "run", next.id], next);
    void client.invalidateQueries({ queryKey: overviewKey });
    void client.invalidateQueries({ queryKey: ["agents", "note", next.id] });
  } });
  const pending = record.approval;
  const note = useNote(record.id, pending?.state === "approved");
  const focus = useRef<HTMLHeadingElement>(null);
  useEffect(() => { if (pending?.state === "waiting") focus.current?.focus(); }, [pending?.state, record.id]);
  if (!pending) return null;
  return <section className="ag-approval" aria-labelledby="ag-approval">
    <h4 id="ag-approval" ref={focus} tabIndex={-1}>{pending.state === "waiting" ? "This run is waiting for your approval" : pending.state === "approved" ? "You approved it" : "You rejected it"}</h4>
    <p>The workflow wants to run this tool, which writes to a file. It is saved in the run’s record, so it waits here even after a reload.</p>
    <pre className="ag-pre ag-pre--short" tabIndex={0} aria-label="The action waiting for approval">{`${pending.tool}(${JSON.stringify(pending.arguments)})`}</pre>
    <p className="ag-note">It writes exactly that line to <code>{pending.file}</code> in this run’s own folder, and nothing else. Read the line: is the number right?
      The known answer is not shown to the model.</p>
    {pending.state === "waiting" && <div className="ag-choices">
      <Explained action="agents.workflow.approve">
        {control => <button {...control} type="button" className="button button--primary" disabled={act.isPending}
          onClick={() => act.mutate({ id: record.id, approve: true })}>Approve and write</button>}
      </Explained>
      <Explained action="agents.workflow.reject">
        {control => <button {...control} type="button" className="button" disabled={act.isPending}
          onClick={() => act.mutate({ id: record.id, approve: false })}>Reject</button>}
      </Explained>
    </div>}
    {act.isPending && <Loading label="Saving your decision" />}
    {act.isError && <ErrorState error={act.error} />}
    {pending.state === "approved" && (note.isPending ? <Loading label="Reading the notes file" /> : note.isError ? <ErrorState error={note.error} />
      : <p>Read back from <code>{pending.file}</code>: <code className="ag-wrap">{note.data?.text ?? "(empty)"}</code></p>)}
  </section>;
}

/** Where a durable run can be interrupted, in the order the run reaches them. */
export const INTERRUPT_WORDS: Record<InterruptPoint, string> = {
  extract: "After call 1 is journalled", formula: "After call 2 is journalled", write: "After call 3 is journalled",
  key: "After the key is recorded, before the write", effect: "After the write, before the journal records it",
};
const SOURCE_WORD = { ran: "Ran for real", replayed: "Replayed from the journal", refused: "Refused: inputs changed" };
const STEP_WORD: Record<string, string> = { extract: "Call 1", formula: "Call 2", write: "Call 3", note: "The write" };

/** A durable run: each attempt's replayed and real steps, what replay saved, the write read back, and Resume. */
function DurablePanel({ record }: { record: RunRecord }) {
  const client = useQueryClient();
  const info = record.durable;
  const copy = info?.mode === "no_journal";
  const notes = useNotes(record.id, !!info);
  const resume = useMutation({ mutationFn: resumeRun, onSuccess: () => {
    void client.invalidateQueries({ queryKey: overviewKey });
    void client.invalidateQueries({ queryKey: ["agents", "run", record.id] });
    void client.invalidateQueries({ queryKey: ["agents", "notes", record.id] });
  } });
  useEffect(() => { if (record.state !== "running") void client.invalidateQueries({ queryKey: ["agents", "notes", record.id] }); },
    [record.state, record.durable?.attempts.length]); // eslint-disable-line react-hooks/exhaustive-deps
  if (!info) return null;
  const key = `${record.id}/note`;
  const file = copy ? "scratch-notes.txt" : "notes.txt";
  const lines = notes.data?.[file] ?? [];
  const keyed = lines.filter(l => l.endsWith(`[key ${key}]`)).length;
  const last = info.attempts.at(-1);
  // A run saved as running that this lab is not running was left by a lab process that stopped mid-run.
  const leftRunning = record.state === "running" && !!record.left_running;
  const canResume = record.state === "interrupted" || record.state === "stopped" || leftRunning;
  return <section className="ag-block ag-stack" aria-labelledby="ag-durable">
    <h4 id="ag-durable">{copy ? "A copy resumed without the journal" : "Attempts, the journal and the write"}</h4>
    {copy && info.copy_of && <p className="note">This run is a copy of run {shortId(info.copy_of, "agentRun")}, started again from the top with no journal and no key check.
      Every call was sent again, and its write went to this copy’s own <code>scratch-notes.txt</code>, which began with what the original’s notes held.</p>}
    {!info.attempts.length ? <Empty title="No attempt has finished yet" hint="The first attempt is still running." />
      : <div className="ag-attempts">{info.attempts.map(a => <div key={a.n} className="ag-attempt">
        <h5 className="ag-sub">Attempt {a.n}{a.mode === "no_journal" ? ", no journal" : ""}: {a.state === "interrupted" ? "Interrupted" : a.ended ? endWord[a.ended] : a.state}</h5>
        <ol aria-label={`Steps of attempt ${a.n}`}>{a.stages.filter(st => st.source).map(st => <li key={st.id}>{STEP_WORD[st.id] ?? st.label}:{" "}
          <span className={`ag-tag ag-tag--${st.source}`}>{SOURCE_WORD[st.source!]}</span>
          {st.id === "note" && st.source === "ran" && st.written === false ? " (the key was already in the file, so nothing was written again)" : ""}</li>)}</ol>
        <p className="ag-note">{formatCount(a.calls.length)} model call{a.calls.length === 1 ? "" : "s"} sent{a.calls.length ? ` (call ${a.calls.join(", ")})` : ""}, {ms(a.wall_ms)} on the lab’s clock.</p>
        {a.saved.model_calls > 0 && <p className="ag-note"><strong>Not sent again:</strong> {formatCount(a.saved.model_calls)} model call{a.saved.model_calls === 1 ? "" : "s"},
          {" "}{formatCount(a.saved.prompt_tokens)} tokens read and {formatCount(a.saved.output_tokens)} written, {ms(a.saved.wall_ms)}: what those calls cost when they first ran
          (Ollama’s counts, the lab’s clock). What they would have cost again is not measured.</p>}
      </div>)}</div>}
    <h5 className="ag-sub">The write, read back from <code>{file}</code></h5>
    {notes.isPending ? <Loading label="Reading the notes file" /> : notes.isError ? <ErrorState error={notes.error} retry={() => void notes.refetch()} />
      : !lines.length ? <Empty title="Nothing written yet" hint={record.state === "interrupted" ? "The run was interrupted before the write." : "The run has not reached the write."} />
        : <><pre className="ag-pre ag-pre--short" tabIndex={0} aria-label={`The lines in ${file}`}>{lines.join("\n")}</pre>
          <p className={`ag-verdict ag-verdict--${copy ? (lines.length > 1 ? "danger" : "ok") : keyed === 1 ? "ok" : "danger"}`}>{copy
            ? `${lines.length} line${lines.length === 1 ? "" : "s"}: ${lines.length > 1 ? "the write was done again, because nothing checked for it" : "written once"}`
            : `${keyed} line${keyed === 1 ? "" : "s"} with this run’s key: ${keyed === 1 ? "written exactly once" : keyed ? "written more than once" : "not written"}`}</p></>}
    {canResume && <div className="ag-stack">
      {leftRunning ? <p className="ag-note">The lab stopped while this run was going (it was closed, or its process was killed), so the saved record
        still says running and nothing in the lab is running it now. This is the failure durable execution is for: Resume reads the record and the
        journal from disk and carries on. A step that had started but not been journalled when the lab stopped is sent again.</p>
        : <p className="ag-note">{record.state === "interrupted" ? `Interrupted ${INTERRUPT_WORDS[record.settings.interrupt_at!]?.toLowerCase() ?? "at the chosen point"}.` : "Stopped."}
        {" "}The run’s thread has ended and nothing of it is kept in memory; what is saved on disk is the record{copy ? "" : " and the journal"}.</p>}
      <div className="ag-choices">
        <Explained action="agents.workflow.resume">
          {control => <button {...control} type="button" className="button button--primary" disabled={resume.isPending}
            onClick={() => resume.mutate({ id: record.id, journal: true })}>Resume</button>}
        </Explained>
        {!copy && <Explained action="agents.workflow.resume_copy">
          {control => <button {...control} type="button" className="button" disabled={resume.isPending}
            onClick={() => resume.mutate({ id: record.id, journal: false })}>Resume without the journal, on a copy</button>}
        </Explained>}
      </div>
      {last && last.state === "interrupted" && last.n === 1 && !lines.length && !copy && <p className="ag-note">This interruption came before the write, so even
        without the journal the line would be written once; only the calls would be sent again. Interrupt after the write to see it written twice.</p>}
    </div>}
    {resume.isPending && <Loading label="Checking the model with Ollama" />}
    {resume.isError && <ErrorState error={resume.error} />}
  </section>;
}

function Findings({ record, overview }: { record: RunRecord; overview: Overview }) {
  const flow = record.workflow!;
  const routes = flow.route;
  const title = (key: string | null) => key ? overview.routes[key]?.title ?? key : "nothing readable";
  return <>
    {routes && <p className={`ag-verdict ag-verdict--${routes.right ? "ok" : "danger"}`}>{routes.right ? `Right route: ${title(routes.chosen)}`
      : `Misroute: chose ${title(routes.chosen)}; the task was written for ${title(routes.expected)}`}</p>}
    {flow.sections && <TableScroll label="Sections"><table className="data-table teaching-table ag-table"><caption>Each section, checked on its own</caption>
      <thead><tr><th scope="col">Section</th><th scope="col">Question</th><th scope="col">Answer</th><th scope="col">Code check</th></tr></thead>
      <tbody>{flow.sections.map(s => <tr key={s.index}><th scope="row">{s.index}</th><td>{s.question}</td><td>{s.answer ?? "(no answer)"}</td><td>{s.passed ? "Right" : "Wrong"}</td></tr>)}</tbody>
    </table></TableScroll>}
    {flow.votes && <TableScroll label="Votes"><table className="data-table teaching-table ag-table"><caption>Each vote’s final number{flow.majority ? `; the majority needs more than ${Math.floor(flow.majority.of / 2)} of ${flow.majority.of}` : ""}</caption>
      <thead><tr><th scope="col">Vote</th><th scope="col">Seed</th><th scope="col">Its number</th><th scope="col">Right on its own?</th></tr></thead>
      <tbody>{flow.votes.map(v => <tr key={v.index}><th scope="row">{v.index}</th><td className="data-table__num">{v.seed ?? record.settings.seed * 100 + v.index}</td>
        <td className="data-table__num">{v.value ?? "—"}</td><td>{v.passed ? "Right" : "Wrong"}</td></tr>)}</tbody>
    </table></TableScroll>}
    {flow.rounds && flow.rounds.length > 0 && <TableScroll label="Rounds"><table className="data-table teaching-table ag-table"><caption>The evaluator graded by the code, round by round</caption>
      <thead><tr><th scope="col">Round</th><th scope="col">Draft</th><th scope="col">Evaluator said</th><th scope="col">Code says the draft is</th><th scope="col">Agree?</th></tr></thead>
      <tbody>{flow.rounds.map(r => <tr key={r.round}><th scope="row">{r.round}</th><td className="ag-wrap">{r.draft}</td>
        <td>{r.approved == null ? "Unreadable" : r.approved ? "Approved" : "Asked for changes"}{r.feedback ? `: “${r.feedback}”` : ""}</td>
        <td>{r.code_passed ? "Right" : "Wrong"}</td>
        <td>{r.agree == null ? "—" : r.agree ? "Yes" : r.approved ? "No: approved a wrong draft" : "No: rejected a right draft"}</td></tr>)}</tbody>
    </table></TableScroll>}
  </>;
}

function WorkflowRun({ record, overview, onInspect, callN }: { record: RunRecord; overview: Overview; onInspect: (n: number) => void; callN?: number }) {
  const pattern = record.pattern as WorkflowId;
  const routes = Object.entries(overview.routes).map(([k, r]) => [k, r.title] as [string, string]);
  const plan = diagramFor(pattern, record.settings.votes, routes);
  // Open on the step that matters: where it stopped or waits, otherwise the first step.
  const states = plan.nodes.map(n => ({ id: n.id, ...nodeState(n, record) })).filter(n => n.stages.length);
  const first = (states.find(n => ["failed", "stopped", "waiting", "running"].includes(n.state))
    ?? states.find(n => n.id === "review") ?? states[0])?.id;
  const [selected, setSelected] = useState<string | undefined>(first);
  useEffect(() => setSelected(first), [record.id]); // eslint-disable-line react-hooks/exhaustive-deps
  const chosen = plan.nodes.find(n => n.id === selected);
  const detail = useRef<HTMLDivElement>(null);
  // Focus the details at once: a delayed focus could take it from a control the person has already moved to.
  const choose = (id: string) => { setSelected(id); detail.current?.focus(); };
  const prefix = roleOf[pattern];
  const times = prefix ? parallelTimes(record.calls, prefix) : null;
  return <div className="ag-stack">
    <h3>Run {record.repeat} of {record.of} · {record.model.name} · seed {record.settings.seed}{record.settings.fault ? " · a step broken on purpose" : ""}</h3>
    <VisualReading
      what={<>The workflow’s steps as the code runs them, with this run’s outcome in each box.</>}
      how={<>Follow the arrows from the top. A green box ran; a red one is where it stopped; a dashed one was not reached. Choose a box to see its exact input and output below.</>}
      why={<>A workflow fails at a step. Seeing which step, with what it was given, tells you what to fix: the prompt, the gate, or the route.</>}
      source={<>This run’s saved record: each stage’s input and output as sent and received, Ollama’s token counts, and the lab’s clock.</>}
      limits={<>One run is one sample; the table further down counts passes over all your runs. A box shows what went in and out, not why the model wrote it.</>} />
    <div className="ag-flowrun">
      <div className="ag-stack">
        <WorkflowDiagram pattern={pattern} record={record} routes={routes} selected={selected} onSelect={choose} />
        <ol className="ag-list ag-note" aria-label="The steps of this run in words">{plan.nodes.map(n => { const s = nodeState(n, record);
          return <li key={n.id}>{n.label}: {STATE_WORD[s.state]}{s.stages.length > 1 ? ` (${s.stages.length} times)` : ""}
            {s.stages.some(x => x.altered) ? ", with an output injected by the lab, wrong on purpose" : ""}</li>; })}</ol>
      </div>
      <div ref={detail} tabIndex={-1} className="ag-stack ag-flowrun__detail" aria-live="polite" aria-label="The chosen step">
        {chosen && <StageDetail stages={nodeState(chosen, record).stages} record={record} onInspect={onInspect} />}
      </div>
    </div>
    {pattern === "approval" && <ApprovalPanel record={record} />}
    {pattern === "durable" && <DurablePanel record={record} />}
    <Findings record={record} overview={overview} />
    {times && <ParallelBars times={times} />}
    <section className="ag-step ag-step--end" aria-labelledby="ag-wf-end">
      <h4 id="ag-wf-end">{record.state === "waiting" ? "Waiting" : record.state === "running" ? "Running" : record.ended ? endWord[record.ended] : record.state}</h4>
      {record.ended_detail && record.ended !== "answer" && <p className="ag-step__body">{record.ended_detail}</p>}
      {record.answer != null && <p className="ag-step__body"><strong>{record.state === "waiting" ? "The line waiting for your decision:" : "Final answer:"}</strong> {record.answer || "(empty)"}</p>}
      {record.check && <p className={`ag-verdict ag-verdict--${record.check.passed ? "ok" : "danger"}`}>{record.check.passed ? "Passed the check" : "Failed the check"}</p>}
      {record.check && <p className="ag-note">{record.check.rule}{record.check.reasons?.length ? ` ${record.check.reasons.join(" ")}` : ""}</p>}
      {record.totals && <p className="ag-note">{formatCount(record.totals.model_calls)} model call{record.totals.model_calls === 1 ? "" : "s"}, {formatCount(record.totals.prompt_tokens)} tokens read
        and {formatCount(record.totals.output_tokens)} written (Ollama’s counts, added up), {ms(record.totals.wall_ms)} on the lab’s clock{record.pattern === "approval" ? ", not counting the wait for you" : ""}.</p>}
      {record.error && <p className="note">{record.error.message}</p>}
    </section>
    {callN && <section className="ag-block" aria-labelledby="ag-wf-context"><h4 id="ag-wf-context">What was in the context of call {callN}</h4>
      <ContextInspector record={record} n={callN} /></section>}
  </div>;
}

interface Row { key: string; kind: RunSummary["kind"]; title: string; model: string; setup: string; runs: RunSummary[]; passed: number; calls: number; tokens: number; time: number }

/** The settings that change the work, beyond the way and the model: runs that differ in any of them are never pooled. */
function setupOf(r: RunSummary): string {
  const s = r.settings;
  return [`context ${formatCount(s.num_ctx)}`, `${s.budget} calls per role`, s.overflow === "cut" ? "oldest cut" : "too long refused",
    r.kind === "team" && r.judge_model && r.judge_model !== r.model ? `judge ${r.judge_model}` : ""].filter(Boolean).join(" · ");
}

/** Finished runs on one task from every tab, one row per kind, pattern, model and setting that changes the work. */
export function compareRuns(overview: Overview, taskId: string): Row[] {
  const title = (r: RunSummary) => r.kind === "workflow" ? overview.workflows[r.pattern as WorkflowId]?.title ?? r.pattern
    : r.kind === "team" ? "Planner, workers and judge" : overview.patterns[r.pattern as keyof Overview["patterns"]]?.title ?? r.pattern;
  const rows = new Map<string, Row>();
  for (const r of overview.runs) {
    // MCP runs answer the MCP tab's own tasks and are compared there.
    if (r.kind === "mcp" || r.task_id !== taskId || !r.totals || ["running", "waiting", "interrupted"].includes(r.state)) continue;
    const extra = r.kind === "workflow" ? `${r.fault ? " (a step broken on purpose)" : ""}${r.pattern === "votes" ? `, ${r.settings.votes} votes` : ""}${r.pattern === "evaluator" ? `, up to ${r.settings.rounds} rounds` : ""}${r.durable ? (r.durable.mode === "no_journal" ? " (a copy resumed without the journal)" : r.durable.attempts > 1 ? " (resumed from the journal)" : "") : ""}` : "";
    const setup = setupOf(r);
    const key = `${r.kind}|${r.pattern}|${r.model}|${extra}|${setup}`;
    const row = rows.get(key) ?? { key, kind: r.kind, title: title(r) + extra, model: r.model, setup, runs: [], passed: 0, calls: 0, tokens: 0, time: 0 };
    row.runs.push(r);
    row.passed += r.passed ? 1 : 0;
    row.calls += r.totals.model_calls; row.tokens += r.totals.prompt_tokens + r.totals.output_tokens; row.time += r.totals.wall_ms;
    rows.set(key, row);
  }
  const order = { workflow: 0, pattern: 1, team: 2, browser: 3, mcp: 4 };
  return [...rows.values()].sort((a, b) => order[a.kind] - order[b.kind] || a.title.localeCompare(b.title) || a.model.localeCompare(b.model)
    || a.setup.localeCompare(b.setup));
}

const KIND_WORD = { workflow: "Workflow", pattern: "Agent pattern", team: "Orchestrator-workers", browser: "Browser agent", mcp: "MCP tool calls" };

function Compare({ overview, taskId, onShow }: { overview: Overview; taskId: string; onShow: (r: RunSummary) => void }) {
  const rows = compareRuns(overview, taskId);
  if (!rows.length) return <Empty title="No finished runs on this task yet"
    hint="Run a workflow above with a few repeats; runs of the agent patterns and the team on the same task appear here too." />;
  const mean = (row: Row, total: number) => total / row.runs.length;
  const topTokens = Math.max(...rows.map(r => mean(r, r.tokens)), 1);
  return <>
    <VisualReading
      what={<>Every finished run on this task, from all three tabs, one row per way of doing it, model and settings. Each dot is one run: filled if it passed the code’s check.</>}
      how={<>Compare pass rates first, then what each way cost: model calls, tokens (the bar is the mean, to scale across rows) and time, all means over the row’s runs.</>}
      why={<>The source’s advice is to add steps only when they measurably help. This table is that measurement on your machine, with your models.</>}
      source={<>Each run’s saved record: the code’s check, Ollama’s token counts added over every call, and the lab’s clock from the run’s start to its end.</>}
      limits={<>A handful of runs is not a benchmark, and rows with one run say little. Runs with different settings (shown under the model) are kept in separate rows, and a run with a step broken on purpose is never pooled with the model’s own. The check reads the answer’s text; an approval run’s time leaves out the wait for you.</>} />
    <TableScroll label="Ways of doing this task compared">
      <table className="data-table teaching-table ag-table"><caption>Workflows, agent patterns and the team on the same task</caption>
        <thead><tr><th scope="col">Kind</th><th scope="col">Way</th><th scope="col">Model</th><th scope="col">Passed</th><th scope="col">Model calls</th>
          <th scope="col">Tokens</th><th scope="col">Time</th><th scope="col">Newest run</th></tr></thead>
        <tbody>{rows.map(row => <tr key={row.key}>
          <td>{KIND_WORD[row.kind]}</td><th scope="row">{row.title}</th><td>{row.model}<br /><span className="ag-note">{row.setup}</span></td>
          <td><svg className="ag-dots" width={row.runs.length * 18} height={14} role="img" aria-label={`${row.passed} of ${row.runs.length} runs passed`}>
            {row.runs.map((r, i) => <circle key={r.id} cx={i * 18 + 7} cy={7} r={6} className={r.passed ? "ag-dot ag-dot--pass" : "ag-dot ag-dot--fail"} />)}</svg> {row.passed} of {row.runs.length}</td>
          <td className="data-table__num">{(Math.round(mean(row, row.calls) * 10) / 10).toLocaleString("en-GB")}</td>
          <td className="data-table__num"><span className="ag-cellbar"><svg width={64} height={8} aria-hidden="true"><rect className="ag-cellbar__bar" x={0} y={0} height={8} rx={2}
            width={Math.max(2, mean(row, row.tokens) / topTokens * 64)} /></svg>{formatCount(Math.round(mean(row, row.tokens)))}</span></td>
          <td className="data-table__num">{ms(mean(row, row.time))}</td>
          <td><button type="button" className="button button--small" data-no-explain="view" aria-label={`Show the newest run of ${row.title} with ${row.model}`}
            onClick={() => onShow(row.runs[0]!)}>Show</button></td></tr>)}</tbody>
      </table>
    </TableScroll>
  </>;
}

export function WorkflowsTab({ overview, connection, model }: { overview: Overview; connection: Connection | undefined;
  model: Connection["models"][number] | undefined }) {
  const client = useQueryClient();
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const [pattern, setPattern] = useState<WorkflowId>(WORKFLOW_ORDER.includes(params.get("workflow") as WorkflowId) ? params.get("workflow") as WorkflowId : "chain");
  const tasksFor = (w: WorkflowId) => overview.workflow_tasks.filter(t => t.workflows.includes(w));
  const [taskId, setTask] = useState(params.get("task") ?? tasksFor(pattern)[0]?.id ?? "");
  // An approval run waits for a person, so it runs once at a time (the server refuses more).
  const [settings, setSettings] = useState<RunSettings>({ repeats: pattern === "approval" || pattern === "durable" ? 1 : 3, num_ctx: 4096, budget: 6, overflow: "refuse" });
  const [votes, setVotes] = useState(overview.limits.vote_choices[0] ?? 3);
  const [rounds, setRounds] = useState(3);
  const [fault, setFault] = useState(false);
  const [interrupt, setInterrupt] = useState<InterruptPoint | "">("write");
  const runId = params.get("run") ?? undefined;
  const callN = Number(params.get("call")) || undefined;
  const run = useRun(runId);
  const start = useMutation({ mutationFn: startRuns, onSuccess: () => void client.invalidateQueries({ queryKey: overviewKey }) });
  const stop = useMutation({ mutationFn: stopRuns, onSuccess: () => void client.invalidateQueries({ queryKey: overviewKey }) });
  const active = overview.active?.kind === "workflow" ? overview.active : null;
  const running = !!overview.active && ["running", "stopping"].includes(overview.active.state);
  const task = tasksFor(pattern).find(t => t.id === taskId) ?? tasksFor(pattern)[0];
  const canBreak = !!task?.can_break.includes(pattern);
  const choosePattern = (id: WorkflowId) => {
    setPattern(id);
    if (!tasksFor(id).some(t => t.id === taskId)) setTask(tasksFor(id)[0]?.id ?? "");
    if (id === "approval" || id === "durable") setSettings(s => ({ ...s, repeats: 1 }));
  };
  const show = (id: string, call?: number) => setParams(old => {
    const next = new URLSearchParams(old); next.set("run", id);
    if (call) next.set("call", String(call)); else next.delete("call");
    return next;
  });
  // The choosers follow the run on screen, so the comparison below is always for the task of the run being shown.
  const opened = run.data?.kind === "workflow" && run.data.id === runId ? run.data : undefined;
  useEffect(() => {
    if (!opened || running) return;
    const id = opened.pattern as WorkflowId;
    if (WORKFLOW_ORDER.includes(id)) choosePattern(id);
    if (tasksFor(id).some(t => t.id === opened.task.id)) setTask(opened.task.id);
  }, [opened?.id]); // eslint-disable-line react-hooks/exhaustive-deps
  const watched = useRef(false);
  if (active && running) watched.current = true;
  const last = active && !running && watched.current ? active.run_ids.at(-1) : undefined;
  useEffect(() => { if (last) { watched.current = false; if (last !== runId) show(last); } }, [last]); // eslint-disable-line react-hooks/exhaustive-deps
  const runHeading = useRef<HTMLHeadingElement>(null);
  useEffect(() => { if (runId) runHeading.current?.focus(); }, [runId]);

  const blocked = !connection ? "Connect to the local Ollama first." : !model ? "Choose an installed model first."
    : !connection.local_only_attested ? LOCAL_ONLY_BLOCKED
      : running ? "Runs are going. Wait for them or stop them."
        : pattern === "approval" && settings.repeats !== 1 ? "An approval run waits for you, so set Repeats to 1."
          : pattern === "durable" && settings.repeats !== 1 ? "A durable run is interrupted and resumed by you, so set Repeats to 1." : null;
  const go = () => model && task && start.mutate({ kind: "workflow", task_id: task.id, pattern, model: model.name, digest: model.digest, ...settings,
    votes, rounds, fault: canBreak && fault, ...(pattern === "durable" ? { interrupt_at: interrupt || null } : {}) });
  const waiting = overview.runs.filter(r => r.kind === "workflow" && r.state === "waiting");
  const saved = overview.runs.filter(r => r.kind === "workflow");
  const text = WORKFLOW_TEXT[pattern];

  return <>
    <section className="ag-panel" aria-labelledby="ag-wf-what">
      <h2 id="ag-wf-what">2. Workflows or agents?</h2>
      <p>Anthropic’s “Building effective agents” calls both <GlossaryTerm term="Agentic system">agentic systems</GlossaryTerm> and draws one line through
        them: “Workflows are systems where LLMs and tools are orchestrated through predefined code paths”, while agents “dynamically direct their own
        processes and tool usage” (<a href={ANTHROPIC.href}>{ANTHROPIC.label}</a>, read 6 December 2026). The other two tabs are agents. This tab is
        <GlossaryTerm term="Agentic workflow"> workflows</GlossaryTerm>, on the same tasks, so you can measure when each is the better choice.</p>
      <WorkflowOrAgent />
      <p>Every workflow here is built from the <GlossaryTerm term="Augmented LLM">augmented LLM</GlossaryTerm>: one model call given what it needs. The
        source calls it “an LLM enhanced with augmentations such as retrieval, tools, and memory”. Here the code does the retrieval (it reads the notes
        and files) and the model writes. The source’s advice is to start there: “we recommend finding the simplest solution possible, and only increasing
        complexity when needed”. So the first workflow below is one call, and the table at the bottom compares everything with it.</p>
    </section>

    <section className="ag-panel" aria-labelledby="ag-wf-choose">
      <h2 id="ag-wf-choose">3. Choose a workflow</h2>
      <Explained id="agents.workflow.pattern">
        {control => <div className="ag-choices" role="group" aria-label="Workflow">
          {WORKFLOW_ORDER.filter(id => overview.workflows[id]).map(id => <button key={id} type="button" className="button" {...control} aria-pressed={pattern === id} disabled={running}
            onClick={() => choosePattern(id)}>{overview.workflows[id].title}</button>)}
        </div>}
      </Explained>
      <p className="ag-note">Orchestrator-workers, where a model decides the parts at run time, already runs on the{" "}
        <Link to="/agents/team">Planner, workers and judge</Link> tab. The difference from parallelisation, such as parallel sections, in the source’s words: {ORCHESTRATOR_QUOTE}</p>
      <div className="ag-pattern">
        <div className="ag-stack">
          <h3>{overview.workflows[pattern].title}</h3>
          <p>{overview.workflows[pattern].short}</p>
          <WorkflowDiagram pattern={pattern} votes={votes} routes={Object.entries(overview.routes).map(([k, r]) => [k, r.title])} />
        </div>
        <dl className="ag-defs">
          <div><dt>The source says</dt><dd>{text.quote} (<a href={(text.source ?? ANTHROPIC).href}>{text.source ? "Temporal" : "Anthropic"}</a>)</dd></div>
          <div><dt>What the lab’s code does</dt><dd>{text.here}</dd></div>
          <div><dt>Use it</dt><dd>{text.use}</dd></div>
          <div><dt>Avoid it</dt><dd>{text.avoid}</dd></div>
          <div><dt>How it fails</dt><dd>{text.fails}</dd></div>
          <div><dt>What it costs</dt><dd>{text.cost} Tokens and time come from your runs, in the table below.</dd></div>
          <div><dt>How to evaluate it</dt><dd>{text.evaluate}</dd></div>
        </dl>
      </div>
      {pattern === "durable" && <DurableIdea />}
      {pattern === "routing" && <details className="ag-block"><summary>The router’s instructions and the three routes</summary>
        <pre className="ag-pre" tabIndex={0} aria-label="Router instructions">{overview.router_prompt}</pre>
        <ul className="ag-list">{Object.entries(overview.routes).map(([k, r]) => <li key={k}><strong>{r.title}</strong> (<code>{k}</code>): reads{" "}
          {r.steps.map(s => Object.values(s.arguments).join("")).join(", ")}. Its instructions: “{r.system}”</li>)}</ul></details>}
    </section>

    <section className="ag-panel" aria-labelledby="ag-wf-run">
      <h2 id="ag-wf-run">4. Choose a task and run it</h2>
      {!tasksFor(pattern).length ? <Empty title="No tasks for this workflow" hint="The lab’s workflows.json lists none for it." /> : <>
        <Explained id="agents.workflow.task">
          {control => <label className="field"><span className="field__label">Task for this workflow</span>
            <select {...control} value={task?.id ?? ""} disabled={running} onChange={event => setTask(event.target.value)}>
              {tasksFor(pattern).map(t => <option key={t.id} value={t.id}>{t.title}</option>)}
            </select></label>}
        </Explained>
        {task && <dl className="ag-defs">
          <div><dt>The question</dt><dd>{task.question}</dd></div>
          <div><dt>Known answer</dt><dd>{task.expected ?? task.parts?.map(p => p.expected).join(" · ")}</dd></div>
          <div><dt>How it is checked</dt><dd>{task.rule}</dd></div>
          {task.route && pattern === "routing" && <div><dt>The route it was written for</dt><dd>{overview.routes[task.route]?.title}</dd></div>}
          <div><dt>Why it is here</dt><dd>{task.why}</dd></div>
        </dl>}
      </>}
      <SettingsFields value={settings} onChange={setSettings} overview={overview} disabled={running} workflow />
      <div className="ag-fields">
        {pattern === "votes" && <Explained id="agents.workflow.votes">
          {control => <label className="field"><span className="field__label">Votes</span>
            <select {...control} value={votes} disabled={running} onChange={event => setVotes(Number(event.target.value))}>
              {overview.limits.vote_choices.map(n => <option key={n} value={n}>{n}</option>)}</select></label>}
        </Explained>}
        {pattern === "evaluator" && <Explained id="agents.workflow.rounds">
          {control => <label className="field"><span className="field__label">Rounds at most</span>
            <input {...control} type="number" min={1} max={overview.limits.max_rounds} value={rounds} disabled={running}
              onChange={event => setRounds(Math.max(1, Math.min(overview.limits.max_rounds, Number(event.target.value) || 1)))} /></label>}
        </Explained>}
        {pattern === "durable" && <Explained id="agents.workflow.interrupt">
          {control => <label className="field"><span className="field__label">Interrupt here</span>
            <select {...control} value={interrupt} disabled={running} onChange={event => setInterrupt(event.target.value as InterruptPoint | "")}>
              <option value="">Do not interrupt</option>
              {(overview.limits.interrupt_points ?? []).map(p => <option key={p} value={p}>{INTERRUPT_WORDS[p]}</option>)}
            </select></label>}
        </Explained>}
        {canBreak && <Explained id="agents.workflow.fault">
          {control => <label className="field field--check"><input {...control} type="checkbox" checked={fault} disabled={running}
            onChange={event => setFault(event.target.checked)} /> <span>Break a step on purpose</span></label>}
        </Explained>}
      </div>
      <Explained action="agents.workflow.start">
        {control => <button {...control} type="button" className="button button--primary" disabled={!!blocked || start.isPending || !task} onClick={go}>Run this workflow</button>}
      </Explained>
      {blocked && <p className="ag-note">{blocked}</p>}
      {start.isPending && <Loading label="Checking the model with Ollama" />}
      {start.isError && <ErrorState error={start.error} />}
      {active && <LiveProgress active={active} onStop={() => stop.mutate()} stopping={stop.isPending} stopError={stop.error} />}
      {waiting.length > 0 && <div className="note" role="status"><p>{waiting.length === 1 ? "A run is" : `${waiting.length} runs are`} waiting for your approval.</p>
        <ul className="ag-list">{waiting.map(r => <li key={r.id}><button type="button" className="button button--small" data-no-explain="view"
          aria-label={`Show the waiting run ${shortId(r.id, "agentRun")}`} onClick={() => show(r.id)}>Show the waiting run <code>{shortId(r.id, "agentRun")}</code></button></li>)}</ul></div>}
    </section>

    <section className="ag-panel" aria-labelledby="ag-wf-result">
      <h2 id="ag-wf-result" ref={runHeading} tabIndex={-1}>5. The run, step by step</h2>
      {!runId ? <Empty title="No workflow run chosen" hint="Run a workflow, or choose Show beside a saved run, to see it flow through the drawing." />
        : run.isPending ? <Loading label="Opening the saved run" />
          : run.isError ? <ErrorState error={run.error} retry={() => void run.refetch()} />
            : run.data.kind !== "workflow" ? <Empty title="That run is not a workflow run" hint={`Open it on its own tab: ${run.data.kind === "team" ? "Planner, workers and judge" : "Patterns and context"}.`} />
              : <WorkflowRun record={run.data} overview={overview} onInspect={n => show(run.data.id, n)} callN={callN} />}
      <DeleteRun runId={runId} onGone={() => setParams(old => { const next = new URLSearchParams(old); next.delete("run"); next.delete("call"); return next; })} />
    </section>

    <section className="ag-panel" aria-labelledby="ag-wf-compare">
      <h2 id="ag-wf-compare">6. Compare on this task: one call, workflows and agents</h2>
      {task && <p className="ag-note">The task: <strong>{task.title}</strong>{opened && opened.task.id === task.id ? ", the task of the run shown above" : ""}.</p>}
      {task && <Compare overview={overview} taskId={task.id} onShow={r => r.kind === "workflow" ? show(r.id)
        : navigate(r.kind === "team" ? `/agents/team?run=${r.id}` : `/agents?task=${r.task_id}&run=${r.id}`)} />}
      <p className="ag-note">Agent patterns run on the <Link to={`/agents?task=${task?.id ?? ""}`}>Patterns and context</Link> tab, and the team on{" "}
        <Link to="/agents/team">Planner, workers and judge</Link>; their runs on the same task are listed here.</p>
    </section>

    <section className="ag-panel" aria-labelledby="ag-wf-saved">
      <h2 id="ag-wf-saved">Saved workflow runs</h2>
      {!saved.length ? <Empty title="No saved workflow runs" hint="Every run is saved with its exact requests and replies, and listed here." />
        : <TableScroll label="Saved workflow runs">
          <table className="data-table teaching-table ag-table"><caption>Newest first</caption>
            <thead><tr><th scope="col">When</th><th scope="col">Workflow</th><th scope="col">Task</th><th scope="col">Model</th><th scope="col">Ended</th>
              <th scope="col">Check</th><th scope="col">Calls</th><th scope="col">Open</th></tr></thead>
            <tbody>{saved.map(r => <tr key={r.id} aria-selected={r.id === runId}><td>{new Date(r.created_at).toLocaleString("en-GB")}</td>
              <th scope="row">{overview.workflows[r.pattern as WorkflowId]?.title ?? r.pattern}{r.fault ? " (broken on purpose)" : ""}</th>
              <td>{overview.workflow_tasks.find(t => t.id === r.task_id)?.title ?? r.task_id}</td><td>{r.model}</td>
              <td>{r.state === "waiting" ? "Waiting for you" : r.left_running ? "Left running when the lab stopped: Resume on its page" : r.ended ? endWord[r.ended] : r.state}</td>
              <td>{r.passed == null ? "—" : r.passed ? "Passed" : "Failed"}</td><td className="data-table__num">{r.totals?.model_calls ?? "—"}</td>
              <td><button type="button" className="button button--small" data-no-explain="view" aria-label={`Show workflow run ${shortId(r.id, "agentRun")}`}
                onClick={() => show(r.id)}>Show</button></td></tr>)}</tbody>
          </table>
        </TableScroll>}
    </section>

    <section className="ag-panel" aria-labelledby="ag-wf-code">
      <h2 id="ag-wf-code">The code that does it: {overview.workflows[pattern].title}</h2>
      {pattern === "chain" && <CodeExcerpt name="workflows_chain" />}
      {pattern === "routing" && <CodeExcerpt name="workflows_route" />}
      {(pattern === "sections" || pattern === "votes") && <CodeExcerpt name="workflows_parallel" />}
      {pattern === "evaluator" && <CodeExcerpt name="workflows_evaluator" />}
      {pattern === "approval" && <CodeExcerpt name="workflows_approval" />}
      {pattern === "durable" && <><CodeExcerpt name="durable_call" /><CodeExcerpt name="durable_effect" /><CodeExcerpt name="durable_journal" />
        <CodeExcerpt name="durable_resume" /></>}
      {pattern === "single" && <p className="ag-note">One call is the function <code>single</code> in <code>server/modellab/agents/workflows.py</code>:
        the code reads the facts, then one call answers. Choose another workflow to read its code here.</p>}
    </section>
  </>;
}
