/**
 * A planner, workers running at the same time, a judge, and one agent alone on the same task
 * (lab-lsz.3). Shows the plan, a timeline of every call, each worker's answer against the
 * code's check, the judge's verdicts against the same check, and the single agent beside it.
 */
import { LOCAL_ONLY_BLOCKED } from "../../components/OllamaLocalOnly";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router";
import { CodeExcerpt } from "../../components/CodeExcerpt";
import { Explained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { VisualReading } from "../../components/VisualReading";
import { formatCount } from "../../components/format";
import { type Call, type Connection, type Overview, overviewKey, type RunRecord, startRuns, stopRuns, useRun } from "./api";
import { ContextInspector } from "./ContextInspector";
import { DeleteRun, endWord, LiveProgress, ms, type RunSettings, SettingsFields } from "./shared";
import { shortId } from "../../components/recordNames";

const roleOrder = (role: string) => role === "planner" ? 0 : role.startsWith("worker") ? 1 : role === "judge" ? 2 : 3;

/**
 * The workers' calls on two clocks. ``busy`` adds up each call's time on the lab's clock (sent to reply), which
 * includes any wait in Ollama's queue; ``span`` is the worker stage, from the first worker call sent to the last
 * reply. ``working`` adds up Ollama's own prompt_eval_duration and eval_duration for those calls: the time it
 * reported reading the prompt and writing the reply, without queueing or loading. Only ``working`` longer than
 * ``span`` shows Ollama computing calls at the same time: calls sent together and computed one by one still give
 * ``busy`` longer than ``span``, because each waits for the others.
 */
export function workerOverlap(calls: Call[]) {
  const workers = calls.filter(c => c.role.startsWith("worker") && c.ended_ms != null);
  if (!workers.length) return null;
  const busy = workers.reduce((sum, c) => sum + (c.ended_ms! - c.started_ms), 0);
  const span = Math.max(...workers.map(c => c.ended_ms!)) - Math.min(...workers.map(c => c.started_ms));
  const reported = workers.every(c => c.timings_ns?.prompt_eval_duration != null && c.timings_ns?.eval_duration != null);
  const working = reported
    ? workers.reduce((sum, c) => sum + (c.timings_ns!.prompt_eval_duration! + c.timings_ns!.eval_duration!) / 1e6, 0) : null;
  return { busy, span, working, calls: workers.length };
}

function Timeline({ record, onInspect }: { record: RunRecord; onInspect: (n: number) => void }) {
  const calls = record.calls.filter(c => c.ended_ms != null);
  const roles = [...new Set(calls.map(c => c.role))].sort((a, b) => roleOrder(a) - roleOrder(b) || a.localeCompare(b));
  const end = Math.max(1, ...calls.map(c => c.ended_ms!));
  const left = 110, width = 1000, row = 28;
  const x = (t: number) => left + t / end * (width - left - 10);
  const ticks = [0, 0.25, 0.5, 0.75, 1].map(f => Math.round(end * f));
  const overlap = workerOverlap(record.calls);
  return <figure className="ag-figure">
    <figcaption><strong>Timeline of every model call.</strong> One row per role; each bar is one call, from the moment the lab sent it to the moment the
      reply arrived, on the lab’s clock. Choose a bar to inspect its context.</figcaption>
    <div className="ag-timeline-scroll" role="region" aria-label="Timeline, scrolls sideways on a narrow screen">
    <svg className="ag-timeline" viewBox={`0 0 ${width} ${roles.length * row + 30}`} role="group" aria-label="Timeline of model calls">
      {ticks.map((t, i) => <g key={t}><line className="ag-timeline__grid" x1={x(t)} x2={x(t)} y1={0} y2={roles.length * row} />
        <text className="ag-timeline__tick" x={x(t)} y={roles.length * row + 18} textAnchor={i === ticks.length - 1 ? "end" : i === 0 ? "start" : "middle"}>{ms(t)}</text></g>)}
      {roles.map((role, i) => <g key={role}>
        <text className="ag-timeline__label" x={0} y={i * row + 18}>{role}</text>
        {calls.filter(c => c.role === role).map(c => <rect key={c.n} className={`ag-timeline__bar${c.error ? " ag-timeline__bar--failed" : ""}`}
          x={x(c.started_ms)} y={i * row + 5} width={Math.max(3, x(c.ended_ms!) - x(c.started_ms))} height={row - 10} tabIndex={0} role="button" data-no-explain="view"
          aria-label={`Call ${c.n}, ${role}, ${ms(c.started_ms)} to ${ms(c.ended_ms)}. Inspect its context.`}
          onClick={() => onInspect(c.n)} onKeyDown={event => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); onInspect(c.n); } }} />)}
      </g>)}
    </svg>
    </div>
    {overlap && <p className="ag-note">Measured here: the workers’ {overlap.calls} calls took {ms(overlap.busy)} added together on the lab’s clock,
      and the worker stage lasted {ms(overlap.span)} from the first worker call sent to the last reply. A call’s time on the lab’s clock includes
      any wait in Ollama’s queue, so that sum is longer than the stage whenever calls are sent together, even if Ollama works on them one by one.
      {" "}{overlap.working == null ? "Ollama did not report its working time for every worker call, so whether it worked on them at once is not known."
        : <>Ollama reported {ms(overlap.working)} of work on them added together (reading the prompt and writing the reply, its
          {" "}<code>prompt_eval_duration</code> and <code>eval_duration</code>). {overlap.working > overlap.span * 1.1
            ? "That is longer than the stage, so Ollama must have worked on some calls at the same time."
            : "That fits inside the stage, so these numbers do not show Ollama working on calls at the same time: the lab sent them together, but they may have waited for each other."}</>}
      {" "}Ollama decides how many requests one model works on at once (its <code>OLLAMA_NUM_PARALLEL</code> setting); the lab does not change it.</p>}
    <details className="ag-block"><summary>The timeline as a table</summary>
      <TableScroll label="Calls in time order">
        <table className="data-table teaching-table ag-table"><caption>Every model call, in the order sent</caption>
          <thead><tr><th scope="col">Call</th><th scope="col">Role</th><th scope="col">Model</th><th scope="col">Sent</th><th scope="col">Reply arrived</th>
            <th scope="col">Tokens read</th><th scope="col">Tokens written</th></tr></thead>
          <tbody>{calls.map(c => <tr key={c.n}><th scope="row">{c.n}</th><td>{c.role}</td><td>{c.model}</td><td className="data-table__num">{ms(c.started_ms)}</td>
            <td className="data-table__num">{ms(c.ended_ms)}</td><td className="data-table__num">{c.usage?.prompt_eval_count ?? "—"}</td>
            <td className="data-table__num">{c.usage?.eval_count ?? "—"}</td></tr>)}</tbody>
        </table>
      </TableScroll>
    </details>
  </figure>;
}

function TeamResult({ record, onInspect }: { record: RunRecord; onInspect: (n: number) => void }) {
  const team = record.team;
  if (!team) return <p>This run holds no team record.</p>;
  const sum = (roles: (r: string) => boolean, key: "prompt_eval_count" | "eval_count") =>
    record.calls.filter(c => roles(c.role)).reduce((t, c) => t + (c.usage?.[key] ?? 0), 0);
  const isTeam = (r: string) => r !== "single agent";
  const isSingle = (r: string) => r === "single agent";
  const singleCalls = record.calls.filter(c => isSingle(c.role));
  const teamCalls = record.calls.filter(c => isTeam(c.role));
  const span = (cs: Call[]) => cs.length ? Math.max(...cs.map(c => c.ended_ms ?? c.started_ms)) - Math.min(...cs.map(c => c.started_ms)) : null;
  const agreement = team.judge?.agreement ?? [];
  return <div className="ag-stack">
    <h3>Run {record.repeat} of {record.of} · workers {record.model.name} · judge {team.judge?.model ?? "not reached"} · seed {record.settings.seed}</h3>
    <section aria-labelledby="ag-plan"><h4 id="ag-plan">The plan</h4>
      {!team.plan ? <p>The planner was not reached.</p> : team.plan.valid ? <ol className="ag-list">{team.plan.questions!.map((q, i) => <li key={i}>{q}</li>)}</ol>
        : <p className="note">The planner’s reply was not a JSON list of questions, so no worker ran.</p>}
    </section>
    <Timeline record={record} onInspect={onInspect} />
    <TableScroll label="Workers">
      <table className="data-table teaching-table ag-table"><caption>Each worker: its own question, its own context, its answer, and the code’s check of it</caption>
        <thead><tr><th scope="col">Worker</th><th scope="col">Question it was given</th><th scope="col">Answer</th><th scope="col">Ended</th>
          <th scope="col">Code check</th><th scope="col">Judge said</th></tr></thead>
        <tbody>{team.workers.map(w => { const a = agreement.find(x => x.index === w.index);
          return <tr key={w.index}><th scope="row">{w.role}</th><td>{w.question}</td><td>{w.answer ?? "(no answer)"}</td><td>{endWord[w.ended]}</td>
            <td>{a ? (a.code_passed ? "Right" : "Wrong") : "—"}</td>
            <td>{a?.judge_correct == null ? "No verdict" : a.judge_correct ? "Correct" : "Incorrect"}{a?.agree === false ? " (disagrees with the code)" : ""}</td></tr>; })}</tbody>
      </table>
    </TableScroll>
    {team.gathered && <section aria-labelledby="ag-gathered"><h4 id="ag-gathered">Gathered answer (joined by code, not a model)</h4>
      <pre className="ag-pre ag-pre--short" tabIndex={0} aria-label="Gathered answer">{team.gathered.text}</pre>
      <p className={`ag-verdict ag-verdict--${record.check?.passed ? "ok" : "danger"}`}>{record.check?.passed ? "Passed the check" : "Failed the check"}</p>
      <p className="ag-note">{record.check?.rule} {team.gathered.checks.filter(c => !c.passed).flatMap(c => c.reasons ?? []).join(" ")}</p></section>}
    {team.judge && <section aria-labelledby="ag-judge"><h4 id="ag-judge">The judge, checked against the code</h4>
      <p>A <GlossaryTerm term="LLM-as-a-judge">judge</GlossaryTerm> is one more model call asked to grade the answers. Here it had no tools and no notes,
        only the questions and answers. The code knows the right answers, so the judge itself is graded: it agreed with the code on
        {" "}{agreement.filter(a => a.agree).length} of {agreement.filter(a => a.agree != null).length} answers.{team.judge.model === record.model.name
          ? " The judge is the same model as the workers, so a mistake the workers make with confidence may look right to it too." : ""}</p>
      {!team.judge.valid && <p className="note">The judge’s reply was not the JSON the rubric asked for, so it gave no usable verdicts.</p>}
      <p className="ag-note">Each worker’s answer is checked against the authored question that shares the most words with the question the planner wrote;
        the match is shown so you can judge it: {agreement.map(a => `worker ${a.index} → “${a.matched_part}”`).join("; ")}.</p>
      {agreement.some(a => a.judge_reason) && <ul className="ag-list">{agreement.filter(a => a.judge_reason).map(a =>
        <li key={a.index}>Worker {a.index}: “{a.judge_reason}”</li>)}</ul>}
    </section>}
    {team.single && <section aria-labelledby="ag-single"><h4 id="ag-single">One agent alone, same task</h4>
      <p>{team.single.answer ?? `(no answer: ${endWord[team.single.ended]})`}</p>
      <p className="ag-note">{team.single.checks.map((c, i) => `Part ${i + 1}: ${c.passed ? "right" : "wrong"}`).join(" · ")}</p>
      <TableScroll label="Team against single agent">
        <table className="data-table teaching-table ag-table"><caption>Cost of each way, from this run (Ollama’s token counts; the lab’s clock)</caption>
          <thead><tr><th scope="col">Way</th><th scope="col">Model calls</th><th scope="col">Tokens read</th><th scope="col">Tokens written</th>
            <th scope="col">First call sent to last reply</th><th scope="col">Parts right</th></tr></thead>
          <tbody>
            <tr><th scope="row">Planner, workers and judge</th><td className="data-table__num">{teamCalls.length}</td>
              <td className="data-table__num">{formatCount(sum(isTeam, "prompt_eval_count"))}</td><td className="data-table__num">{formatCount(sum(isTeam, "eval_count"))}</td>
              <td className="data-table__num">{ms(span(teamCalls))}</td><td className="data-table__num">{team.gathered ? team.gathered.checks.filter(c => c.passed).length : 0} of 3</td></tr>
            <tr><th scope="row">Single agent</th><td className="data-table__num">{singleCalls.length}</td>
              <td className="data-table__num">{formatCount(sum(isSingle, "prompt_eval_count"))}</td><td className="data-table__num">{formatCount(sum(isSingle, "eval_count"))}</td>
              <td className="data-table__num">{ms(span(singleCalls))}</td><td className="data-table__num">{team.single.checks.filter(c => c.passed).length} of 3</td></tr>
          </tbody>
        </table>
      </TableScroll>
    </section>}
  </div>;
}

export function TeamTab({ overview, connection, model }: { overview: Overview; connection: Connection | undefined;
  model: Connection["models"][number] | undefined }) {
  const client = useQueryClient();
  const [params, setParams] = useSearchParams();
  const [settings, setSettings] = useState<RunSettings>({ repeats: 1, num_ctx: 4096, budget: 6, overflow: "refuse" });
  const [judge, setJudge] = useState("");
  const runId = params.get("run") ?? undefined;
  const callN = Number(params.get("call")) || undefined;
  const run = useRun(runId);
  const start = useMutation({ mutationFn: startRuns, onSuccess: () => void client.invalidateQueries({ queryKey: overviewKey }) });
  const stop = useMutation({ mutationFn: stopRuns, onSuccess: () => void client.invalidateQueries({ queryKey: overviewKey }) });
  const active = overview.active?.kind === "team" ? overview.active : null;
  const running = !!overview.active && ["running", "stopping"].includes(overview.active.state);
  const task = overview.team_task;
  const show = (id: string, call?: number) => setParams(old => {
    const next = new URLSearchParams(old); next.set("run", id);
    if (call) next.set("call", String(call)); else next.delete("call");
    return next;
  });
  // When a batch that was running while this page was open finishes, show its last run. A batch that had
  // already finished when the page opened does not replace the run named in the address.
  const watched = useRef(false);
  if (active && running) watched.current = true;
  const last = active && !running && watched.current ? active.run_ids.at(-1) : undefined;
  useEffect(() => { if (last) { watched.current = false; if (last !== runId) show(last); } }, [last]); // eslint-disable-line react-hooks/exhaustive-deps
  const blocked = !connection ? "Connect to the local Ollama first." : !model ? "Choose an installed model first."
    : !connection.local_only_attested ? LOCAL_ONLY_BLOCKED
      : running ? "Runs are going. Wait for them or stop them." : null;
  const go = () => model && start.mutate({ kind: "team", model: model.name, digest: model.digest, judge_model: judge || null, ...settings });
  const teamRuns = overview.runs.filter(r => r.kind === "team");

  return <>
    <section className="ag-panel" aria-labelledby="ag-team-task">
      <h2 id="ag-team-task">2. The task, and how the work is split</h2>
      <p>Here “several agents” means several separate series of model calls, each with its own messages. They share no memory and run no hidden
        thoughts in parallel inside one model: each worker sees only its own question and its own tool results.</p>
      <ol className="ag-flow" aria-label="The steps of the team">
        <li>A planner call splits the task into separate questions (JSON, checked by code)</li>
        <li>Each question goes to its own worker, a tool-use loop; up to {overview.limits.max_workers} are sent at the same time</li>
        <li>The code joins the answers into one (no model)</li>
        <li>A judge call grades each answer; the code’s check then grades the judge</li>
        <li>Then one agent alone gets the whole task, for comparison</li>
      </ol>
      <dl className="ag-defs">
        <div><dt>The task sent</dt><dd>{task.question}</dd></div>
        <div><dt>Known answers</dt><dd>{task.parts.map(p => p.expected).join(" · ")}</dd></div>
        <div><dt>Why it is here</dt><dd>{task.why}</dd></div>
      </dl>
      <details className="ag-block"><summary>The judge’s rubric</summary><pre className="ag-pre" tabIndex={0} aria-label="Judge rubric">{overview.judge_rubric}</pre></details>
    </section>
    <section className="ag-panel" aria-labelledby="ag-team-run">
      <h2 id="ag-team-run">3. Run the team</h2>
      {connection && <Explained id="agents.team.judge">
        {control => <label className="field"><span className="field__label">Judge model</span>
          <select {...control} value={judge} disabled={running} onChange={event => setJudge(event.target.value)}>
            <option value="">The same model as the workers</option>
            {connection.models.map(m => <option key={m.name} value={m.name}>{m.name}</option>)}
          </select></label>}
      </Explained>}
      <SettingsFields value={settings} onChange={setSettings} overview={overview} disabled={running} />
      <Explained action="agents.team.start">
        {control => <button {...control} type="button" className="button button--primary" disabled={!!blocked || start.isPending} onClick={go}>Run the team</button>}
      </Explained>
      {blocked && <p className="ag-note">{blocked}</p>}
      {start.isPending && <Loading label="Checking the models with Ollama" />}
      {start.isError && <ErrorState error={start.error} />}
      {active && <LiveProgress active={active} onStop={() => stop.mutate()} stopping={stop.isPending} stopError={stop.error} />}
    </section>
    <section className="ag-panel" aria-labelledby="ag-team-result">
      <h2 id="ag-team-result">4. What happened</h2>
      {!runId ? <Empty title="No team run chosen" hint="Run the team, or choose Show beside a saved run below." />
        : run.isPending ? <Loading label="Opening the saved run" />
          : run.isError ? <ErrorState error={run.error} retry={() => void run.refetch()} />
            : run.data.kind !== "team" ? <Empty title="That run is not a team run" hint="Choose a run from the list below." />
              : <><VisualReading
                what={<>One saved run of the planner, workers and judge, then the single agent, on the same three questions.</>}
                how={<>Follow the plan, then the timeline left to right, then the tables: each worker’s answer, the code’s check and the judge’s verdict.</>}
                why={<>Splitting work costs extra calls (the planner, the judge) and only saves time if Ollama really works on the calls at once. Whether it
                  helps the answers is what the code’s check measures.</>}
                source={<>This run’s saved record and Ollama’s counts for each call; times are the lab’s clock from the start of the run.</>}
                limits={<>One run is one sample. The judge’s verdicts depend on the judge model; the code’s check tests the answer text only.</>} />
                <TeamResult record={run.data} onInspect={n => show(run.data.id, n)} />
                {callN && <section className="ag-block" aria-labelledby="ag-team-context"><h3 id="ag-team-context">What was in the context of call {callN}</h3>
                  <ContextInspector record={run.data} n={callN} /></section>}</>}
      <DeleteRun runId={runId} onGone={() => setParams(old => { const next = new URLSearchParams(old); next.delete("run"); next.delete("call"); return next; })} />
    </section>
    <section className="ag-panel" aria-labelledby="ag-team-saved">
      <h2 id="ag-team-saved">Saved team runs</h2>
      {!teamRuns.length ? <Empty title="No saved team runs" hint="Each team run is saved with every request and reply, and listed here." />
        : <TableScroll label="Saved team runs">
          <table className="data-table teaching-table ag-table"><caption>Newest first</caption>
            <thead><tr><th scope="col">When</th><th scope="col">Workers</th><th scope="col">Judge</th><th scope="col">Team check</th>
              <th scope="col">Judge agreed with code</th><th scope="col">Single agent</th><th scope="col">Open</th></tr></thead>
            <tbody>{teamRuns.map(r => <tr key={r.id} aria-selected={r.id === runId}><td>{new Date(r.created_at).toLocaleString("en-GB")}</td>
              <td>{r.model}</td><td>{r.judge_model ?? "—"}</td><td>{r.passed ? "Passed" : "Failed"}</td>
              <td>{r.judge_compared ? `${r.judge_agreed} of ${r.judge_compared}` : "—"}</td><td>{r.single_passed ? "Passed" : "Failed"}</td>
              <td><button type="button" className="button button--small" data-no-explain="view" aria-label={`Show team run ${shortId(r.id, "agentRun")}`}
                onClick={() => show(r.id)}>Show</button></td></tr>)}</tbody>
          </table>
        </TableScroll>}
    </section>
    <section className="ag-panel" aria-labelledby="ag-team-code"><h2 id="ag-team-code">The code that does it</h2>
      <CodeExcerpt name="agents_team" /></section>
  </>;
}
