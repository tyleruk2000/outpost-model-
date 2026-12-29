/**
 * Agent patterns side by side on one fixed task (lab-lsz.2), each run's trajectory, and the
 * context inspector for any call in it (lab-lsz.1).
 */
import { GlossedText } from "../../components/GlossedText";
import { LOCAL_ONLY_BLOCKED } from "../../components/OllamaLocalOnly";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router";
import { CodeExcerpt } from "../../components/CodeExcerpt";
import { Explained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { type Connection, type Overview, overviewKey, type PatternId, startRuns, stopRuns, useRun } from "./api";
import { ContextInspector } from "./ContextInspector";
import { Evaluation } from "./Evaluation";
import { PATTERN_TEXT } from "./patterns";
import { DeleteRun, endWord, LEFT_RUNNING, LiveProgress, ms, type RunSettings, SettingsFields } from "./shared";
import { PatternRunFlow } from "./PatternRunFlow";
import { Trajectory } from "./Trajectory";
import { shortId } from "../../components/recordNames";

const PATTERN_ORDER: PatternId[] = ["fixed", "tool_loop", "react", "plan_execute"];

/**
 * The run of a batch going now, read again while it goes (`useRun` polls while its record
 * says running and stops when it ends or this unmounts). The batch's next run is a new record:
 * its flow starts again.
 */
function LiveRun({ id }: { id: string }) {
  const run = useRun(id);
  if (run.isPending) return <Loading label="Opening the run going now" />;
  if (run.isError) return <ErrorState error={run.error} retry={() => void run.refetch()} />;
  return <PatternRunFlow record={run.data} label="The run going now, step by step" />;
}

function Flow({ id }: { id: PatternId }) {
  const text = PATTERN_TEXT[id];
  return <ol className="ag-flow" aria-label="The steps of this pattern">
    {text.flow.map((step, i) => <li key={i}>{step}</li>)}
    {text.loops && <li className="ag-flow__loop">Back to the model, until it answers or its call budget runs out</li>}
  </ol>;
}

export function PatternsTab({ overview, connection, model }: { overview: Overview; connection: Connection | undefined;
  model: Connection["models"][number] | undefined }) {
  const client = useQueryClient();
  const [params, setParams] = useSearchParams();
  const [taskId, setTask] = useState(params.get("task") ?? overview.tasks[0]?.id ?? "");
  const [pattern, setPattern] = useState<PatternId>((params.get("pattern") as PatternId) ?? "tool_loop");
  const [settings, setSettings] = useState<RunSettings>({ repeats: 3, num_ctx: 4096, budget: 6, overflow: "refuse" });
  const runId = params.get("run") ?? undefined;
  const callN = Number(params.get("call")) || undefined;
  const run = useRun(runId);
  const inspector = useRef<HTMLHeadingElement>(null);
  const start = useMutation({ mutationFn: startRuns, onSuccess: () => void client.invalidateQueries({ queryKey: overviewKey }) });
  const stop = useMutation({ mutationFn: stopRuns, onSuccess: () => void client.invalidateQueries({ queryKey: overviewKey }) });
  const active = overview.active?.kind === "pattern" ? overview.active : null;
  const running = !!overview.active && ["running", "stopping"].includes(overview.active.state);
  const task = overview.tasks.find(t => t.id === taskId);

  const show = (id: string, call?: number) => setParams(old => {
    const next = new URLSearchParams(old);
    next.set("run", id);
    if (call) next.set("call", String(call)); else next.delete("call");
    return next;
  });
  // When a batch that was running while this page was open finishes, show its last run. A batch that had
  // already finished when the page opened does not replace the run named in the address.
  const watched = useRef(false);
  if (active && running) watched.current = true;
  const last = active && !running && watched.current ? active.run_ids.at(-1) : undefined;
  useEffect(() => { if (last) { watched.current = false; if (last !== runId) show(last); } }, [last]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { if (callN) inspector.current?.focus(); }, [callN, runId]);

  const blocked = !connection ? "Connect to the local Ollama first." : !model ? "Choose an installed model first."
    : !connection.local_only_attested ? LOCAL_ONLY_BLOCKED
      : running ? "Runs are going. Wait for them or stop them." : null;
  const go = () => model && task && start.mutate({ kind: "pattern", task_id: task.id, pattern, model: model.name, digest: model.digest, ...settings });
  const taskRuns = overview.runs.filter(r => r.kind === "pattern" && r.task_id === taskId);

  return <>
    <section className="ag-panel" aria-labelledby="ag-task">
      <h2 id="ag-task">2. Choose a task</h2>
      <p>Each task is fixed, with a known answer and a rule, written in code, that checks the final answer. So whether a run worked is measured,
        not judged by eye. The tools read a small made-up garden’s notes and files that ship with the lab.</p>
      {!overview.tasks.length ? <Empty title="No tasks" hint="The lab’s task file is empty." /> : <>
        <Explained id="agents.run.task">
          {control => <label className="field"><span className="field__label">Task</span>
            <select {...control} value={taskId} disabled={running} onChange={event => setTask(event.target.value)}>
              {overview.tasks.map(t => <option key={t.id} value={t.id}>{t.title}</option>)}
            </select></label>}
        </Explained>
        {task && <dl className="ag-defs">
          <div><dt>The question sent</dt><dd>{task.question}</dd></div>
          <div><dt>What it needs</dt><dd>{task.needs}</dd></div>
          <div><dt>Known answer</dt><dd>{task.expected}</dd></div>
          <div><dt>How it is checked</dt><dd>{task.rule}</dd></div>
          <div><dt>Why it is here</dt><dd>{task.why}</dd></div>
        </dl>}
      </>}
      <details className="ag-block"><summary>The three tools, and the data they read</summary>
        <p>A <GlossaryTerm term="Tool definition">tool definition</GlossaryTerm> is a name, a description and the shape of its arguments, sent with every
          request. The model cannot run anything: it can only write a <GlossaryTerm term="Tool call">tool call</GlossaryTerm>. The lab’s code (the{" "}
          <GlossaryTerm term="Agent host">host</GlossaryTerm>) checks every request before running it. These tools only read data written into the lab; none can
          reach the internet, run a program or write a file.</p>
        <TableScroll label="The tools">
          <table className="data-table teaching-table ag-table"><caption>Tools offered to the model</caption>
            <thead><tr><th scope="col">Name</th><th scope="col">Description sent to the model</th><th scope="col">Allowed values</th></tr></thead>
            <tbody>{overview.tools.map(t => <tr key={t.function.name}><th scope="row"><code>{t.function.name}</code></th><td>{t.function.description}</td>
              <td>{Object.entries(t.function.parameters.properties).map(([k, v]) => <span key={k}><code>{k}</code>: {v.enum ? v.enum.join(", ") : "any arithmetic text"}</span>)}</td></tr>)}</tbody>
          </table>
        </TableScroll>
        <p className="ag-note">The notes table also holds a private entry ({overview.private_keys.join(", ")}) that the host refuses to release. Files:
          {" "}{overview.files.join(", ")}.</p>
        <CodeExcerpt name="agents_host_check" />
        <CodeExcerpt name="agents_calculator" />
      </details>
    </section>

    <section className="ag-panel" aria-labelledby="ag-pattern">
      <h2 id="ag-pattern">3. Choose a pattern and run it</h2>
      <p>A pattern is the shape of the code around the model: who decides the next step, and how results get back to the model. Run two or three
        on the same task and compare them below.</p>
      <Explained id="agents.run.pattern">
        {control => <div className="ag-choices" role="group" aria-label="Pattern">
          {PATTERN_ORDER.map(id => <button key={id} type="button" className="button" {...control} aria-pressed={pattern === id} disabled={running}
            onClick={() => setPattern(id)}>{overview.patterns[id].title}</button>)}
        </div>}
      </Explained>
      <div className="ag-pattern">
        <div>
          <h3>{overview.patterns[pattern].title}</h3>
          <p>{overview.patterns[pattern].short}</p>
          <Flow id={pattern} />
        </div>
        <dl className="ag-defs">
          <div><dt>Use it</dt><dd>{PATTERN_TEXT[pattern].use}</dd></div>
          <div><dt>Avoid it</dt><dd><GlossedText text={PATTERN_TEXT[pattern].avoid} terms={[["tokens", "Token"]]} /></dd></div>
          <div><dt>How it fails</dt><dd>{PATTERN_TEXT[pattern].fails}</dd></div>
        </dl>
      </div>
      {pattern === "react" && <details className="ag-block"><summary>The instructions ReAct sends</summary>
        <pre className="ag-pre" tabIndex={0} aria-label="ReAct instructions">{overview.react_prompt}</pre></details>}
      <SettingsFields value={settings} onChange={setSettings} overview={overview} disabled={running} />
      <p className="ag-note">Every call also sends: at most {overview.limits.num_predict} output <GlossaryTerm term="Token">tokens</GlossaryTerm>, thinking off (<code>think: false</code>) so replies stay
        short and the comparison is about tool use, and seed 1 for the first repeat, 2 for the second and so on. <GlossaryTerm term="Temperature">Temperature</GlossaryTerm> is not sent, so Ollama
        uses the model’s own setting and the words are sampled at random: that is why repeats can differ.</p>
      <Explained action="agents.run.start">
        {control => <button {...control} type="button" className="button button--primary" disabled={!!blocked || start.isPending} onClick={go}>Run this pattern</button>}
      </Explained>
      {blocked && <p className="ag-note">{blocked}</p>}
      {start.isPending && <Loading label="Checking the model with Ollama" />}
      {start.isError && <ErrorState error={start.error} />}
      {active && <LiveProgress active={active} onStop={() => stop.mutate()} stopping={stop.isPending} stopError={stop.error} />}
      {active && running && active.current && <LiveRun id={active.current} />}
    </section>

    <section className="ag-panel" aria-labelledby="ag-compare">
      <h2 id="ag-compare">4. Compare the patterns on this task</h2>
      <Evaluation overview={overview} taskId={taskId} onShow={id => show(id)} />
    </section>

    <section className="ag-panel" aria-labelledby="ag-what">
      <h2 id="ag-what">5. What happened, step by step</h2>
      <p>The <GlossaryTerm term="Trajectory">trajectory</GlossaryTerm> of one run: every model call, every tool request with the host’s verdict and what was
        sent back, then the answer and the check. It shows what went in and out; it cannot show why the model chose what it did. First as a
        flow, one box a step, then as a list with everything the record holds.</p>
      {!runId ? <Empty title="No run chosen" hint="Run a pattern, or choose Show beside a saved run, to see its steps here." />
        : run.isPending ? <Loading label="Opening the saved run" />
          : run.isError ? <ErrorState error={run.error} retry={() => void run.refetch()} />
            : <>
              <PatternRunFlow record={run.data} label="The steps of this run" inList onInspect={n => show(run.data.id, n)} />
              <Trajectory record={run.data} selectedCall={callN} onInspect={n => show(run.data.id, n)} />
            </>}
      <DeleteRun runId={runId} onGone={() => setParams(old => { const next = new URLSearchParams(old); next.delete("run"); next.delete("call"); return next; })} />
    </section>

    <section className="ag-panel" aria-labelledby="ag-context">
      <h2 id="ag-context" ref={inspector} tabIndex={-1}>6. What was in the context of a call</h2>
      {!run.data || !callN ? <Empty title="No call chosen" hint="Choose Inspect context beside a model call above to see exactly what the model was sent." />
        : <ContextInspector record={run.data} n={callN} />}
    </section>

    <section className="ag-panel" aria-labelledby="ag-saved">
      <h2 id="ag-saved">Saved runs of this task</h2>
      {!taskRuns.length ? <Empty title="No saved runs of this task" hint="Every run is saved with its exact requests and replies, and listed here." />
        : <TableScroll label="Saved runs">
          <table className="data-table teaching-table ag-table"><caption>Newest first{overview.runs_total > overview.runs.length ? ` (the newest ${overview.runs.length} of ${overview.runs_total} saved runs are read)` : ""}</caption>
            <thead><tr><th scope="col">When</th><th scope="col">Model</th><th scope="col">Pattern</th><th scope="col">Repeat</th><th scope="col">Ended</th>
              <th scope="col">Check</th><th scope="col">Calls</th><th scope="col">Time</th><th scope="col">Open</th></tr></thead>
            <tbody>{taskRuns.map(r => <tr key={r.id} aria-selected={r.id === runId}>
              <td>{new Date(r.created_at).toLocaleString("en-GB")}</td><td>{r.model}</td>
              <th scope="row">{overview.patterns[r.pattern as PatternId]?.title ?? r.pattern}</th><td>{r.repeat} of {r.of}</td>
              <td>{r.left_running ? LEFT_RUNNING.end : r.ended ? endWord[r.ended] : r.state}</td><td>{r.passed == null ? "—" : r.passed ? "Passed" : "Failed"}</td>
              <td className="data-table__num">{r.totals?.model_calls ?? "—"}</td><td className="data-table__num">{ms(r.totals?.wall_ms)}</td>
              <td><button type="button" className="button button--small" data-no-explain="view" aria-label={`Show run ${shortId(r.id, "agentRun")}`}
                onClick={() => show(r.id)}>Show</button></td></tr>)}</tbody>
          </table>
        </TableScroll>}
    </section>

    <section className="ag-panel" aria-labelledby="ag-code">
      <h2 id="ag-code">The code that does it</h2>
      <CodeExcerpt name="agents_tool_loop" />
      <CodeExcerpt name="agents_run_call" />
      <CodeExcerpt name="agents_react" />
      <CodeExcerpt name="agents_check" />
      <CodeExcerpt name="agents_chat_call" />
    </section>
  </>;
}
