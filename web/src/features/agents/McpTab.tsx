/**
 * MCP and code mode (`/agents/mcp`, lab-lsz.7): an agent that discovers an MCP server's
 * tools and uses them in two ways, tool calls or one program (code mode), with every
 * exchange's bytes kept and the two compared over saved runs.
 *
 * The server is the lab's own MCP handler, called in the lab's process (no socket):
 * the practice records, or this lab's records while the MCP server is switched on in
 * Settings. Opening the tab sends nothing to Ollama and makes only GET requests:
 * `GET /api/agents/mcp` and `GET /api/agents/mcp/compare` (files only). Listing the
 * tools and running are POSTs the person presses.
 */
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router";
import { guideHref } from "../../content/guideSlugs";
import { CodeExcerpt } from "../../components/CodeExcerpt";
import { Explained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { LOCAL_ONLY_BLOCKED } from "../../components/OllamaLocalOnly";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { formatCount } from "../../components/format";
import { shortId } from "../../components/recordNames";
import { type Active, type Connection, type Overview, overviewKey, type StartBody, startRuns, stopRuns, useRun } from "./api";
import { listTools, mcpCompareKey, type McpListed, type McpMethod, type McpOverview, type McpRecord, type McpSource, type McpTask,
  useMcpOverview } from "./mcpApi";
import { McpCompare } from "./McpCompare";
import { McpDiagram } from "./McpDiagram";
import { ExchangeText } from "./McpExchange";
import { McpRun } from "./McpRun";
import { McpRunFlow } from "./McpRunFlow";
import { QUOTED, quotedText } from "./mcpSources";
import { DeleteRun, endWord, LEFT_RUNNING, type RunSettings, SettingsFields } from "./shared";
import { ToolTranslation } from "./ToolTranslation";
import "./mcp.css";

export const mcpGuide = guideHref("docs/concepts/agents-and-mcp.md");

type Choice = McpMethod | "both";
const CHOICES: Choice[] = ["tool_loop", "code_mode", "both"];

/** The interpreter's limits as the overview names them, in plain words with their units. */
const LIMIT_ROWS: [string, string, (n: number) => string][] = [
  ["program_chars", "Program length", n => `${formatCount(n)} characters`],
  ["program_nodes", "Parts of the program’s parse tree", n => formatCount(n)],
  ["program_nesting", "Nesting depth of the program", n => `${formatCount(n)} levels`],
  ["steps", "Steps (one per part of the tree walked)", n => formatCount(n)],
  ["tool_calls", "Tool calls", n => formatCount(n)],
  ["string_chars", "One string", n => `${formatCount(n)} characters`],
  ["list_items", "One list, tuple or dict", n => `${formatCount(n)} items`],
  ["integer_bound", "Size of one whole number", n => `less than ${n.toLocaleString("en-GB")} either side of zero`],
  ["value_nesting", "Nesting depth of a value", n => `${formatCount(n)} levels`],
  ["value_items", "A value compared, sorted or used as a key", n => `${formatCount(n)} items`],
  ["values_made", "Items and characters made in all", n => formatCount(n)],
  ["output_chars", "Printed output", n => `${formatCount(n)} characters`],
  ["wall_seconds", "Time, counting its tool calls", n => `${n.toLocaleString("en-GB")} seconds`],
  ["call_depth", "Calls of the program’s own functions, one inside another", n => `${formatCount(n)} deep`],
  ["call_nesting", "Nesting of those calls’ bodies, added together", n => `${formatCount(n)} levels`],
];

const sourceWords = (source: McpSource) => source === "lab" ? "this lab’s records" : "the practice records";

function Purpose({ o }: { o: McpOverview }) {
  return <section className="ag-panel" aria-labelledby="mcp-what">
    <h2 id="mcp-what">2. What MCP and code mode are for</h2>
    <p>Two kinds of developer meet this. One owns an application with useful records (a training lab, a shop, a notes app) and wants other programs,
      such as a desktop assistant, an editor or a hosted agent, to read them: they write a server that offers a few operations and describes each
      one so a model can choose it. The other writes an agent that uses someone else’s server: it asks what the server offers, hands that to a model,
      and carries out what the model asks for. <GlossaryTerm term="MCP (Model Context Protocol)">MCP</GlossaryTerm> (Model Context Protocol) is a
      standard way for the two to talk: the agent’s side is the MCP client, which sends <code>tools/list</code> to learn the tools and{" "}
      <code>tools/call</code> to use one.</p>
    <p>The agent can let the model use those tools in two ways. With <strong>tool calls</strong>, each reply of the model asks for one or more tools,
      the host runs them, and the results go into the next request: one model round per batch of calls. With{" "}
      <strong><GlossaryTerm term="Code mode">code mode</GlossaryTerm></strong>, the model is given the tools as function signatures and writes one short
      program that makes the calls; the host runs the program and sends back only what it printed.</p>
    <p>This tab is the agent’s side. Its server is the lab’s own MCP server code, called inside the lab’s process with no network: by default over
      the <strong>practice records</strong> (authored runs and datasets that are nobody’s), or over this lab’s own records while you have switched the
      server on. The server’s side for other programs is the card <Link to="/settings">MCP server for other programs</Link> on Settings.</p>
    <p className="ag-note">The guide <Link to={mcpGuide}>Agents and MCP</Link> follows one real run stage by stage and says what the real runs on
      this Mac did, and what they do not show.</p>
    <McpDiagram />
    <h3>What crosses each boundary, and what never does</h3>
    <TableScroll label="What crosses each boundary">
      <table className="data-table teaching-table ag-table">
        <caption>What crosses each boundary, as the lab’s code lets it</caption>
        <thead><tr><th scope="col">Boundary</th><th scope="col">What crosses</th><th scope="col">What never crosses</th></tr></thead>
        <tbody>
          <tr><th scope="row">The records to the MCP server</th>
            <td>Metadata and counts only: ids, kinds and statuses, step counts, a run’s numeric settings with its device and its tokeniser and dataset
              ids, recorded losses, character, word, line and file counts, the kinds of source a dataset came from, and the names of datasets that are
              not private. Each answer is built from a list of allowed fields.</td>
            <td>Dataset text and previews, file paths, source folders and addresses, labels and Hub ids, the tallies of which words and characters a
              dataset holds, generated samples, prompts, error messages (they can hold paths), and the name of a private dataset (sent as no name).</td></tr>
          <tr><th scope="row">The server to the client (this tab)</th>
            <td>The reply’s JSON bytes, up to {formatCount(o.limits.max_reply_bytes)} bytes read: each result as structured content and as the same JSON in a text block.
              Every request and reply is saved with the run.</td>
            <td>Nothing goes over a network: the client hands the request’s bytes to the handler in the same process.</td></tr>
          <tr><th scope="row">The host to the model, tool calls</th>
            <td>The tools field (each tool’s name, description and input schema), then each result’s text, up to {formatCount(o.limits.max_result_chars)} characters, in
              the next request.</td>
            <td>Each tool’s title, annotations and output schema.</td></tr>
          <tr><th scope="row">The host to the model, code mode</th>
            <td>The rules, the interpreter’s subset and the typed interface in the system message; then what the program printed, or how it ended, up to
              {" "}{formatCount(o.limits.max_result_chars)} characters.</td>
            <td>The tool results as the server sent them: they go to the program. The model sees a result only as far as the program prints it, or
              in the words of a tool’s failure that ended the program.</td></tr>
          <tr><th scope="row">The model to the host</th>
            <td>Text only: a tool request, or a program in a fenced block.</td>
            <td>Anything that runs by itself: the host checks the tool’s name and arguments before any <code>tools/call</code>, and the program runs
              only in the lab’s interpreter.</td></tr>
        </tbody>
      </table>
    </TableScroll>
    <dl className="ag-defs">
      <div><dt>What exists before a run</dt><dd>The server’s code and its four tool descriptions, the records it serves, and the model’s weights in Ollama.</dd></div>
      <div><dt>What a run changes</dt><dd>Each request’s context, built again in full for every model call, and the run’s saved record with every model
        call and MCP exchange in its folder.</dd></div>
      <div><dt>What never changes</dt><dd>The model’s weights, and the records served: every tool only reads.</dd></div>
    </dl>
  </section>;
}

function TaskFacts({ task, source }: { task: McpTask; source: McpSource }) {
  return <dl className="ag-defs">
    <div><dt>The question the agent is given</dt><dd>{task.question}</dd></div>
    <div><dt>What it takes</dt><dd>{task.needs}</dd></div>
    <div><dt>How it is checked</dt><dd>{task.rule}{source === "lab" ? " That is the check on the practice records; on this lab’s records the answer is worked out from your records when the run starts, and a run whose records cannot answer the task is not checked." : ""}</dd></div>
    <div><dt>Fewest model calls the task allows (worked out, not measured)</dt><dd>Tool calls {task.fewest_calls.tool_loop}, code mode {task.fewest_calls.code_mode}. {task.fewest_note}</dd></div>
    <div><dt>Why it is here</dt><dd>{task.why}</dd></div>
  </dl>;
}

/** The batch going: progress without a live region (the tab announces only its start and end). */
function McpLive({ active, onStop, stopping, stopError }: { active: Active; onStop: () => void; stopping: boolean; stopError: Error | null }) {
  const running = active.state === "running" || active.state === "stopping";
  return <div className="ag-live">
    <p><strong>{running ? (active.state === "stopping" ? "Stopping" : "Running") : active.state === "complete" ? "Finished" : active.state === "stopped" ? "Stopped" : "Failed"}</strong>
      {" "}· run {Math.min(active.done + (running ? 1 : 0), active.total)} of {active.total} · {active.model}
      {running && active.live ? ` · ${active.live.calls} model calls so far in this run` : ""}</p>
    {running && active.live && active.live.steps.length > 0 && <ol className="ag-live__steps">
      {active.live.steps.map((step, i) => <li key={i}>{step.kind === "model_call" ? `Model call ${step.call}` : step.kind === "tool" ? `${step.tool}: ${step.verdict === "ran" ? "answered" : "not answered"}`
        : (step as { kind: string }).kind === "program" ? `Program: ${(step as unknown as { state: string }).state === "running" ? "running in the lab’s interpreter" : "ended"}` : "Reply could not be read"}</li>)}</ol>}
    {active.error && <p className="note">{[active.error.message, active.error.hint].filter(Boolean).join(" ")}</p>}
    {running && <Explained action="agents.run.stop">
      {control => <button {...control} type="button" className="button" disabled={stopping || active.state === "stopping"} onClick={onStop}>Stop the runs</button>}
    </Explained>}
    {stopError && <ErrorState error={stopError} />}
  </div>;
}

/**
 * The run of a batch going now, read again while it goes (`useRun` polls while its record says
 * running and stops when it ends or this unmounts), beside the finished run of the same batch by
 * the other method once there is one. The batch's next run is a new record: its flow starts again.
 */
function LiveMcp({ id, runs, methods }: { id: string; runs: Overview["runs"]; methods: McpOverview["methods"] }) {
  const run = useRun(id);
  if (run.isPending) return <Loading label="Opening the run going now" />;
  if (run.isError) return <ErrorState error={run.error} retry={() => void run.refetch()} />;
  if (run.data.kind !== "mcp") return null;
  return <McpRunFlow record={run.data as unknown as McpRecord} runs={runs} methods={methods} sameBatch label="The run going now, step by step" />;
}

/** What another run keeping the Agents lab busy is, in words. */
export function busyWords(active: Active): string {
  const actor = (active as Active & { actor?: string }).actor;
  if ((active.kind as string) === "actor") return `The Agents lab is busy: the agent that sleeps${actor ? ` “${actor}”` : ""} is awake. One run at a time: wait for it to sleep, or stop it on its own tab.`;
  return "The Agents lab is busy with a run on another tab. One run at a time: wait for it, or stop it on its own tab.";
}

export function McpTab({ overview, connection, model }: { overview: Overview; connection: Connection | undefined; model: Connection["models"][number] | undefined }) {
  const client = useQueryClient();
  const mcp = useMcpOverview();
  const [params, setParams] = useSearchParams();
  const [source, setSource] = useState<McpSource>("practice");
  const [taskId, setTask] = useState("");
  // One method and one run to start with: the cheapest thing to press. Both methods and more repeats are one click each.
  const [choice, setChoice] = useState<Choice>("tool_loop");
  const [settings, setSettings] = useState<RunSettings>({ repeats: 1, num_ctx: 4096, budget: 6, overflow: "refuse" });
  const list = useMutation({ mutationFn: listTools });
  const runId = params.get("run") ?? undefined;
  const callN = Number(params.get("call")) || undefined;
  const run = useRun(runId);
  const startedGroup = useRef<string | null>(null);
  const start = useMutation({ mutationFn: startRuns, onSuccess: started => {
    startedGroup.current = started?.group ?? null; void client.invalidateQueries({ queryKey: overviewKey });
  } });
  const stop = useMutation({ mutationFn: stopRuns, onSuccess: () => void client.invalidateQueries({ queryKey: overviewKey }) });
  const going = !!overview.active && ["running", "stopping"].includes(overview.active.state);
  const active = overview.active?.kind === "mcp" ? overview.active : null;
  const mine = going && active != null;
  const show = (id: string, call?: number) => setParams(old => {
    const next = new URLSearchParams(old); next.set("run", id);
    if (call) next.set("call", String(call)); else next.delete("call");
    return next;
  });
  // When a batch this tab watched ends, show its last run and read the figures again.
  const watched = useRef(false);
  if (active && mine) watched.current = true;
  const last = active && !going && (watched.current || active.group === startedGroup.current) ? active.run_ids.at(-1) : undefined;
  useEffect(() => {
    if (!last) return;
    watched.current = false; startedGroup.current = null;
    void client.invalidateQueries({ queryKey: mcpCompareKey });
    if (last !== runId) show(last);
  }, [last]); // eslint-disable-line react-hooks/exhaustive-deps

  if (mcp.isPending) return <Loading label="Reading the MCP tasks" />;
  if (mcp.isError) return <ErrorState error={mcp.error} retry={() => void mcp.refetch()} />;
  const o: McpOverview = mcp.data;
  const task = o.tasks.find(t => t.id === taskId) ?? o.tasks[0];
  const labOn = o.sources.lab;
  const chosenSource: McpSource = source === "lab" && !labOn ? "practice" : source;
  const blocked = going ? (mine ? "Runs are going. Wait for them or stop them." : busyWords(overview.active!))
    : !connection ? "Connect to the local Ollama first (above)." : !model ? "Choose an installed model first (above)."
      : !connection.local_only_attested ? LOCAL_ONLY_BLOCKED : !task ? "There is no task to run." : null;
  const runs = settings.repeats * (choice === "both" ? 2 : 1);
  const go = () => task && model && start.mutate({ kind: "mcp", task_id: task.id, pattern: choice, model: model.name, digest: model.digest,
    repeats: settings.repeats, num_ctx: settings.num_ctx, budget: settings.budget, overflow: settings.overflow, source: chosenSource } satisfies StartBody);
  const saved = overview.runs.filter(r => r.kind === "mcp");
  const opened = run.data && run.data.id === runId ? run.data as unknown as McpRecord : undefined;
  const listed: McpListed | undefined = list.data;
  const codeMode = quotedText(QUOTED.codeMode);
  const announce = !active ? "" : mine ? "MCP runs started." : active.state === "complete" ? "MCP runs finished." : active.state === "stopped" ? "MCP runs stopped." : "MCP runs failed.";

  return <>
    <p className="visually-hidden" role="status" aria-live="polite">{announce}</p>
    <Purpose o={o} />

    <section className="ag-panel" aria-labelledby="mcp-server">
      <h2 id="mcp-server">3. Choose the server</h2>
      <Explained id="agents.mcp.source">
        {control => <div className="ag-choices" role="group" aria-label="MCP server to use">
          <button {...control} type="button" className="button" aria-pressed={chosenSource === "practice"} disabled={going}
            onClick={() => { setSource("practice"); list.reset(); }}>Practice records</button>
          <button {...control} type="button" className="button" aria-pressed={chosenSource === "lab"} disabled={going || !labOn}
            onClick={() => { setSource("lab"); list.reset(); }}>This lab’s records</button>
        </div>}
      </Explained>
      <p className="ag-note">Changing the choice sends nothing.</p>
      {chosenSource === "practice"
        ? <p><strong>Practice records</strong>: five authored training runs and three datasets, one of them private, written for this tab. These are
          not your runs. The server names itself <code>model-lab-practice</code>, “Model lab practice records”, so its answers cannot be taken for yours.</p>
        : <p><strong>This lab’s records</strong>: the lab’s own MCP server answers from your runs and datasets: their names (not a private dataset’s),
          settings, recorded losses and counts, never their text, file paths, source addresses or generated samples. The answers are not sent over a
          network by this tab: they go into this run’s requests to the Ollama at the lab’s loopback address, and the run saves them in its folder. The
          lab talks only to the Ollama on this computer, but it cannot see whether that Ollama passes a prompt on; that is why runs wait until you have
          said its cloud features are off. These calls are listed in the server’s call log on Settings.</p>}
      <p className={labOn ? "ag-note" : "note"}>The lab’s MCP server is switched <strong>{labOn ? "on" : "off"}</strong>.
        {labOn ? " This lab’s records can be used here." : " This lab’s records can be used only while it is on."}{" "}
        Its switch is on Settings: <Link to="/settings">MCP server for other programs</Link>.</p>
    </section>

    <section className="ag-panel" aria-labelledby="mcp-discover">
      <h2 id="mcp-discover">4. Discover the tools, and what they become</h2>
      <p>An MCP client learns a server’s tools by asking. Listing sends one <code>tools/list</code> request to {sourceWords(chosenSource)}’ server
        inside the lab, shows the exact bytes both ways, and saves nothing. No model is asked.</p>
      <Explained action="agents.mcp.list">
        {control => <button {...control} type="button" className="button" disabled={list.isPending} onClick={() => list.mutate(chosenSource)}>List the tools</button>}
      </Explained>
      {list.isPending && <Loading label="Asking the server for its tools" />}
      {list.isError && <ErrorState error={list.error} retry={() => list.mutate(chosenSource)} />}
      {!listed && !list.isPending && !list.isError && <Empty title="No tools listed yet" hint="Press List the tools to see the server's reply and what each tool becomes for each method." />}
      {listed && <>
        <h3>The exchange</h3>
        <ExchangeText request={listed.request} response={listed.response} headers={listed.headers} status={listed.status}
          requestBytes={listed.request_bytes} responseBytes={listed.response_bytes} what="tools/list" />
        {listed.error && <p className="note">The client could not read a tool list from this reply: {listed.error.message}</p>}
        {!listed.tools.length ? <Empty title="The server listed no tools" hint="A run on this server would end before any model call (The MCP server listed no tools)." />
          : <ToolTranslation listed={listed} />}
      </>}
    </section>

    <section className="ag-panel" aria-labelledby="mcp-run">
      <h2 id="mcp-run">5. Run a task</h2>
      <Explained id="agents.mcp.task">
        {control => <label className="field"><span className="field__label">MCP task</span>
          <select {...control} value={task?.id ?? ""} disabled={going} onChange={event => setTask(event.target.value)}>
            {o.tasks.map(t => <option key={t.id} value={t.id}>{t.title}</option>)}
          </select></label>}
      </Explained>
      {task && <TaskFacts task={task} source={chosenSource} />}
      <Explained id="agents.mcp.method">
        {control => <div className="ag-choices" role="group" aria-label="Method">
          {CHOICES.map(id => <button key={id} {...control} type="button" className="button" aria-pressed={choice === id} disabled={going}
            onClick={() => setChoice(id)}>{id === "both" ? "Both" : o.methods[id].title}</button>)}
        </div>}
      </Explained>
      <p>{choice === "both" ? "One batch: every repeat by tool calls, then every repeat by code mode, on the same seeds." : o.methods[choice].short}</p>
      <SettingsFields value={settings} onChange={setSettings} overview={overview} disabled={going} />
      <details className="ag-block"><summary>The instructions each method starts with</summary>
        <p className="ag-note">Tool calls, the system message:</p>
        <pre className="ag-pre ag-pre--short" tabIndex={0} aria-label="Tool calls system message">{o.system}</pre>
        <p className="ag-note">Code mode, the start of the system message (then the subset and the typed interface):</p>
        <pre className="ag-pre ag-pre--short" tabIndex={0} aria-label="Code mode rules">{o.code_mode.rules}</pre>
      </details>
      <p className="mcp-sends" id="mcp-sends">Pressing Run checks the model with the Ollama on this computer, then makes {runs} {runs === 1 ? "run" : "runs"}
        {choice === "both" ? ` (${settings.repeats} by each method)` : ""}{runs > 1 ? ", one after another" : ""}: at most {formatCount(runs * settings.budget)} model calls in all.
        Each run sends one <code>tools/list</code> to {sourceWords(chosenSource)}’ server inside the lab, up to {settings.budget} model calls
        to {model ? model.name : "the chosen model"}, and one <code>tools/call</code> for each tool request the host allows
        {choice !== "tool_loop" ? " (in code mode, each one made by the program in the lab’s interpreter)" : ""}. Each run is saved with every byte.</p>
      <Explained action="agents.mcp.start">
        {control => <button {...control} type="button" className="button button--primary" aria-describedby={`mcp-sends ${control["aria-describedby"] ?? ""}`.trim()}
          disabled={!!blocked || start.isPending} onClick={go}>Run this MCP task</button>}
      </Explained>
      {blocked && <p className={going && !mine ? "note" : "ag-note"}>{blocked}</p>}
      {start.isPending && <Loading label="Checking the model with Ollama" />}
      {start.isError && <ErrorState error={start.error} />}
      {active && <McpLive active={active} onStop={() => stop.mutate()} stopping={stop.isPending} stopError={stop.error} />}
      {active && mine && active.current && <LiveMcp key={active.current} id={active.current} runs={overview.runs} methods={o.methods} />}
    </section>

    <section className="ag-panel" aria-labelledby="mcp-result">
      <h2 id="mcp-result">6. The run, step by step</h2>
      {!runId ? <Empty title="No MCP run chosen" hint="Run a task, or choose Show beside a saved run below, to see every exchange, tool call and program." />
        : run.isPending ? <Loading label="Opening the saved run" />
          : run.isError ? <ErrorState error={run.error} retry={() => void run.refetch()} />
            : run.data.kind !== "mcp" ? <Empty title="That run is not an MCP run" hint="Open it on its own tab of the Agents lab." />
              : opened && <McpRun record={opened} overview={o} callN={callN} onInspect={n => show(opened.id, n)}
                flow={<McpRunFlow record={opened} runs={overview.runs} methods={o.methods} label="The steps of this run" inList
                  onInspect={n => show(opened.id, n)} onOpen={id => show(id)} />} />}
      <DeleteRun runId={runId} onGone={() => {
        void client.invalidateQueries({ queryKey: mcpCompareKey });
        setParams(old => { const next = new URLSearchParams(old); next.delete("run"); next.delete("call"); return next; });
      }} />
    </section>

    <section className="ag-panel" aria-labelledby="mcp-compare">
      <h2 id="mcp-compare">7. Compare the two methods</h2>
      <p>One table for each set of runs that can be compared, read from the saved runs. The fewest model calls the task allows is worked out from the
        task’s design; every other figure is counted or measured from the runs, and each column says whose count it is.</p>
      <McpCompare overview={o} onShow={id => show(id)} />
    </section>

    <section className="ag-panel" aria-labelledby="mcp-sandbox">
      <h2 id="mcp-sandbox">8. Where a program runs: the lab’s interpreter</h2>
      <p>The program runs in the lab’s own interpreter for a small part of Python, in a separate process with step, size, time and tool-call limits.
        It can use only the tools it was offered and a few built-ins; nothing at the operating-system level stops it reading files, so that rests on
        the interpreter offering no way to name one. It is not Python itself, not an isolate and not a container: it walks the program’s parse tree and
        refuses anything outside the subset, naming the line.</p>
      <ul className="ag-list">
        <li>macOS enforces no memory limit, so the lab sets one only on Linux, where the program’s process is held
          to {formatCount(o.code_mode.process.memory_bytes / 1024 / 1024)} MiB. Where the operating system allows it (macOS and Linux), it ends the process after
          about {formatCount(o.code_mode.process.cpu_seconds)} seconds of CPU time. Each program’s record says which of the two were set.</li>
        <li>A tool call still running when Stop is pressed cannot be stopped: it finishes in the background and its result is thrown away.</li>
        <li>A program whose top level holds only function definitions is not run, because nothing in it could run: the model is told that its
          functions were defined but never called, as it is told of a refusal. A program that calls one of them, or does anything else at its
          top level, runs as usual even if it prints nothing.</li>
        <li>A lone surrogate (half of a character pair) from the program becomes “?”.</li>
      </ul>
      <details className="ag-block"><summary>The subset, as the model is told it</summary>
        <pre className="ag-pre" tabIndex={0} aria-label="The interpreter's subset">{o.code_mode.subset}</pre></details>
      <details className="ag-block"><summary>Which part of a reply is the program (the extraction rule)</summary>
        <p>{o.code_mode.extraction}</p></details>
      <TableScroll label="The interpreter's limits">
        <table className="data-table teaching-table ag-table">
          <caption>The interpreter’s limits (a program that reaches one stops, and the model is told which)</caption>
          <thead><tr><th scope="col">What is limited</th><th scope="col">At most</th></tr></thead>
          <tbody>{LIMIT_ROWS.filter(([key]) => key in o.code_mode.limits).map(([key, what, words]) => <tr key={key}>
            <th scope="row">{what}</th><td className="data-table__num">{words(o.code_mode.limits[key]!)}</td></tr>)}</tbody>
        </table>
      </TableScroll>
      <p className="ag-note"><strong>What a real platform adds</strong> (from its documentation, not run here): a separate isolate per program with
        memory and CPU limits enforced by the runtime, credentials held by the host outside the sandbox, sign-in for many users and a policy for the
        network. {codeMode.text} (<a href={QUOTED.codeMode.href}>{QUOTED.codeMode.label}</a>, 26 September 2025; {codeMode.note}.) The lab
        has a parse-tree walker over a Python subset in one child process.</p>
    </section>

    <section className="ag-panel" aria-labelledby="mcp-saved">
      <h2 id="mcp-saved">Saved MCP runs</h2>
      {!saved.length ? <Empty title="No MCP runs yet" hint="Every run is saved with each model call, MCP exchange and program, and listed here. Opening one sends nothing." />
        : <TableScroll label="Saved MCP runs">
          <table className="data-table teaching-table ag-table"><caption>Newest first</caption>
            <thead><tr><th scope="col">When</th><th scope="col">Task</th><th scope="col">Method</th><th scope="col">Server</th><th scope="col">Model</th>
              <th scope="col">Ended</th><th scope="col">Check</th><th scope="col">Open</th></tr></thead>
            <tbody>{saved.map(r => {
              const s = r as typeof r & { source?: McpSource; method?: McpMethod };
              return <tr key={r.id} aria-selected={r.id === runId}><td>{new Date(r.created_at).toLocaleString("en-GB")}</td>
                <th scope="row">{o.tasks.find(t => t.id === r.task_id)?.title ?? r.task_id}</th>
                <td>{o.methods[(s.method ?? r.pattern) as McpMethod]?.title ?? r.pattern}</td>
                <td>{s.source === "lab" ? "This lab’s records" : "Practice records"}</td><td>{r.model}</td>
                <td>{r.left_running ? LEFT_RUNNING.end : r.state === "running" ? "Running" : r.state === "failed" ? "Failed" : r.ended ? endWord[r.ended] : r.state}</td>
                <td>{r.passed == null ? "Not checked" : r.passed ? "Passed" : "Failed"}</td>
                <td><button type="button" className="button button--small" data-no-explain="view" aria-label={`Show MCP run ${shortId(r.id, "agentRun")}`}
                  onClick={() => show(r.id)}>Show</button></td></tr>;
            })}</tbody>
          </table>
        </TableScroll>}
    </section>

    <section className="ag-panel" aria-labelledby="mcp-code">
      <h2 id="mcp-code">The code that does it</h2>
      <CodeExcerpt name="mcp_handle" />
      <CodeExcerpt name="mcp_records_projection" />
      <CodeExcerpt name="code_mode_loop" />
      <CodeExcerpt name="code_mode_walk" />
    </section>
  </>;
}

