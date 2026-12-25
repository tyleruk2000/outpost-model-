import { useEffect, useId, useRef, useState } from "react";
import example from "../../../../examples/coding-laboratory/tiny_model.py?raw";
import recorded from "../../../../examples/coding-laboratory/tiny_model.output.json";
import { BarList } from "../../components/BarList";
import { Explained } from "../../components/ControlHelp";
import { formatPercent } from "../../components/format";
import { LearningFlow } from "../../components/LearningFlow";
import { TableScroll } from "../../components/TableScroll";
import { VisualReading } from "../../components/VisualReading";
import { PythonEditor } from "./PythonEditor";
import "./coding.css";
import { pythonLineCount } from "./lines";

type Value = { text: string } | { shape: number[]; dtype: string; values: (number | boolean | string)[] };
type Paused = { kind: "paused"; line: number; function: string; locals: Record<string, Value> };
type Result = { event: Paused | { kind: "finished" | "stopped" } | { kind: "error"; text: string }; console: string };

const exerciseText = "a cat ";
const exerciseAlphabet = "act ";
const embeddingRoles = new Map([
  ["embedding", "The current weights used to look up input characters and score possible next characters."],
  ["gradient", "How the loss responds to a small increase in each matching weight before the update."],
  ["before", "A copy of the weights before the update."],
  ["after", "A copy of the weights after the update."],
  ["change", "Updated weight minus starting weight in each cell."],
]);

/** The four chances printed on the program's last line, if it has the expected shape. */
function printedChances(stdout: string): number[] | undefined {
  const list = /chances: \[([^\]]*)\]/.exec(stdout)?.[1]?.split(",").map(Number);
  return list?.length === exerciseAlphabet.length && list.every(Number.isFinite) ? list : undefined;
}

const percent = (share: number) => formatPercent(share, { significant: 3 });

/**
 * What the bundled program printed when `scripts/record_coding_example.py` last ran it on
 * the owner's machine, outside the runner. The record names its date, command and versions,
 * and a test fails if `tiny_model.py` changes without a new recording.
 */
function RecordedOutput() {
  const title = useId();
  const chances = printedChances(recorded.stdout);
  const date = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" })
    .format(new Date(recorded.recorded_on + "T00:00:00Z"));
  return <section className="coding-recorded" aria-labelledby={title}>
    <h3 id={title}>What the bundled program printed</h3>
    <p>Recorded on {date} on one computer ({recorded.platform}, CPU, Python {recorded.python}, PyTorch {recorded.torch}), outside the runner, by
      {" "}<code>{recorded.command}</code>. The program fixes its random seed and uses one thread, so a rerun with these versions on that computer printed the same numbers.</p>
    <pre className="coding-output">{recorded.stdout}</pre>
    {chances && <>
      <BarList label="Chances for the character after the final space, after the update" max={1} format={percent}
        items={chances.map((chance, id) => ({ key: id, label: exerciseAlphabet[id] === " " ? "space" : exerciseAlphabet[id], value: chance }))} />
      <p>The bars draw the last line: after one update, the four characters’ chances for the next character are all close to a quarter.
        The starting loss is close to −ln(1/4) ≈ 1.386, the loss of a guess that gives each of the four characters the same chance:
        with small random starting weights, and after one small step, the model is still close to an even guess.</p>
    </>}
  </section>;
}

function ExerciseWalkthrough({ isBundledExample }: { isBundledExample: boolean }) {
  const title = useId();
  const caption = "Training input and expected next characters";
  const rows = [["Input", exerciseText.slice(0, -1)], ["Target", exerciseText.slice(1)]] as const;
  return <section className="section" aria-labelledby={title}>
    <h2 id={title}>Follow one weight update</h2>
    <p className="section__note">{isBundledExample
      ? <>This walkthrough follows the bundled <code>tiny_model.py</code> in the editor.</>
      : <>Static walkthrough of the original bundled example. The editor now contains different Python.</>}</p>
    <p>The program reads <code>{JSON.stringify(exerciseText)}</code>. Its alphabet <code>{JSON.stringify(exerciseAlphabet)}</code> gives each character an ID in order
      from zero. The final character in both strings is a space. Shift the text by one place to get the answers directly from the text.</p>
    <TableScroll label={caption}>
      <table className="data-table teaching-table">
        <caption>{caption}</caption>
        <thead><tr><th scope="col">Row</th><th scope="col">Characters</th><th scope="col">IDs</th></tr></thead>
        <tbody>{rows.map(([label, text]) => {
          const characters = Array.from(text);
          return <tr key={label}><th scope="row">{label}</th>
            <td>{characters.map(character => character === " " ? "space" : character).join(" · ")}</td>
            <td><code>{characters.map(character => exerciseAlphabet.indexOf(character)).join(" ")}</code></td>
          </tr>;
        })}</tbody>
      </table>
    </TableScroll>
    <LearningFlow label="From the training rows to a new prediction" steps={[
      { label: "Score each candidate", visual: "scores",
        detail: "Look up each input ID’s learned row. Attention uses that character and the earlier ones to score each possible next character.",
        why: "Each guess uses only the text the model has read so far." },
      { label: "Measure the error", visual: "compare",
        detail: "Turn each position’s scores into chances and take minus the natural logarithm of the correct character’s chance. The mean over the five targets is the loss (cross-entropy): a smaller chance gives a larger penalty.",
        why: "One loss summarises how well the model scored the known answers." },
      { label: "Update and predict again", visual: "adjust",
        detail: "loss.backward() works out each weight’s gradient: how fast the loss rises as that weight rises. Subtract rate (0.2, the learning rate) times the gradient from each weight. The new weights score the character after the final space.",
        why: "Moving each weight against its gradient lowers the loss for these five targets, if the step is small enough." },
    ]} />
    <RecordedOutput />
    <details><summary>Try one weight update</summary><p>In the bundled example, set a breakpoint on <code>after = embedding.detach().clone()</code>.
      Choose Debug Python, then Continue. Inspect the gradient and step over the line to see the updated weights.
      Finish the run, change <code>rate = 0.2</code> to <code>rate = 0.0</code> and repeat. Compare the largest embedding change in the output.</p>
      <p>Step into follows your own Python functions. PyTorch computes its native tensor operations internally.
      Steps and breakpoints pause before the highlighted statement executes.</p></details>
  </section>;
}

function exampleEmbeddingRole(name: string, value: Value) {
  if ("shape" in value && value.shape.length === 2 && value.shape[0] === exerciseAlphabet.length && value.shape[1] === 4) {
    return embeddingRoles.get(name);
  }
}

function download(source: string) {
  const link = document.createElement("a");
  const url = URL.createObjectURL(new Blob([source], { type: "text/plain" }));
  link.href = url;
  link.download = "experiment.py";
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function sessionId() {
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6]! & 0x0f) | 0x40;
  bytes[8] = (bytes[8]! & 0x3f) | 0x80;
  const hex = Array.from(bytes, byte => byte.toString(16).padStart(2, "0")).join("");
  return [hex.slice(0, 8), hex.slice(8, 12), hex.slice(12, 16), hex.slice(16, 20), hex.slice(20)].join("-");
}

class RunnerError extends Error {
  constructor(message: string, readonly status: number, readonly runnerState: string | null) { super(message); }
}

async function control<T>(local: boolean, action: string, key: string, fields: object): Promise<T> {
  const header: Record<string, string> = local ? { Authorization: "Bearer " + key } : { "X-Modellab-Runner-Key": key };
  const reply = await fetch((local ? "/control/" : "/api/coding-runner/control/") + action, {
    method: "POST", headers: { ...header, "Content-Type": "application/json" },
    credentials: local ? "omit" : "same-origin", redirect: "error", cache: "no-store", body: JSON.stringify(fields),
  });
  const body = await reply.json();
  if (!reply.ok) throw new RunnerError(typeof body.detail === "string" ? body.detail : body.error?.message ?? "The runner could not complete this command.", reply.status, reply.headers.get("X-Modellab-Runner-State"));
  return body as T;
}

export function CodingLaboratory({ localRunner = false }: { localRunner?: boolean }) {
  const [source, setSource] = useState(example);
  const [key, setKey] = useState("");
  const [ready, setReady] = useState(false);
  const [busy, setBusy] = useState(false);
  const [opening, setOpening] = useState(false);
  const [session, setSession] = useState("");
  const currentSession = useRef("");
  const ordinaryRequest = useRef("");
  const stopRequest = useRef("");
  const [stopping, setStopping] = useState(false);
  function rememberSession(value: string) {
    currentSession.current = value;
    setSession(value);
  }
  const [line, setLine] = useState("1");
  const [breakpoints, setBreakpoints] = useState<number[]>([]);
  const [paused, setPaused] = useState<Paused>();
  const [consoleText, setConsoleText] = useState("");
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  // The editor's text from before the last file was opened, so opening a file never loses it.
  const [replaced, setReplaced] = useState<{ text: string; note: string }>();
  const [access, setAccess] = useState<"checking" | "disabled" | "denied" | "offline" | "pending" | "enabled">("checking");
  const [check, setCheck] = useState(0);
  useEffect(() => {
    if (localRunner) return;
    const abort = new AbortController();
    async function readStatus() {
      try {
        const reply = await fetch("/api/coding-runner/status", {
          credentials: "same-origin", redirect: "error", cache: "no-store", signal: abort.signal,
          // Only the lab's own page sends this (PAGE_HEADER in api/client.ts); the server asks for it.
          headers: { "X-Modellab-Page": "1" },
        });
        if (!reply.ok) {
          if (!abort.signal.aborted) setAccess(reply.status === 403 ? "denied" : "offline");
          return;
        }
        const value = await reply.json();
        if (!abort.signal.aborted) setAccess(!value.enabled ? "disabled" : !value.reachable ? "offline" :
          value.cleanup_pending ? "pending" : "enabled");
      } catch {
        if (!abort.signal.aborted) setAccess("offline");
      }
    }
    void readStatus();
    return () => abort.abort();
  }, [check, localRunner]);
  const generation = useRef(0);
  const sourceLocked = !!session || opening;
  const isBundledExample = source === example;
  const locals = Object.entries(paused?.locals ?? {}).map(([name, value]) => ({
    name, value, role: isBundledExample && paused?.function === "<module>" ? exampleEmbeddingRole(name, value) : undefined,
  }));

  function edit(value: string) {
    setSource(value);
    setBreakpoints([]);
    setPaused(undefined);
    setConsoleText("");
    setStatus("");
  }

  function toggle(value: number) {
    if (!Number.isInteger(value) || value < 1 || value > pythonLineCount(source)) {
      setError("Choose a line inside this file.");
      return;
    }
    if (!breakpoints.includes(value) && breakpoints.length >= 32) {
      setError("Use up to 32 breakpoints.");
      return;
    }
    setError("");
    setBreakpoints(current => current.includes(value) ? current.filter(n => n !== value) : [...current, value].sort((a, b) => a - b));
  }

  async function unlock() {
    setBusy(true);
    setError("");
    try {
      await control(localRunner, "unlock", key.trim(), {});
      setKey(key.trim());
      setReady(true);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "The local runner is unavailable.");
    } finally { setBusy(false); }
  }

  async function stop() {
    const id = currentSession.current;
    if (!id || stopRequest.current) return;
    stopRequest.current = id;
    setStopping(true);
    setError("");
    const deadline = Date.now() + 15000;
    try {
      while (currentSession.current === id) {
        try {
          await control<Result>(localRunner, "stop", key, { session: id });
          if (currentSession.current === id) {
            generation.current++;
            rememberSession("");
            setPaused(undefined);
            setError("");
            setStatus("Python stopped.");
            setBusy(false);
          }
          break;
        } catch (problem) {
          if (currentSession.current !== id) break;
          if (problem instanceof RunnerError && problem.status === 409 && problem.runnerState === "unadmitted") {
            generation.current++;
            rememberSession("");
            setBusy(false);
            setPaused(undefined);
            setStatus("The runner confirmed this session is closed. You can edit or run again.");
            break;
          }
          if (problem instanceof RunnerError && problem.status === 409 &&
              problem.message === "Start a new session for this editor." &&
              ordinaryRequest.current === id && Date.now() < deadline) {
            await new Promise(resolve => window.setTimeout(resolve, 150));
            continue;
          }
          throw problem;
        }
      }
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "Stop was not confirmed.");
      setStatus("Stop was not confirmed. You can retry Stop.");
    } finally {
      stopRequest.current = "";
      setStopping(false);
    }
  }

  async function execute(action: string, debug = false) {
    const nextGeneration = ++generation.current;
    const id = action === "run" ? sessionId() : session;
    setError("");
    setBusy(true);
    ordinaryRequest.current = id;
    setStatus("Running Python…");
    if (action === "run") {
      rememberSession(id);
      setConsoleText("");
    }
    const fields = action === "run" ? { session: id, source, breakpoints, debug } : { session: id };
    try {
      const result = await control<Result>(localRunner, action, key, fields);
      if (nextGeneration !== generation.current) return;
      setConsoleText(previous => previous + result.console);
      const event = result.event;
      setPaused(event.kind === "paused" ? event : undefined);
      if (event.kind === "paused") {
        setStatus("Paused before line " + event.line + " in " + event.function + ".");
      } else {
        rememberSession("");
        setStatus(event.kind === "finished" ? "Python finished." : "Python stopped.");
        if (event.kind === "error") setError(event.text);
      }
    } catch (problem) {
      if (nextGeneration !== generation.current) return;
      setError(problem instanceof Error ? problem.message : "The runner is unavailable.");
      if (problem instanceof RunnerError && problem.status === 403) {
        setReady(false);
        setKey("");
      }
      const uncertain = !(problem instanceof RunnerError) || problem.status >= 500 ||
        problem.message.includes("cleanup is pending");
      if (!uncertain && stopRequest.current !== id) rememberSession("");
      setPaused(undefined);
      setStatus(uncertain ? "The runner did not confirm the outcome. Choose Stop to check and close the session." : "");
    } finally {
      if (ordinaryRequest.current === id) ordinaryRequest.current = "";
      if (nextGeneration === generation.current) setBusy(false);
    }
  }

  return <section className="coding-lab">
    <header><h1>Coding laboratory</h1>
      <p>Edit a small character language model, follow its Python and inspect the numbers it actually uses.</p>
      <a href="#coding-experiment-code" className="button button--primary">Open the Python editor</a>
      <p>This opens the current source so you can read or edit it. Running and downloading are separate actions.</p>
    </header>
    <ExerciseWalkthrough isBundledExample={isBundledExample} />
    {!localRunner && access !== "enabled" && <section className="section">
      <h2>Python runner</h2>
      <p role="status">{{
        checking: "Checking the runner…",
        disabled: "Execution is disabled. You can edit and download the Python file here.",
        denied: "This device or address has editor access only.",
        offline: "The runner is unavailable. Your edits are still here.",
        pending: "The runner cannot yet confirm that its previous Python workspace and temporary files are gone. Another run must wait, but you can keep editing here. Choose Check runner to check again.",
      }[access]}</p>
      {access === "disabled" && <p>On the lab computer, prepare the CPU image once with <code>scripts/prepare-coding-lab.sh</code>.
        Start Model lab with <code>MODELLAB_CODING_RUNNER=1 scripts/start.sh</code>, then enter its printed key here.</p>}
      {access !== "checking" && <button className="button" data-no-explain="view" onClick={() => { setAccess("checking"); setCheck(value => value + 1); }}>Check runner</button>}
    </section>}
    {(localRunner || access === "enabled") && !ready && <form className="coding-controls" onSubmit={event => { event.preventDefault(); void unlock(); }}>
      <Explained id="coding-laboratory.runner.key">
        {control => <label>Local session key <input {...control} type="password" autoComplete="off" value={key} onChange={e => setKey(e.target.value)} /></label>}
      </Explained>
      <Explained action="coding-laboratory.runner.unlock">
        {control => <button {...control} className="button" disabled={!key.trim() || busy}>Unlock runner</button>}
      </Explained>
    </form>}
    <section className="section"><h2 id="coding-experiment-code" tabIndex={-1}>Experiment code</h2>
      <div className="coding-controls"><Explained action="coding-laboratory.editor.download">
        {control => <button {...control} className="button" onClick={() => download(source)}>Download Python file</button>}
      </Explained>
        <Explained id="coding-laboratory.editor.open">
        {control => <label>Open Python file <input {...control} type="file" accept=".py,text/plain" disabled={sourceLocked} onChange={async event => {
          const file = event.target.files?.[0];
          event.target.value = "";
          if (!file) return;
          if (file.size > 32768) { setError("Open a Python file of up to 32 KiB."); return; }
          setOpening(true);
          try {
            const text = await file.text();
            if (text !== source) setReplaced({ text: source, note: `Opened ${file.name}.` });
            edit(text); setError("");
          }
          catch { setError("This Python file could not be opened."); }
          finally { setOpening(false); }
        }} /></label>}
        </Explained>
      </div>
      {replaced && <div className="coding-controls"><p role="status">{replaced.note} The text it replaced is kept on this page until you leave it.</p>
        <Explained action="coding-laboratory.editor.bring_back">
          {control => <button {...control} type="button" className="button button--small" disabled={sourceLocked} onClick={() => {
            // Swap, so the text on screen is kept in its turn and neither version is lost.
            setReplaced({ text: source, note: "Brought back the previous text." });
            edit(replaced.text);
          }}>Bring back the previous text</button>}
        </Explained></div>}
      <PythonEditor explain="coding-laboratory.editor.source" source={source} locked={sourceLocked} breakpoints={breakpoints} paused={paused?.line} onChange={edit} onBreakpoint={toggle} />
      <div className="coding-controls"><Explained id="coding-laboratory.editor.breakpoint_line">
        {control => <label>Breakpoint line <input {...control} type="number" min="1" value={line} disabled={sourceLocked} onChange={e => setLine(e.target.value)} /></label>}
      </Explained>
        <Explained action="coding-laboratory.editor.toggle_breakpoint">
          {control => <button {...control} className="button" disabled={sourceLocked} onClick={() => toggle(Number(line))}>Toggle breakpoint</button>}
        </Explained></div>
      <p>Breakpoints: {breakpoints.join(", ") || "none"}. You can also select line numbers in the margin. Editing clears breakpoints.</p>
    </section>
    {ready && <section className="section"><h2>Python debugger</h2>
      <div className="coding-controls">
        <Explained action="coding-laboratory.runner.run">
          {control => <button {...control} className="button button--primary" disabled={busy || sourceLocked || !source.trim()} onClick={() => void execute("run")}>Run Python</button>}
        </Explained>
        <Explained action="coding-laboratory.runner.debug">
          {control => <button {...control} className="button" disabled={busy || sourceLocked || !source.trim()} onClick={() => void execute("run", true)}>Debug Python</button>}
        </Explained>
        <Explained action="coding-laboratory.runner.step_into">
          {control => <button {...control} className="button" disabled={busy || !paused} onClick={() => void execute("step")}>Step into</button>}
        </Explained>
        <Explained action="coding-laboratory.runner.step_over">
          {control => <button {...control} className="button" disabled={busy || !paused} onClick={() => void execute("next")}>Step over</button>}
        </Explained>
        <Explained action="coding-laboratory.runner.continue">
          {control => <button {...control} className="button" disabled={busy || !paused} onClick={() => void execute("continue")}>Continue</button>}
        </Explained>
        <Explained action="coding-laboratory.runner.stop">
          {control => <button {...control} className="button" disabled={!session || stopping} onClick={() => void stop()}>Stop</button>}
        </Explained>
      </div>
      <p>Each run starts a fresh CPU container. It has three minutes, including time paused, and loses its working files when it stops.</p>
      <p role="status">{stopping ? "Stopping Python…" : status || "Ready to run."}</p>
      <h3>Local variables</h3>
      {paused && <p>These names hold the values in the paused function before the highlighted line runs.
        For a tensor, shape gives the length of each dimension. Read the preview in row order and step over a statement to see what changed.</p>}
      {locals.some(local => local.role) && <VisualReading
        what="The labelled weight arrays below share the embedding table’s layout."
        how="Rows follow character IDs. Row 0 is a, 1 is c, 2 is t and 3 is space. The columns are the four learned numbers for each character, counted from zero."
        why="Match the same row and column across the arrays to follow one weight through the update."
        source={<>The Python debugger captured these values at the current pause in the bundled <code>tiny_model.py</code>.</>}
        limits="The debugger shows up to 16 cells per array. The labels for the weight arrays apply to this original exercise." />}
      {locals.length ? <dl className="coding-locals">
        {locals.map(({ name, value, role }) => <div key={name}><dt>{name}</dt>
          <dd>{role && <p>{role}</p>}
            {"text" in value ? value.text : <><span>{value.dtype}</span> · shape [{value.shape.join(", ")}]
            <pre>{JSON.stringify(value.values)}</pre><small>First {value.values.length} cells in row order</small></>}</dd></div>)}
      </dl> : <p>{paused ? "No displayable values in this frame yet." : "Pause Python to inspect values from the current frame."}</p>}
      <h3>Output</h3><pre className="coding-output">{consoleText || "No output yet."}</pre>
    </section>}
    {error && <pre className="coding-error" role="alert">{error}</pre>}
  </section>;
}
