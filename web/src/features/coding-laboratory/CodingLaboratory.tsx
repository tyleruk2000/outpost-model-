import { useRef, useState } from "react";
import example from "../../../../examples/coding-laboratory/tiny_model.py?raw";
import { PythonEditor } from "./PythonEditor";
import "./coding.css";

type Value = { text: string } | { shape: number[]; dtype: string; values: (number | boolean | string)[] };
type Paused = { kind: "paused"; line: number; function: string; locals: Record<string, Value> };
type Result = { event: Paused | { kind: "finished" | "stopped" } | { kind: "error"; text: string }; console: string };

function download(source: string) {
  const link = document.createElement("a");
  const url = URL.createObjectURL(new Blob([source], { type: "text/plain" }));
  link.href = url;
  link.download = "experiment.py";
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function control<T>(action: string, key: string, fields: object): Promise<T> {
  const reply = await fetch("/control/" + action, {
    method: "POST", headers: { Authorization: "Bearer " + key, "Content-Type": "application/json" },
    credentials: "omit", redirect: "error", cache: "no-store", body: JSON.stringify(fields),
  });
  const body = await reply.json();
  if (!reply.ok) throw new Error(typeof body.detail === "string" ? body.detail : "The runner could not complete this command.");
  return body as T;
}

export function CodingLaboratory({ localRunner = false }: { localRunner?: boolean }) {
  const [source, setSource] = useState(example);
  const [key, setKey] = useState("");
  const [ready, setReady] = useState(false);
  const [busy, setBusy] = useState(false);
  const [opening, setOpening] = useState(false);
  const [session, setSession] = useState("");
  const [line, setLine] = useState("1");
  const [breakpoints, setBreakpoints] = useState<number[]>([]);
  const [paused, setPaused] = useState<Paused>();
  const [consoleText, setConsoleText] = useState("");
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const generation = useRef(0);
  const sourceLocked = !!session || opening;

  function edit(value: string) {
    setSource(value);
    setBreakpoints([]);
    setPaused(undefined);
    setConsoleText("");
    setStatus("");
  }

  function toggle(value: number) {
    if (!Number.isInteger(value) || value < 1 || value > source.split("\n").length) {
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
      await control("unlock", key.trim(), {});
      setKey(key.trim());
      setReady(true);
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : "The local runner is unavailable.");
    } finally { setBusy(false); }
  }

  async function execute(action: string, debug = false) {
    const nextGeneration = ++generation.current;
    const id = action === "run" ? crypto.randomUUID() : session;
    setError("");
    setBusy(true);
    setStatus(action === "stop" ? "Stopping Python…" : "Running Python…");
    if (action === "run") {
      setSession(id);
      setConsoleText("");
    }
    const fields = action === "run" ? { session: id, source, breakpoints, debug } : { session: id };
    try {
      const result = await control<Result>(action, key, fields);
      if (nextGeneration !== generation.current) return;
      setConsoleText(previous => previous + result.console);
      const event = result.event;
      setPaused(event.kind === "paused" ? event : undefined);
      if (event.kind === "paused") {
        setStatus("Paused before line " + event.line + " in " + event.function + ".");
      } else {
        setSession("");
        setStatus(event.kind === "finished" ? "Python finished." : "Python stopped.");
        if (event.kind === "error") setError(event.text);
      }
    } catch (problem) {
      if (nextGeneration !== generation.current) return;
      setError(problem instanceof Error ? problem.message : "The runner is unavailable.");
      setSession("");
      setPaused(undefined);
      setStatus("");
    } finally {
      if (nextGeneration === generation.current) setBusy(false);
    }
  }

  return <section className="coding-lab">
    <header><h1>Coding laboratory</h1>
      <p>Edit a small character language model, follow its Python and inspect the numbers it actually uses.</p>
    </header>
    {!localRunner && <section className="section">
      <h2>Start your local runner</h2>
      <p>Open a terminal on the computer with Model lab and Docker. Prepare the CPU image once, then start the runner.</p>
      <ol><li><code>scripts/prepare-coding-lab.sh</code> downloads the Python environment.</li>
        <li><code>scripts/coding-lab.sh</code> prints a local address and a session key.</li></ol>
      <p>Open that address and enter the key there. To carry edits from this page, download the Python file and open it in the runner.</p>
    </section>}
    {localRunner && !ready && <form className="coding-controls" onSubmit={event => { event.preventDefault(); void unlock(); }}>
      <label>Local session key <input type="password" autoComplete="off" value={key} onChange={e => setKey(e.target.value)} /></label>
      <button className="button" disabled={!key.trim() || busy}>Unlock runner</button>
    </form>}
    <details><summary>Try one weight update</summary><p>Find <code>after = embedding.detach().clone()</code> and set a breakpoint on its line.
      Choose Debug Python, then Continue. Inspect the gradient. Step over the clone to see the updated weights.
      Finish the run, change <code>rate = 0.2</code> to <code>rate = 0.0</code> and repeat. Compare the largest embedding change in the output.</p>
      <p>Step into follows your own Python functions. PyTorch computes its native tensor operations internally.
      Steps and breakpoints pause before the highlighted statement executes.</p></details>
    <section className="section"><h2>Experiment code</h2>
      <div className="coding-controls"><button className="button" onClick={() => download(source)}>Download Python file</button>
        <label>Open Python file <input type="file" accept=".py,text/plain" disabled={sourceLocked} onChange={async event => {
          const file = event.target.files?.[0];
          event.target.value = "";
          if (!file) return;
          if (file.size > 32768) { setError("Open a Python file of up to 32 KiB."); return; }
          setOpening(true);
          try { edit(await file.text()); setError(""); }
          catch { setError("This Python file could not be opened."); }
          finally { setOpening(false); }
        }} /></label>
      </div>
      <PythonEditor source={source} locked={sourceLocked} breakpoints={breakpoints} paused={paused?.line} onChange={edit} onBreakpoint={toggle} />
      <div className="coding-controls"><label>Breakpoint line <input type="number" min="1" value={line} disabled={sourceLocked} onChange={e => setLine(e.target.value)} /></label>
        <button className="button" disabled={sourceLocked} onClick={() => toggle(Number(line))}>Toggle breakpoint</button></div>
      <p>Breakpoints: {breakpoints.join(", ") || "none"}. You can also select line numbers in the margin. Editing clears breakpoints.</p>
    </section>
    {ready && <section className="section"><h2>Python debugger</h2>
      <div className="coding-controls">
        <button className="button button--primary" disabled={busy || sourceLocked || !source.trim()} onClick={() => void execute("run")}>Run Python</button>
        <button className="button" disabled={busy || sourceLocked || !source.trim()} onClick={() => void execute("run", true)}>Debug Python</button>
        {(["step", "next", "continue"] as const).map((action, index) => <button key={action} className="button" disabled={busy || !paused}
          onClick={() => void execute(action)}>{["Step into", "Step over", "Continue"][index]}</button>)}
        <button className="button" disabled={!session} onClick={() => void execute("stop")}>Stop</button>
      </div>
      <p>Each run starts a fresh CPU container. It has three minutes, including time paused, and loses its working files when it stops.</p>
      <p role="status">{status || "Ready to run."}</p>
      <h3>Local variables</h3>
      {paused && Object.keys(paused.locals).length ? <dl className="coding-locals">
        {Object.entries(paused.locals).map(([name, value]) => <div key={name}><dt>{name}</dt>
          <dd>{"text" in value ? value.text : <><span>{value.dtype}</span> · shape [{value.shape.join(", ")}]
            <pre>{JSON.stringify(value.values)}</pre><small>First {value.values.length} cells in row order</small></>}</dd></div>)}
      </dl> : <p>{paused ? "No displayable values in this frame yet." : "Pause Python to inspect values from the current frame."}</p>}
      <h3>Output</h3><pre className="coding-output">{consoleText || "No output yet."}</pre>
    </section>}
    {error && <pre className="coding-error" role="alert">{error}</pre>}
  </section>;
}
