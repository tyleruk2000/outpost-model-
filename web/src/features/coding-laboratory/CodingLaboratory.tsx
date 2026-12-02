import { useEffect, useRef, useState } from "react";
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
  const [access, setAccess] = useState<"checking" | "disabled" | "denied" | "offline" | "pending" | "enabled">("checking");
  const [check, setCheck] = useState(0);
  useEffect(() => {
    if (localRunner) return;
    const abort = new AbortController();
    async function readStatus() {
      try {
        const reply = await fetch("/api/coding-runner/status", {
          credentials: "same-origin", redirect: "error", cache: "no-store", signal: abort.signal,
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
    </header>
    {!localRunner && access !== "enabled" && <section className="section">
      <h2>Python runner</h2>
      <p role="status">{{
        checking: "Checking the runner…",
        disabled: "Execution is disabled. You can edit and download the Python file here.",
        denied: "This device or address has editor access only.",
        offline: "The runner is unavailable. Your edits are still here.",
        pending: "Cleanup pending. The supervisor needs to confirm that the previous container has gone before another run.",
      }[access]}</p>
      {access === "disabled" && <p>On the lab computer, prepare the CPU image once with <code>scripts/prepare-coding-lab.sh</code>.
        Start Model lab with <code>MODELLAB_CODING_RUNNER=1 scripts/start.sh</code>, then enter its printed key here.</p>}
      {access !== "checking" && <button className="button" onClick={() => { setAccess("checking"); setCheck(value => value + 1); }}>Check runner</button>}
    </section>}
    {(localRunner || access === "enabled") && !ready && <form className="coding-controls" onSubmit={event => { event.preventDefault(); void unlock(); }}>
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
        <button className="button" disabled={!session || stopping} onClick={() => void stop()}>Stop</button>
      </div>
      <p>Each run starts a fresh CPU container. It has three minutes, including time paused, and loses its working files when it stops.</p>
      <p role="status">{stopping ? "Stopping Python…" : status || "Ready to run."}</p>
      <h3>Local variables</h3>
      {paused && <p>These names hold the values in the paused function before the highlighted line runs.
        For a tensor, shape gives the length of each dimension. Read the preview in row order and step over a statement to see what changed.</p>}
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
