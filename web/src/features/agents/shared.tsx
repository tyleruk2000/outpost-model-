/**
 * Pieces both agents lab tabs use: connecting to the local Ollama, the run settings, the
 * live progress of a batch, and plain words for verdicts, endings and parts of a context.
 */
import { useQueryClient } from "@tanstack/react-query";
import { type ReactNode, useEffect, useLayoutEffect, useRef, useState } from "react";
import { ConfirmDeletion, serverDeletion } from "../../components/ConfirmDeletion";
import { Explained } from "../../components/ControlHelp";
import { OllamaLocalOnly } from "../../components/OllamaLocalOnly";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { ApiError } from "../../api/client";
import { formatBytes, formatCount } from "../../components/format";
import type { PartKind } from "../outpostChat";
import { type Active, type Connection, type EndReason, type Overview, overviewKey, type Step, type Verdict } from "./api";

export const ms = (value: number | null | undefined) => value == null ? "—" : `${Math.round(value).toLocaleString("en-GB")} ms`;
export const count = (value: number | null | undefined) => value == null ? "Not reported" : formatCount(value);

export const verdictWord: Record<Verdict, string> = {
  ran: "Ran", unknown_tool: "Refused: no such tool", bad_arguments: "Refused: wrong arguments",
  refused: "Refused: not permitted", tool_error: "Ran, tool reported an error",
  needs_approval: "Stopped: waits for your approval",
  server_error: "Ran, the MCP server reported an error", protocol_error: "Refused by the MCP server",
  bad_reply: "The MCP server’s reply was malformed or too large",
  not_run: "Not run: only the first tool in a reply runs",
};
export const endWord: Record<EndReason, string> = {
  answer: "Gave an answer", call_budget: "Ran out of model calls", context: "Context too long",
  invalid_output: "Unreadable reply", ollama_error: "Ollama error", stopped: "Stopped",
  gate: "Stopped by a gate", no_majority: "No majority", rounds: "Rounds used up", rejected: "You rejected it",
  approved: "You approved it; the line was written", interrupted: "Interrupted: can be resumed",
  journal_changed: "Refused: a step’s inputs changed",
  script_done: "Script finished", script_failed: "Script could not go on", order_approved: "You approved the order",
  order_rejected: "You rejected the order", mcp_unavailable: "The MCP server listed no tools",
  no_program: "Answered without a program",
};

/** The words for a run a stopped lab left saved as running (`left_running`), the same on every tab. */
export const LEFT_RUNNING = {
  end: "Left running when the lab stopped",
  call: "Outcome not known: the lab stopped before its reply was saved",
  step: "Outcome not known: the lab stopped while it ran",
  page: "The lab stopped while this run was going (it was closed, or its process was killed), so the saved record still says running and nothing in the lab is running it now.",
} as const;

/** Each kind of part in an agent's request: plain name, colour token and where it came from. */
export const AGENT_KINDS: Record<PartKind | "template", { name: string; colour: string; from: string }> = {
  system: { name: "Instructions (system prompt)", colour: "var(--series-1)",
    from: "The lab's standing instructions for this role, sent first on every call." },
  tool_definition: { name: "Tool definitions", colour: "var(--series-7)",
    from: "The description of each tool the model may ask for, sent in the request's tools field on every call." },
  question: { name: "The task", colour: "var(--series-2)", from: "The task's question (or, for a plan step or a worker, the part it was given)." },
  history: { name: "Earlier messages", colour: "var(--series-4)",
    from: "Earlier messages of this conversation, sent again: in ReAct, the model's own earlier thoughts and actions and the observations." },
  tool_call: { name: "Tool requests", colour: "var(--series-6)",
    from: "An earlier reply in which the model asked for a tool, sent back so the model can see what it asked." },
  tool_result: { name: "Tool results", colour: "var(--series-8)",
    from: "What the host sent back after checking and (if allowed) running a tool: a result or a refusal." },
  passage: { name: "Passages", colour: "var(--series-3)", from: "Text pasted into a message." },
  instructions: { name: "Wording around the task", colour: "var(--series-5)", from: "Wording the lab adds around the task." },
  thinking: { name: "Earlier thinking text", colour: "var(--status-info)", from: "Thinking text from an earlier reply." },
  template: { name: "Template wrapping", colour: "var(--status-idle)",
    from: "Marker tokens the chat template adds around each message, such as <|im_start|>user. Ollama adds them; the lab never writes them." },
};

export function ConnectPanel({ connection, pending, error, onConnect, modelKey, onModel, disabled, headingId }: {
  connection: Connection | undefined; pending: boolean; error: Error | null; onConnect: () => void;
  modelKey: string; onModel: (key: string) => void; disabled: boolean; headingId: string;
}) {
  return <section className="ag-panel" aria-labelledby={headingId}>
    <h2 id={headingId}>1. Connect to the local model</h2>
    <p className="ag-note">Asks the Ollama service on this computer which models it has and whether each one lists tool calling. It sends
      no task. Opening this page contacted nothing.</p>
    <Explained action="agents.ollama.connect">
      {control => <button {...control} type="button" className="button" disabled={pending || disabled} onClick={onConnect}>Connect to local Ollama</button>}
    </Explained>
    {pending && <Loading label="Asking the local Ollama for its models" />}
    {error && <><ErrorState error={error} retry={onConnect} />
      <p className="ag-note">If Ollama is not running, start it on this computer (for example, open the Ollama app), then try again.</p></>}
    {connection && <>
      <p className="ag-note">Ollama {connection.version ?? "(version not reported)"} at <code>{connection.address}</code>.</p>
      {!connection.local_only_attested && <OllamaLocalOnly />}
      {!connection.models.length ? <Empty title="No installed local models" hint="Install a model from the Ollama terminal yourself (for example ollama pull qwen3:1.7b), then connect again. The lab does not download models." />
        : <Explained id="agents.run.model">
          {control => <label className="field">
            <span className="field__label">Model</span>
            <select {...control} value={modelKey} disabled={disabled} onChange={event => onModel(event.target.value)}>
              <option value="">Choose an installed model</option>
              {connection.models.map(m => <option key={m.name} value={`${m.name}@${m.digest}`}>
                {m.name}{m.parameter_size ? ` (${m.parameter_size} parameters)` : ""}{m.tools ? "" : " (does not list tool calling)"}</option>)}
            </select></label>}
        </Explained>}
    </>}
  </section>;
}

export interface RunSettings { repeats: number; num_ctx: number; budget: number; overflow: "refuse" | "cut" }

/** `workflow` draws the call budget's help as it applies to a workflow's named calls, not to an agent's roles. */
export function SettingsFields({ value, onChange, overview, disabled, budgetLabel = "Model calls allowed per role", workflow = false }: {
  value: RunSettings; onChange: (next: RunSettings) => void; overview: Overview; disabled: boolean; budgetLabel?: string; workflow?: boolean;
}) {
  const set = (patch: Partial<RunSettings>) => onChange({ ...value, ...patch });
  return <div className="ag-fields">
    <Explained id="agents.run.repeats">
      {control => <label className="field"><span className="field__label">Repeats</span>
        <input {...control} type="number" min={1} max={overview.limits.repeats} value={value.repeats} disabled={disabled}
          onChange={event => set({ repeats: Math.max(1, Math.min(overview.limits.repeats, Number(event.target.value) || 1)) })} /></label>}
    </Explained>
    {workflow ? <Explained id="agents.workflow.budget">
      {control => <label className="field"><span className="field__label">{budgetLabel}</span>
        <input {...control} type="number" min={1} max={overview.limits.budget} value={value.budget} disabled={disabled}
          onChange={event => set({ budget: Math.max(1, Math.min(overview.limits.budget, Number(event.target.value) || 1)) })} /></label>}
    </Explained> : <Explained id="agents.run.budget">
      {control => <label className="field"><span className="field__label">{budgetLabel}</span>
        <input {...control} type="number" min={1} max={overview.limits.budget} value={value.budget} disabled={disabled}
          onChange={event => set({ budget: Math.max(1, Math.min(overview.limits.budget, Number(event.target.value) || 1)) })} /></label>}
    </Explained>}
    <Explained id="agents.run.num_ctx">
      {control => <label className="field"><span className="field__label">Context window (tokens)</span>
        <select {...control} value={value.num_ctx} disabled={disabled} onChange={event => set({ num_ctx: Number(event.target.value) })}>
          {overview.limits.context_choices.map(n => <option key={n} value={n}>{n.toLocaleString("en-GB")}</option>)}
        </select></label>}
    </Explained>
    <Explained id="agents.run.overflow">
      {control => <label className="field"><span className="field__label">When a request is too long</span>
        <select {...control} value={value.overflow} disabled={disabled} onChange={event => set({ overflow: event.target.value as RunSettings["overflow"] })}>
          <option value="refuse">Refuse it</option>
          <option value="cut">Let Ollama cut the start</option>
        </select></label>}
    </Explained>
  </div>;
}

function stepLine(step: Step): string {
  if (step.kind === "model_call") return `Model call ${step.call} (${step.role})`;
  if (step.kind === "tool") return `${step.role}: ${step.tool} — ${verdictWord[step.verdict]}`;
  if (step.kind === "plan") return step.valid ? `Plan with ${step.items?.length} steps` : "Plan could not be read";
  return `Reply could not be read: ${step.error}`;
}

export function LiveProgress({ active, onStop, stopping, stopError }: { active: Active; onStop: () => void; stopping: boolean; stopError: Error | null }) {
  const running = active.state === "running" || active.state === "stopping";
  return <div className="ag-live" role="status" aria-live="polite">
    <p><strong>{running ? (active.state === "stopping" ? "Stopping" : "Running") : active.state === "complete" ? "Finished" : active.state === "stopped" ? "Stopped" : "Failed"}</strong>
      {" "}· run {Math.min(active.done + (running ? 1 : 0), active.total)} of {active.total} · {active.model}
      {active.live ? ` · ${active.live.calls} model calls so far in this run` : ""}</p>
    {running && active.live && active.live.steps.length > 0 && <ol className="ag-live__steps">
      {active.live.steps.map((step, i) => <li key={i}>{stepLine(step)}</li>)}</ol>}
    {active.error && <ErrorState error={new ApiError({ status: 0, code: active.error.code, message: active.error.message, hint: active.error.hint ?? undefined })} />}
    {running && <Explained action="agents.run.stop">
      {control => <button {...control} type="button" className="button" disabled={stopping || active.state === "stopping"} onClick={onStop}>Stop the runs</button>}
    </Explained>}
    {stopError && <ErrorState error={stopError} />}
  </div>;
}

export function Figure({ title, children, caption }: { title: string; children: ReactNode; caption: ReactNode }) {
  return <figure className="ag-figure"><figcaption><strong>{title}</strong> {caption}</figcaption>{children}</figure>;
}

/**
 * Delete the saved run that is shown, through the shared preview and confirmation
 * (server: the `agent-run` kind in `deletion_kinds.py`). It stays drawn when no run is
 * shown, so the line saying what was deleted outlives the run it names.
 */
export function DeleteRun({ runId, onGone }: { runId: string | undefined; onGone: () => void }) {
  const client = useQueryClient();
  const [done, setDone] = useState<string | null>(null);
  const line = useRef<HTMLParagraphElement>(null);
  useEffect(() => { if (runId) setDone(null); }, [runId]);
  useLayoutEffect(() => { if (done && !runId) line.current?.focus(); }, [done, runId]);
  if (!runId) return done ? <p className="ag-note" role="status" tabIndex={-1} ref={line}>{done}</p> : null;
  const routes = serverDeletion("agent-run", runId);
  return <ConfirmDeletion key={runId} label="Delete this run" title="Delete this saved run?" level={3}
    load={routes.load} confirm={routes.confirm}
    describe={() => <p>The run’s folder goes: its record, the exact request and reply of every model call, for a durable run its journal and notes, and for a browser run the shop’s saved state.</p>}
    keeps={<p>Other saved runs, the tasks and the models in Ollama are kept.</p>}
    onDeleted={(preview, result) => {
      const reported = (result ?? {}) as { bytes?: number; files?: number };
      const bytes = reported.bytes ?? preview.bytes;
      const files = reported.files ?? preview.files;
      setDone(`Deleted ${preview.items.map(item => item.name).join(", ")}${bytes == null ? "" : ` (${files == null ? "" : `${formatCount(files)} ${files === 1 ? "file" : "files"}, `}${formatBytes(bytes)})`}.`);
      client.removeQueries({ queryKey: ["agents", "run", runId] });
      void client.invalidateQueries({ queryKey: overviewKey });
      void client.invalidateQueries({ queryKey: ["storage"] });
      onGone();
    }} />;
}
