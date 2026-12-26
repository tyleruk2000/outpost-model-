/**
 * After a crash and after carrying on: how the last wake ended, the turn it left open,
 * and for any turn, which model calls each attempt sent and which it replayed from the
 * journal, each side effect with its key and how many times its file holds it, then the
 * turn step by step with the context of each call. Every read is a GET of saved files.
 */
import { useEffect, useRef } from "react";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { formatCount, formatDuration } from "../../components/format";
import { shortId } from "../../components/recordNames";
import { type ActorView, type TurnRecordPart, useActorFile } from "./actorApi";
import { callTable } from "./actorMeasures";
import { endedWords } from "./actorWords";
import { type RunRecord, type Step, useRun } from "./api";
import { ContextInspector } from "./ContextInspector";
import { count } from "./shared";
import { Trajectory } from "./Trajectory";

type TurnRecord = RunRecord & { actor?: TurnRecordPart };
type ToolStep = Extract<Step, { kind: "tool" }> & { step?: string; key?: string | null; written?: boolean; replayed?: boolean };

/** What the last wake did to the turn it left open: its process, the signal, the point chosen, and the message still waiting. */
export function UnfinishedTurn({ view }: { view: ActorView }) {
  const open = view.open_turn;
  if (!open) return null;
  const last = view.wakes.at(-1);
  const message = view.mailbox.find(m => m.id === open.message);
  return <div className="ag-stack">
    <h3>{last?.outcome === "stopped" ? "Stopped mid-turn" : last?.outcome === "ended_with_lab" ? "Left mid-turn when the lab stopped"
      : last?.outcome === "crashed" ? "Crashed mid-turn" : "Left mid-turn"}</h3>
    {last && <p>Wake {last.n}{last.pid ? ` (process ${last.pid})` : ""}: {endedWords(last)}.</p>}
    {last?.outcome === "crashed" && last.signal === 9 && <p className="ag-note">What the lab knows: a crash point was {last.crash_at ? "chosen" : "not chosen"}, and the operating
      system ended the process with {last.signal_name ?? "a signal"}. A process ended by SIGKILL runs no clean-up code, so nothing it held in memory was saved.
      The next wake is a new process that reads only the files.</p>}
    <p>Turn {open.turn} (message <code>{open.message}</code>{message ? `: “${message.text.slice(0, 120)}${message.text.length > 120 ? "…" : ""}”` : ""}) did not
      finish: the steps attempt {open.attempt} finished are in its journal, and the message is still in the mailbox. Its journal is listed with the files above. Wake to carry on
      starts attempt {open.attempt + 1}: a new process that replays every step the journal holds and sends only what is missing.</p>
  </div>;
}

/** Every turn the files name, newest last, with a button to show one step by step. */
export function TurnList({ view, chosen, onShow }: { view: ActorView; chosen?: string; onShow: (runId: string) => void }) {
  if (!view.turns.length) return <Empty title="No turns yet" hint="A turn is one message handled: wake the agent to handle its mailbox." />;
  return <TableScroll label="The agent’s turns">
    <table className="data-table teaching-table ag-table">
      <caption>Each turn: one message handled, as <code>turns.json</code> records it ({formatCount(view.turns_total)} in all)</caption>
      <thead><tr><th scope="col">Turn</th><th scope="col">Message</th><th scope="col">Attempts</th><th scope="col">State</th><th scope="col">Step by step</th></tr></thead>
      <tbody>{view.turns.map(t => <tr key={t.run_id} aria-selected={t.run_id === chosen ? true : undefined}>
        <th scope="row">{t.turn}</th><td><code>{t.message}</code></td><td className="data-table__num">{t.attempt}</td>
        <td>{t.state === "handled" ? "Handled" : t.state === "open" ? "Unfinished" : t.state === "failed" ? `Failed: ${t.detail ?? t.ended ?? ""}` : "Discarded"}</td>
        <td><button type="button" className="button button--small" data-no-explain="view" aria-pressed={t.run_id === chosen}
          aria-label={`Show turn ${t.turn} step by step`} onClick={() => onShow(t.run_id)}>Show</button></td></tr>)}</tbody>
    </table>
  </TableScroll>;
}

function CallTable({ record }: { record: TurnRecord }) {
  const table = callTable(record);
  if (!table.rows.length) return <Empty title="No model call yet" hint="The turn has not reached its first model call." />;
  const calls = new Map(record.calls.map(c => [c.n, c]));
  return <TableScroll label="Model calls sent and replayed">
    <table className="data-table teaching-table ag-table">
      <caption>Turn {record.actor?.turn}’s model calls, attempt by attempt: {formatCount(table.sent)} sent to Ollama, {formatCount(table.replayed)} replayed from
        the journal (counted from the turn’s record)</caption>
      <thead><tr><th scope="col">Step</th>{table.attempts.map(n => <th key={n} scope="col">Attempt {n}</th>)}</tr></thead>
      <tbody>{table.rows.map(row => <tr key={row.step}><th scope="row">Model call {row.step.slice(1)}</th>
        {row.cells.map((cell, i) => {
          const call = cell?.call != null ? calls.get(cell.call) : undefined;
          return <td key={i}>{!cell ? <span className="ag-note">Not reached</span> : cell.how === "replayed"
            ? <span className="ag-tag ag-tag--replayed">Replayed from the journal: nothing sent</span>
            : <><span className="ag-tag ag-tag--ran">Sent to Ollama</span>{call ? <span className="ag-note"> as call {call.n}: read {count(call.usage?.prompt_eval_count)},
              wrote {count(call.usage?.eval_count)} tokens{call.timings_ns?.total_duration != null ? `, ${formatDuration(call.timings_ns.total_duration, "ns", { digits: 1 })} by Ollama’s clock` : ""}
              {call.timings_ns?.load_duration != null ? `, ${formatDuration(call.timings_ns.load_duration, "ns", { digits: 1 })} of it loading` : ""} (reported by Ollama)</span> : null}</>}</td>;
        })}</tr>)}</tbody>
    </table>
  </TableScroll>;
}

const keyed = (lines: string, key: string) => lines.split("\n").filter(l => l.endsWith(`[key ${key}]`)).length;

function Effects({ name, view, record }: { name: string; view: ActorView; record: TurnRecord }) {
  const steps = record.steps.filter((s): s is ToolStep => s.kind === "tool" && !!(s as ToolStep).key);
  const file = (n: string) => view.files.find(f => f.name === n);
  const board = file("board.txt"), memory = file("memory.json");
  const wantsBoard = steps.some(s => s.tool === "post_to_board"), wantsMemory = steps.some(s => s.tool === "remember");
  const boardText = useActorFile(name, "board.txt", board?.sha256 ?? "none", wantsBoard && board?.bytes != null);
  const memoryText = useActorFile(name, "memory.json", memory?.sha256 ?? "none", wantsMemory && memory?.bytes != null);
  if (!steps.length) return <p className="ag-note">This turn changed nothing outside its own record: no remember, set_timer or post_to_board ran.</p>;
  const times = (s: ToolStep): number | null | "loading" | "error" => {
    if (s.tool === "set_timer") return view.timers.filter(t => t.id === s.key).length;
    const q = s.tool === "post_to_board" ? boardText : memoryText;
    const f = s.tool === "post_to_board" ? board : memory;
    if (f?.bytes == null) return 0;
    if (q.isPending) return "loading";
    if (q.isError || q.data == null) return "error";
    if (s.tool === "post_to_board") return keyed(q.data, s.key!);
    try { return Object.values(JSON.parse(q.data) as Record<string, { set_by?: string }>).filter(e => e.set_by === s.key).length; } catch { return "error"; }
  };
  return <TableScroll label="Side effects and their keys">
    <table className="data-table teaching-table ag-table">
      <caption>Each change this turn made, with its <GlossaryTerm term="Idempotency key">idempotency key</GlossaryTerm>, and how many times its file holds
        that key now (read from the files)</caption>
      <thead><tr><th scope="col">Step</th><th scope="col">Tool</th><th scope="col">Key</th><th scope="col">What the step did</th><th scope="col">Times in the file</th></tr></thead>
      <tbody>{steps.map(s => {
        const n = times(s);
        return <tr key={s.step ?? s.key}><th scope="row">{s.step}</th><td><code>{s.tool}</code></td><td><code className="ag-wrap">{s.key}</code></td>
          <td>{s.replayed ? "Replayed from the journal: done in an earlier attempt, so nothing was run again"
            : s.verdict !== "ran" ? `Refused by the host: ${s.content}` : s.written === false ? "Ran, found the key already in the file, and wrote nothing again"
              : "Ran and wrote the change with its key"}</td>
          <td>{n === "loading" ? "Reading the file…" : n === "error" ? "Could not read the file" : n === null ? "—"
            : <span className={`ag-verdict ${n === 1 ? "ag-verdict--ok" : n === 0 ? "ag-actor-neutral" : "ag-verdict--danger"}`}>{n === 1 ? "Once" : n === 0 ? "Not there" : `${n} times`}</span>}</td></tr>;
      })}</tbody>
    </table>
  </TableScroll>;
}

/** One turn: calls sent and replayed per attempt, its side effects, then step by step with each call's context. */
export function TurnDetail({ name, view, runId, callN, onInspect }: { name: string; view: ActorView; runId: string; callN?: number; onInspect: (n: number) => void }) {
  const run = useRun(runId);
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => { heading.current?.focus(); }, [runId]);
  const turn = view.turns.find(t => t.run_id === runId);
  return <section className="ag-block ag-stack" aria-labelledby="ag-actor-turn">
    <h3 id="ag-actor-turn" ref={heading} tabIndex={-1}>Turn {turn?.turn ?? ""}, run <code>{shortId(runId, "agentRun")}</code></h3>
    {run.isPending ? <Loading label="Opening the turn’s saved run" />
      : run.isError ? <ErrorState error={run.error} retry={() => void run.refetch()} />
        : <>
          <CallTable record={run.data as TurnRecord} />
          <Effects name={name} view={view} record={run.data as TurnRecord} />
          <details className="ag-block" open={callN ? true : undefined}>
            <summary>The turn step by step, and what each call’s context held</summary>
            <Trajectory record={run.data} selectedCall={callN} onInspect={onInspect} />
            {callN && <section className="ag-block" aria-labelledby="ag-actor-context"><h4 id="ag-actor-context">What was in the context of call {callN}</h4>
              <ContextInspector record={run.data} n={callN} /></section>}
          </details>
        </>}
  </section>;
}

