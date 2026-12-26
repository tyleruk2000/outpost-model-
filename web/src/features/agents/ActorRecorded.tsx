/**
 * Recorded on the owner's Mac: what the real runs of 26 December 2026 did, shown in its own
 * section whether or not this lab has agents of its own. Everything comes from actorEvidence.json, which was built from the
 * lab's own replies saved during those runs (its `about` says how); the words the models
 * wrote are theirs, the failures are as they happened, and the figures carry the same
 * labels as a live agent's.
 */
import { TableScroll } from "../../components/TableScroll";
import { formatDuration, formatNumber } from "../../components/format";
import type { ActorCheck, ActorView, TurnRecordPart, Wake } from "./actorApi";
import evidence from "./actorEvidence.json";
import { ActorWakes } from "./ActorWakes";
import { CRASH_WORDS } from "./actorWords";
import type { RunRecord } from "./api";
import { verdictWord } from "./shared";

type Turn = RunRecord & { actor: TurnRecordPart };
interface Recorded { model: string; state: ActorView; check: ActorCheck; check_at_end?: ActorCheck; board_txt?: string }

export const RECORDED = evidence as unknown as {
  about: { date: string; machine: string; busy: string; kill_seen: string; ollama: { version: string }; models: { name: string; digest: string }[] };
  actors: { "greenhouse-keeper": Recorded; "greenhouse-small": Recorded };
  turns: Record<string, Turn>;
  kill: { stop_after_s: number; probe_before_ms: number; probe_after_ms: number; runner_samples: { t_s: number; runner_cputime: string }[];
    uninterrupted: { elapsed_ms: number; eval_count: number } };
  restart: { wakes_before: number; wakes_after: number; timer_after: { id: string; due_for_s: number }[] };
};

/** "0:25.33" (ps cputime, minutes:seconds) as seconds. */
const cpuSeconds = (text: string) => text.split(":").reduce((t, part) => t * 60 + Number(part), 0);

/** The wake an attempt of a turn ran in: the one whose start and end hold the attempt's start (a killed wake has no report to name it). */
function wakeOf(view: ActorView, record: Turn, attempt: number): Wake | undefined {
  const started = record.actor.attempts.find(a => a.n === attempt)?.started_at;
  if (!started) return undefined;
  const at = Date.parse(started);
  return view.wakes.find(w => w.ended_at && at >= Date.parse(w.started_at) && at <= Date.parse(w.ended_at));
}

function attemptWords(view: ActorView, record: Turn): string {
  return record.actor.attempts.map(a => {
    const wake = wakeOf(view, record, a.n);
    const how = !wake ? "" : wake.outcome === "crashed" ? `, ended by signal ${wake.signal}${wake.crash_at ? ` at the chosen point “${CRASH_WORDS[wake.crash_at].toLowerCase()}”` : ""}`
      : wake.outcome === "stopped" ? `, stopped (signal ${wake.signal}) during a model call` : "";
    return `attempt ${a.n}${wake ? ` in wake ${wake.n}` : ""}: ${a.sent} sent, ${a.replayed} replayed${how}`;
  }).join("; ");
}

function Turns({ name, data }: { name: string; data: Recorded }) {
  const view = data.state;
  return <TableScroll label={`${name}: every turn`}>
    <table className="data-table teaching-table ag-table">
      <caption>{name} ({data.model}): each message and what the model did with it (the model’s own words; saved turn records)</caption>
      <thead><tr><th scope="col">Turn</th><th scope="col">Message</th><th scope="col">Tools it asked for (the lab’s verdict)</th>
        <th scope="col">Model calls, attempt by attempt (counted)</th><th scope="col">Its reply</th></tr></thead>
      <tbody>{view.turns.map(t => {
        const record = RECORDED.turns[t.run_id];
        const message = view.mailbox.find(m => m.id === t.message);
        const tools = record?.steps.filter(s => s.kind === "tool") ?? [];
        return <tr key={t.run_id}>
          <th scope="row">{t.turn}</th>
          <td className="ag-wrap">{message?.kind === "timer" ? "Timer delivered: " : ""}{message?.text ?? t.message}</td>
          <td className="ag-wrap">{tools.length ? tools.map((s, i) => <span key={i}>{"tool" in s ? `${s.tool}(${JSON.stringify(s.arguments)})` : ""}: {"verdict" in s ? verdictWord[s.verdict] : ""}{i < tools.length - 1 ? "; " : ""}</span>) : "None"}</td>
          <td className="ag-wrap">{record ? attemptWords(view, record) : "—"}</td>
          <td className="ag-wrap">{t.state === "discarded" ? "None: the unfinished turn was discarded" : record?.answer ? (record.answer.length > 160 ? `${record.answer.slice(0, 160)}… (${formatNumber(record.answer.length, { digits: 0 })} characters)` : record.answer) : "—"}</td>
        </tr>;
      })}</tbody>
    </table>
  </TableScroll>;
}

function Check({ data }: { data: Recorded }) {
  return <>
    <p className={`ag-verdict ${data.check.passed ? "ag-verdict--ok" : "ag-verdict--danger"}`}>{data.model}: the worked example’s code check {data.check.passed ? "passed" : "did not pass"} (run when the example ended)</p>
    <ul className="ag-list ag-note">{data.check.checks.map(c => <li key={c.name}>{c.passed ? "Passed" : "Not passed"}: {c.detail}</li>)}</ul>
  </>;
}

export function ActorRecorded() {
  const { about, actors, kill, restart } = RECORDED;
  const big = actors["greenhouse-keeper"], small = actors["greenhouse-small"];
  const samples = kill.runner_samples.map(s => ({ t: s.t_s, cpu: cpuSeconds(s.runner_cputime) }));
  return <div className="ag-stack">
    <p>What happened when the worked example was run on the owner’s Mac ({about.machine}) on {about.date}, against
      the real Ollama {about.ollama.version} with {about.models.map(m => m.name).join(" and ")}. Every figure below is copied from the lab’s own replies saved
      during those runs. {about.busy}</p>
    <p className="note" role="note">The agents named in this section are the recorded ones, not agents in this lab, even where a name is the same as one of
      yours. Nothing here changes when you make, wake or delete an agent.</p>

    <h3>The worked example: neither model passed</h3>
    <p>The message asks only for the memory and the reminder. It does not ask for the look-up, the sum or the board line: the example expects the agent
      to decide on those when the reminder comes, from “water them” and the tools it has. Failing looks like what follows: a tool not used, a reminder
      repeated back instead of acted on, and the code check listing what is missing.</p>
    <p>On qwen3:1.7b the agent set the 2-minute timer but did not use <code>remember</code>. When the timer was delivered it repeated the note and used no
      tool, so the crash point chosen for that wake (after the line is written) was never reached and no line was posted. On qwen3:0.6b the agent used no
      tool at all and replied that none had been called, so no timer was set and there was nothing to deliver. The page shows that as it happened; the
      prompt was not changed to make it pass.</p>
    <Check data={big} />
    <Check data={small} />
    <Turns name="greenhouse-small" data={small} />

    <h3>Crashes and carrying on, on qwen3:1.7b</h3>
    <p>To see a real crash on a real model, the 1.7b agent was then sent messages of its own (turns 3 to 7 below). In turn 3 it looked up greenhouse A,
      asked the calculator for an expression it could not read, guessed 10 litres instead of 24, and posted that line; its process was killed after the line
      was written and before the journal recorded it. The next wake replayed model call 1 and the two finished tool steps from the journal, ran the
      noticeboard step again, found its key already in <code>board.txt</code> and wrote nothing, and sent only the last call. The board holds the line once:</p>
    <pre className="ag-pre ag-pre--short" tabIndex={0} aria-label="board.txt of greenhouse-keeper">{big.board_txt}</pre>
    <Turns name="greenhouse-keeper" data={big} />
    {big.check_at_end && <p className="ag-note">The same check run again after these extra turns also does not pass, as it says it will not on another
      conversation: {big.check_at_end.checks.filter(c => !c.passed).map(c => c.detail).join(" ")}</p>}

    <h3>Each wake, measured</h3>
    <ActorWakes view={big.state} recorded />

    <h3>Does Ollama stop when the process is killed?</h3>
    <p>{about.kill_seen}</p>
    <TableScroll label="Ollama's runner around Stop the process now">
      <table className="data-table teaching-table ag-table">
        <caption>The Ollama runner’s processor time (ps, measured) from sending the long message; Stop the process now at {formatNumber(kill.stop_after_s, { digits: 2 })} s</caption>
        <thead><tr><th scope="col">Seconds after sending</th><th scope="col">Runner’s processor time so far</th><th scope="col">Since the reading before</th></tr></thead>
        <tbody>{samples.map((s, i) => <tr key={i}>
          <th scope="row">{formatNumber(s.t, { digits: 2, minDigits: 2 })}{s.t >= kill.stop_after_s && (i === 0 || samples[i - 1]!.t < kill.stop_after_s) ? " (the stop)" : ""}</th>
          <td className="data-table__num">{formatNumber(s.cpu, { digits: 2, minDigits: 2 })} s</td>
          <td className="data-table__num">{i ? `+${formatNumber(s.cpu - samples[i - 1]!.cpu, { digits: 2, minDigits: 2 })} s` : "—"}</td></tr>)}</tbody>
      </table>
    </TableScroll>
    <p className="ag-note">A one-token request straight to Ollama took {formatNumber(kill.probe_before_ms, { digits: 1, minDigits: 1 })} ms before and
      {" "}{formatNumber(kill.probe_after_ms, { digits: 1, minDigits: 1 })} ms after the stop (measured). Uninterrupted, the same long request took
      {" "}{formatDuration(kill.uninterrupted.elapsed_ms, "ms", { digits: 0 })} for {kill.uninterrupted.eval_count} tokens.</p>

    <h3>After a restart</h3>
    <p>The lab was stopped with a 1-minute timer waiting and started again after it was due. It listed the timer as due ({restart.timer_after.map(t =>
      `${t.id}, due for ${formatNumber(t.due_for_s, { digits: 1 })} s`).join("; ")}), the wakes were still {restart.wakes_after} as before
      ({restart.wakes_before}), and the lab had no connection open to Ollama: starting it delivered nothing.</p>
  </div>;
}
