/**
 * Recorded on the owner's Mac: what the real runs of 26 December 2026 did after the change to
 * one tool per reply (lab-05p), shown in its own section whether or not this lab has agents of
 * its own. Everything comes from actorEvidence.json, which was built from the lab's own replies
 * saved during those runs (its `about` says how); the words the models wrote are theirs, the
 * failures are as they happened, and the figures carry the same labels as a live agent's.
 */
import { reasonSentence } from "../../components/passRateWords";
import { TableScroll } from "../../components/TableScroll";
import { formatDuration, formatNumber } from "../../components/format";
import type { ActorCheck, ActorView, TurnRecordPart, Wake } from "./actorApi";
import evidence from "./actorEvidence.json";
import { ActorWakes } from "./ActorWakes";
import { CRASH_WORDS } from "./actorWords";
import type { RunRecord, Verdict } from "./api";
import { verdictWord } from "./shared";

type Turn = RunRecord & { actor: TurnRecordPart };
interface Recorded { model: string; state: ActorView; check?: ActorCheck; check_at_end?: ActorCheck; board_txt?: string }
interface ToolAsked { step: string; tool: string; arguments: Record<string, unknown>; verdict: Verdict }
interface ExampleRun {
  actor: string; model: string; passed: boolean; checks: ActorCheck["checks"]; deliver_status: number; late_s: number | null;
  crashed: boolean; board_txt: string;
  turns: { turn: number; kind: string; tools: ToolAsked[]; answer: string | null; attempts: { n: number; sent: number; replayed: number }[] }[];
}
type Samples = { t_s: number; runner_cputime: string | null }[];

export const RECORDED = evidence as unknown as {
  about: { date: string; machine: string; busy: string; seeds: string; message: string; ollama: { version: string }; models: { name: string; digest: string }[] };
  example_runs: Record<"qwen3:1.7b" | "qwen3:0.6b", ExampleRun[]>;
  actors: { "greenhouse-keeper": Recorded; "greenhouse-small": Recorded; "greenhouse-helper": Recorded };
  turns: Record<string, Turn>;
  kill: { stop_after_s: number; probe_before_ms: number; probe_after_ms: number; probe_before_load_duration_ns: number;
    probe_after_load_duration_ns: number; runner_samples: Samples; uninterrupted: { elapsed_ms: number; eval_count: number };
    second: { stop_after_s: number; runner_samples: Samples } };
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
      : wake.outcome === "stopped" ? `, stopped (signal ${wake.signal})` : "";
    return `attempt ${a.n}${wake ? ` in wake ${wake.n}` : ""}: ${a.sent} sent, ${a.replayed} replayed${how}`;
  }).join("; ");
}

const toolWords = (tools: ToolAsked[]) => tools.length
  ? tools.map((s, i) => <span key={i}>{`${s.tool}(${JSON.stringify(s.arguments)})`}: {verdictWord[s.verdict]}{i < tools.length - 1 ? "; " : ""}</span>) : "None";

const short = (text: string | null | undefined) => !text ? "—" : text.length > 160 ? `${text.slice(0, 160)}… (${formatNumber(text.length, { digits: 0 })} characters)` : text;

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
        const tools = (record?.steps.filter(s => s.kind === "tool") ?? []) as unknown as ToolAsked[];
        return <tr key={t.run_id}>
          <th scope="row">{t.turn}</th>
          <td className="ag-wrap">{message?.kind === "timer" ? "Timer delivered: " : ""}{message?.text ?? t.message}</td>
          <td className="ag-wrap">{toolWords(tools)}</td>
          <td className="ag-wrap">{record ? attemptWords(view, record) : "—"}</td>
          <td className="ag-wrap">{t.state === "discarded" ? "None: the unfinished turn was discarded" : short(record?.answer)}</td>
        </tr>;
      })}</tbody>
    </table>
  </TableScroll>;
}

function ExampleRuns({ model }: { model: keyof typeof RECORDED.example_runs }) {
  const runs = RECORDED.example_runs[model];
  const passed = runs.filter(r => r.passed).length;
  return <>
    <p className={`ag-verdict ${passed ? "ag-verdict--warn" : "ag-verdict--danger"}`}>{model}: the worked example’s code check passed in {passed} of {runs.length} runs</p>
    {/* Every run sent seed 1 for the message and seed 2 for the timer: the same requests again, so the shared rule gives no interval. */}
    <p className="ag-note">{reasonSentence("same-request", "run")}</p>
    <TableScroll label={`${model}: the worked example, run by run`}>
      <table className="data-table teaching-table ag-table">
        <caption>{model}: the worked example, run by run (the model’s own tool requests and the lab’s verdicts; the code check run when the example ended)</caption>
        <thead><tr><th scope="col">Agent</th><th scope="col">The message: tools asked for</th><th scope="col">The timer, delivered: tools asked for</th>
          <th scope="col">Board line</th><th scope="col">Code check</th></tr></thead>
        <tbody>{runs.map(r => {
          const [message, timer] = r.turns;
          return <tr key={r.actor}>
            <th scope="row">{r.actor}</th>
            <td className="ag-wrap">{message?.tools.length ? toolWords(message.tools) : `None. Its reply: ${short(message?.answer)}`}</td>
            <td className="ag-wrap">{r.deliver_status === 409 ? "Nothing to deliver: no timer was set" : timer ? toolWords(timer.tools) : "—"}</td>
            <td className="ag-wrap">{r.board_txt.trim() || "None"}</td>
            <td className="ag-wrap">{r.passed ? "Passed" : `Not passed: ${r.checks.filter(c => !c.passed).map(c => c.name).join(", ")}`}</td>
          </tr>;
        })}</tbody>
      </table>
    </TableScroll>
  </>;
}

function RunnerTable({ label, stop, samples }: { label: string; stop: number; samples: Samples }) {
  const rows = samples.map(s => ({ t: s.t_s, cpu: s.runner_cputime == null ? null : cpuSeconds(s.runner_cputime) }));
  return <TableScroll label={label}>
    <table className="data-table teaching-table ag-table">
      <caption>{label}: the Ollama runner’s processor time (ps, measured) from sending the long message; Stop the process now at {formatNumber(stop, { digits: 2 })} s</caption>
      <thead><tr><th scope="col">Seconds after sending</th><th scope="col">Runner’s processor time so far</th><th scope="col">Since the reading before</th></tr></thead>
      <tbody>{rows.map((s, i) => {
        const before = i ? rows[i - 1]! : null;
        return <tr key={i}>
          <th scope="row">{formatNumber(s.t, { digits: 2, minDigits: 2 })}{s.t >= stop && (!before || before.t < stop) ? " (the stop)" : ""}</th>
          <td className="data-table__num">{s.cpu == null ? "No runner process" : `${formatNumber(s.cpu, { digits: 2, minDigits: 2 })} s`}</td>
          <td className="data-table__num">{s.cpu == null || before?.cpu == null ? "—" : s.cpu < before.cpu ? "A new runner process"
            : `+${formatNumber(s.cpu - before.cpu, { digits: 2, minDigits: 2 })} s`}</td></tr>;
      })}</tbody>
    </table>
  </TableScroll>;
}

export function ActorRecorded() {
  const { about, actors, kill, restart } = RECORDED;
  const keeper = actors["greenhouse-keeper"], helper = actors["greenhouse-helper"];
  const big = RECORDED.example_runs["qwen3:1.7b"];
  const lates = big.map(r => r.late_s).filter((s): s is number => s != null);
  return <div className="ag-stack">
    <p>What happened when the worked example was run on the owner’s Mac ({about.machine}) on {about.date}, against
      the real Ollama {about.ollama.version} with {about.models.map(m => m.name).join(" and ")}, five times on each model, with one tool run per
      reply. Every figure below is copied from the lab’s own replies saved during those runs. {about.busy}</p>
    <p className="note" role="note">The agents named in this section are the recorded ones, not agents in this lab, even where a name is the same as one of
      yours. Nothing here changes when you make, wake or delete an agent.</p>

    <h3>The worked example: qwen3:1.7b passed once in five, qwen3:0.6b never</h3>
    <p>The message: “{about.message}” Each run was a new agent with this message; when its timer was due it was delivered with the crash point
      “after the line is written, before the journal records it”, and a wake that crashed there was carried on. {about.seeds}</p>
    <p>On qwen3:1.7b every run used <code>remember</code>, then asked for <code>set_timer</code> twice: once in the same reply as
      {" "}<code>remember</code>, which was not run, and again in its next reply, which ran. When the timer was delivered, every run looked up
      greenhouse A first and none looked up <code>water-per-plant</code>, although the note named it: four runs went on to the calculator with a
      number of their own for the water per plant (0.15, 1.5, 1.5 and, in the run that passed, 0.5, which is the note’s value though it was never
      read), one stopped after the look-up, and two posted a line. On qwen3:0.6b every run used no tool: it wrote what look like tool calls as
      text in its reply, so nothing ran, no timer was set, and there was nothing to deliver. The code check reads the agent’s files, not its steps,
      so it passed that one run although the look-up the note asked for was never made. The prompt was not changed to make it pass.</p>
    <ExampleRuns model="qwen3:1.7b" />
    <ExampleRuns model="qwen3:0.6b" />
    {lates.length > 0 && <p className="ag-note">The 1.7b runs’ timers were delivered {formatNumber(Math.min(...lates), { digits: 0 })} to
      {" "}{formatNumber(Math.max(...lates), { digits: 0 })} s after they were due (measured): the button was pressed only once another agent’s
      model runs on the same Ollama had finished.</p>}

    <h3>Crashes and carrying on, on qwen3:1.7b</h3>
    <p>In the first 1.7b run (turn 2 below) the agent looked up greenhouse A, asked the calculator for <code>(48 * 0.15)</code>, and posted 7.2 litres;
      its process was killed after the line was written and before the journal recorded it. The next wake replayed the three finished model calls
      and the two finished tool steps from the journal, ran the noticeboard step again, found its key already in <code>board.txt</code> and wrote
      nothing, and sent only the last call. The board holds the line once:</p>
    <pre className="ag-pre ag-pre--short" tabIndex={0} aria-label="board.txt of greenhouse-keeper">{keeper.board_txt}</pre>
    <p>The same agent was then sent messages of its own (turns 3 to 7). In turns 3, 6 and 7 it wrote a tool call as text in its reply instead of
      asking for it, so nothing ran: the crash point of turn 3 was never reached and turn 7 set no timer. Turn 6 was crashed after model call 1 and
      carried on with that call replayed. Turn 4’s stop came after its reply was saved. Turn 5 was stopped during its call, but the runner’s
      processor time was not read (the script looked for it under the wrong process name), and the turn was discarded; the stop was measured
      again on a fresh agent, below.</p>
    <Turns name="greenhouse-keeper" data={keeper} />
    {keeper.check_at_end && <p className="ag-note">The same check run again after these extra turns: {keeper.check_at_end.passed ? "passed" : "not passed"}
      {keeper.check_at_end.passed ? "." : `: ${keeper.check_at_end.checks.filter(c => !c.passed).map(c => c.detail).join(" ")}`}</p>}

    <h3>Each wake, measured</h3>
    <ActorWakes view={keeper.state} recorded />

    <h3>Does Ollama stop when the process is killed?</h3>
    <p>A fresh 1.7b agent, greenhouse-helper, was sent a long message twice and stopped about 2 s in each time. While its call ran the runner’s
      processor time rose; after the stop it rose for two more readings, by 0.19 s in all the first time and 0.09 s the second, and then not at
      all. In both runs Ollama had loaded the model again for the call
      (the runner’s process changed, shown below), so part of the time before the stop was loading. A one-token request straight to Ollama took
      {" "}{formatNumber(kill.probe_before_ms, { digits: 1, minDigits: 1 })} ms before the first stop and {formatNumber(kill.probe_after_ms, { digits: 1, minDigits: 1 })} ms
      after it (measured), of which Ollama reports {formatNumber(kill.probe_before_load_duration_ns / 1e6, { digits: 0 })} and
      {" "}{formatNumber(kill.probe_after_load_duration_ns / 1e6, { digits: 0 })} ms loading the model, so the probes say little about the slot.
      Uninterrupted, the same long request took {formatDuration(kill.uninterrupted.elapsed_ms, "ms", { digits: 0 })} for
      {" "}{kill.uninterrupted.eval_count} tokens. Two runs, on Ollama {about.ollama.version}, with the model reloading; not shown for another version,
      another moment or a SIGKILL at a chosen point.</p>
    <RunnerTable label="The first stop" stop={kill.stop_after_s} samples={kill.runner_samples} />
    <RunnerTable label="The second stop" stop={kill.second.stop_after_s} samples={kill.second.runner_samples} />
    <Turns name="greenhouse-helper" data={helper} />

    <h3>After a restart</h3>
    <p>The lab was stopped with greenhouse-helper’s 1-minute timer waiting and started again after it was due. It listed the timer as due ({restart.timer_after.map(t =>
      `${t.id}, due for ${formatNumber(t.due_for_s, { digits: 1 })} s`).join("; ")}), the wakes were still {restart.wakes_after} as before
      ({restart.wakes_before}), and the lab had no connection open to Ollama: starting it delivered nothing.</p>
  </div>;
}
