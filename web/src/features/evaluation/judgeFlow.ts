/**
 * A judge run's path as a process flow (lab-e5i's shared component): the replies chosen from
 * a scoring run and the calls planned, the reply store looked up, the calls sent to the judge
 * model, the verdict read from each reply, and the verdicts set against the code scorer. The
 * five boxes are the five operations of `server/modellab/evaluation/` a judge run goes
 * through (`judge.make`, `ReplyStore.get`, the Gateway's `upstream.send` in `runner.py`,
 * `judge.read` with `scorers.read_judge_verdict`, `report.judge_report`); their ids are fixed,
 * so a poll never moves a box.
 *
 * - `plan`: before Start, from the server's judge plan (`POST /plans`).
 * - `live`: a judge run going, read again while it runs (`GET /runs/{id}`).
 * - `recorded`: a judge run that has ended, from its saved record.
 *
 * Every figure is from the record: the replies chosen (half right and half not by the
 * tolerant scorer) and the calls planned; the calls answered from the saved replies; the
 * calls sent; the verdicts read, and of them the replies with no verdict; and, once ended,
 * the judged replies whose verdict was set against the code scorer. The judge samples tuning
 * replies only (`judge._eligible`), so nothing here is a held-out outcome.
 */
import type { Figure, FlowEdge, FlowNode, FlowRecord, StepState } from "../../components/processFlow/types";
import { isGoing, type PlanSummary, type RunView } from "./evaluationApi";
import { ENDED_WORDS, loadSentence, otherWorkSentence, runLabel } from "./evaluationWords";

export const JUDGE_BOX_IDS = ["plan", "saved", "send", "read", "compare"] as const;

const LABELS: Record<(typeof JUDGE_BOX_IDS)[number], string> = {
  plan: "Choose replies and plan",
  saved: "Look up the saved replies",
  send: "Send to the judge model",
  read: "Read the verdict",
  compare: "Compare with the code scorer",
};

const count = (label: string, value: number | null, basis: Figure["basis"]): Figure => ({ label, value, unit: "count", basis });

const edges = (taken: (to: string, from: string) => boolean | null): FlowEdge[] => [
  { from: "plan", to: "saved", taken: taken("saved", "plan") },
  { from: "saved", to: "send", label: "not saved", taken: taken("send", "saved") },
  { from: "saved", to: "read", label: "saved", taken: taken("read", "saved") },
  { from: "send", to: "read", label: "replied", taken: taken("read", "send") },
  { from: "read", to: "compare", taken: taken("compare", "read") },
];

/** The spec's chosen sample, as the server's judge plan records it. */
interface Chosen { right: number; not_right: number; pairs: number }
const chosenOf = (spec: unknown): Chosen | null => {
  const found = (spec as { chosen?: Chosen } | null)?.chosen;
  return found && typeof found.right === "number" ? found : null;
};

/** The flow of a judge plan before anything is sent. */
export function judgePlanFlow(plan: PlanSummary): FlowRecord {
  const refused = plan.refusals.length > 0;
  const chosen = chosenOf(plan.spec);
  const planFigures: Figure[] = [count("calls planned", plan.calls, "planned")];
  if (chosen) planFigures.unshift(count("replies chosen", chosen.right + chosen.not_right, "planned"));
  const nodes: FlowNode[] = [
    { id: "plan", label: LABELS.plan, kind: "code", state: refused ? "failed" : "not_started", figures: planFigures,
      ...(refused ? { stateNote: `Refused: ${plan.refusals.length === 1 ? "one reason" : `${plan.refusals.length} reasons`}, listed above the Start button` } : {}) },
    { id: "saved", label: LABELS.saved, kind: "data", state: refused ? "not_reached" : "not_started",
      ...(refused ? {} : { figures: [count("saved already", plan.saved, "planned")] }) },
    { id: "send", label: LABELS.send, kind: "model", state: refused ? "not_reached" : "not_started",
      ...(refused ? {} : { figures: [count("to send", plan.to_send, "planned")] }) },
    { id: "read", label: LABELS.read, kind: "code", state: refused ? "not_reached" : "not_started" },
    { id: "compare", label: LABELS.compare, kind: "code", state: refused ? "not_reached" : "not_started" },
  ];
  return { mode: "plan", source: "The server’s judge plan for these settings; nothing is sent until Start", nodes, edges: edges(() => null) };
}

/** The flow of a judge run going (live) or ended (recorded), from its record and lines. */
export function judgeRunFlow(run: RunView): FlowRecord {
  const live = isGoing(run.state);
  const summary = run.summary;
  const ended: StepState = run.state === "complete" ? "done" : "stopped";
  const going: StepState = live ? "running" : ended;
  const lines = run.lines as (RunView["lines"][number] & { verdict?: string; choice?: string | null; order?: string | null })[];
  const read = lines.filter(line => line.ended === "ok");
  const noVerdict = read.filter(line => line.order == null ? line.verdict === "no-verdict" : line.choice == null).length;
  const judged = new Set(read.filter(line => line.order == null && line.verdict !== "no-verdict").map(line => (line as { judged?: unknown }).judged)).size;
  const chosen = chosenOf(run.spec);
  const lastNotOk = summary.not_ok.at(-1);
  const sendNote = run.state === "failed" && run.error ? run.error.message
    : run.state === "stopping" ? "The call in flight finishes, then nothing more is sent"
      : run.state === "interrupted" ? "The lab stopped while this run was going; the call in flight then was lost"
        : summary.not_ok.length ? `${summary.not_ok.length} did not end ok; the last ${lastNotOk ? ENDED_WORDS[lastNotOk.ended] : "ended otherwise"}` : undefined;
  const compareState: StepState = live ? "not_started" : run.state === "complete" ? "done" : "stopped";
  const nodes: FlowNode[] = [
    { id: "plan", label: LABELS.plan, kind: "code", state: "done",
      figures: [...(chosen ? [count("replies chosen", chosen.right + chosen.not_right, "planned")] : []), count("calls planned", run.calls, "planned")] },
    { id: "saved", label: LABELS.saved, kind: "data", state: going, figures: [count("answered from the saved replies", summary.from_store, "measured")] },
    { id: "send", label: LABELS.send, kind: "model", state: run.state === "failed" ? "failed" : going,
      ...(sendNote ? { stateNote: sendNote } : {}), figures: [count("calls sent", summary.sent, "measured")] },
    { id: "read", label: LABELS.read, kind: "code", state: going,
      figures: [count("verdicts read", read.length, "measured"), count("no verdict or no choice", noVerdict, "measured")] },
    { id: "compare", label: LABELS.compare, kind: "code", state: compareState,
      ...(!live ? { figures: [count("judged replies with a verdict", judged, "worked_out")] } : {}) },
  ];
  const sentOk = lines.filter(line => line.source === "sent" && line.ended === "ok").length;
  const notes = [loadSentence(run.load_start, run.load_end), otherWorkSentence(summary.other_ollama_work)].filter((n): n is string => !!n);
  return {
    mode: live ? "live" : "recorded",
    source: `${runLabel(run)}, a judge run, from its saved record${live ? ", read again every 2 seconds while it runs" : ""}`,
    nodes,
    edges: edges((to, from) => {
      if (to === "saved") return true;
      if (to === "send") return summary.sent > 0;
      if (to === "read" && from === "saved") return summary.from_store > 0;
      if (to === "read") return sentOk > 0;
      return compareState === "done";
    }),
    ...(notes.length ? { note: notes.join(" ") } : {}),
  };
}
