/**
 * A scoring run's path as a process flow (the evaluation lesson's design, "The flow, as the
 * page draws it", on lab-e5i's shared component): the plan, the reply store looked up for
 * every planned call, the calls sent to Ollama for the ones not saved, the code scorers, and
 * the report on the tuning cases. The five boxes are the five operations of
 * `server/modellab/evaluation/` that a run goes through (`plan.make`, `ReplyStore.get`, the
 * Gateway's `upstream.send` in `runner.py`, `scorers.score`, `report.score_report`); their ids
 * are fixed, so a poll never moves a box.
 *
 * - `plan`: before Start, from the server's plan (`POST /plans`): every figure planned.
 * - `live`: a run going, read again while it runs (`GET /runs/{id}`).
 * - `recorded`: a run that has ended, from its saved record.
 *
 * One figure a box, each from the record: the calls planned; the calls answered from the
 * saved replies; the calls sent; the replies scored; and, for the report, the tuning cases
 * this run finished at every one of its settings at its smallest seed (worked out from the
 * run's lines, said so). A held-out run's lines carry no outcome, so its report box is
 * skipped: only the counted look shows held-out outcomes.
 */
import type { Figure, FlowEdge, FlowNode, FlowRecord, StepState } from "../../components/processFlow/types";
import { isGoing, type PlanSummary, type RunView } from "./evaluationApi";
import { ENDED_WORDS, loadSentence, otherWorkSentence, runLabel } from "./evaluationWords";

export const BOX_IDS = ["plan", "saved", "send", "score", "report"] as const;

const LABELS: Record<(typeof BOX_IDS)[number], string> = {
  plan: "Plan the calls",
  saved: "Look up the saved replies",
  send: "Send to Ollama",
  score: "Score by code",
  report: "Report on the tuning cases",
};

const count = (label: string, value: number | null, basis: Figure["basis"]): Figure[] => [{ label, value, unit: "count", basis }];

const EDGES = (taken: (to: string, from: string) => boolean | null): FlowEdge[] => [
  { from: "plan", to: "saved", taken: taken("saved", "plan") },
  { from: "saved", to: "send", label: "not saved", taken: taken("send", "saved") },
  { from: "saved", to: "score", label: "saved", taken: taken("score", "saved") },
  { from: "send", to: "score", label: "replied", taken: taken("score", "send") },
  { from: "score", to: "report", taken: taken("report", "score") },
];

/** The flow of a plan before anything is sent. */
export function planFlow(plan: PlanSummary): FlowRecord {
  const refused = plan.refusals.length > 0;
  const nodes: FlowNode[] = [
    { id: "plan", label: LABELS.plan, kind: "code", state: refused ? "failed" : "not_started",
      ...(refused ? { stateNote: `Refused: ${plan.refusals.length === 1 ? "one reason" : `${plan.refusals.length} reasons`}, listed above the Start button` } : {}),
      figures: count("calls planned", plan.calls, "planned") },
    { id: "saved", label: LABELS.saved, kind: "data", state: refused ? "not_reached" : "not_started", fanOut: "one",
      ...(refused ? {} : { figures: count("saved already", plan.saved, "planned") }) },
    { id: "send", label: LABELS.send, kind: "model", state: refused ? "not_reached" : "not_started",
      ...(refused ? {} : { figures: count("to send", plan.to_send, "planned") }) },
    { id: "score", label: LABELS.score, kind: "code", state: refused ? "not_reached" : "not_started" },
    { id: "report", label: LABELS.report, kind: "code", state: refused ? "not_reached" : "not_started" },
  ];
  return {
    mode: "plan",
    source: "The server’s plan for these settings; nothing is sent until Start",
    nodes, edges: EDGES(() => null),
  };
}

/** The tuning cases a run finished at every setting it planned, at its smallest seed (worked out from its lines). */
export function finishedCases(run: RunView): number {
  const seed = Math.min(...run.spec.seeds);
  const settings = run.spec.models.length * run.spec.prompts.length;
  const done = new Map<string, number>();
  for (const line of run.lines) {
    if (line.part !== "tuning" || line.seed !== seed || line.ended !== "ok" || !line.scores) continue;
    done.set(line.case, (done.get(line.case) ?? 0) + 1);
  }
  return [...done.values()].filter(n => n >= settings).length;
}

const seconds = (from: string, to: string | null) => to ? Math.round((Date.parse(to) - Date.parse(from)) / 100) / 10 : null;

/** The flow of a run going (live) or ended (recorded), from its record. */
export function runFlow(run: RunView): FlowRecord {
  const live = isGoing(run.state);
  const summary = run.summary;
  const heldOut = run.spec.cases === "held-out";
  const sentOk = run.lines.filter(line => line.source === "sent" && line.ended === "ok").length;
  // A failed run failed at the call to Ollama (the send box says so); the other steps stopped with it.
  const ended: StepState = run.state === "complete" ? "done" : "stopped";
  const going: StepState = live ? "running" : ended;
  const lastNotOk = summary.not_ok.at(-1);
  const sendNote = run.state === "failed" && run.error ? run.error.message
    : run.state === "stopping" ? "The call in flight finishes, then nothing more is sent"
      : run.state === "interrupted" ? "The lab stopped while this run was going; the call in flight then was lost"
        : summary.not_ok.length ? `${summary.not_ok.length} did not end ok; the last ${lastNotOk ? ENDED_WORDS[lastNotOk.ended] : "ended otherwise"}` : undefined;
  const reportState: StepState = heldOut ? "skipped" : live ? "not_started" : "done";
  const nodes: FlowNode[] = [
    { id: "plan", label: LABELS.plan, kind: "code", state: "done", figures: count("calls planned", run.calls, "planned") },
    // No fanOut: each call takes one branch, but a run's calls may take both.
    { id: "saved", label: LABELS.saved, kind: "data", state: going,
      figures: count("answered from the saved replies", summary.from_store, "measured") },
    { id: "send", label: LABELS.send, kind: "model", state: run.state === "failed" ? "failed" : going,
      ...(sendNote ? { stateNote: sendNote } : {}), figures: count("calls sent", summary.sent, "measured") },
    { id: "score", label: LABELS.score, kind: "code", state: going,
      ...(heldOut ? { stateNote: "Held-out outcomes are kept out of this view" } : {}),
      figures: count("replies scored", summary.scored, "measured") },
    { id: "report", label: LABELS.report, kind: "code", state: reportState,
      ...(heldOut ? { stateNote: "The report reads tuning cases only; the held-out check shows these, as a counted look" } : {}),
      ...(!heldOut && !live ? { figures: count("tuning cases finished at every setting", finishedCases(run), "worked_out") } : {}) },
  ];
  const edges = EDGES((to, from) => {
    if (to === "saved") return true;
    if (to === "send") return summary.sent > 0;
    if (to === "score" && from === "saved") return summary.from_store > 0;
    if (to === "score") return sentOk > 0;
    return reportState === "done";
  });
  const notes = [loadSentence(run.load_start, run.load_end), otherWorkSentence(summary.other_ollama_work)].filter((n): n is string => !!n);
  const took = seconds(run.started, run.ended);
  return {
    mode: live ? "live" : "recorded",
    source: `${runLabel(run)}, from its saved record${live ? ", read again every 2 seconds while it runs" : ""}`,
    nodes, edges,
    ...(took != null ? { total: [{ label: "time from start to end, on the lab’s clock", value: took, unit: "s", basis: "measured" }] } : {}),
    ...(notes.length ? { note: notes.join(" ") } : {}),
  };
}
