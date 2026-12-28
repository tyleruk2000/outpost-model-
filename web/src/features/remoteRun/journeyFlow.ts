/**
 * "Where this sits" as a process flow (lab-4gh.10, phase 5): the server's own list of steps
 * (`server/modellab/remote_run/journey.py` STEPS and EDGES), drawn in recorded mode, each box's
 * state taken from what this lab's records hold about that step. A box is drawn done only when
 * the lab holds a record of the real step (a Mistral run, an export of one, a deploy that made a
 * fine-tune on Cloudflare); work done only on the lab's test adapter or against its stand-in for
 * Cloudflare leaves the box not reached, with a mark in words saying which. Plan mode was tried
 * first (review of phase 5, 28 December 2026): it draws every box not started under "Nothing
 * has run yet", which a box marked done contradicted.
 */
import type { FlowNode, FlowRecord, StepState } from "../../components/processFlow/types";
import type { JourneyRecord, JourneyStep, RemoteRunJourney } from "./api";

/** The state each record gives its box. The lab saves no comparison, so a run there after a
 * real deploy is "waiting" on the person, with the mark "not recorded": the lab cannot say. */
export const RECORD_STATES: Record<JourneyRecord, StepState> = {
  done: "done",
  not_done: "not_reached",
  changed: "failed",
  test_adapter_only: "not_reached",
  stand_in_only: "not_reached",
  not_recorded: "waiting",
};

/** The mark a box carries where its state alone would say less; the step's note says the rest. */
export const RECORD_MARKS: Partial<Record<JourneyRecord, string>> = {
  changed: "files changed",
  test_adapter_only: "test adapter only",
  stand_in_only: "stand-in only",
  not_recorded: "not recorded",
};

export const WHERE_WORDS: Record<JourneyStep["where"], string> = {
  this_computer: "this computer",
  cloudflare: "Cloudflare",
};

export function journeyFlow(journey: RemoteRunJourney): FlowRecord {
  const nodes: FlowNode[] = journey.steps.map(step => {
    const mark = RECORD_MARKS[step.record];
    return {
      id: step.id, label: step.label, kind: step.kind, state: RECORD_STATES[step.record],
      tags: [WHERE_WORDS[step.where]], ...(mark ? { marks: [mark] } : {}),
    };
  });
  const done = new Set<string>(journey.steps.filter(step => step.record === "done").map(step => step.id));
  return {
    mode: "recorded",
    source: `The steps of the path, in the server's own order (${journey.source}); each box's state is what this lab's records hold about it.`,
    nodes,
    edges: journey.edges.map(edge => ({ from: edge.from, to: edge.to, label: edge.label, taken: done.has(edge.from) && done.has(edge.to) })),
  };
}
