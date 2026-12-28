/**
 * "Where this sits" as a process flow (lab-4gh.10, phase 5): the server's own list of steps
 * (`server/modellab/remote_run/journey.py` STEPS and EDGES), in plan mode, so every box is a
 * step the code will run and none is drawn as having run in this view. What this lab's records
 * hold about each step is a mark on its box, in words, from the step's `record`: the drawing
 * never says a step ran because of where it sits in the path.
 */
import type { FlowNode, FlowRecord } from "../../components/processFlow/types";
import type { JourneyRecord, JourneyStep, RemoteRunJourney } from "./api";

/** The mark each record gives a box, short enough for the box; the step's note says the rest. */
export const RECORD_MARKS: Record<JourneyRecord, string> = {
  done: "done in this lab",
  not_done: "not done in this lab",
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
  const nodes: FlowNode[] = journey.steps.map(step => ({
    id: step.id, label: step.label, kind: step.kind, state: "not_started",
    tags: [WHERE_WORDS[step.where]], marks: [RECORD_MARKS[step.record]],
  }));
  return {
    mode: "plan",
    source: `The steps of the path, in the server's own order (${journey.source}); each box's mark is what this lab's records hold about it.`,
    nodes,
    edges: journey.edges.map(edge => ({ from: edge.from, to: edge.to, label: edge.label, taken: null })),
  };
}
