import type { ChatRequest } from "../../api/types";
import { decisionWindow, type Reply } from "./conversation";
import type { PreparedChatRequest } from "./streamReply";

export const EXPERIMENT_SEED = 0;
export const EXPERIMENT_BUDGET = 24;
export const EXPERIMENT_MESSAGE_LIMIT = 160;
export const POSITIVE_TEMPERATURES = [0.5, 1, 1.5] as const;

export type PositiveTemperature = (typeof POSITIVE_TEMPERATURES)[number];

export interface ExperimentInput {
  runId: string;
  checkpoint: number;
  message: string;
  temperature: PositiveTemperature;
  confirmed: boolean;
}

export function experimentRequests({ runId, checkpoint, message, temperature, confirmed }: ExperimentInput): [PreparedChatRequest, PreparedChatRequest] {
  const fixed = {
    run_id: runId, step: checkpoint, seed: EXPERIMENT_SEED, top_k: null, max_new_tokens: EXPERIMENT_BUDGET,
    use_cache: true, inspect_reply: true,
    ...(confirmed ? { confirm_private: true } : {}),
  };
  return [
    { ...fixed, messages: [{ role: "you", text: message }], temperature: 0 },
    { ...fixed, messages: [{ role: "you", text: message }], temperature },
  ];
}

export type ComparisonState = "verified" | "missing_evidence" | "different_conditions";

const VALID_REVISION = /^[a-f\d]{64}$/i;

function validRevision(revision: unknown): revision is string {
  return typeof revision === "string" && revision.length === 64 && VALID_REVISION.test(revision);
}

export function compareFirstDecisions(requests: [ChatRequest, ChatRequest], replies: [Reply, Reply]): ComparisonState {
  if (replies.some(reply => reply.steps[0]?.index !== 0)) return "missing_evidence";

  // Undefined means the server did not record a field. Explicit null for top-k
  // means all candidates and must match the request.
  let missing = false;
  for (const [arm, request] of requests.entries()) {
    const generation = replies[arm]!.generation;
    const comparisons = [
      [generation?.run_id, request.run_id],
      [generation?.step, request.step],
      [generation?.seed, request.seed],
      [generation?.temperature, request.temperature],
      [generation?.top_k, request.top_k],
      [generation?.max_new_tokens, request.max_new_tokens],
      [generation?.use_cache, request.use_cache],
    ];
    if (comparisons.some(([actual, expected]) => actual !== undefined && actual !== expected)) return "different_conditions";
    const forced = generation?.forced;
    if (forced && typeof forced === "object" && Object.keys(forced).length > 0) return "different_conditions";
    missing ||= comparisons.some(([actual]) => actual === undefined) || !forced || typeof forced !== "object" || Array.isArray(forced);
  }

  const [first, second] = replies;
  const firstRevision = first.generation?.revision;
  const secondRevision = second.generation?.revision;
  if (validRevision(firstRevision) && validRevision(secondRevision)) {
    if (firstRevision !== secondRevision) return "different_conditions";
  } else {
    missing = true;
  }

  if (!first.context?.window || !second.context?.window) missing = true;
  else if (first.context.window !== second.context.window) return "different_conditions";

  const firstInput = decisionWindow(first, 0);
  const secondInput = decisionWindow(second, 0);
  if (!firstInput?.length || !secondInput?.length) missing = true;
  else if (firstInput.length !== secondInput.length || firstInput.some((id, index) => id !== secondInput[index])) {
    return "different_conditions";
  }

  return missing ? "missing_evidence" : "verified";
}
