/**
 * Section 9's drawing: one step of a forced reply as `server/modellab/inference/constrained.py`
 * `forced_reply` runs it, one lane of the shared process flow (`components/processFlow/`):
 * the forward pass scores every token; the grammar's machine, in its state, gives the
 * allowed set (less any the budget rule removes); the mask gives every other token a score
 * of minus infinity; the lab's own settings (top-k, then temperature) and the draw pick one
 * token; the token joins the text and is fed to the machine, and the loop goes back to the
 * forward pass, once for each further token of the reply.
 *
 * Each box carries one figure from the record's step: the forward time, the tokens allowed,
 * the model's own probability on them (temperature 1, no cuts: what the mask took away is the
 * rest), the top allowed token's probability after the mask and settings, and the token drawn.
 * Before any record the lane is the plan: the same boxes, not started, with no figures.
 */
import type { FlowEdge, FlowNode, FlowRecord } from "../../components/processFlow/types";
import type { ForcedStep } from "./inferenceApi";
import { shownToken } from "./ChangedPrompt";
import { probability } from "./samplingMath";
import { ms } from "./timings";

export const CONSTRAINED_BOXES: Pick<FlowNode, "id" | "label" | "kind">[] = [
  { id: "forward", label: "Score every token: one forward pass", kind: "model" },
  { id: "allowed", label: "The tokens the grammar allows from the machine’s state", kind: "check" },
  { id: "mask", label: "Mask: minus infinity for every token not allowed", kind: "code" },
  { id: "settings", label: "The settings on what is left: top-k, then temperature", kind: "code" },
  { id: "draw", label: "Draw one token", kind: "code" },
];

function edges(nodes: FlowNode[], taken: boolean | null, times: number | null): FlowEdge[] {
  const chain: FlowEdge[] = nodes.slice(1).map((node, index) => ({ from: nodes[index]!.id, to: node.id, taken }));
  const back: FlowEdge = { from: "draw", to: "forward", label: "the token joins the text and is fed to the machine", taken, back: true };
  if (times !== null) back.times = times;
  return [...chain, back];
}

/** The lane as the plan: `forced_reply`'s steps, nothing run yet. */
export function plannedStep(): FlowRecord {
  const nodes = CONSTRAINED_BOXES.map((box): FlowNode => ({ ...box, state: "not_started" }));
  return { mode: "plan", nodes, edges: edges(nodes, null, null),
    source: "The order server/modellab/inference/constrained.py forced_reply runs them; nothing has been measured yet",
    note: "Nothing has run yet. Measure section 9 to step through a forced reply." };
}

/** Step `step` of a forced reply of `steps` tokens, from the record. */
export function recordedStep(step: ForcedStep, steps: number, source: string): { record: FlowRecord; details: Record<string, string> } {
  const quoted = `“${shownToken(step.text)}”`;
  const top = step.allowed_top[0];
  const details: Record<string, string> = {
    forward: `The model’s scores for all ${step.vocab_size} tokens, with the cache.`,
    allowed: `${step.state}. The machine allows ${step.allowed_count} of the ${step.vocab_size} tokens here${step.budget_removed ? `; the budget rule took away ${step.budget_removed} more that the grammar allows, so the reply can still finish in the tokens left` : ""}.${step.forced ? " Only one is allowed, so this token is forced." : ""}`,
    mask: `Every token not allowed gets a score of minus infinity, a probability of exactly 0. Before the mask the model gave the allowed tokens ${probability(step.allowed_share)} of its own probability (temperature 1, no cuts), and the rest ${probability(step.removed_share)}. The budget rule and the mask took ${ms(step.mask_ms)}.`,
    settings: top ? `After the mask and the settings the likeliest allowed token, “${shownToken(top.text)}”, has ${probability(top.prob)} (the model’s own: ${probability(top.model_prob)}).` : "No allowed token was listed.",
    draw: `Drew ${quoted} from the lab’s own sampler; the mask, the settings and the draw together took ${ms(step.pick_ms)}.`,
  };
  const nodes = CONSTRAINED_BOXES.map((box): FlowNode => {
    const done = { ...box, state: "done" as const };
    if (box.id === "forward") return { ...done, figures: [{ label: "forward time", value: step.forward_ms, text: ms(step.forward_ms), unit: "ms", basis: "measured" }] };
    if (box.id === "allowed") return { ...done, stateNote: step.state, figures: [{ label: `tokens allowed of ${step.vocab_size}`, value: step.allowed_count, unit: "count", basis: "measured" }],
      ...(step.forced ? { tags: ["forced"] } : {}), ...(step.budget_removed ? { marks: [`budget rule removed ${step.budget_removed}`] } : {}) };
    if (box.id === "mask") return { ...done, figures: [{ label: "model’s own probability on allowed tokens, temperature 1, no cuts", value: step.allowed_share, text: probability(step.allowed_share), unit: "share", basis: "measured" }] };
    if (box.id === "settings") return { ...done, figures: [{ label: "likeliest allowed token, after the mask and settings", value: top?.prob ?? null, ...(top ? { text: probability(top.prob) } : {}), unit: "share", basis: "measured" }] };
    return { ...done, figures: [{ label: "token drawn", value: null, text: quoted, unit: "tokens", basis: "measured" }] };
  });
  return {
    details,
    record: { mode: "recorded", source, nodes, edges: edges(nodes, true, Math.max(steps - 1, 0)),
      total: [{ label: "the mask, the settings and the draw", value: step.pick_ms, text: ms(step.pick_ms), unit: "ms", basis: "measured" }] },
  };
}
