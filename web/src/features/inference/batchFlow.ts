/**
 * Section 6's drawing: the path of one batch through `server/modellab/inference/batched.py`
 * `write_together`, as one lane of the shared process flow (`components/processFlow/`).
 *
 * The boxes are what that function does, in its order: `left_pad` pads the prompts on the
 * left to the longest; each column gets its own row's position (`c − pad_i`); the key mask
 * hides every pad key from every query; `batched_forward` runs every row at once; each row
 * gets its greedy pick (`sampling.adjust` and `sampling.sample`); and each reply keeps its
 * first `N_i` tokens (static batching: a finished row is still computed). The loop goes back
 * to the positions with one new column for every row, as many times as there were decode
 * steps.
 *
 * Each box carries one figure from the record's steps for one kept repetition of one batch
 * size, counted by the loop from the shapes it sent or timed by its clocks: pad positions in
 * the prefill, positions computed, pad keys hidden, forward time, pick time, and the
 * row-steps computed after a reply had ended. Before any section 6 record the lane is the
 * plan: the same boxes, not started, with no figures.
 */
import type { Figure, FlowEdge, FlowNode, FlowRecord } from "../../components/processFlow/types";
import type { BatchingResult, BatchRepetition } from "./inferenceApi";
import { ms } from "./timings";

export const BATCH_BOXES: Pick<FlowNode, "id" | "label" | "kind">[] = [
  { id: "pad", label: "Pad the prompts on the left to the longest", kind: "code" },
  { id: "positions", label: "Give each column its own row’s position", kind: "code" },
  { id: "mask", label: "Hide every pad key from every query: the key mask", kind: "code" },
  { id: "forward", label: "One forward pass for every row at once", kind: "model" },
  { id: "pick", label: "Pick each row’s next token, greedily", kind: "code" },
  { id: "keep", label: "Keep each reply’s own number of tokens", kind: "end" },
];

const SOURCE_PLAN = "The order server/modellab/inference/batched.py write_together runs them (left_pad, batched_forward, then each row's pick); nothing has been measured yet";

function edges(nodes: FlowNode[], taken: boolean | null, decodeSteps: number | null): FlowEdge[] {
  const chain: FlowEdge[] = nodes.slice(1).map((node, index) => ({ from: nodes[index]!.id, to: node.id, taken }));
  const back: FlowEdge = { from: "pick", to: "positions", label: "one new column for every row", taken, back: true };
  if (decodeSteps !== null) back.times = decodeSteps;
  return [...chain, back];
}

/** The lane as the plan: `write_together`'s steps, nothing run yet. */
export function plannedBatch(): FlowRecord {
  const nodes = BATCH_BOXES.map((box): FlowNode => ({ ...box, state: "not_started" }));
  return { mode: "plan", source: SOURCE_PLAN, nodes, edges: edges(nodes, null, null),
    note: "Nothing has run yet. Measure section 6 to fill the drawing with one batch’s own numbers." };
}

const sum = (values: number[]) => values.reduce((total, value) => total + value, 0);
const count = (label: string, value: number): Figure => ({ label, value, unit: "count", basis: "measured" });

export interface BatchDrawing {
  record: FlowRecord;
  /** Per box id, what it did in words, for the component's detail. */
  details: Record<string, string>;
}

/** The first kept repetition of batch size `size` (the warm-up when nothing else was kept). */
export function drawnRepetition(result: BatchingResult, size: number): BatchRepetition | undefined {
  const rows = result.repetitions.filter(rep => rep.batch_size === size);
  return rows.find(rep => !rep.warmup) ?? rows[0];
}

/** One batch size's path through `write_together`, from the record's steps. */
export function recordedBatch(result: BatchingResult, size: number, source: string): BatchDrawing | null {
  const rep = drawnRepetition(result, size);
  const entry = result.summary.by_batch_size.find(row => row.batch_size === size);
  if (!rep || !entry) return null;
  const { steps } = rep.together;
  const first = steps[0]!;
  const width = first.key_slots / size;
  const pads = first.masked_key_slots;
  const finishedRowSteps = sum(steps.map(step => step.rows_finished));
  const lengths = entry.prompt_lengths, replies = entry.reply_lengths;
  const details: Record<string, string> = {
    pad: pads ? `Prompts of ${lengths.join(", ")} tokens padded on the left to ${width} columns: ${pads} pad positions in the prefill, so every row’s newest token is in the last column.`
      : `Every prompt has ${width} tokens, so nothing is padded.`,
    positions: `A real token in column c of row i gets position c − pad_i, so each row’s first real token has position 0, as it would alone. ${sum(steps.map(step => step.computed_positions))} positions computed over ${steps.length} steps: ${first.computed_positions} in the prefill, then ${size} a step.`,
    mask: pads ? `Each query sees its own row’s real keys and itself; a pad key gets a score of minus infinity, so softmax gives it a weight of exactly 0. ${sum(steps.map(step => step.masked_key_slots))} of ${sum(steps.map(step => step.key_slots))} key slots were pad keys, hidden.`
      : "With no padding every key is real, and the mask hides nothing.",
    forward: `${steps.length} calls of batched_forward, one a step, each for all ${size} row${size === 1 ? "" : "s"}; timed from just before the call to the last column’s scores on the processor.`,
    pick: `Each row’s greedy pick, ${size} a step, through the lab’s own sampler.`,
    keep: finishedRowSteps ? `Replies of ${replies.join(", ")} tokens: the batch ran ${steps.length} steps for the longest, so ${finishedRowSteps} row-steps were computed after their reply had ended (the lesson sets the endings; lab GPTs write no end token).`
      : `Every reply has ${replies[0]} tokens, so no row is computed after its reply ends.`,
  };
  const figures: Record<string, Figure> = {
    pad: count("pad positions, prefill", pads),
    positions: count("positions computed, all steps", sum(steps.map(step => step.computed_positions))),
    mask: count("pad keys hidden, all steps", sum(steps.map(step => step.masked_key_slots))),
    // Printed as the page prints every time (`ms`, three figures), not to the flow's one decimal.
    forward: { label: "forward time, all steps", value: sum(steps.map(step => step.forward_ms)), text: ms(sum(steps.map(step => step.forward_ms))), unit: "ms", basis: "measured" },
    pick: { label: "pick time, all steps", value: sum(steps.map(step => step.pick_ms)), text: ms(sum(steps.map(step => step.pick_ms))), unit: "ms", basis: "measured" },
    keep: count("row-steps after a reply ended", finishedRowSteps),
  };
  const nodes = BATCH_BOXES.map((box): FlowNode => ({
    ...box, state: "done", figures: [figures[box.id]!],
    ...(box.id === "pad" && pads ? { tags: ["padded"] } : {}),
    ...(box.id === "keep" && finishedRowSteps ? { marks: ["rows computed after they ended"] } : {}),
  }));
  return {
    details,
    record: {
      mode: "recorded", source, nodes, edges: edges(nodes, true, steps.length - 1),
      total: [{ label: `the batch's measured time, ${rep.warmup ? "the warm-up" : "one kept repetition"}`, value: rep.together.total_ms, text: ms(rep.together.total_ms), unit: "ms", basis: "measured" },
        { label: "tokens the replies keep", value: rep.together.tokens, unit: "tokens", basis: "measured" }],
      note: rep.warmup ? "The warm-up, since no other repetition was kept; it is left out of every median." : "The first kept repetition; the warm-up is left out.",
    },
  };
}
