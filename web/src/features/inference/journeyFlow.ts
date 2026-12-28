/**
 * Section 1 of Inside a reply: one step of a reply drawn twice, without the key-value cache
 * and with it, as two lanes of the shared process flow (`components/processFlow/`).
 *
 * The boxes are the operations `GPT.forward` (`server/modellab/model/gpt.py`) runs for one
 * call, in its order: the embeddings of the positions it is sent, each block (its attention
 * and MLP; past `FOLD_AFTER` layers one box with `rounds`), the head that scores every
 * position sent, and the pick (`sampling.adjust` and `sampling.sample`, as
 * `cache_lab.run_reply` calls them). Both lanes use the same ids, so the component lines them
 * up row by row. The cached lane has one box the other has not: "Read the cache", where
 * `cache_lab.run_reply` reads how many positions the cache holds and sends only the tokens
 * after them; it stands first, so the uncached lane starts a row lower. Each box carries one
 * measured figure from section 3's record for the chosen step: positions reused, positions
 * computed, rows scored, the token picked; the keys attended to (worked out) and the shapes go
 * in each box's detail. The record times the whole forward pass,
 * not each box, so no box has a time: the median forward time is the flow's total.
 *
 * Before any section 3 record, the lanes are the plan: the same boxes from the run's shape,
 * not started, with no figures.
 */
import type { Figure, FlowEdge, FlowLane, FlowNode, FlowRecord } from "../../components/processFlow/types";
import type { Architecture, ReplyResult, SetupRun } from "./inferenceApi";
import { keptOnly, median, ms, spread } from "./timings";

/** Up to this many layers each block is its own box; beyond it one box stands for them all, with `rounds`. */
export const FOLD_AFTER = 8;

export const LANE_TITLES = ["Without the cache", "With the cache"] as const;

type Shape = Pick<Architecture, "n_layer" | "n_head" | "n_embd" | "use_position" | "use_mlp">;

interface Box extends Pick<FlowNode, "id" | "label" | "kind"> {
  /** The block's layer, or every layer for a folded box. */
  layers?: number[];
}

/** The box only the cached lane has: the loop reads the cache's length and sends only what comes after it. */
export const CACHE_BOX: Box = { id: "cache", label: "Read the cache: send only the positions it does not hold", kind: "code" };

/** The boxes of one forward call and its pick, in the order the code runs them. */
export function journeyBoxes(shape: Shape): Box[] {
  const blockLabel = shape.use_mlp ? "attention and MLP" : "attention";
  const blocks: Box[] = shape.n_layer > FOLD_AFTER
    ? [{ id: "blocks", label: `Blocks 0 to ${shape.n_layer - 1}: ${blockLabel}`, kind: "model", layers: Array.from({ length: shape.n_layer }, (_, i) => i) }]
    : Array.from({ length: shape.n_layer }, (_, layer) => ({ id: `block-${layer}`, label: `Block ${layer}: ${blockLabel}`, kind: "model" as const, layers: [layer] }));
  return [
    { id: "embed", label: shape.use_position ? "Embed the tokens sent, with their positions" : "Embed the tokens sent", kind: "model" },
    ...blocks,
    { id: "head", label: "Score the next token at every position sent", kind: "model" },
    { id: "pick", label: "Pick one token from the last row", kind: "code" },
  ];
}

const chain = (nodes: FlowNode[], taken: boolean | null): FlowEdge[] =>
  nodes.slice(1).map((node, index) => ({ from: nodes[index]!.id, to: node.id, taken }));

const count = (label: string, value: number, basis: Figure["basis"] = "measured"): Figure => ({ label, value, unit: "count", basis });

export interface Journey {
  lanes: FlowLane[];
  /** Per lane, per box id: the shapes and what the box did, for the component's detail. */
  details: Record<string, string>[];
  /** The two lanes compared in words: the text alternative of the drawing. */
  summary: string;
  /** How many steps the record has (the step control's bound), 0 for the plan. */
  steps: number;
}

/** The two lanes as the plan: the boxes for this run's shape, nothing run yet. */
export function plannedJourney(run: SetupRun): Journey | null {
  if (run.n_layer === null || run.n_head === null || run.n_embd === null) return null;
  const shape: Shape = { n_layer: run.n_layer, n_head: run.n_head, n_embd: run.n_embd, use_position: true, use_mlp: true };
  const lane = (boxes: Box[]): FlowRecord => {
    const nodes = boxes.map(({ layers: _layers, ...box }): FlowNode => ({ ...box, state: "not_started" }));
    return {
      mode: "plan", nodes, edges: chain(nodes, null),
      source: `The order server/modellab/model/gpt.py GPT.forward runs them (after server/modellab/inference/cache_lab.py run_reply reads the cache), for this run's ${run.n_layer} layers; nothing has been measured yet`,
      note: "Nothing has run yet. Measure section 3 to fill both drawings with that reply's own numbers.",
    };
  };
  const boxes = journeyBoxes(shape);
  return { lanes: [{ title: LANE_TITLES[0], record: lane(boxes) }, { title: LANE_TITLES[1], record: lane([CACHE_BOX, ...boxes]) }], details: [{}, {}], steps: 0,
    summary: "Nothing has run yet: measure section 3, and each box shows what that step of the reply computed, both ways." };
}

const shapeText = (heads: number, positions: number, width: number) => `(1, ${heads}, ${positions}, ${width})`;

/**
 * The two lanes for step `index` (0 is the first new token) of section 3's record. `tokenText`
 * names a token id (the run's vocabulary), `source` the record the boxes come from.
 */
export function recordedJourney(result: ReplyResult, architecture: Architecture, index: number, tokenText: (id: number) => string, source: string): Journey | null {
  const kept = keptOnly(result.repetitions);
  const cached = kept.find(rep => rep.cache), uncached = kept.find(rep => !rep.cache);
  if (!cached || !uncached || index < 0 || index >= cached.steps.length) return null;
  const P = result.prompt.length;
  const head = architecture.n_embd / architecture.n_head;
  const quoted = (id: number) => `“${tokenText(id)}”`;
  const boxes = journeyBoxes(architecture);
  const details: Record<string, string>[] = [{}, {}];
  const lanes = [uncached, cached].map((rep, lane): FlowLane => {
    const row = rep.steps[index]!;
    const sent = row.computed_positions, reused = row.reused_positions, keys = sent + reused;
    const withCache = rep.cache;
    const times = kept.filter(other => other.cache === withCache).map(other => other.steps[index]!.forward_ms);
    const range = spread(times)!;
    const nodes = (withCache ? [CACHE_BOX, ...boxes] : boxes).map(({ layers, ...box }): FlowNode => {
      if (box.id === "cache") {
        details[lane]![box.id] = reused
          ? `The cache held keys and values for positions 0 to ${reused - 1} in every layer, so only position ${reused} is sent.`
          : `The cache is empty before the first step, so all ${sent} prompt positions are sent; this step fills it.`;
        return { ...box, state: "done", figures: [count("positions reused", reused)] };
      }
      if (box.id === "embed") {
        details[lane]![box.id] = withCache && reused
          ? `Sent ${sent} new position (position ${reused}); the ${reused} positions before it are not sent again.`
          : `Sent all ${sent} positions, 0 to ${sent - 1}: the tokens embedded so far are embedded again.`;
        return { ...box, state: "done", figures: [count("positions computed", sent)] };
      }
      if (layers) {
        const blockWords = layers.length > 1 ? `Each of the ${layers.length} blocks` : `Block ${layers[0]}`;
        details[lane]![box.id] = withCache
          ? `${blockWords} computes ${sent === 1 ? "one query, one key and one value" : `${sent} queries, keys and values`} (new keys ${shapeText(architecture.n_head, sent, head)}), appends the keys and values to that layer’s stored ones (now ${shapeText(architecture.n_head, keys, head)}), and scores ${sent === 1 ? "the one query" : "each query"} against the stored keys up to its own position: ${keys} keys for the newest (worked out from the positions).`
          : `${blockWords} computes ${sent} queries, keys and values (${shapeText(architecture.n_head, sent, head)} each), ${index > 0 ? `${sent - 1} of them for positions an earlier step already computed, ` : ""}keeps none, and scores each query against the keys up to its own position: ${keys} keys for the newest (worked out from the positions).`;
        return {
          ...box, state: "done", ...(layers.length > 1 ? { rounds: layers.length } : {}),
          figures: [count("positions computed", sent)],
          ...(withCache && reused ? { tags: ["reads stored keys"] } : !withCache && index > 0 ? { tags: ["recomputes earlier positions"] } : {}),
        };
      }
      if (box.id === "head") {
        details[lane]![box.id] = `Scores ${sent === 1 ? "the one position sent" : `all ${sent} positions sent`} over the vocabulary of ${architecture.vocab_size}; only the last row is used for the pick.`;
        return { ...box, state: "done", figures: [count("rows scored", sent)] };
      }
      const fed = !withCache && row.token !== row.drawn;
      details[lane]![box.id] = withCache
        ? `Drew ${quoted(row.drawn)} with the record’s settings; it is appended to the text for the next step.`
        : `Drew ${quoted(row.drawn)}${fed ? `, but was fed the cached run’s ${quoted(row.token)}` : ""}; this run is fed the cached run’s tokens so the two compare the same text at every step.`;
      return { ...box, state: "done", figures: [{ label: "token drawn", value: null, text: quoted(row.drawn), unit: "tokens", basis: "measured" }],
        ...(fed ? { marks: ["fed another token"] } : {}) };
    });
    const record: FlowRecord = {
      mode: "recorded", source, nodes, edges: chain(nodes, true),
      total: [
        // Printed by the page's own `ms` (three figures), as the range beside it: the shared
        // component's one decimal turned a median of 0.43 ms into "0.4 ms" beside "0.409 to 2.52".
        { label: range.count === 1 ? "forward pass, its one kept repetition" : `forward pass, median of ${range.count} kept repetitions`, value: median(times), text: ms(median(times)), unit: "ms", basis: "measured" },
        { label: "multiply-adds, worked out from the shapes", value: row.multiply_adds, unit: "count", basis: "worked_out" },
      ],
      note: range.count > 1 ? `Range ${ms(range.min)} to ${ms(range.max)}; the warm-up is left out.` : "One kept repetition, so no range; the warm-up is left out.",
    };
    return { title: LANE_TITLES[lane]!, record };
  });
  const cachedRow = cached.steps[index]!, uncachedRow = uncached.steps[index]!;
  const position = P + index - 1;
  const summary = index === 0
    ? `Step 0, the first new token: both ways send all ${P} prompt positions, so they do the same work (${uncachedRow.computed_positions} and ${cachedRow.computed_positions} positions computed). With the cache, each block also keeps its keys and values.`
    : `Step ${index}, the token after position ${position}: without the cache the model computes ${uncachedRow.computed_positions} positions again; with it, ${cachedRow.computed_positions}, reading ${cachedRow.reused_positions} stored keys and values per layer. Both attend to ${uncachedRow.computed_positions} keys for the newest position: the cache skips recomputing the past’s keys and values, not attention over them.`;
  return { lanes, details, summary, steps: cached.steps.length };
}
