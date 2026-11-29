/**
 * The flow view's diagram, worked out from real numbers only: the walkthrough's trace
 * for the chosen token and head, and the chosen token's attention in every head
 * (`attention_row`, the same answer the Attention panel uses). Pure, so it can be
 * tested without drawing anything.
 *
 * The picture, left to right:
 * - the prompt's tokens; the chosen one goes through the token and position tables
 *   (`tok_emb`, `pos_emb`) and their sum starts the residual stream, the lane along
 *   the bottom;
 * - each block: a column of dots, the tokens' streams as the block reads them (the
 *   chosen token's own is on the lane); a link from each dot to each head whose
 *   attention from the chosen token to that token is at least `ATTENTION_THRESHOLD`,
 *   as thick as the weight; the heads joined into the attention output, which is added
 *   to the stream; then the MLP, read from the stream and added back;
 * - the final layer norm, the unembedding and the likeliest next tokens, with bars for
 *   their probabilities.
 *
 * What each line's thickness means, all from the trace or worked out from it:
 * - along the stream: the stream's length (its norm, the square root of the sum of its
 *   numbers squared) after each stage, from the vector the trace returns there;
 * - into the stream: the length of what attention or the MLP adds (or, without
 *   residual connections, puts in its place);
 * - from the embeddings: the token vector's and the position vector's lengths;
 * - from a token to a head: that head's attention weight;
 * - to a candidate: its probability.
 * Lengths share one square-root scale (`lengthWidth`: 0 to the largest length, 1 to
 * 12 pixels, so a zero is still a hairline), so a thick add next to a thin stream means
 * a big change; shares (attention weights, probabilities) are on a straight one
 * (`shareWidth`: 0 to 1, 0.75 to 8 pixels). The panel's key (`WidthKey` in
 * `Walkthrough.tsx`) says the same; change both together.
 * The lines from the heads into the attention output, from the stream into the MLP,
 * the other tokens' streams, and a stream a block replaces (residual connections off)
 * carry no weight: the trace follows only the chosen token and one head, so it holds
 * no number for the first three, and nothing of the last goes on.
 */

import { scaleLinear, scaleSqrt } from "d3-scale";
import type { Token, TraceStep, TraceStepId } from "../../api/types";
import { exactText } from "../../components/TokenStrip";
import { formatPercent } from "./odds";

/** A token-to-head link is drawn when the head gives the token at least this share of its attention. */
export const ATTENTION_THRESHOLD = 0.02;
/** At most this many token-to-head links; past it, the threshold is raised until they fit, and the panel says so. */
export const MAX_ATTENTION_LINKS = 1200;
/** How many of the likeliest next tokens the diagram ends with. */
export const CANDIDATES = 8;
/** Token rows at least this tall (in pixels at zoom 1) are labelled with their text. */
const LABELLED_ROW = 9;

export type FlowNodeKind = "token" | "embed" | "position" | "add" | "block" | "head" | "attn_out" | "mlp" | "final" | "unembed" | "candidate";
export type FlowLinkKind = "attention" | "stream" | "add" | "embed" | "head_out" | "read" | "prob" | "other_stream";

export interface FlowNode {
  id: string;
  kind: FlowNodeKind;
  /** Centre, and size, in the diagram's own units (pixels at zoom 1). */
  x: number;
  y: number;
  w: number;
  h: number;
  /** The few characters drawn on it. */
  label: string;
  /** Its accessible name and readout: what it is, then its numbers in words. */
  detail: string;
  /** Nodes that share a column; the up and down arrows move within one. */
  column: number;
  /** Its place in the order data flows, which the animation follows. */
  order: number;
  layer: number | null;
  head: number | null;
  token: number | null;
  /** The step it opens below, or -1 (a token other than the chosen one is chosen instead). */
  step: number;
  /** A candidate's probability, for its bar. */
  prob?: number;
}

export interface FlowLink {
  id: string;
  kind: FlowLinkKind;
  source: string;
  target: string;
  from: [number, number];
  to: [number, number];
  /** The number its thickness shows (a weight, a length or a probability), or null for none. */
  weight: number | null;
  width: number;
  order: number;
}

export interface FlowLayout {
  nodes: FlowNode[];
  links: FlowLink[];
  width: number;
  height: number;
  /** Set when there were too many token-to-head links: the threshold used instead, and how many were drawn of how many. */
  thinned: { threshold: number; shown: number; total: number } | null;
  /** Whether the attention of every head was there to draw. */
  hasAttention: boolean;
  /** The diagram in words, stage by stage: its text alternative. */
  stages: string[];
}

export interface FlowInput {
  tokens: Token[];
  position: number;
  steps: TraceStep[];
  /** (L, H, T): the chosen token's attention in every head of every layer; null until it arrives. */
  attention: number[][][] | null;
  nHead: number;
}

/** A vector's length: the square root of the sum of its numbers squared (masked scores skipped). */
export function vectorLength(values: unknown): number {
  if (!Array.isArray(values)) return 0;
  let sum = 0;
  for (const value of values) if (typeof value === "number") sum += value * value;
  return Math.sqrt(sum);
}

const two = (value: number) => value.toFixed(2);

/** The token-to-head links to draw: those at or above the threshold, raised if there are too many. */
export function attentionCut(attention: number[][][], visible: number, limit = MAX_ATTENTION_LINKS): { threshold: number; shown: number; total: number } {
  const weights: number[] = [];
  for (const layer of attention) for (const row of layer) for (let j = 0; j < visible && j < row.length; j++) if ((row[j] ?? 0) >= ATTENTION_THRESHOLD) weights.push(row[j] as number);
  const total = weights.length;
  if (total <= limit) return { threshold: ATTENTION_THRESHOLD, shown: total, total };
  weights.sort((a, b) => b - a);
  // The smallest weight that keeps no more than `limit`: ties above it are all kept or all dropped.
  let threshold = weights[limit - 1] as number;
  let shown = weights.filter((weight) => weight >= threshold).length;
  if (shown > limit) {
    threshold = Math.min(...weights.filter((weight) => weight > threshold));
    shown = weights.filter((weight) => weight >= threshold).length;
  }
  return { threshold, shown, total };
}

/** The three weights a head gives most, in words: `"a", 70% to …`. */
function looks(row: number[] | undefined, tokens: Token[], visible: number): string {
  if (!row) return "not loaded";
  return row
    .slice(0, visible)
    .map((weight, index) => ({ weight, index }))
    .sort((a, b) => b.weight - a.weight)
    .slice(0, 3)
    .map(({ weight, index }) => `${formatPercent(weight)} to ${exactText(tokens[index]?.text ?? "")}`)
    .join(", ");
}

export function layoutFlow({ tokens, position, steps, attention, nHead }: FlowInput): FlowLayout {
  const T = tokens.length;
  const H = nHead;
  const has = (id: TraceStepId) => steps.some((step) => step.id === id);
  const layers = Math.max(0, ...steps.map((step) => (step.layer ?? -1) + 1));
  const causal = has("mask");
  // Without residual connections each output replaces the stream: the old stream ends there.
  const residual = !has("replace_attn");
  const visible = causal ? position + 1 : T;
  const find = (id: TraceStepId, layer: number | null = null) => steps.findIndex((step) => step.id === id && step.layer === layer);
  const stepAt = (index: number) => steps[index];
  const chosen = exactText(tokens[position]?.text ?? "");

  // Every length the diagram shows, from the trace's vectors.
  const tokIndex = find("tok_emb");
  const posIndex = find("pos_emb");
  const tokLength = vectorLength(stepAt(tokIndex)?.output.values);
  const posLength = posIndex >= 0 ? vectorLength(stepAt(posIndex)?.output.values) : 0;
  const startIndex = find("add_emb");
  const startLength = startIndex >= 0 ? vectorLength(stepAt(startIndex)?.output.values) : tokLength;
  interface BlockNumbers {
    attnAdded: number;
    afterAttn: number;
    mlpAdded: number | null;
    afterMlp: number | null;
    addAttn: number;
    addMlp: number;
  }
  const blocks: BlockNumbers[] = [];
  for (let layer = 0; layer < layers; layer++) {
    const addAttn = Math.max(find("add_attn", layer), find("replace_attn", layer));
    const addMlp = Math.max(find("add_mlp", layer), find("replace_mlp", layer));
    const attnStep = stepAt(addAttn);
    const mlpStep = stepAt(addMlp);
    // The output being added is the add's second input, or a replacement's only one.
    const added = (step: TraceStep | undefined) => vectorLength(step?.inputs[step.inputs.length - 1]?.values);
    blocks.push({
      attnAdded: added(attnStep),
      afterAttn: vectorLength(attnStep?.output.values),
      mlpAdded: mlpStep ? added(mlpStep) : null,
      afterMlp: mlpStep ? vectorLength(mlpStep.output.values) : null,
      addAttn,
      addMlp,
    });
  }
  const finalIndex = find("ln_f");
  const finalLength = finalIndex >= 0 ? vectorLength(stepAt(finalIndex)?.output.values) : null;
  const unembedIndex = find("unembed");
  const outIndex = find("softmax_out");
  const outValue = stepAt(outIndex)?.output;
  const probs = (Array.isArray(outValue?.values) ? (outValue.values as number[]) : []).slice(0, CANDIDATES);
  const probLabels = outValue?.labels ?? [];
  const topLogit = stepAt(unembedIndex)?.output.values[0];

  const lengths = [tokLength, posLength, startLength, ...blocks.flatMap((block) => [block.attnAdded, block.afterAttn, block.mlpAdded ?? 0, block.afterMlp ?? 0]), finalLength ?? 0];
  const lengthWidth = scaleSqrt().domain([0, Math.max(...lengths, 1e-9)]).range([1, 12]);
  const shareWidth = scaleLinear().domain([0, 1]).range([0.75, 8]).clamp(true);

  // Geometry.
  // A long prompt's rows are packed tight (its tokens' labels are then left off; the readout names them).
  const ROW = Math.max(3, Math.min(18, 480 / Math.max(T, 1)));
  const TOP = 40;
  const HEAD_H = 30;
  const band = Math.max(T * ROW, H * HEAD_H, 160);
  const tokenY = (j: number) => TOP + (band - T * ROW) / 2 + j * ROW + ROW / 2;
  const headY = (h: number) => TOP + band / 2 + (h - (H - 1) / 2) * HEAD_H;
  const lane = TOP + band + 60; // the residual stream of the chosen token
  const BLOCK_X = 290;
  const BLOCK_W = 300;
  const blockX = (layer: number) => BLOCK_X + layer * BLOCK_W;

  const nodes: FlowNode[] = [];
  const links: FlowLink[] = [];
  const stages: string[] = [];
  const point = (node: FlowNode, side: "left" | "right" | "top" | "bottom" | "centre" = "centre"): [number, number] => {
    if (side === "left") return [node.x - node.w / 2, node.y];
    if (side === "right") return [node.x + node.w / 2, node.y];
    if (side === "top") return [node.x, node.y - node.h / 2];
    if (side === "bottom") return [node.x, node.y + node.h / 2];
    return [node.x, node.y];
  };
  const link = (kind: FlowLinkKind, source: string, target: string, from: [number, number], to: [number, number], weight: number | null, width: number, order: number) => {
    links.push({ id: `${kind}:${source}>${target}`, kind, source, target, from, to, weight, width, order });
  };
  const node = (spec: Omit<FlowNode, "layer" | "head" | "token"> & Partial<Pick<FlowNode, "layer" | "head" | "token">>): FlowNode => {
    const made: FlowNode = { layer: null, head: null, token: null, ...spec };
    nodes.push(made);
    return made;
  };

  // The tokens.
  const tokenNodes = tokens.map((token, j) =>
    node({
      id: `token-${j}`,
      kind: "token",
      x: 50,
      y: tokenY(j),
      w: 96,
      h: Math.max(ROW - 1, 2),
      label: ROW >= LABELLED_ROW ? exactText(token.text) : "",
      detail:
        j === position
          ? `Token ${j + 1} ${exactText(token.text)}: the token followed, id ${token.id}`
          : `Token ${j + 1} ${exactText(token.text)}: choose it to follow this token instead`,
      column: 0,
      order: 0,
      token: j,
      step: j === position ? tokIndex : -1,
    }),
  );
  stages.push(`Tokens: ${T}, of which token ${position + 1} ${chosen} is followed.`);

  // The embeddings, on the lane.
  const embed = node({
    id: "embed",
    kind: "embed",
    x: 150,
    y: lane,
    w: 70,
    h: 22,
    label: "token",
    detail: `Token embedding: row ${tokens[position]?.id ?? ""} of the token table, length ${two(tokLength)}`,
    column: 1,
    order: 1,
    step: tokIndex,
  });
  const chosenToken = tokenNodes[position];
  if (chosenToken) link("embed", chosenToken.id, embed.id, point(chosenToken, "right"), point(embed, "left"), tokLength, lengthWidth(tokLength), 1);
  let streamEnd: { id: string; at: [number, number] } = { id: embed.id, at: point(embed, "right") };
  if (posIndex >= 0) {
    const pos = node({
      id: "position",
      kind: "position",
      x: 150,
      y: lane + 36,
      w: 70,
      h: 22,
      label: "position",
      detail: `Position embedding: row ${position} of the position table, length ${two(posLength)}`,
      column: 1,
      order: 1,
      step: posIndex,
    });
    const add = node({
      id: "add-emb",
      kind: "add",
      x: 225,
      y: lane,
      w: 20,
      h: 20,
      label: "+",
      detail: `Token plus position: the stream starts at length ${two(startLength)}`,
      column: 2,
      order: 2,
      step: startIndex,
    });
    link("embed", embed.id, add.id, point(embed, "right"), point(add, "left"), tokLength, lengthWidth(tokLength), 2);
    link("embed", pos.id, add.id, point(pos, "right"), point(add, "bottom"), posLength, lengthWidth(posLength), 2);
    streamEnd = { id: add.id, at: point(add, "right") };
    stages.push(`Embeddings: the token vector (length ${two(tokLength)}) plus the position vector (length ${two(posLength)}) start the stream, at length ${two(startLength)}.`);
  } else {
    stages.push(`Embeddings: the token vector (length ${two(tokLength)}) starts the stream; this model has no position embeddings.`);
  }
  let streamLength = startLength;

  // Where the other tokens' streams were last drawn to.
  let others: [number, number][] = tokenNodes.map((token) => point(token, "right"));
  const cut = attention ? attentionCut(attention, visible) : null;
  let column = 3;
  blocks.forEach((numbers, layer) => {
    const bx = blockX(layer);
    const base = 3 + layer * 5;
    const firstStep = steps.findIndex((step) => step.layer === layer);
    const hasMlp = numbers.mlpAdded !== null;
    const frameBottom = lane + (hasMlp ? 64 : 24);
    node({
      id: `block-${layer}`,
      kind: "block",
      x: bx + 128,
      y: (TOP - 30 + frameBottom) / 2,
      w: 284,
      h: frameBottom - (TOP - 30),
      label: `Block ${layer + 1}`,
      detail: `Block ${layer + 1}: attention ${residual ? "adds" : "puts in the stream's place"} a vector of length ${two(numbers.attnAdded)}${hasMlp ? `, the MLP one of length ${two(numbers.mlpAdded ?? 0)}` : ", and it has no MLP"}`,
      column: column++,
      order: base,
      layer,
      step: firstStep,
    });
    // The tokens' streams as this block reads them: dots, the chosen token's on the lane.
    const dot = (j: number): [number, number] => (j === position ? [bx, lane] : [bx, tokenY(j)]);
    others.forEach((from, j) => {
      if (j !== position) link("other_stream", layer === 0 ? `token-${j}` : `dot-${layer - 1}-${j}`, `dot-${layer}-${j}`, from, dot(j), null, 1, base);
    });
    others = tokens.map((_, j) => dot(j));
    link("stream", streamEnd.id, `dot-${layer}-${position}`, streamEnd.at, dot(position), streamLength, lengthWidth(streamLength), base);

    // The heads, and the attention from the chosen token to each token.
    const headColumn = column++;
    const heads = Array.from({ length: H }, (_, head) => {
      const row = attention?.[layer]?.[head];
      const name = `Block ${layer + 1}, head ${head + 1}`;
      const made = node({
        id: `head-${layer}-${head}`,
        kind: "head",
        x: bx + 110,
        y: headY(head),
        w: 46,
        h: 20,
        label: `h${head + 1}`,
        detail: `${name}: from ${chosen}, ${looks(row, tokens, visible)}`,
        column: headColumn,
        order: base + 1,
        layer,
        head,
        step: find("softmax", layer),
      });
      if (row && cut) {
        for (let j = 0; j < visible && j < row.length; j++) {
          const weight = row[j] ?? 0;
          if (weight >= cut.threshold) link("attention", `dot-${layer}-${j}`, made.id, dot(j), point(made, "left"), weight, shareWidth(weight), base + 1);
        }
      }
      return made;
    });

    // The heads side by side, projected, and added to the stream.
    const out = node({
      id: `attn-out-${layer}`,
      kind: "attn_out",
      x: bx + 180,
      y: lane - 30,
      w: 56,
      h: 20,
      label: "attn",
      detail: `Block ${layer + 1} attention output: the heads side by side, projected, length ${two(numbers.attnAdded)}`,
      column: column++,
      order: base + 2,
      layer,
      step: find("proj", layer),
    });
    for (const head of heads) link("head_out", head.id, out.id, point(head, "right"), point(out, "top"), null, 1, base + 2);
    const addAttn = node({
      id: `add-attn-${layer}`,
      kind: "add",
      x: bx + 215,
      y: lane,
      w: 20,
      h: 20,
      label: residual ? "+" : "=",
      detail: residual
        ? `Block ${layer + 1}: attention's output (length ${two(numbers.attnAdded)}) added, the stream is now length ${two(numbers.afterAttn)}`
        : `Block ${layer + 1}: attention's output (length ${two(numbers.attnAdded)}) replaces the stream`,
      column: column++,
      order: base + 3,
      layer,
      step: numbers.addAttn,
    });
    // Replaced, the old stream is thrown away here: drawn with no weight, since nothing of it goes on.
    link("stream", `dot-${layer}-${position}`, addAttn.id, dot(position), point(addAttn, "left"), residual ? streamLength : null, residual ? lengthWidth(streamLength) : 1, base + 3);
    link("add", out.id, addAttn.id, point(out, "right"), point(addAttn, "top"), numbers.attnAdded, lengthWidth(numbers.attnAdded), base + 3);
    streamLength = numbers.afterAttn;
    streamEnd = { id: addAttn.id, at: point(addAttn, "right") };
    const headWords = heads.map((head) => `head ${(head.head ?? 0) + 1} ${looks(attention?.[layer]?.[head.head ?? 0], tokens, visible)}`).join("; ");
    let words = `Block ${layer + 1}: attention from ${chosen}: ${headWords}. Its output, length ${two(numbers.attnAdded)}, ${residual ? `is added; the stream is now length ${two(numbers.afterAttn)}` : "replaces the stream"}.`;

    if (hasMlp) {
      const mlp = node({
        id: `mlp-${layer}`,
        kind: "mlp",
        x: bx + 240,
        y: lane + 38,
        w: 50,
        h: 22,
        label: "MLP",
        detail: `Block ${layer + 1} MLP: reads the stream and gives an output of length ${two(numbers.mlpAdded ?? 0)}`,
        column: column++,
        order: base + 4,
        layer,
        step: find("mlp_up", layer),
      });
      const addMlp = node({
        id: `add-mlp-${layer}`,
        kind: "add",
        x: bx + 268,
        y: lane,
        w: 20,
        h: 20,
        label: residual ? "+" : "=",
        detail: residual
          ? `Block ${layer + 1}: the MLP's output (length ${two(numbers.mlpAdded ?? 0)}) added, the stream is now length ${two(numbers.afterMlp ?? 0)}`
          : `Block ${layer + 1}: the MLP's output (length ${two(numbers.mlpAdded ?? 0)}) replaces the stream`,
        column: column++,
        order: base + 4,
        layer,
        step: numbers.addMlp,
      });
      link("read", addAttn.id, mlp.id, point(addAttn, "bottom"), point(mlp, "left"), null, 1, base + 4);
      link("stream", addAttn.id, addMlp.id, point(addAttn, "right"), point(addMlp, "left"), residual ? streamLength : null, residual ? lengthWidth(streamLength) : 1, base + 4);
      link("add", mlp.id, addMlp.id, point(mlp, "right"), point(addMlp, "bottom"), numbers.mlpAdded, lengthWidth(numbers.mlpAdded ?? 0), base + 4);
      streamLength = numbers.afterMlp ?? 0;
      streamEnd = { id: addMlp.id, at: point(addMlp, "right") };
      words += ` MLP: its output, length ${two(numbers.mlpAdded ?? 0)}, ${residual ? `is added; the stream is now length ${two(numbers.afterMlp ?? 0)}` : "replaces the stream"}.`;
    } else {
      words += " No MLP.";
    }
    stages.push(words);
  });

  // The final norm, the unembedding and the candidates.
  const fx = blockX(layers);
  const end = 3 + layers * 5;
  let into = streamEnd;
  if (finalIndex >= 0) {
    const final = node({
      id: "final",
      kind: "final",
      x: fx + 20,
      y: lane,
      w: 76,
      h: 22,
      label: "final norm",
      detail: `Final layer norm: the stream (length ${two(streamLength)}) normalised to length ${two(finalLength ?? 0)}`,
      column: column++,
      order: end,
      step: finalIndex,
    });
    link("stream", into.id, final.id, into.at, point(final, "left"), streamLength, lengthWidth(streamLength), end);
    into = { id: final.id, at: point(final, "right") };
    streamLength = finalLength ?? streamLength;
  }
  const unembed = node({
    id: "unembed",
    kind: "unembed",
    x: fx + 120,
    y: lane,
    w: 70,
    h: 22,
    label: "unembed",
    detail: `Unembed: a score for each of the ${outValue?.shape[0] ?? ""} tokens; the highest, ${typeof topLogit === "number" ? two(topLogit) : ""}, for ${exactText(probLabels[0] ?? "")}`,
    column: column++,
    order: end + 1,
    step: unembedIndex,
  });
  link("stream", into.id, unembed.id, into.at, point(unembed, "left"), streamLength, lengthWidth(streamLength), end + 1);
  stages.push(
    `${finalIndex >= 0 ? `Final layer norm and unembedding: the stream is normalised to length ${two(finalLength ?? 0)}` : "Unembedding (no final layer norm): the stream"} and scored against all ${outValue?.shape[0] ?? ""} tokens; the highest score, ${typeof topLogit === "number" ? two(topLogit) : ""}, is for ${exactText(probLabels[0] ?? "")}.`,
  );
  const candidateColumn = column++;
  const K = probs.length;
  probs.forEach((prob, c) => {
    const y = Math.max(TOP + 10, lane + (c - (K - 1) / 2) * 24);
    const text = exactText(probLabels[c] ?? "");
    const candidate = node({
      id: `candidate-${c}`,
      kind: "candidate",
      x: fx + 300,
      y,
      w: 180,
      h: 20,
      label: text,
      detail: `Output: ${text}, ${formatPercent(prob)} (probability ${prob})`,
      column: candidateColumn,
      order: end + 2,
      step: outIndex,
      prob,
    });
    link("prob", unembed.id, candidate.id, point(unembed, "right"), point(candidate, "left"), prob, shareWidth(prob), end + 2);
  });
  stages.push(`Probabilities: ${probs.map((prob, c) => `${exactText(probLabels[c] ?? "")} ${formatPercent(prob)}`).join(", ")}.`);

  const height = Math.max(lane + 110, ...nodes.map((one) => one.y + one.h / 2 + 16));
  return { nodes, links, width: fx + 420, height, thinned: cut && cut.shown < cut.total ? cut : null, hasAttention: attention !== null, stages };
}
