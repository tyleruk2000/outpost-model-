/**
 * For tests only: a walkthrough trace shaped as `inspect/trace.py` sends it, for a
 * small model, with the steps a model built with or without each part would have.
 */

import type { StepValue, Token, TraceResult, TraceStep, TraceStepId } from "../../api/types";

export interface FakeModel {
  layers?: number;
  heads?: number;
  width?: number;
  mlp?: boolean;
  position?: boolean;
  mask?: boolean;
  layerNorm?: boolean;
  residual?: boolean;
}

const LINES: Record<TraceStepId, [TraceStep["excerpt"], number]> = {
  tok_emb: ["embeddings", 398],
  pos_emb: ["embeddings", 402],
  add_emb: ["embeddings", 405],
  ln1: ["block", 285],
  qkv: ["attention", 152],
  scores: ["attention", 171],
  mask: ["attention", 188],
  softmax: ["attention", 191],
  mix: ["attention", 196],
  proj: ["attention", 201],
  add_attn: ["block", 291],
  replace_attn: ["block", 291],
  ln2: ["block", 294],
  mlp_up: ["mlp", 230],
  gelu: ["mlp", 234],
  mlp_down: ["mlp", 235],
  add_mlp: ["block", 295],
  replace_mlp: ["block", 295],
  ln_f: ["unembed", 461],
  unembed: ["unembed", 464],
  softmax_out: ["temperature", 111],
};

/** A vector of `n` numbers, different for each `seed`. */
export function numbers(n: number, seed: number): number[] {
  return Array.from({ length: n }, (_, i) => Math.round(Math.sin(seed * 7.3 + i * 1.7) * 10000) / 10000);
}

const vector = (name: string, values: (number | null)[], labels: string[] | null = null): StepValue => ({ name, shape: [values.length], kind: "vector", values, row: null, labels });

/** The trace of `tokens` for the token at `position` and head `head`, for a model shaped as `model` says. */
export function fakeTrace(tokens: Token[], position: number, head: number, model: FakeModel = {}): TraceResult {
  const { layers = 2, heads = 2, width = 4, mlp = true, position: usePosition = true, mask = true, layerNorm = true, residual = true } = model;
  const C = width;
  const D = C / heads;
  const T = tokens.length;
  const labels = tokens.map((token) => token.text);
  const steps: TraceStep[] = [];
  let seed = 1 + head * 100 + position * 1000;
  const add = (id: TraceStepId, title: string, inputs: StepValue[], output: StepValue, layer: number | null = null, perHead = false) => {
    const [excerpt, line] = LINES[id];
    steps.push({ id, title, formula: `${id}(x)`, layer, head: perHead ? head : null, excerpt, line, inputs, output, note: `Note for ${id}${layer === null ? "" : ` in block ${layer + 1}`}${perHead ? `, head ${head + 1}` : ""}.` });
  };
  const next = (n: number) => numbers(n, seed++);
  add("tok_emb", "Token embedding", [{ name: "token id", shape: [], kind: "scalar", values: [tokens[position]?.id ?? 0], row: null, labels: null }], vector("token vector", next(C)));
  if (usePosition) {
    add("pos_emb", "Position embedding", [{ name: "position", shape: [], kind: "scalar", values: [position], row: null, labels: null }], vector("position vector", next(C)));
    add("add_emb", "Add them", [vector("token vector", next(C)), vector("position vector", next(C))], vector("stream", next(C)));
  }
  const visible = mask ? position + 1 : T;
  for (let layer = 0; layer < layers; layer++) {
    if (layerNorm) add("ln1", "Layer norm", [vector("stream", next(C))], vector("normalised", next(C)), layer);
    add("qkv", "Query, key and value", [vector("normalised", next(C))], { name: "query, key, value", shape: [3, D], kind: "matrix", values: [next(D), next(D), next(D)], row: null, labels: ["query", "key", "value"] }, layer, true);
    const scores = next(T);
    add("scores", "Scores", [vector("query", next(D)), { name: "keys", shape: [T, D], kind: "matrix", values: tokens.map(() => next(D)), row: position, labels }], vector("scores", scores, labels), layer, true);
    if (mask) add("mask", "Causal mask", [vector("scores", scores, labels)], vector("masked scores", scores.map((s, j) => (j < visible ? s : null)), labels), layer, true);
    const weights = tokens.map((_, j) => (j < visible ? 1 / visible : 0));
    add("softmax", "Softmax", [vector("masked scores", scores, labels)], vector("attention", weights, labels), layer, true);
    add("mix", "Weighted sum of values", [vector("attention", weights, labels), { name: "values", shape: [visible, D], kind: "matrix", values: tokens.slice(0, visible).map(() => next(D)), row: position, labels: labels.slice(0, visible) }], vector("head output", next(D)), layer, true);
    add("proj", "Output projection", [vector("heads side by side", next(C))], vector("attention output", next(C)), layer);
    if (residual) add("add_attn", "Add to the stream", [vector("stream", next(C)), vector("attention output", next(C))], vector("new stream", next(C)), layer);
    else add("replace_attn", "Replace the stream", [vector("attention output", next(C))], vector("new stream", next(C)), layer);
    if (mlp) {
      if (layerNorm) add("ln2", "Layer norm", [vector("stream", next(C))], vector("normalised", next(C)), layer);
      add("mlp_up", "MLP up", [vector("normalised", next(C))], vector("widened", next(4 * C)), layer);
      add("gelu", "GELU", [vector("widened", next(4 * C))], vector("after GELU", next(4 * C)), layer);
      add("mlp_down", "MLP down", [vector("after GELU", next(4 * C))], vector("MLP output", next(C)), layer);
      if (residual) add("add_mlp", "Add to the stream", [vector("stream", next(C)), vector("MLP output", next(C))], vector("new stream", next(C)), layer);
      else add("replace_mlp", "Replace the stream", [vector("MLP output", next(C))], vector("new stream", next(C)), layer);
    }
  }
  if (layerNorm) add("ln_f", "Final layer norm", [vector("stream", next(C))], vector("normalised", next(C)));
  const top = ["a", "b", "c"];
  add("unembed", "Unembed", [vector("normalised", next(C))], { ...vector("logits", [3, 2, 1], top), shape: [10] });
  add("softmax_out", "Softmax", [{ ...vector("logits", [3, 2, 1], top), shape: [10] }], { ...vector("probabilities", [0.6, 0.3, 0.1], top), shape: [10] });
  return { tokens, position, steps, truncated: false };
}
