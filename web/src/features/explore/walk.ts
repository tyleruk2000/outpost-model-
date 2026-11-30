/**
 * The Walkthrough's bookkeeping, kept pure so it can be tested on its own: which
 * stage each step of the trace belongs to, the steps grouped by stage and block, moving
 * from one step to the next, and which parts the model was built without (read from
 * the steps the trace holds, so the walkthrough always shows the model as it was built).
 */

import type { TraceStep, TraceStepId } from "../../api/types";

/** The four stages a step belongs to: each has its own teaching text. */
export type Stage = "embeddings" | "attention" | "mlp" | "output";

export const STAGE_OF: Record<TraceStepId, Stage> = {
  tok_emb: "embeddings",
  pos_emb: "embeddings",
  add_emb: "embeddings",
  ln1: "attention",
  qkv: "attention",
  scores: "attention",
  mask: "attention",
  softmax: "attention",
  mix: "attention",
  proj: "attention",
  add_attn: "attention",
  replace_attn: "attention",
  ln2: "mlp",
  mlp_up: "mlp",
  gelu: "mlp",
  mlp_down: "mlp",
  add_mlp: "mlp",
  replace_mlp: "mlp",
  ln_f: "output",
  unembed: "output",
  softmax_out: "output",
};

/** The explain topic of each stage. */
export const STAGE_TOPIC = {
  embeddings: "walk_embeddings",
  attention: "walk_attention",
  mlp: "walk_mlp",
  output: "walk_unembed",
} as const satisfies Record<Stage, string>;

export function stageOf(step: TraceStep): Stage {
  return STAGE_OF[step.id] ?? "output";
}

/** A step and its place in the whole trace. */
export interface PlacedStep {
  step: TraceStep;
  index: number;
}

/** A run of consecutive steps in one stage of one block (or outside the blocks). */
export interface StepGroup {
  /** Unique within a trace: the stage, and the block for a stage inside one. */
  key: string;
  stage: Stage;
  layer: number | null;
  title: string;
  steps: PlacedStep[];
}

function groupTitle(stage: Stage, layer: number | null): string {
  switch (stage) {
    case "embeddings":
      return "Embeddings";
    case "attention":
      return `Block ${(layer ?? 0) + 1} · attention`;
    case "mlp":
      return `Block ${(layer ?? 0) + 1} · MLP`;
    case "output":
      return "Output";
  }
}

/** The steps in their own order, cut into groups wherever the stage or the block changes. */
export function groupSteps(steps: TraceStep[]): StepGroup[] {
  const groups: StepGroup[] = [];
  steps.forEach((step, index) => {
    const stage = stageOf(step);
    const layer = stage === "attention" || stage === "mlp" ? step.layer : null;
    const last = groups[groups.length - 1];
    if (last && last.stage === stage && last.layer === layer) {
      last.steps.push({ step, index });
      return;
    }
    groups.push({ key: layer === null ? stage : `${stage}-${layer}`, stage, layer, title: groupTitle(stage, layer), steps: [{ step, index }] });
  });
  return groups;
}

/** The step after `index`, or `index` itself at the last of `count` steps. */
export function nextStep(index: number, count: number): number {
  return Math.max(0, Math.min(count - 1, index + 1));
}

/** The step before `index`, or the first. */
export function prevStep(index: number): number {
  return Math.max(0, index - 1);
}

/** The first step of block `layer` (0-based), or -1 if the trace has no such block. */
export function firstStepOfBlock(steps: TraceStep[], layer: number): number {
  return steps.findIndex((step) => step.layer === layer);
}

/** The index of the step `id` (in block `layer`, for a step inside one), or -1. */
export function findStep(steps: TraceStep[], id: TraceStepId, layer: number | null = null): number {
  return steps.findIndex((step) => step.id === id && (layer === null || step.layer === layer));
}

/** How many blocks the trace goes through. */
export function blockCount(steps: TraceStep[]): number {
  let most = -1;
  for (const step of steps) if (step.layer !== null && step.layer > most) most = step.layer;
  return most + 1;
}

/**
 * The parts the model was built without ("break it" switches), each as a sentence.
 * Read from which steps the trace holds (it leaves out a step for a part that is not
 * there, and replaces the adds when residual connections are off), except weight
 * tying, which changes no step: `untied` says it was off (from the run's settings).
 */
export function removedParts(steps: TraceStep[], untied = false): string[] {
  if (steps.length === 0) return [];
  const has = (id: TraceStepId) => steps.some((step) => step.id === id);
  const blocks = blockCount(steps) > 0;
  const mlp = has("mlp_up");
  const parts: string[] = [];
  if (!has("pos_emb")) {
    const context = has("mask")
      ? " The causal mask still limits each token to itself and earlier tokens, so its place changes which tokens it can see."
      : blocks ? " With the mask off, every position can see the same tokens. Attention has no position signal." : "";
    parts.push(`No position embeddings: the stream starts as the token's own vector.${context}`);
  }
  if (blocks && !has("ln1")) parts.push("No layer norm: each layer reads the stream as it is, and the final layer norm is left out too.");
  if (blocks && !has("mask")) parts.push("No causal mask: every token may look at the tokens after it as well, so no score is masked.");
  if (blocks && !mlp) parts.push("No MLP: each block is attention alone.");
  if (has("replace_attn"))
    parts.push(`No residual connections: each block's ${mlp ? "attention output and MLP output each replace" : "attention output replaces"} the stream instead of being added to it.`);
  if (untied) parts.push("No weight tying: the unembedding has its own weights instead of reusing the token table; no step changes, but its scores are no longer dot products with the tokens' own embeddings.");
  return parts;
}

/** A value's shape as code writes it: `(64,)`, `(3, 16)`, or `()` for a scalar. */
export function formatShape(shape: number[]): string {
  if (shape.length === 0) return "()";
  if (shape.length === 1) return `(${shape[0]},)`;
  return `(${shape.join(", ")})`;
}
