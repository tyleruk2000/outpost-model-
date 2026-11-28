/**
 * What a GPT with these settings will be: how many parameters it has, and roughly how
 * long it will take to train.
 */

import type { Device } from "../../api/types";

export interface ModelShape {
  n_layer: number;
  n_embd: number;
  block_size: number;
  vocab_size: number;
}

/**
 * How many numbers the model learns, as `GPT.parameter_count()` counts them
 * (`model/gpt.py`). C is the width, V the vocabulary, T the context length, L the layers:
 *
 * - token embedding V×C, which the output projection shares, so it is counted once;
 * - position embedding T×C;
 * - each block: two layer norms (2C each: scale and shift), the attention's query,
 *   key and value projection (C×3C plus 3C biases) and output projection (C×C + C),
 *   and the feed-forward layer (C×4C + 4C, then 4C×C + C): 12C² + 13C in all;
 * - the final layer norm, 2C.
 */
export function parameterCount({ n_layer: L, n_embd: C, block_size: T, vocab_size: V }: ModelShape): number {
  const block = 12 * C * C + 13 * C;
  return V * C + T * C + L * block + 2 * C;
}

/**
 * Under this many parameters, a run whose device is "auto" trains on the CPU
 * (`training/worker.py` `AUTO_CPU_BELOW`): a small model's steps are many small sums,
 * and a graphics processor usually spends about as long launching and copying as summing.
 */
export const AUTO_CPU_BELOW = 1_000_000;

/** The device "auto" stands for: the CPU for a small model, else `best` (the machine's best). */
export function autoDevice(parameters: number | null, best: Device): Device {
  return parameters !== null && parameters < AUTO_CPU_BELOW ? "cpu" : best;
}

/** Which device "auto" will use for a model of `parameters` (null: not known yet), and why. */
export function autoReason(parameters: number | null, best: Device): string {
  if (best === "cpu") return "Auto uses the cpu: it is the only device this computer has.";
  if (parameters === null) return `Auto uses the cpu for a model of under 1,000,000 parameters and the ${best} for a bigger one; choose a tokeniser to see which.`;
  const size = parameters.toLocaleString("en-GB");
  if (parameters < AUTO_CPU_BELOW) {
    return `Auto uses the cpu for these settings: ${size} parameters is under 1,000,000, and for a model this small the ${best} usually gains nothing. Choose ${best} to use it anyway.`;
  }
  return `Auto uses the ${best} for these settings: ${size} parameters is 1,000,000 or more, where a graphics processor usually pays off. Choose cpu to use the CPU instead.`;
}

export interface TrainingShape extends ModelShape {
  batch_size: number;
  steps: number;
  eval_interval: number;
}

/**
 * Rough speeds, measured once with the presets on a 4-core CPU and guessed for the
 * graphics processors: sums per second, and a fixed cost per step and per layer for
 * everything that is not arithmetic (Python, launching each operation).
 */
const SPEEDS: Record<Device, { flops: number; stepMs: number; layerMs: number }> = {
  cpu: { flops: 2.5e11, stepMs: 3, layerMs: 4 },
  mps: { flops: 2e12, stepMs: 8, layerMs: 3 },
  cuda: { flops: 1e13, stepMs: 4, layerMs: 1.5 },
};

/** The evaluation's extra work (`training/loop.py`): 20 batches on each split, and a 200-token sample. */
const EVAL_BATCHES = 40;
const SAMPLE_TOKENS = 200;

/**
 * A rough guess at how long a run takes, in seconds. A training step costs about
 * 6 sums per parameter per token (2 forward, 4 backward), plus attention's
 * comparisons of every pair of positions (12·L·T²·C per window); a forward pass
 * alone costs a third of that. The real speed shows on the run as tokens per second.
 */
export function estimateTrainingSeconds(shape: TrainingShape, device: Device): number {
  const speed = SPEEDS[device];
  const { n_layer: L, n_embd: C, block_size: T, batch_size: B, steps, eval_interval } = shape;
  const parameters = parameterCount(shape);
  const stepFlops = 6 * parameters * B * T + 12 * L * B * T * T * C;
  const overhead = (speed.stepMs + speed.layerMs * L) / 1000;
  const stepSeconds = stepFlops / speed.flops + overhead;
  // Forward only: a third of the sums and of the overhead.
  const evalSeconds = EVAL_BATCHES * (stepSeconds / 3) + SAMPLE_TOKENS * (2 * parameters / speed.flops + overhead / 3);
  const evaluations = Math.floor(steps / Math.max(1, eval_interval)) + (steps % Math.max(1, eval_interval) === 0 ? 0 : 1);
  return steps * stepSeconds + evaluations * evalSeconds;
}

/** A duration in words, rounded as befits a rough guess. */
export function formatDuration(seconds: number): string {
  if (seconds < 10) return "under 10 seconds";
  if (seconds < 60) return `about ${Math.round(seconds / 10) * 10} seconds`;
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `about ${minutes} minute${minutes === 1 ? "" : "s"}`;
  const hours = Math.round(seconds / 3600);
  return `about ${hours} hour${hours === 1 ? "" : "s"}`;
}
