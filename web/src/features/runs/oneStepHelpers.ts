/**
 * One step in slow motion: the page's address, its request, and the update's
 * arithmetic written out so a calculator can check it.
 *
 * The page's state lives in its address, `/runs/<id>/one-step?step=N&seed=S&steps=K
 * &weight=NAME&index=I,J`: `step` absent is the fresh weights a new run starts from,
 * `seed` absent the batches the run itself draws next, `weight` absent the weight
 * with the largest gradient.
 */

import { api } from "../../api/client";
import type { OneStepRequest, OneStepResult, OneStepUpdate, OneStepWeight, RunConfig } from "../../api/types";
import { runPath } from "../../api/runQueries";

/** The most steps the server takes in one request (`training/one_step.py` `MAX_STEPS`). */
export const MAX_STEPS = 20;

/** The digits every number of the written-out arithmetic is rounded to. */
export const FIGURES = 6;

// ---------------------------------------------------------------- the address

function whole(value: string | null, low: number, high = Number.MAX_SAFE_INTEGER): number | null {
  if (value === null || !/^\d+$/.test(value)) return null;
  const number = Number(value);
  return number >= low && number <= high ? number : null;
}

/** What the address asks for; anything it cannot read counts as left out. */
export function readRequest(params: URLSearchParams): OneStepRequest {
  const name = params.get("weight");
  const index = params.get("index");
  let weight: OneStepWeight = "largest";
  if (name && index !== null && /^\d+(,\d+)*$/.test(index)) weight = { parameter: name, index: index.split(",").map(Number) };
  return {
    step: whole(params.get("step"), 0),
    seed: whole(params.get("seed"), 0),
    steps: whole(params.get("steps"), 1, MAX_STEPS) ?? 1,
    weight,
  };
}

/** The address's query string for `request` (without the "?"). */
export function writeRequest(request: OneStepRequest): string {
  const params = new URLSearchParams();
  if (request.step !== null) params.set("step", String(request.step));
  if (request.seed !== null) params.set("seed", String(request.seed));
  if (request.steps !== 1) params.set("steps", String(request.steps));
  if (request.weight !== "largest") {
    params.set("weight", request.weight.parameter);
    params.set("index", request.weight.index.join(","));
  }
  return params.toString();
}

/** The page's address for one step of run `id` from `step` (null: fresh weights). */
export function oneStepPath(id: string, step: number | null): string {
  const query = writeRequest({ step, seed: null, steps: 1, weight: "largest" });
  return `/runs/${encodeURIComponent(id)}/one-step${query ? `?${query}` : ""}`;
}

export function sameWeight(a: OneStepWeight, b: OneStepWeight): boolean {
  if (a === "largest" || b === "largest") return a === b;
  return a.parameter === b.parameter && a.index.join(",") === b.index.join(",");
}

/**
 * The query for `request`. Under `["runs", id]`, so a run's change of status asks
 * again (the server keeps the stepped model, so asking again costs no new steps, and
 * a run deleted meanwhile is noticed).
 */
export function oneStepQuery(id: string, request: OneStepRequest) {
  return {
    queryKey: ["runs", id, "one-step", request] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) => api.post<OneStepResult>(`${runPath(id)}/one-step`, request, { signal }),
    // The same request gives the same numbers: no asking again on a refocus.
    staleTime: Infinity,
  };
}

// ---------------------------------------------------------------- rounding and writing numbers

/** `value` rounded to `FIGURES` significant figures, as a number. */
export function rounded(value: number): number {
  return value === 0 || !Number.isFinite(value) ? value : Number(value.toPrecision(FIGURES));
}

const SUPERSCRIPT: Record<string, string> = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };

/**
 * A number as the arithmetic writes it: rounded to `FIGURES` significant figures,
 * with no trailing zeros, a true minus sign, and very small or large numbers as
 * `6.46198 × 10⁻⁶`. A calculator reads it back as the same number.
 */
export function written(value: number): string {
  const text = String(rounded(value));
  const [mantissa = text, power] = text.split("e");
  const signed = (part: string) => part.replace("-", "−");
  if (power === undefined) return signed(mantissa);
  const digits = power.replace("+", "");
  return `${signed(mantissa)} × 10${[...digits].map((char) => SUPERSCRIPT[char] ?? char).join("")}`;
}

/** A labelled number after a sign: in brackets when it is negative itself, as `0.9 × (−0.002)`. */
function after(value: number, label: string): (string | Operand)[] {
  return value < 0 ? ["(", { value, label }, ")"] : [{ value, label }];
}

// ---------------------------------------------------------------- the learning rate

/** The base rate, warm-up and length of the run, from its settings; null if one is missing. */
export function scheduleOf(config: RunConfig): { base: number; warmup: number; total: number } | null {
  const { learning_rate: base, warmup_steps: warmup, steps: total } = config;
  if (typeof base !== "number" || typeof warmup !== "number" || typeof total !== "number") return null;
  return { base, warmup, total };
}

/** One labelled number in a sum. */
export interface Operand {
  value: number;
  /** What the number is, written under it. */
  label: string;
}

/** One line of the written-out arithmetic: the rule in symbols, then the same with the numbers in. */
export interface SumLine {
  id: string;
  title: string;
  /** The rule in symbols. */
  rule: string;
  /** The sum, as text and labelled numbers in order; each number is already rounded. */
  parts: (string | Operand)[];
  /** The result worked out from the rounded numbers shown, then rounded. */
  result: number;
  /** What the server worked out for this line (unrounded), where it reports one. */
  reported: number | null;
}

/**
 * The learning rate at step `s`, as `training/schedule.py` `lr_at` works it out,
 * written as a sum: a linear warm-up, then half a cosine down to a tenth of the rate.
 */
export function learningRateLine(s: number, schedule: { base: number; warmup: number; total: number }, reported: number): SumLine {
  const base = rounded(schedule.base);
  if (s < schedule.warmup) {
    return {
      id: "lr",
      title: "Learning rate, warming up",
      rule: "lr = rate × s / warmup_steps",
      parts: [{ value: base, label: "rate" }, " × ", { value: s, label: "step s" }, " / ", { value: schedule.warmup, label: "warm-up steps" }],
      result: rounded((base * s) / schedule.warmup),
      reported,
    };
  }
  const progress = Math.min(1, (s - schedule.warmup) / Math.max(1, schedule.total - schedule.warmup));
  const shown = rounded(progress);
  const final = rounded(base * 0.1);
  return {
    id: "lr",
    title: progress >= 1 ? "Learning rate, past the run's last step" : "Learning rate, decaying",
    rule: "lr = 0.1 × rate + 0.9 × rate × ½ (1 + cos(π × progress)), progress = (s − warmup_steps) / (steps − warmup_steps), at most 1",
    parts: [
      { value: final, label: "0.1 × rate" },
      " + ",
      { value: rounded(base * 0.9), label: "0.9 × rate" },
      " × ½ (1 + cos(π × ",
      { value: shown, label: progress >= 1 ? "progress (capped at 1)" : `progress, (${s} − ${schedule.warmup}) / (${schedule.total} − ${schedule.warmup})` },
      "))",
    ],
    result: rounded(final + rounded(base * 0.9) * 0.5 * (1 + Math.cos(Math.PI * shown))),
    reported,
  };
}

// ---------------------------------------------------------------- AdamW's update of one weight

/**
 * The update of one weight as a list of sums, each worked out from the rounded
 * numbers written in it, so that a calculator gives the same figures line by line.
 * Each later line uses the earlier lines' rounded results. `reported` is the server's
 * own value for the line (`update.arithmetic`), to compare with.
 *
 * The sums are PyTorch's AdamW for one weight: clip, the two running averages, their
 * bias correction, the step, the decoupled weight decay, and the new value.
 */
export function updateLines(update: OneStepUpdate, backward: { total_norm: number; clip_at: number; clipped: boolean }): SumLine[] {
  const reported = (label: string) => update.arithmetic.find((line) => line.label === label)?.value ?? null;
  const g = rounded(update.grad);
  const w = rounded(update.value);
  const lr = rounded(update.lr);
  const beta1 = rounded(update.beta1);
  const beta2 = rounded(update.beta2);
  const t = update.t;

  let clipping: SumLine;
  if (backward.clipped) {
    const limit = rounded(backward.clip_at);
    const total = rounded(backward.total_norm);
    clipping = {
      id: "clip",
      title: "Gradient after clipping",
      rule: "g = gradient × grad_clip / (total norm + 0.000001)",
      parts: [{ value: g, label: "gradient" }, " × ", { value: limit, label: "grad_clip" }, " / (", { value: total, label: "total norm" }, " + 0.000001)"],
      result: rounded((g * limit) / (total + 1e-6)),
      reported: reported("gradient after clipping"),
    };
  } else {
    clipping = {
      id: "clip",
      title: "Gradient after clipping",
      rule: backward.clip_at > 0 ? "g = gradient, since the total norm is within grad_clip" : "g = gradient, since clipping is switched off",
      parts: [{ value: g, label: "gradient" }],
      result: g,
      reported: reported("gradient after clipping"),
    };
  }
  const gc = clipping.result;

  const mBefore = rounded(update.m_before);
  const oneMinusBeta1 = rounded(1 - beta1);
  const m = rounded(beta1 * mBefore + oneMinusBeta1 * gc);
  const vBefore = rounded(update.v_before);
  const oneMinusBeta2 = rounded(1 - beta2);
  const v = rounded(beta2 * vBefore + oneMinusBeta2 * gc * gc);
  const mHat = rounded(m / (1 - beta1 ** t));
  const vHat = rounded(v / (1 - beta2 ** t));
  const eps = rounded(update.eps);
  const step = rounded((lr * mHat) / (Math.sqrt(vHat) + eps));
  const decay = rounded(update.weight_decay);
  const decayTerm = rounded(w * lr * decay);
  const newValue = rounded(w - decayTerm - step);

  return [
    clipping,
    {
      id: "m",
      title: "First moment, m",
      rule: "m = β1 × m before + (1 − β1) × g",
      parts: [{ value: beta1, label: "β1" }, " × ", ...after(mBefore, "m before"), " + ", ...after(oneMinusBeta1, "1 − β1"), " × ", ...after(gc, "g")],
      result: m,
      reported: reported("first moment"),
    },
    {
      id: "v",
      title: "Second moment, v",
      rule: "v = β2 × v before + (1 − β2) × g²",
      parts: [{ value: beta2, label: "β2" }, " × ", ...after(vBefore, "v before"), " + ", ...after(oneMinusBeta2, "1 − β2"), " × (", { value: gc, label: "g" }, ")²"],
      result: v,
      reported: reported("second moment"),
    },
    {
      id: "m_hat",
      title: "First moment, bias-corrected, m̂",
      rule: "m̂ = m / (1 − β1^t)",
      parts: [{ value: m, label: "m" }, " / (1 − ", ...after(beta1, "β1"), "^", ...after(t, "t, updates so far"), ")"],
      result: mHat,
      reported: reported("first moment, bias-corrected"),
    },
    {
      id: "v_hat",
      title: "Second moment, bias-corrected, v̂",
      rule: "v̂ = v / (1 − β2^t)",
      parts: [{ value: v, label: "v" }, " / (1 − ", ...after(beta2, "β2"), "^", ...after(t, "t"), ")"],
      result: vHat,
      reported: reported("second moment, bias-corrected"),
    },
    {
      id: "step",
      title: "Step",
      rule: "step = lr × m̂ / (√v̂ + ε)",
      parts: [{ value: lr, label: "lr" }, " × ", ...after(mHat, "m̂"), " / (√", ...after(vHat, "v̂"), " + ", ...after(eps, "ε"), ")"],
      result: step,
      reported: reported("step"),
    },
    {
      id: "decay",
      title: update.decayed ? "Weight decay" : "Weight decay (none for this parameter)",
      rule: "decay = w × lr × λ",
      parts: [{ value: w, label: "w" }, " × ", ...after(lr, "lr"), " × ", ...after(decay, "λ, weight decay")],
      result: decayTerm,
      reported: reported("weight decay"),
    },
    {
      id: "new",
      title: "New value",
      rule: "w after = w − decay − step",
      parts: [{ value: w, label: "w" }, " − ", ...after(decayTerm, "decay"), " − ", ...after(step, "step")],
      result: newValue,
      reported: reported("new value"),
    },
  ];
}

// ---------------------------------------------------------------- the gradients' sums

/**
 * Every sum the page writes out goes through a `SumLine`: its numbers rounded with
 * `rounded` and written with `written`, its result worked out from those rounded
 * numbers. So whatever a person checks with a calculator comes out as shown.
 */

/** The factor clipping multiplied every gradient by: `grad_clip / (total + 0.000001)`. */
export function clipFactorLine(backward: { total_norm: number; clip_at: number }): SumLine {
  const limit = rounded(backward.clip_at);
  const total = rounded(backward.total_norm);
  return {
    id: "clip_factor",
    title: "Clipping factor",
    rule: "factor = grad_clip / (total norm + 0.000001)",
    parts: [{ value: limit, label: "grad_clip" }, " / (", { value: total, label: "total norm" }, " + 0.000001)"],
    result: rounded(limit / (total + 1e-6)),
    reported: null,
  };
}

/**
 * The total gradient norm from the tensors' norms as the list writes them:
 * `√(n1² + n2² + …)`. The loop measures it from every gradient number itself, so it
 * can differ from this in the last figure (`reported`).
 */
export function totalNormLine(layers: { name: string; grad_norm: number | null }[], total: number): SumLine {
  const norms = layers.map((layer) => ({ value: rounded(layer.grad_norm ?? 0), label: layer.name }));
  const parts: (string | Operand)[] = ["√("];
  norms.forEach((norm, index) => parts.push(...(index === 0 ? [] : [" + "]), norm, "²"));
  parts.push(")");
  return {
    id: "total",
    title: "Total gradient norm",
    rule: "total = √(the sum of every tensor's norm, squared)",
    parts,
    result: rounded(Math.sqrt(norms.reduce((sum, norm) => sum + norm.value ** 2, 0))),
    reported: total,
  };
}

/**
 * How a sum's result compares with the model's own value, both as written: the same,
 * different only in the last figure shown, or different by more (with the size).
 */
export function agreement(shown: number, own: number): { kind: "same" | "last_figure" | "more"; difference: number } {
  const difference = Math.abs(shown - rounded(own));
  if (difference === 0) return { kind: "same", difference };
  // One unit in the last of `FIGURES` significant figures of the model's value.
  const unit = 10 ** (Math.floor(Math.log10(Math.abs(own) || 1)) - (FIGURES - 1));
  return { kind: difference <= unit * 1.0000001 ? "last_figure" : "more", difference };
}

// ---------------------------------------------------------------- the batch and its losses

/** The average of every position's loss in the windows shown. */
export function shownAverage(perPosition: number[][]): number {
  let sum = 0;
  let count = 0;
  for (const row of perPosition) for (const value of row) (sum += value), count++;
  return count > 0 ? sum / count : Number.NaN;
}

/** `√(Σ norm²)` over every tensor: the total the clipping compares with its limit. */
export function totalFromLayers(norms: (number | null)[]): number {
  return Math.sqrt(norms.reduce<number>((sum, norm) => sum + (norm ?? 0) ** 2, 0));
}

/** Each history row's step number in the run: the first is the start's step plus one. */
export function historyPoints(result: OneStepResult): { step: number; before: number; after: number }[] {
  const first = (result.from_step ?? 0) + 1;
  return result.history.map((row, k) => ({ step: first + k, before: row.loss_before, after: row.loss_after }));
}
