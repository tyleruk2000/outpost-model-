import type { Token } from "./shared";

// ---------------------------------------------------------------- one step (training/one_step.py)

/** Which weight's update to write out: the one with the largest gradient, or a parameter's name and an index into it. */
export type OneStepWeight = "largest" | { parameter: string; index: number[] };

/** `POST /api/runs/{id}/one-step` body: `training/routes.py` `OneStep`. */
export interface OneStepRequest {
  /** A full checkpoint's step; null for the fresh weights a new run starts from. */
  step: number | null;
  /** null: the batches the run itself would draw next; a number: step k's batch from a generator seeded `seed + k`. */
  seed: number | null;
  /** How many steps to take, 1 to 20; the last is reported in full. */
  steps: number;
  weight: OneStepWeight;
}

/** One window of the batch: the inputs, and the targets one token further on. */
export interface OneStepWindow {
  inputs: Token[];
  targets: Token[];
}

/** One parameter tensor's gradient, before clipping. */
export interface OneStepLayer {
  name: string;
  grad_norm: number | null;
  /** Said of the token table when the output projection shares it. */
  note: string | null;
}

/** One line of the written-out sum, as the server words it. */
export interface OneStepLine {
  label: string;
  expression: string;
  value: number;
}

/** AdamW's update of one weight at the step reported: `one_step.py` `_update`. */
export interface OneStepUpdate {
  parameter: string;
  index: number[];
  value: number;
  grad: number;
  grad_after_clip: number;
  m_before: number;
  v_before: number;
  m: number;
  v: number;
  m_hat: number;
  v_hat: number;
  beta1: number;
  beta2: number;
  eps: number;
  /** How many updates the weight has had, this one included. */
  t: number;
  lr: number;
  weight_decay: number;
  decayed: boolean;
  step_size: number;
  new_value: number;
  arithmetic: OneStepLine[];
}

/** The loss on one step's batch before and after its update, measured with dropout off. */
export interface OneStepLosses {
  loss_before: number;
  loss_after: number;
}

export interface OneStepParameter {
  name: string;
  shape: number[];
  decayed: boolean;
}

/** `POST /api/runs/{id}/one-step`: `one_step.py` `one_step`. */
export interface OneStepResult {
  run_id: string;
  from_step: number | null;
  /** The reported step's number in the run. */
  step: number;
  seed: number | null;
  steps: number;
  dropout: number;
  /** False when a training run may have drawn from the same random generator meanwhile (dropout only). */
  deterministic: boolean;
  note: string | null;
  batch_size: number;
  parameters: OneStepParameter[];
  /** Up to four windows of the batch. */
  batch: OneStepWindow[];
  forward: { loss: number; per_position: number[][] };
  backward: { layers: OneStepLayer[]; total_norm: number; clip_at: number; clipped: boolean };
  update: OneStepUpdate;
  after: OneStepLosses;
  history: OneStepLosses[];
}
