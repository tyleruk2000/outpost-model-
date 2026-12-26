import type { ErrorInfo } from "./errors";
import type { Token } from "./shared";

// ---------------------------------------------------------------- neurons

/** `GET /api/runs/{id}/neurons/status`, and the answer to a build: `inspect/neurons.py` `status`. */
export interface NeuronsStatus {
  state: "none" | "building" | "stopping" | "ready";
  /** While building: making the training text into token ids (`done`/`total` in characters), then reading windows. */
  phase: "preparing" | "scanning" | null;
  done: number;
  total: number;
  /** How many windows the index reads (known once the text is sampled). */
  windows: number;
  /** Why the last build of this step failed, if it did. */
  error: ErrorInfo | null;
  /** Once ready: each passage's length, the model's context, and a sentence when the passages are shorter. */
  window_tokens: number | null;
  context: number | null;
  window_note: string | null;
}

export interface NeuronLayer {
  run_id: string;
  step: number;
  layer: number;
  tokens: number;
  neurons: { neuron: number; fires: number; firing_rate: number }[];
}

export interface SplitSample {
  dataset_id: string;
  split: "train" | "val";
  text: string;
  truncated: boolean;
}

/** One signed token-score projection per unit of activation. */
export interface NeuronEffect {
  id: number;
  text: string;
  logit: number;
}

/** One passage that makes a neuron fire: a window of the training text. */
export interface NeuronExample {
  tokens: Token[];
  /** Where in the window it fired most. */
  position: number;
  /** The stored 32-bit peak rounded for display. */
  activation: number;
  /** Its activation at every position of the window (stored as described by `precision`, with a separate peak). */
  activations: number[];
}

/** `GET /api/runs/{id}/neurons`: `inspect/neurons.py` `neuron`. */
export interface NeuronResult {
  layer: number;
  neuron: number;
  step: number;
  /** The fraction of every position read where its activation was above 0. */
  firing_rate: number;
  never_fired: boolean;
  windows: number;
  window_tokens: number | null;
  context: number | null;
  window_note: string | null;
  precision: "half" | "mixed";
  examples: NeuronExample[];
  raises: NeuronEffect[];
  lowers: NeuronEffect[];
  effect_note: string;
}

/** `POST /api/runs/{id}/neurons/active` body: `inspect/routes.py` `ActiveNeuronsRequest`. */
export interface ActiveNeuronsRequest {
  step?: number | null;
  text?: string;
  ids?: number[];
  position?: number | null;
  layer: number;
}

/** `POST /api/runs/{id}/neurons/active` response: `inspect/neurons.py` `active`. */
export interface ActiveNeurons {
  tokens: Token[];
  position: number;
  layer: number;
  step: number;
  /** Whether the index is built (else no firing rates). */
  built: boolean;
  /** Most active first. */
  neurons: { neuron: number; activation: number; firing_rate: number | null }[];
}
