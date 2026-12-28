import type { AblationRequest } from "./inspection";
import type { Token } from "./shared";
import type { TraceStepId } from "./sources";

// ---------------------------------------------------------------- the timeline (inspect/timeline.py)

/**
 * What every timeline response says about the steps: those the whole timeline covers
 * (`all_steps`, at most 60, thinned evenly), those this response answers (`steps`, at
 * most 12), those it could not open (`missing`), and of those, the ones whose file was
 * there but could not be read (`unreadable`).
 */
export interface TimelineSteps {
  steps: number[];
  all_steps: number[];
  missing: number[];
  unreadable: number[];
}

/** `POST /api/runs/{id}/timeline/attention` body: `inspect/routes.py` `TimelineAttentionRequest`. */
export interface TimelineAttentionRequest {
  text?: string;
  ids?: number[];
  /** null: the last token. */
  position?: number | null;
  layer: number;
  head: number;
  /** At most 12; null for the timeline's first 12. */
  steps?: number[] | null;
}

/** `POST /api/runs/{id}/timeline/attention` response: `inspect/timeline.py` `attention`. */
export interface TimelineAttention extends TimelineSteps {
  tokens: Token[];
  position: number;
  truncated: boolean;
  unknown: number[];
  layer: number;
  head: number;
  /** rows[k] (T,): token `position` looking at each token at `steps[k]`; summing to 1. */
  rows: number[][];
  /** Each row's entropy in nats. */
  entropy: number[];
  /** The number of positions included in the attention reference. */
  visible_positions: number;
  /** Natural log of visible_positions. */
  uniform_entropy: number;
}

/** `GET /api/runs/{id}/timeline/vocab-map?steps=&reference_step=` response: `inspect/timeline.py` `vocab_map`. */
export interface TimelineVocabMap extends TimelineSteps {
  /** frames[k]: one point per token of `tokens`, at `steps[k]`, turned to match the reference step's map. */
  frames: { id: number; x: number; y: number }[][];
  /** The share of each step's embeddings' spread its two axes show together. */
  explained: number[];
  /** |X R - Ref|^2 / |Ref|^2: 0 is a perfect match; null when the reference has no spread. */
  fit: (number | null)[];
  tokens: Token[];
  shown: number;
  of: number;
  chosen_by: "all" | "first";
  reference_step: number;
}

/** `POST /api/runs/{id}/timeline/surprise` body: `inspect/routes.py` `TimelineSurpriseRequest`. */
export interface TimelineSurpriseRequest {
  text?: string;
  ids?: number[];
  steps?: number[] | null;
}

/** `POST /api/runs/{id}/timeline/surprise` response: `inspect/timeline.py` `surprise`. */
export interface TimelineSurprise extends TimelineSteps {
  tokens: Token[];
  unknown: number[];
  /** ln V. */
  uniform_loss: number;
  mean_loss: (number | null)[];
  /** losses[k][i]: token i's loss at `steps[k]`; null for the first token. */
  losses: (number | null)[][];
}

/** `POST /api/runs/{id}/timeline/chances` body: `inspect/routes.py` `TimelineChancesRequest`. */
export interface TimelineChancesRequest {
  text?: string;
  ids?: number[];
  /** null: the last token. */
  position?: number | null;
  /** null: the likeliest five at the first step answered. */
  candidates?: number[] | null;
  steps?: number[] | null;
}

/** `POST /api/runs/{id}/timeline/chances` response: `inspect/timeline.py` `chances`. */
export interface TimelineChances extends TimelineSteps {
  tokens: Token[];
  position: number;
  truncated: boolean;
  unknown: number[];
  candidates: number[];
  candidate_tokens: Token[];
  /** chances[k][c]: candidate c's chance at `steps[k]`, after a softmax over the whole vocabulary. */
  chances: number[][];
  /** others[k]: every other token's share at `steps[k]`. */
  others: number[];
}

/** `snippets/templates.py` `TEMPLATES`: the "Reproduce this in Python" programs, one per kind of panel. */
export type SnippetName =
  | "tokens"
  | "embeddings"
  | "neighbours"
  | "vocab_map"
  | "attention_row"
  | "attention_grid"
  | "logit_lens"
  | "odds"
  | "ablation"
  | "attribution"
  | "surprise"
  | "neuron"
  | "neuron_calculation"
  | "trace_step"
  | "generate"
  | "one_step"
  | "loss_curve"
  | "timeline"
  | "timeline_map"
  | "saved_sample"
  | "patch";

/**
 * `POST /api/snippets/{name}` body: `snippets/routes.py` `SnippetRequest`, a panel's
 * current state. Only the fields a snippet uses matter to it; unknown fields are refused.
 */
export interface SnippetRequest {
  run_id: string;
  /** Omit (or null) for the latest; for `one_step`, 0 or null is the fresh weights. */
  step?: number | null;
  /** The prompt, as text or as token ids (exactly one), except for `one_step` and `loss_curve`. */
  text?: string;
  ids?: number[];
  /** Omit (or null) for the last token. */
  position?: number | null;
  layer?: number;
  head?: number;
  temperature?: number;
  top_k?: number | null;
  /** Attribution's candidate; null for the likeliest. */
  candidate?: number | null;
  measure?: "logit" | "logit_minus_mean";
  selected?: number | null;
  run2?: string;
  step2?: number | null;
  ablation?: AblationRequest;
  /** "Swap one activation": one cell of a patching map (`PatchSite`); `layer` and `head` say where. */
  patch?: { corrupted_ids: number[]; answers: number[]; kind: "resid" | "attn" | "mlp" | "head"; positions: number[] };
  seed?: number | null;
  /** The Walkthrough's step. */
  operation?: TraceStepId;
  neuron?: number | null;
  /** How many tokens Step through wrote. */
  new_tokens?: number;
  /** Whether the first draw actually used the cache. A sliding context drops it thereafter. */
  use_cache?: boolean;
  /** The fixed reference returned for this timeline map. */
  reference_step?: number;
  /** Step through's forced tokens: step index -> token id. */
  forced?: Record<number, number>;
  /** How many steps One step took. */
  train_steps?: number;
  weight?: { parameter: string; index: number[] };
  /** The timeline's steps (at most 12). */
  steps?: number[];
}

/** `POST /api/snippets/{name}` response. */
export interface Snippet {
  name: SnippetName;
  /** The program: run it in the repository's `server` folder with `uv run python`. */
  code: string;
  /** What it prints, in a sentence. */
  expects: string;
}
