import type { ArchInfo, Candidate, Token } from "./shared";

// ---------------------------------------------------------------- inspection

export type InspectPart = "embeddings" | "attention_row" | "attention_layer" | "layers" | "odds";

/** `POST /api/inspect` body: `inspect/routes.py` `InspectRequest`. */
export interface InspectRequest {
  run_id: string;
  /** Omit (or null) for the latest checkpoint. */
  step?: number | null;
  /** The prompt as text, or as token `ids` used as they are: exactly one of the two. */
  text?: string;
  ids?: number[];
  /** Omit (or null) for the last token. */
  position?: number | null;
  parts?: InspectPart[];
  layer?: number;
  head?: number;
  temperature?: number;
  top_k?: number | null;
  /** Parts of the model to switch off; omit for the whole model. */
  ablation?: AblationRequest;
}

/**
 * One part to switch off, as a request names it: `inspect/routes.py` `SwitchedOff`.
 * Layers and heads count from 0. A block is its heads, its attention bias and its MLP.
 */
export type SwitchedOff = { kind: "head"; layer: number; head: number } | { kind: "mlp"; layer: number } | { kind: "block"; layer: number };

/** What replaces a switched-off part: zeros, or its average output over the prompt. */
export type AblationMode = "zero" | "mean";

/** `inspect/routes.py` `AblationRequest`: at most 200 components. */
export interface AblationRequest {
  components: SwitchedOff[];
  mode: AblationMode;
}

/** One part as the server switched it off, blocks expanded: `model/edits.py` `Component`. */
export interface AppliedComponent {
  kind: "head" | "mlp" | "attn_bias";
  layer: number;
  head: number | null;
}

/** The ablation as the server understood it: `inspect/service.py` `switch_off`. */
export interface AblationEcho {
  mode: AblationMode;
  /** Each part once, in the order first named, blocks expanded into their heads, attention bias and MLP. */
  components: AppliedComponent[];
  count: number;
  /** In a sentence, what the mode puts in place of each part. */
  note: string;
}

/** `POST /api/inspect/attribution` body: `inspect/routes.py` `AttributionRequest`. */
export interface AttributionRequest {
  run_id: string;
  step?: number | null;
  text?: string;
  ids?: number[];
  /** Omit (or null) for the last token. */
  position?: number | null;
  /** The token id to split the score of; omit for the model's likeliest next token. */
  candidate?: number | null;
  compare?: boolean;
}

/** A part of the model as attribution names it: the embeddings, or one layer's head, attention bias or MLP. */
export interface AttributedComponent {
  kind: "embed" | "head" | "attn_bias" | "mlp";
  layer: number | null;
  head: number | null;
}

export interface Contribution {
  component: AttributedComponent;
  /** Its direct push on the candidate's score (logit). */
  logit: number;
  /** That push less the part's average push over the whole vocabulary: what changes probabilities. */
  logit_minus_mean: number;
}

/** One candidate's score split by part: `inspect/attribution.py` `_breakdown`. */
export interface AttributionBreakdown {
  candidate: Token;
  /** Its real score. */
  logit: number;
  prob: number;
  /** The contributions plus `bias`: equals `logit` to within rounding. */
  sum: number;
  /** The final layer norm's bias through the unembedding. */
  bias: number;
  contributions: Contribution[];
}

/** `POST /api/inspect/attribution` response: `inspect/attribution.py` `attribute`. */
export interface AttributionResult extends AttributionBreakdown {
  tokens: Token[];
  truncated: boolean;
  position: number;
  /** What these numbers leave out, in the server's words. */
  approximation: string;
  runner_up: AttributionBreakdown | null;
}

export interface InspectEmbeddings {
  /** (T, C) each. */
  token: number[][];
  /** Null for a model with no learned position table (it encodes position another way, or not at all). */
  position: number[][] | null;
  /** Token plus position; null with no position table, where the token vectors enter block 1 as they are. */
  sum: number[][] | null;
}

/** Where the final answer stands at one stage of the logit lens. */
export interface AnswerStage {
  /** 1 for the stage's top guess. */
  rank: number;
  prob: number;
}

export interface InspectLayers {
  /** (L + 1, T): the residual stream's length after the embeddings and after each block. */
  resid_norm: number[][];
  /** L + 1 lists of the top 5 guesses at the chosen position. */
  lens: Candidate[][];
  /** The model's final top token at the chosen position, and its rank and probability at each of the L + 1 stages. */
  answer: { token: Token; trace: AnswerStage[] };
}

export interface InspectOdds {
  /** The model's own probabilities. */
  raw: Candidate[];
  /** After temperature and top-k. */
  adjusted: Candidate[];
  /** With parts switched off: the whole model's own probabilities, to set beside `raw`. */
  baseline?: Candidate[];
}

/** `POST /api/inspect` response: `inspect/service.py` `inspect`. Parts are present only when asked for. */
export interface InspectResult {
  tokens: Token[];
  arch: ArchInfo;
  /** The prompt was longer than the context and was cut to its last tokens. */
  truncated: boolean;
  /** Indexes into `tokens` of the unknown token. */
  unknown: number[];
  position: number;
  embeddings?: InspectEmbeddings;
  /** (L, H, T): the chosen token's attention in every head of every layer. */
  attention_row?: number[][][];
  /** (T, T): one head's whole pattern. */
  attention_layer?: number[][];
  layers?: InspectLayers;
  odds?: InspectOdds;
  /** With parts switched off: what was switched off, as the server applied it. */
  ablation?: AblationEcho;
}

/** `GET /api/runs/{id}/vocab-map?step=`: one point per token. */
export interface VocabPoint {
  id: number;
  text: string;
  x: number;
  y: number;
}

/** `POST /api/runs/{id}/neighbours` body. `k` above 50 is cut to 50. */
export interface NeighboursRequest {
  step?: number | null;
  token_id: number;
  k?: number;
}

/** `POST /api/runs/{id}/neighbours` response row, most similar first. */
export interface Neighbour {
  id: number;
  text: string;
  /** Cosine similarity, from -1 to 1. */
  similarity: number;
}
