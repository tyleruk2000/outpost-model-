import type { Token } from "./shared";

// ---------------------------------------------------------------- surprise

/** `POST /api/inspect/surprise` body: `inspect/routes.py` `SurpriseRequest`. */
export interface SurpriseRequest {
  run_id: string;
  step?: number | null;
  /** The text, as text or as token ids (exactly one). */
  text?: string;
  ids?: number[];
  /** The checkpoint to compare with: `run2` (left out for the same run) at `step2` (left out for its latest). */
  step2?: number | null;
  run2?: string | null;
}

/** One token's surprise: `inspect/surprise.py` `surprise`. The first token has nothing to predict it from, so null for all but `token` and `context`. */
export interface SurpriseToken {
  token: Token;
  /** −ln of `prob`, in nats, to 4 places. */
  loss: number | null;
  /** The probability the model gave this token, to 6 significant figures. */
  prob: number | null;
  /** Where this token came in the model's list of guesses (1 for its top guess). */
  rank: number | null;
  /** The model's top guess. */
  expected: Token | null;
  /** How many tokens before this one the model saw. */
  context: number;
}

/** `POST /api/inspect/surprise` response: `inspect/surprise.py` `score_text`. */
export interface SurpriseResult {
  tokens: SurpriseToken[];
  /** The indexes of the tokeniser's unknown token. */
  unknown: number[];
  mean_loss: number | null;
  /** e to the mean loss. */
  perplexity: number | null;
  /** ln V: the loss of a guess spread evenly over the vocabulary. */
  uniform_loss: number;
  /** How many windows of the context the text was read in. */
  windows: number;
  stride: number;
  /** Always false: the whole text is read, in windows. */
  truncated: boolean;
  /** The second checkpoint's surprise on the same tokens, or null with no comparison. */
  second: SurpriseToken[] | null;
  second_mean_loss: number | null;
  second_windows: number | null;
  second_stride: number | null;
  /** How the two were checked to read the same tokens: by tokeniser, or only by vocabulary size. */
  second_compared_by: "tokeniser" | "vocab_size" | null;
  /** Whether the two models have the same context, so read the text in the same windows. */
  same_windows: boolean | null;
  /** The second's mean loss less the first's. */
  difference_mean: number | null;
}
