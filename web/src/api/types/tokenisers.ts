import type { ErrorInfo } from "./errors";
import type { Token } from "./shared";

// ---------------------------------------------------------------- tokenisers

export type TokeniserType = "char" | "word" | "bpe";
export type TokeniserStatus = "ready" | "training" | "failed";

/** `tokenisers/store.py` `TokeniserInfo`: `GET /api/tokenisers`, `GET /api/tokenisers/{id}`. */
export interface TokeniserInfo {
  id: string;
  type: TokeniserType | (string & {});
  dataset_id: string;
  vocab_size: number;
  status: TokeniserStatus;
  created_at: string;
  /** Why training failed, when the status is "failed". */
  error: ErrorInfo | null;
  has_fitting_input?: true;
  fitting_input_private?: true;
  /** The mark of a tokeniser a control lab sent to this machine (`tokenisers/received_mark.py`), or null. */
  received_from?: { controller: string; controller_name: string; at: string; tokeniser: string; train: string; validation: string } | null;
}

/** `POST /api/tokenisers`. `vocab_size` is for byte-pair and whole-word (1,024 if left out). */
export interface NewTokeniser {
  dataset_id: string;
  type: TokeniserType;
  vocab_size?: number | null;
}

/** One learned merge: `tokenisers/bpe.py` `Merge`. `GET /api/tokenisers/{id}/merges`. */
export interface Merge {
  index: number;
  left: Token;
  right: Token;
  new: Token;
  /** How often the pair occurred when it was chosen. */
  count: number;
}

/** `POST /api/tokenisers/{id}/encode` body. */
export interface EncodeRequest {
  text: string;
}

/** `POST /api/tokenisers/{id}/encode` response. `unknown` indexes into `tokens`. */
export interface EncodeResult {
  tokens: Token[];
  unknown: number[];
  /** Whole-word input spans in Unicode code points, with the end excluded. */
  spans?: { start: number; end: number }[];
}
