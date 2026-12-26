// ---------------------------------------------------------------- shared

/** One token: `tokenisers/base.py` `Token`. */
export interface Token {
  id: number;
  text: string;
}

/** One possible next token: `model/sampling.py` `Candidate`. */
export interface Candidate {
  id: number;
  text: string;
  /** The raw score straight out of the model. */
  logit: number;
  /** Its probability (after temperature and top-k, in a generation step). */
  prob: number;
}

/** A trained model's shape: `kinds/base.py` `ArchInfo`. */
export interface ArchInfo {
  kind: string;
  n_layer: number;
  n_head: number;
  n_embd: number;
  block_size: number;
  vocab_size: number;
  parameters: number;
  /** The optional views this model offers: its kind's, less any its build rules out. */
  abilities: Ability[];
  /** Each of the kind's abilities this model does not offer, with why, as a sentence to show in its place. */
  unavailable: Partial<Record<Ability, string>>;
  /** Whether each block has an MLP (a GPT can be built without). */
  has_mlp: boolean;
  mlp_width?: number;
  has_causal_mask?: boolean;
  has_position_embeddings?: boolean;
}

/** The optional views a kind may offer: `kinds/base.py` `ABILITIES`. */
export type Ability = "surprise" | "components" | "neurons" | "timeline" | "walkthrough" | "one_step" | (string & {});

/** One turn of the generation loop: `model/sampling.py` `GenStep`. */
export interface GenStep {
  /** The sampling evidence retained by an opted-in local Chat reply. */
  sampling_evidence?: {
    point: number; lower: number; upper: number; sampled_id: number; forced: boolean; logit: number; base_prob: number; prob: number;
    /** Full-distribution probability outside the recorded candidate IDs, before and after settings. */
    base_omitted_mass?: number;
    omitted_mass?: number;
  };
  /** 0 for the first new token. */
  index: number;
  token: Token;
  /** The likeliest tokens, most likely first (up to 20). */
  candidates: Candidate[];
  ms: number;
  cache_used: boolean;
  /** Present when generation was asked to switch off parts, including a stopped stream. */
  ablated?: boolean;
  computed_positions: number;
  reused_positions: number;
}
