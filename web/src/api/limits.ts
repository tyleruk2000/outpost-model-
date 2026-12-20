/**
 * The limits the server's routes enforce, read from `GET /api/limits`
 * (`server/modellab/limits_routes.py`), so no screen copies a number (lab-koq, lab-15p).
 */

import { useQuery } from "@tanstack/react-query";
import { api } from "./client";

/** A limit's number. A whole number beyond 2^53 − 1 comes as a decimal string, exact. */
export type LimitNumber = number | string;

/** One setting's allowed values, inclusive; `maximum` null: no maximum. */
export interface Limit {
  minimum: LimitNumber;
  maximum: LimitNumber | null;
  /** What the route uses when a request leaves the setting out; null: it depends on the model. */
  default: LimitNumber | null;
  whole: boolean;
}

/** The sampling settings of one kind of model (`server/modellab/generation_limits.py`). */
export interface GenerationLimits {
  temperature: Limit;
  /** 0 (or none) keeps every token. */
  top_k: Limit;
  seed: Limit;
  max_new_tokens: Limit;
  /** Temperatures below this are treated as 0; null where the sampler has no such rule. */
  greedy_below: number | null;
  /** A top-k at or above the vocabulary size keeps every token, so it is accepted. */
  top_k_beyond_vocabulary: boolean;
}

export interface KnowledgeLimits extends GenerationLimits {
  /** The reply limit when the lab's own GPT answers. */
  native_max_new_tokens: number;
  /** The context Ollama is asked to allocate, in tokens. */
  num_ctx: Limit;
}

/** The most a text field may hold, in UTF-8 bytes (and characters where both count). */
export interface TextLimit {
  bytes: number;
  characters: number | null;
}

/** A whole number from `minimum` to `maximum`; `suggested`: what the form offers first (the route has no default). */
export interface CountLimit {
  minimum: number;
  maximum: number;
  suggested: number | null;
}

export interface Limits {
  generation: {
    gpt: GenerationLimits;
    microscope_sample: GenerationLimits;
    ngram: GenerationLimits;
    ollama: GenerationLimits;
    knowledge: KnowledgeLimits;
  };
  text: {
    prompt: TextLimit;
    ngram_prompt: TextLimit;
    knowledge_question: TextLimit;
    gpt2_compare_prompt: TextLimit;
    encoder_text: TextLimit;
    embeddings_lookup: TextLimit;
    tokeniser_text: TextLimit;
    dataset_name: TextLimit;
    training_lesson_prompt: TextLimit;
    pasted_text: TextLimit;
    pasted_title: TextLimit;
    zim_title: TextLimit;
  };
  /** How many ZIM articles a dataset source may ask for (`server/modellab/datasets/limits.py`). */
  datasets: {
    zim_article_count: CountLimit;
    zim_title_count: CountLimit;
    /** The most one uploaded file may hold, in bytes (`POST /api/uploads`). */
    upload_file_bytes: number;
  };
}

export const limitsQuery = {
  queryKey: ["limits"] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<Limits>("/api/limits", { signal }),
  // The same for as long as this server runs.
  staleTime: Infinity,
};

/** The server's limits; loading, error and data as any query. */
export function useLimits() {
  return useQuery(limitsQuery);
}
