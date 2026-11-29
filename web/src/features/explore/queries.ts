/**
 * Explore's queries. Each panel asks `/api/inspect` for only the part it shows, keyed
 * by exactly the inputs that change its answer: the embeddings and a head's whole
 * pattern do not depend on the chosen token, so choosing another token does not
 * fetch them again. A checkpoint never changes, so nothing here goes stale.
 *
 * Keys start with "explore"; run events refresh `["runs"]`, which these are not
 * under, since what a saved checkpoint answers never changes.
 */

import { api, streamPost } from "../../api/client";
import type {
  AblationRequest,
  AttributionRequest,
  AttributionResult,
  DoneEvent,
  GenerateEvent,
  GenerateRequest,
  GenStep,
  InspectPart,
  InspectRequest,
  InspectResult,
  Neighbour,
  Token,
  TraceRequest,
  TraceResult,
  VocabPoint,
} from "../../api/types";
import { formatOff } from "./ablation";

type Signal = { signal: AbortSignal };

/** The prompt, on one checkpoint of one run: what every panel's question starts from. */
export interface PromptInputs {
  runId: string;
  step: number;
  /** The prompt as text: what is sent unless `ids` are given. */
  text: string;
  /**
   * The prompt as token ids, sent instead of the text and used as they are: tokens a
   * model generated, which the text would not always encode back to.
   */
  ids?: number[];
}

function inspect(inputs: PromptInputs, parts: InspectPart[], extra: Partial<InspectRequest>, signal: AbortSignal): Promise<InspectResult> {
  const prompt = inputs.ids ? { ids: inputs.ids } : { text: inputs.text };
  const body: InspectRequest = { run_id: inputs.runId, step: inputs.step, ...prompt, parts, ...extra };
  return api.post<InspectResult>("/api/inspect", body, { signal });
}

function base(inputs: PromptInputs) {
  const prompt = inputs.ids ? `ids:${inputs.ids.join(",")}` : inputs.text;
  return ["explore", "inspect", inputs.runId, inputs.step, prompt] as const;
}

/** The tokens and the model's shape: no parts, so the cheapest forward pass. */
export function promptQuery(inputs: PromptInputs) {
  return {
    queryKey: [...base(inputs), "tokens"] as const,
    queryFn: ({ signal }: Signal) => inspect(inputs, [], {}, signal),
    staleTime: Infinity,
  };
}

/** Every token's token, position and summed vectors: (T, C) each, fetched once per prompt. */
export function embeddingsQuery(inputs: PromptInputs) {
  return {
    queryKey: [...base(inputs), "embeddings"] as const,
    queryFn: ({ signal }: Signal) => inspect(inputs, ["embeddings"], {}, signal),
    staleTime: Infinity,
  };
}

/** The chosen token's attention in every head of every layer: (L, H, T). */
export function attentionRowQuery(inputs: PromptInputs, position: number) {
  return {
    queryKey: [...base(inputs), "attention_row", position] as const,
    queryFn: ({ signal }: Signal) => inspect(inputs, ["attention_row"], { position }, signal),
    staleTime: Infinity,
  };
}

/** One head's whole pattern: (T, T), the same whichever token is chosen. */
export function attentionLayerQuery(inputs: PromptInputs, layer: number, head: number) {
  return {
    queryKey: [...base(inputs), "attention_layer", layer, head] as const,
    queryFn: ({ signal }: Signal) => inspect(inputs, ["attention_layer"], { layer, head }, signal),
    staleTime: Infinity,
  };
}

/** The residual stream's size at every stage, and the logit lens at the chosen token. */
export function layersQuery(inputs: PromptInputs, position: number) {
  return {
    queryKey: [...base(inputs), "layers", position] as const,
    queryFn: ({ signal }: Signal) => inspect(inputs, ["layers"], { position }, signal),
    staleTime: Infinity,
  };
}

/** The odds, with the settings they were asked for: a view kept on screen while new odds load must describe its own settings. */
export interface OddsAnswer {
  result: InspectResult;
  temperature: number;
  topK: number | null;
}

/** What is switched off, as part of a query key: "whole" for the whole model. */
export function ablationKey(ablation: AblationRequest | null): string {
  return ablation ? `${ablation.mode}:${formatOff(ablation.components)}` : "whole";
}

/**
 * The next-token candidates at the chosen token, raw and after temperature and top-k.
 * With an `ablation`, from the model with those parts switched off, with the whole
 * model's own odds as `baseline` and what was switched off as the result's `ablation`.
 */
export function oddsQuery(inputs: PromptInputs, position: number, temperature: number, topK: number | null, ablation: AblationRequest | null = null) {
  return {
    queryKey: [...base(inputs), "odds", position, temperature, topK, ablationKey(ablation)] as const,
    queryFn: async ({ signal }: Signal): Promise<OddsAnswer> => ({
      result: await inspect(inputs, ["odds"], { position, temperature, top_k: topK, ...(ablation ? { ablation } : {}) }, signal),
      temperature,
      topK,
    }),
    staleTime: Infinity,
  };
}

/**
 * How much each part of the whole model pushed `candidate`'s score at `position` (null:
 * the likeliest token there), sent as the panels' token ids or text.
 */
export function attributionQuery(inputs: PromptInputs, position: number, candidate: number | null) {
  return {
    queryKey: [...base(inputs), "attribution", position, candidate] as const,
    queryFn: ({ signal }: Signal) => {
      const prompt = inputs.ids ? { ids: inputs.ids } : { text: inputs.text };
      const body: AttributionRequest = { run_id: inputs.runId, step: inputs.step, ...prompt, position, candidate };
      return api.post<AttributionResult>("/api/inspect/attribution", body, { signal });
    },
    staleTime: Infinity,
  };
}

/**
 * The Walkthrough's trace: every operation of the forward pass for the token at
 * `position`, with head `head` in attention. Sent as the panels' token ids (already
 * cut to the context), so exactly one request is made for each checkpoint, prompt,
 * token and head.
 */
export function traceQuery(runId: string, step: number, ids: number[], position: number, head: number) {
  return {
    queryKey: ["explore", "trace", runId, step, ids.join(","), position, head] as const,
    queryFn: ({ signal }: Signal) => {
      const body: TraceRequest = { run_id: runId, step, ids, position, head };
      return api.post<TraceResult>("/api/inspect/trace", body, { signal });
    },
    staleTime: Infinity,
  };
}

function runPath(runId: string): string {
  return `/api/runs/${encodeURIComponent(runId)}`;
}

/** Every vocabulary token as a point in 2-D, at one checkpoint. */
export function vocabMapQuery(runId: string, step: number) {
  return {
    queryKey: ["explore", "vocab-map", runId, step] as const,
    queryFn: ({ signal }: Signal) => api.get<VocabPoint[]>(`${runPath(runId)}/vocab-map?step=${step}`, { signal }),
    staleTime: Infinity,
  };
}

export const NEIGHBOURS = 10;

/** The tokens whose embeddings point most nearly the same way as `tokenId`'s. */
export function neighboursQuery(runId: string, step: number, tokenId: number) {
  return {
    queryKey: ["explore", "neighbours", runId, step, tokenId] as const,
    queryFn: ({ signal }: Signal) => api.post<Neighbour[]>(`${runPath(runId)}/neighbours`, { step, token_id: tokenId, k: NEIGHBOURS }, { signal }),
    staleTime: Infinity,
  };
}

/**
 * Continue a text with `POST /api/generate`, calling `onStep` with each step as it
 * streams in. Resolves with the final event; rejects with the server's error, or
 * with the abort when `signal` stops it part-way (the steps before it have been
 * delivered). Not a query: each call is the person's action, and its answer is
 * kept by the screen that asked.
 */
export async function generate(body: GenerateRequest, onStep: (step: GenStep) => void, signal?: AbortSignal): Promise<DoneEvent | null> {
  let done: DoneEvent | null = null;
  await streamPost<GenerateEvent>(
    "/api/generate",
    body,
    (event) => {
      if ("done" in event) done = event;
      else onStep(event);
    },
    { signal },
  );
  return done;
}

/**
 * Every token of `text`, as the run's own model cuts it (`POST /api/runs/{id}/encode`,
 * through the model's adapter, so a kind with a tokeniser of its own works too): the
 * whole prompt, where inspection keeps only the last `block_size`.
 */
export function encodeQuery(runId: string, step: number, text: string) {
  return {
    queryKey: ["explore", "encode", runId, step, text] as const,
    queryFn: ({ signal }: Signal) => api.post<{ tokens: Token[]; unknown: number[] }>(`${runPath(runId)}/encode`, { text, step }, { signal }),
    staleTime: Infinity,
  };
}

/** Every token of the run's own model, in id order (`GET /api/runs/{id}/vocab`): for naming ids given without their text. */
export function vocabQuery(runId: string, step: number) {
  return {
    queryKey: ["explore", "vocab", runId, step] as const,
    queryFn: ({ signal }: Signal) => api.get<Token[]>(`${runPath(runId)}/vocab?step=${step}`, { signal }),
    staleTime: Infinity,
  };
}
