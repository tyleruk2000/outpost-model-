/**
 * Asking the model for a reply with `POST /api/chat`. Not a query: each reply is the
 * person's action, and the screen keeps what it answers. Nothing is stored on the
 * server; the conversation lives in the page. And the model's vocabulary, to show the
 * prompt's ids as the tokens they are.
 */

import { api, streamPost } from "../../api/client";
import type { ChatEvent, ChatMeasurement, ChatRequest, ChatStepEvent, DoneEvent, PromptContext, PromptEvent, ReplyGeneration, Token } from "../../api/types";

export interface ChatHandlers {
  /** The exact text the model was given, its token ids, and how it divides into parts against the model's context: always the stream's first event. */
  onPrompt: (prompt: string, ids: number[] | null, context: PromptContext | null, generation?: ReplyGeneration, measurement?: ChatMeasurement) => void;
  /** One step of generation, as it is made. */
  onStep: (step: ChatStepEvent) => void;
}

/**
 * Stream the model's reply to `body.messages`. Resolves with the final event (the
 * reply's text); rejects with the server's error, or with the abort when `signal`
 * stops it part-way. Every event before that has been delivered.
 */
export async function chat(body: ChatRequest, { onPrompt, onStep }: ChatHandlers, signal?: AbortSignal): Promise<DoneEvent | null> {
  let done: DoneEvent | null = null;
  await streamPost<ChatEvent>(
    "/api/chat",
    body,
    (event) => {
      // A server from before prompts carried ids, or their parts, sends none.
      if ("prompt" in event) onPrompt(event.prompt, event.ids ?? null, promptContext(event), event.generation, event.measurement);
      else if ("done" in event) done = event;
      else onStep(event);
    },
    { signal },
  );
  return done;
}

/** The context a prompt event describes, or null if it says nothing of it (a server from before it did). */
function promptContext(event: PromptEvent): PromptContext | null {
  const { segments, window, total, dropped } = event;
  if (segments === undefined || window === undefined || total === undefined || dropped === undefined) return null;
  return { segments, window, total, dropped };
}

/** Every token of the checkpoint's model, in id order (`GET /api/runs/{id}/vocab`): to show the prompt's ids, which come without their text. */
export function chatVocabQuery(runId: string, step: number) {
  return {
    queryKey: ["chat", "vocab", runId, step] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) => api.get<Token[]>(`/api/runs/${encodeURIComponent(runId)}/vocab?step=${step}`, { signal }),
    staleTime: Infinity,
  };
}
