/**
 * Asking the model for a reply with `POST /api/chat`. Not a query: each reply is the
 * person's action, and the screen keeps what it answers. Nothing is stored on the
 * server; the conversation lives in the page.
 */

import { streamPost } from "../../api/client";
import type { ChatEvent, ChatRequest, DoneEvent, GenStep } from "../../api/types";

export interface ChatHandlers {
  /** The exact text the model was given, and its token ids: always the stream's first event. */
  onPrompt: (prompt: string, ids: number[] | null) => void;
  /** One step of generation, as it is made. */
  onStep: (step: GenStep) => void;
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
      // A server from before prompts carried ids sends none.
      if ("prompt" in event) onPrompt(event.prompt, event.ids ?? null);
      else if ("done" in event) done = event;
      else onStep(event);
    },
    { signal },
  );
  return done;
}
