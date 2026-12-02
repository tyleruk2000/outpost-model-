import { ApiError } from "../../api/client";
import type { ChatRequest } from "../../api/types";
import type { Reply, ReplyStatus } from "./conversation";
import { chat } from "./queries";

export type PreparedChatRequest = ChatRequest & Required<Pick<ChatRequest, "seed" | "max_new_tokens">>;
export type ReplyChange = (reply: Reply) => Reply;

export function pendingReply(request: PreparedChatRequest): Reply {
  return {
    status: "streaming",
    prompt: null,
    promptIds: null,
    context: null,
    steps: [],
    text: null,
    ids: null,
    seed: request.seed,
    maxNewTokens: request.max_new_tokens,
    ...(request.measure_inference ? { measureRequested: true } : {}),
    error: null,
  };
}

/** Keep what arrived even when the reply ended early. The caller owns which reply receives the changes. */
export async function streamReply(request: PreparedChatRequest, signal: AbortSignal, patch: (change: ReplyChange) => void): Promise<ReplyStatus> {
  try {
    signal.throwIfAborted();
    const done = await chat(request, {
      onPrompt: (prompt, promptIds, context, generation, measurement) => {
        if (!signal.aborted) patch(current => ({ ...current, prompt, promptIds, context, generation, measurement }));
      },
      onStep: ({ reply_prefix, measurement, ...step }) => {
        if (!signal.aborted) patch(current => ({ ...current, steps: [...current.steps, step],
          ...(typeof reply_prefix === "string" ? { text: reply_prefix, canonicalPrefix: true } : {}),
          ...(measurement ? { measurement } : {}) }));
      },
    }, signal);
    signal.throwIfAborted();
    if (!done) throw new ApiError({
      status: 200, code: "generation_failed", message: "The reply ended before the server finished it.",
      hint: "Try again. If it happens again, the lab’s log in the terminal has the details.",
    });
    patch(current => ({ ...current, status: "done", text: done.text, stopReason: done.stop_reason,
      ids: done.ids ?? null, measurement: done.measurement ?? current.measurement }));
    return "done";
  } catch (error: unknown) {
    if (signal.aborted) {
      patch(current => ({ ...current, status: "stopped" }));
      return "stopped";
    }
    patch(current => ({ ...current, status: "failed", error }));
    return "failed";
  }
}
