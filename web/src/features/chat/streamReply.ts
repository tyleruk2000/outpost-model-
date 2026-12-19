import { ApiError } from "../../api/client";
import type { ChatRequest } from "../../api/types";
import { MAX_RECORDED_PREFIX_UNITS, type Reply, type ReplyStatus } from "./conversation";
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
  let prefixUnits = 0;
  try {
    signal.throwIfAborted();
    const done = await chat(request, {
      onPrompt: (prompt, promptIds, context, generation, measurement, limit) => {
        if (!signal.aborted) patch(current => ({ ...current, prompt, promptIds, context, generation, measurement,
          ...(limit ? { maxNewTokens: limit.maxNewTokens, loweredFrom: limit.loweredFrom } : {}) }));
      },
      onStep: ({ reply_prefix, measurement, ...step }) => {
        if (signal.aborted) return;
        const prefix = typeof reply_prefix === "string" ? reply_prefix : undefined;
        prefixUnits += prefix?.length ?? 0;
        const recorded = prefix !== undefined && prefixUnits <= MAX_RECORDED_PREFIX_UNITS
          ? { ...step, reply_prefix: prefix } : step;
        patch(current => ({ ...current, steps: [...current.steps, recorded],
          ...(prefix !== undefined ? { text: prefix, canonicalPrefix: true } : {}),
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
