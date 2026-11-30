/**
 * The conversation on screen, and asking the model for each reply.
 *
 * It lives in the page for as long as the screen is open on one checkpoint: another
 * run or checkpoint starts a new, empty conversation, and nothing is stored on the
 * server. One reply streams at a time; stopping it, or a failure part-way, keeps what
 * arrived, and the last reply can be asked for again.
 */

import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { ApiError } from "../../api/client";
import type { ChatRequest } from "../../api/types";
import { messagesBefore, type Reply, replyCount, type Turn } from "./conversation";
import { chat } from "./queries";

export interface ChatSettings {
  temperature: number;
  /** 0 keeps every token. */
  topK: number;
  /** Reply n is asked for with seed + n − 1. */
  seed: number;
  maxNewTokens: number;
}

export interface Conversation {
  turns: Turn[];
  /** A reply is being written. */
  streaming: boolean;
  /** Add the person's message and ask for the model's reply. */
  send: (text: string, settings: ChatSettings) => void;
  /** Ask for the last reply again, in its place, with its own seed. */
  retry: (settings: ChatSettings) => void;
  /** Stop the reply being written, keeping what arrived. */
  stop: () => void;
  /** Start a new, empty conversation. */
  clear: () => void;
}

const NONE: Turn[] = [];

export function useConversation(runId: string, checkpoint: number, consent: { scope: string; blocked: boolean; confirmed: boolean }): Conversation {
  const key = `${consent.scope}\u0000${checkpoint}`;
  const [kept, setKept] = useState<{ key: string; turns: Turn[] }>({ key, turns: [] });
  const turns = kept.key === key ? kept.turns : NONE;
  const controller = useRef<AbortController | null>(null);

  useLayoutEffect(() => {
    if (consent.blocked) controller.current?.abort();
  }, [consent.blocked]);
  // Another checkpoint: the reply being written is stopped, and the conversation, even
  // if this checkpoint is opened again, starts empty.
  useEffect(() => {
    setKept((current) => (current.key === key ? current : { key, turns: [] }));
    return () => {
      controller.current?.abort();
      controller.current = null;
    };
  }, [key]);

  const last = turns.at(-1);
  const streaming = last?.role === "model" && last.reply.status === "streaming";

  /** Ask for the reply that follows `base`, which ends with the person's message, drawn with `seed`. */
  const ask = (base: Turn[], settings: ChatSettings, seed: number) => {
    if (consent.blocked) return;
    controller.current?.abort();
    const control = new AbortController();
    controller.current = control;
    const index = base.length;
    const reply: Reply = {
      status: "streaming",
      prompt: null,
      promptIds: null,
      context: null,
      steps: [],
      text: null,
      ids: null,
      seed,
      maxNewTokens: settings.maxNewTokens,
      error: null,
    };
    setKept({ key, turns: [...base, { role: "model", reply }] });

    // Only the request still in hand may change its reply: one stopped by a new
    // conversation or another checkpoint has nowhere to go.
    const patch = (change: (reply: Reply) => Reply) => {
      if (controller.current !== control) return;
      setKept((current) =>
        current.key !== key
          ? current
          : { key, turns: current.turns.map((turn, at) => (at === index && turn.role === "model" ? { ...turn, reply: change(turn.reply) } : turn)) },
      );
    };
    const body: ChatRequest = {
      run_id: runId,
      inspect_reply: true,
      ...(consent.confirmed ? { confirm_private: true } : {}),
      step: checkpoint,
      messages: messagesBefore(base, index),
      max_new_tokens: settings.maxNewTokens,
      temperature: settings.temperature,
      top_k: settings.topK === 0 ? null : settings.topK,
      seed: reply.seed,
      use_cache: true,
    };
    chat(
      body,
      {
        onPrompt: (prompt, promptIds, context, generation) => patch((current) => ({ ...current, prompt, promptIds, context, generation })),
        onStep: (step) => patch((current) => ({ ...current, steps: [...current.steps, step] })),
      },
      control.signal,
    )
      .then((done) =>
        patch((current) =>
          done
            ? { ...current, status: "done", text: done.text, stopReason: done.stop_reason, ids: done.ids ?? null }
            : // The stream ended without its last event: the server stopped part-way.
              { ...current, status: "failed", error: new ApiError({ status: 200, code: "generation_failed", message: "The reply ended before the server finished it.", hint: "Retry it; if it happens again, the lab's log in the terminal has the details." }) },
        ),
      )
      .catch((error: unknown) => patch((current) => (control.signal.aborted ? { ...current, status: "stopped" } : { ...current, status: "failed", error })))
      .finally(() => {
        if (controller.current === control) controller.current = null;
      });
  };

  return {
    turns,
    streaming,
    send: (text, settings) => {
      if (streaming || text.trim() === "") return;
      ask([...turns, { role: "you", text }], settings, settings.seed + replyCount(turns));
    },
    retry: (settings) => {
      if (streaming || last?.role !== "model") return;
      ask(turns.slice(0, -1), settings, last.reply.seed);
    },
    stop: () => controller.current?.abort(),
    clear: () => {
      controller.current?.abort();
      controller.current = null;
      setKept({ key, turns: [] });
    },
  };
}
