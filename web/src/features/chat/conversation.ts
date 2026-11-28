/**
 * A conversation with a model, as this screen keeps it: the person's messages and the
 * model's replies, each reply with every step of generation that wrote it.
 *
 * Pure functions, checked against `chat/routes.py`: what the server is sent for a
 * reply, the text an unfinished reply stands for, and where one token of a reply sits
 * in the text the model read.
 */

import type { ChatMessage, GenStep } from "../../api/types";

export type ReplyStatus = "streaming" | "done" | "stopped" | "failed";

export interface Reply {
  status: ReplyStatus;
  /** The exact text the model was given (the stream's first event); null until it arrives. */
  prompt: string | null;
  /** Every step as it arrived, the one that wrote the newline included. */
  steps: GenStep[];
  /** The reply as the server gave it at the end; null until then. */
  text: string | null;
  /** The seed it was asked for with. */
  seed: number;
  /** The limit it was asked for with. */
  maxNewTokens: number;
  /** Why it failed, when it did. */
  error: unknown;
}

export type Turn = { role: "you"; text: string } | { role: "model"; reply: Reply };

/** One token of a reply: the turn it is in, and its step. */
export interface TokenRef {
  turn: number;
  step: number;
}

/** A reply stopped or failed part-way. */
export function isIncomplete(reply: Reply): boolean {
  return reply.status === "stopped" || reply.status === "failed";
}

/**
 * Whether a reply is a line of the script sent with later messages: every reply but
 * an incomplete one with no tokens, which would add an empty "Model:" line.
 */
export function inScript(reply: Reply): boolean {
  return !(isIncomplete(reply) && reply.steps.length === 0);
}

/**
 * The text a reply stands for in the conversation. A finished reply's is the server's;
 * an unfinished one's is what arrived, cut as the server cuts it: up to the first
 * newline, without the space that follows "Model:".
 *
 * Token texts are joined here, so a token holding only part of a character (byte-pair
 * encoding over bytes) reads as U+FFFD; the server's own text is decoded from the ids.
 */
export function replyText(reply: Reply): string {
  if (reply.text !== null) return reply.text;
  const written = reply.steps.map((step) => step.token.text).join("");
  return written.split("\n", 1)[0]?.replace(/^ /, "") ?? "";
}

/** The messages before turn `index`, as `POST /api/chat` takes them; incomplete replies with no tokens are left out. */
export function messagesBefore(turns: Turn[], index: number): ChatMessage[] {
  const messages: ChatMessage[] = [];
  for (const turn of turns.slice(0, index)) {
    if (turn.role === "you") messages.push({ role: "you", text: turn.text });
    else if (inScript(turn.reply)) messages.push({ role: "model", text: replyText(turn.reply) });
  }
  return messages;
}

/** How many replies come before turn `before` (all of them if left out). */
export function replyCount(turns: Turn[], before = turns.length): number {
  return turns.slice(0, before).filter((turn) => turn.role === "model").length;
}

/** The text the model had read once it wrote step `index` of `reply`: the prompt, then the reply up to and including that token. */
export function promptUpTo(reply: Reply, index: number): string {
  return (
    (reply.prompt ?? "") +
    reply.steps
      .slice(0, index + 1)
      .map((step) => step.token.text)
      .join("")
  );
}

/**
 * Explore's step-through, on the same checkpoint, with that text as the prompt.
 *
 * Explore's address carries a prompt only as text, which it cuts into tokens again.
 * For a token holding part of a character (byte-pair encoding over bytes) the joined
 * text has U+FFFD in its place, and a pair byte-pair encoding would merge may be read
 * as one token: there Explore starts from slightly different tokens than the model
 * read here.
 */
export function exploreLink(runId: string, checkpoint: number, reply: Reply, index: number): string {
  const search = new URLSearchParams({ run: runId, step: String(checkpoint), text: promptUpTo(reply, index), panel: "step" });
  return `/explore?${search.toString()}`;
}

/** Where the drawn token stands among the candidates listed (1 for the likeliest), or null if it is not among them. */
export function rankOf(step: GenStep): number | null {
  const index = step.candidates.findIndex((candidate) => candidate.id === step.token.id);
  return index === -1 ? null : index + 1;
}

/**
 * Why a finished reply ended: at a token holding a newline (the script's next line
 * would be the person's), or at the limit of new tokens. Null for an unfinished one.
 */
export function howItEnded(reply: Reply): "newline" | "limit" | null {
  if (reply.status !== "done") return null;
  const last = reply.steps.at(-1);
  if (last?.token.text.includes("\n")) return "newline";
  return reply.steps.length >= reply.maxNewTokens ? "limit" : null;
}
