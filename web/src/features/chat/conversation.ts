/**
 * A conversation with a model, as this screen keeps it: the person's messages and the
 * model's replies, each reply with every step of generation that wrote it.
 *
 * Pure functions, checked against `chat/routes.py`: what the server is sent for a
 * reply, the text an unfinished reply stands for, and where one token of a reply sits
 * in the text the model read.
 */

import type { ChatMessage, GenStep, PromptContext } from "../../api/types";

export type ReplyStatus = "streaming" | "done" | "stopped" | "failed";

export interface Reply {
  status: ReplyStatus;
  /** The exact text the model was given (the stream's first event); null until it arrives. */
  prompt: string | null;
  /** The token ids the model read, from the same event; null until it arrives. */
  promptIds: number[] | null;
  /** How the script divides into parts and how much of it the model reads, from the same event; null until it arrives, or from a server that does not send it. */
  context: PromptContext | null;
  /** Every step as it arrived, the one that wrote the newline included. */
  steps: GenStep[];
  /** The reply as the server gave it at the end; null until then. */
  text: string | null;
  /** The reply's own token ids as the server gave them at the end (without the line's end); null until then. */
  ids: number[] | null;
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

/**
 * The messages before turn `index`, as `POST /api/chat` takes them; incomplete replies
 * with no tokens are left out. A finished reply goes with its own token ids, so the
 * model reads it as it wrote it; an unfinished one only as text.
 */
export function messagesBefore(turns: Turn[], index: number): ChatMessage[] {
  return sentTurns(turns, index).map((at) => {
    const turn = turns[at] as Turn;
    if (turn.role === "you") return { role: "you", text: turn.text };
    const { reply } = turn;
    return reply.status === "done" && reply.ids !== null ? { role: "model", text: replyText(reply), ids: reply.ids } : { role: "model", text: replyText(reply) };
  });
}

/** Which turns before `index` are sent as messages (`messagesBefore`), by their index in `turns`: message n of the request is turn `sentTurns(…)[n]`. */
export function sentTurns(turns: Turn[], index: number): number[] {
  const sent: number[] = [];
  turns.slice(0, index).forEach((turn, at) => {
    if (turn.role === "you" || inScript(turn.reply)) sent.push(at);
  });
  return sent;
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

/** The token ids the model had read once it wrote step `index` of `reply`, or null before the prompt's ids arrived. */
export function idsUpTo(reply: Reply, index: number): number[] | null {
  if (reply.promptIds === null) return null;
  return [...reply.promptIds, ...reply.steps.slice(0, index + 1).map((step) => step.token.id)];
}

/**
 * The longest list of ids an Explore link carries, as written in the address. Past it
 * the address would be too long for some servers and browsers to take back (a reload),
 * so the link gives the text alone.
 */
export const MAX_LINK_IDS_CHARS = 6000;

export interface ExploreLink {
  href: string;
  /** Whether the link carries the token ids, so Explore starts from exactly what the model read. */
  exact: boolean;
}

/**
 * Explore's step-through, on the same checkpoint, at that point: the token ids the
 * model had read and written (`ids`, which Explore uses as they are), with the text
 * for its prompt box. Too many ids for an address, or none yet, and only the text goes,
 * which Explore cuts into tokens again: then it may start from slightly different
 * tokens than the model read (a token holding part of a character, a pair byte-pair
 * encoding would merge), and `exact` is false.
 */
export function exploreLink(runId: string, checkpoint: number, reply: Reply, index: number): ExploreLink {
  const search = new URLSearchParams({ run: runId, step: String(checkpoint), text: promptUpTo(reply, index), panel: "step" });
  const ids = idsUpTo(reply, index)?.join(",");
  const exact = ids !== undefined && ids.length <= MAX_LINK_IDS_CHARS;
  if (exact) search.set("ids", ids);
  return { href: `/explore?${search.toString()}`, exact };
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
