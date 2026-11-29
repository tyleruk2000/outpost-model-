/**
 * What the model reads for one reply, its context: the script the server laid out
 * (`chat/routes.py` `chat_prompt_ids`), part by part, against the most tokens the
 * model can read at once (`block_size`, the window).
 *
 * Pure functions, checked against the server: `model/sampling.py` `_next_logits`
 * reads only the last `block_size` tokens of the sequence, so a longer script loses
 * its front. Step n of a reply (from 0) reads the script and the n tokens written
 * before it, then picks a token and appends it, so the token a step picks is read only
 * by the next step: the latest token written has not been read (and a finished reply's
 * last token never is). As a reply streams, the last part (the cue "Model:" that the
 * reply follows) grows by each token once it is read, and once the window is full each
 * one pushes one more off the front.
 */

import type { ContextSegment } from "../../api/types";
import { formatCount } from "../../components/format";
import { type Reply, replyCount, sentTurns, type Turn } from "./conversation";

export interface ContextLayout {
  /** The parts the model can see, in order; a part cut by the window's start keeps only its visible end. */
  visible: ContextSegment[];
  /** The parts, or the front of a part, before the window's start: the model cannot see them. */
  dropped: ContextSegment[];
  /** How full the window is, from 0 to 1. */
  fill: number;
}

/**
 * `segments` (which tile `total` tokens from 0) split at the window's start: the first
 * `max(0, total − window)` tokens are dropped, the rest visible. A segment that
 * straddles the cut is split into its dropped front and its visible end.
 */
export function layout(segments: ContextSegment[], window: number, total: number): ContextLayout {
  const cut = Math.max(0, total - window);
  const visible: ContextSegment[] = [];
  const dropped: ContextSegment[] = [];
  for (const segment of segments) {
    const end = segment.start + segment.tokens;
    if (end <= cut) dropped.push(segment);
    else if (segment.start >= cut) visible.push(segment);
    else {
      dropped.push({ ...segment, tokens: cut - segment.start });
      visible.push({ ...segment, start: cut, tokens: end - cut });
    }
  }
  return { visible, dropped, fill: window > 0 ? Math.min(total, window) / window : 0 };
}

/** `segments` with `written` tokens added to the last one: the reply follows the cue that ends the script. */
export function withWritten(segments: ContextSegment[], written: number): ContextSegment[] {
  const last = segments.at(-1);
  if (!last || written === 0) return segments;
  return [...segments.slice(0, -1), { ...last, tokens: last.tokens + written }];
}

export interface ReplyContext {
  /** Every part, the last grown by the reply's tokens that were read. */
  segments: ContextSegment[];
  window: number;
  /** The tokens of the sequence the latest step read: the script, then every token written before that step. (Before any step: what the first will read.) */
  total: number;
  /** How many of them were in the window, which the model saw. */
  seen: number;
  /** How many at the front it could not see: `total − seen`. */
  dropped: number;
  /** How many tokens the script itself is, before the reply. */
  scriptTotal: number;
  /** How many of the reply's tokens were read: all but the latest. */
  readWritten: number;
  /** Tokens written but not read: the latest one (0 before any is written). */
  unread: number;
  layout: ContextLayout;
}

/**
 * What the latest step of `reply` read: the script it was given, then every token
 * written before that step, against the window; the token that step picked is
 * `unread`. Before any step, what the first will read. The number seen is the step's
 * own count where it gives one (`computed_positions + reused_positions` is exactly how
 * many positions it read), else `min(total, window)`. Null before the prompt event
 * arrives, or when the server did not say how the script divides (an older server).
 */
export function contextOf(reply: Reply): ReplyContext | null {
  const { context } = reply;
  if (context === null) return null;
  const written = reply.steps.length;
  const readWritten = Math.max(0, written - 1);
  const segments = withWritten(context.segments, readWritten);
  const total = context.total + readWritten;
  const last = reply.steps.at(-1);
  const counted = last ? last.computed_positions + last.reused_positions : null;
  const seen = counted !== null && counted > 0 && counted <= total ? counted : Math.min(total, context.window);
  const found = layout(segments, seen, total);
  return {
    segments,
    window: context.window,
    total,
    seen,
    dropped: total - seen,
    scriptTotal: context.total,
    readWritten,
    unread: written - readWritten,
    layout: { ...found, fill: context.window > 0 ? seen / context.window : 0 },
  };
}

export interface PartName {
  who: "You" | "Model" | "System";
  /** The turn on screen it is (1 for the first), or null for a system line, which is not one. */
  turn: number | null;
  /** A short label for the bar: the turn and who. */
  label: string;
  /** Its name in a sentence. */
  name: string;
}

/** 1 → "1st", 2 → "2nd", 11 → "11th". */
function ordinal(n: number): string {
  const tens = n % 100;
  const suffix = tens >= 11 && tens <= 13 ? "th" : (["th", "st", "nd", "rd"][n % 10] ?? "th");
  return `${formatCount(n)}${suffix}`;
}

/**
 * A name for each of `segments`, the parts of the script sent for the reply at turn
 * `replyIndex` of `turns`. A segment's `turn` is its place among the messages sent,
 * which skip replies left out of the script (`sentTurns`); the cue's is the reply's own.
 */
export function partNames(turns: Turn[], replyIndex: number, segments: ContextSegment[]): PartName[] {
  const sent = sentTurns(turns, replyIndex);
  return segments.map((segment) => {
    if (segment.kind === "system") return { who: "System", turn: null, label: "System", name: `system line ${formatCount(segment.turn + 1)}` };
    const at = segment.kind === "cue" ? replyIndex : (sent[segment.turn] ?? replyIndex);
    const turn = at + 1;
    if (segment.kind === "you") {
      const mine = turns.slice(0, at + 1).filter((item) => item.role === "you").length;
      return { who: "You", turn, label: `${formatCount(turn)} You`, name: `your ${ordinal(mine)} message` };
    }
    const reply = `reply ${formatCount(replyCount(turns, at) + 1)}`;
    return { who: "Model", turn, label: `${formatCount(turn)} Model`, name: segment.kind === "cue" ? `the cue "Model:" and ${reply}` : reply };
  });
}

function tokens(count: number): string {
  return `${formatCount(count)} ${count === 1 ? "token" : "tokens"}`;
}

/** "a", "a and b", "a, b and c". */
function listed(items: string[]): string {
  if (items.length <= 1) return items.join("");
  return `${items.slice(0, -1).join(", ")} and ${items.at(-1)}`;
}

/**
 * What was lost, in words: the parts dropped whole (by name if one, else as a run of
 * turns), and the front of the part the window's start cuts.
 */
function lostParts(found: ContextLayout, segments: ContextSegment[], names: PartName[]): string {
  const whole: PartName[] = [];
  let cut: { part: PartName; dropped: number; of: number } | null = null;
  // The dropped parts are the first of `segments`, in order: dropped part n is segment n, or its front.
  for (const [index, part] of found.dropped.entries()) {
    const name = names[index];
    const full = segments[index];
    if (!name || !full) continue;
    if (part.tokens === full.tokens) whole.push(name);
    else cut = { part: name, dropped: part.tokens, of: full.tokens };
  }
  const items: string[] = [];
  const first = whole[0];
  const last = whole.at(-1);
  if (whole.length === 1 && first) items.push(`all of ${first.name}`);
  else if (first && last) {
    items.push(first.turn !== null && last.turn !== null ? `all of turns ${formatCount(first.turn)} to ${formatCount(last.turn)}` : `all of the first ${formatCount(whole.length)} parts`);
  }
  if (cut !== null) {
    const { part, dropped, of } = cut;
    items.push(`the first ${dropped === 1 ? "" : `${formatCount(dropped)} `}of the ${tokens(of)} of ${part.name}`);
  }
  return listed(items);
}

/**
 * One sentence, in plain words, on what the model can see of the conversation: the
 * window, how long the conversation is, and what no longer fits (`segments` are the
 * parts as laid out, `names` theirs).
 */
export function contextSentence(
  found: ContextLayout,
  segments: ContextSegment[],
  names: PartName[],
  window: number,
  total: number,
  unread: { count: number; streaming: boolean } = { count: 0, streaming: false },
): string {
  const opening = `The model can see ${tokens(window)}. This conversation is ${formatCount(total)}, so`;
  const dropped = found.dropped.reduce((sum, part) => sum + part.tokens, 0);
  let said: string;
  if (dropped === 0) {
    said = total === window ? `${opening} it fills the window exactly.` : `${opening} all of it is visible to it, with room for ${formatCount(window - total)} more.`;
  } else {
    const lost = lostParts(found, segments, names);
    said =
      dropped === 1
        ? `${opening} the first token, ${lost}, is no longer visible to it. It cannot know it was ever said.`
        : `${opening} the first ${formatCount(dropped)}, ${lost}, are no longer visible to it. It cannot know they were ever said.`;
  }
  if (unread.count === 0) return said;
  return unread.streaming
    ? `${said} That counts what its latest step read; the token that step wrote is not read yet, and the next step reads it.`
    : `${said} That counts what its last step read; the token that step wrote, the reply's last, was written but never read.`;
}
