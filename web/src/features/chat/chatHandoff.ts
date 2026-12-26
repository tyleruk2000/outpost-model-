import { useSyncExternalStore } from "react";
import type { ChatMeasurement, ReplyGeneration } from "../../api/types";
import { accessRequired, sessionGeneration } from "../../api/accessSession";
import type { ModelManifest } from "../microscope/modelState";
import type { PromptInput } from "../microscope/prompt/promptApi";
import { decisionWindow, MAX_RECORDED_PREFIX_UNITS, replyText, type RecordedReplyStep, type Reply, type TokenRef, type Turn } from "./conversation";

export const CHAT_HANDOFF_MS = 15 * 60 * 1000;
export const MAX_CHAT_PROMPT_IDS = 128;
const MAX_TURNS = 32;
const MAX_IDS = 16_384;
const MAX_EVENTS = 4_096;
const MAX_SEGMENTS = 256;
const MAX_TEXT_UNITS = 131_072;
const MAX_BYTES = 4 * 1024 * 1024;
const revisionPattern = /^[a-f0-9]{64}$/;
const keyPattern = /^[a-f0-9]{32}$/;

type RecordedWindow = Readonly<{ first: number; total: number; ids: readonly number[] }>;
export type ChatDestination = "microscope" | "explore" | "playback" | "continue";

export type RecordedChatPoint = Readonly<{
  runId: string;
  step: number;
  revision: string | null;
  generation: ReplyGeneration | undefined;
  prompt: string | null;
  originalMessage: string | null;
  replyText: string;
  replyStatus: Reply["status"];
  canonicalPrefix: boolean;
  measurement: ChatMeasurement | undefined;
  event: RecordedReplyStep;
  window: RecordedWindow | null;
  replyNumber: number;
  stopReason: Reply["stopReason"];
}>;

type ChatConsent = Readonly<{ scope: string; confirmed: boolean }>;
export type ChatHandoff = Readonly<{
  key: string;
  expires: number;
  access: number;
  consent: ChatConsent;
  point: RecordedChatPoint;
  turns: Turn[];
  selected: TokenRef;
  destination: ChatDestination;
  imported: boolean;
}>;

let current: ChatHandoff | null = null;
let expiry: ReturnType<typeof setTimeout> | undefined;
const listeners = new Set<() => void>();

function notify() {
  for (const listener of listeners) listener();
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => { listeners.delete(listener); };
}

export function clearChatHandoff() {
  if (expiry !== undefined) clearTimeout(expiry);
  expiry = undefined;
  if (!current) return;
  current = null;
  window.removeEventListener("pagehide", clearChatHandoff);
  document.removeEventListener("visibilitychange", clearExpiredChatHandoff);
  notify();
}

export function getChatHandoff() {
  return current && current.expires > Date.now() && !accessRequired() && current.access === sessionGeneration() ? current : null;
}

export function revokeChatHandoff(receipt: ChatHandoff) {
  if (current === receipt) clearChatHandoff();
}

/** Check at the point of use, including when the browser has delayed the expiry timer. */
export function authoriseChatHandoff(receipt: ChatHandoff) {
  if (getChatHandoff() === receipt) return true;
  revokeChatHandoff(receipt);
  return false;
}

/** Move within the immutable reply, without replacing its transcript or its original expiry. */
export function selectChatHandoffStep(receipt: ChatHandoff, step: number) {
  if (!authoriseChatHandoff(receipt) || !isId(step)) return false;
  const turn = receipt.turns[receipt.selected.turn];
  const event = turn?.role === "model" ? turn.reply.steps[step] : undefined;
  if (!event || turn?.role !== "model") return false;
  if (step !== receipt.selected.step) {
    current = freeze({ ...receipt, selected: { ...receipt.selected, step },
      point: { ...receipt.point, event, window: recordedWindow(turn.reply, step) } });
    notify();
  }
  return true;
}

/** Consent for an imported record comes from the current local model's warning. */
export function confirmImportedChatModel(receipt: ChatHandoff, scope: string) {
  if (!receipt.imported || !authoriseChatHandoff(receipt)) return;
  current = freeze({ ...receipt, consent: { scope, confirmed: true } });
  notify();
}

function clearExpiredChatHandoff() {
  if (!getChatHandoff()) clearChatHandoff();
}

export function useChatHandoff() {
  return useSyncExternalStore(subscribe, getChatHandoff);
}

export function readChatHandoffKey(search: URLSearchParams) {
  const keys = search.getAll("reply");
  return keys.length === 1 && keyPattern.test(keys[0] ?? "") ? keys[0]! : null;
}

export function chatReturnPath(key: string) {
  return `/chat?reply=${key}`;
}

export function microscopeChatPath(key: string) {
  return `/microscope?reply=${key}`;
}

export function exploreChatPath(key: string, continuation = false) {
  return `/explore?reply=${key}${continuation ? "&panel=step" : ""}`;
}

export function playbackChatPath(key: string) {
  return `${exploreChatPath(key)}&panel=playback`;
}

/** An unrelated navigation gives up the tab's private receipt. */
export function revokeUnrelatedChatHandoff(path: string, key: string | null) {
  if (current && ((path !== "/microscope" && path !== "/chat" && path !== "/explore") || current.key !== key)) clearChatHandoff();
}

const isId = (value: number) => Number.isSafeInteger(value) && value >= 0;

/** This is the input to the decision, so it excludes the piece the decision wrote. */
export function recordedWindow(reply: Reply, index: number): RecordedWindow | null {
  const { context, promptIds, steps } = reply;
  if (!context || !promptIds || !isId(index) || !steps[index] || !isId(context.window) || context.window === 0 ||
      context.total !== promptIds.length || context.dropped !== Math.max(0, promptIds.length - context.window) ||
      !steps.slice(0, index + 1).every((step, at) => step.index === at && isId(step.token.id))) return null;
  const ids = decisionWindow(reply, index);
  if (!ids?.length || !ids.every(isId)) return null;
  const total = promptIds.length + index;
  return { ids, first: total - ids.length, total };
}

function freeze<T>(value: T): T {
  if (value && typeof value === "object" && !Object.isFrozen(value)) {
    for (const part of Object.values(value)) freeze(part);
    Object.freeze(value);
  }
  return value;
}

/** Bound this scan before making a second copy of an existing conversation. */
function copyTranscript(turns: Turn[], selectedTurn: number): Turn[] | null {
  if (turns.length > MAX_TURNS) return null;
  let units = 0;
  let ids = 0;
  let events = 0;
  for (const turn of turns) {
    if (turn.role === "you") {
      units += turn.text.length;
      if (units > MAX_TEXT_UNITS) return null;
      continue;
    }
    const { reply } = turn;
    units += (reply.prompt?.length ?? 0) + replyText(reply).length;
    ids += (reply.promptIds?.length ?? 0) + (reply.ids?.length ?? 0) + reply.steps.length;
    events += reply.steps.length;
    if (ids > MAX_IDS || events > MAX_EVENTS || units > MAX_TEXT_UNITS ||
        (reply.context?.segments.length ?? 0) > MAX_SEGMENTS ||
        Object.keys(reply.generation?.forced ?? {}).length > reply.maxNewTokens) return null;
    for (const step of reply.steps) {
      if (step.candidates.length > 20) return null;
      units += step.token.text.length + step.candidates.reduce((sum, candidate) => sum + candidate.text.length, 0);
      if (units > MAX_TEXT_UNITS) return null;
    }
  }
  // Give the chosen reply first use of the optional prefix budget. The original
  // display text still travels with each reply if its snapshots do not fit.
  let remaining = MAX_RECORDED_PREFIX_UNITS;
  function copy(turn: Turn): Turn {
    if (turn.role === "you") return turn;
    const { reply } = turn;
    const steps = reply.steps.map(({ reply_prefix, ...step }) => {
      if (typeof reply_prefix !== "string" || reply_prefix.length > remaining) return step;
      remaining -= reply_prefix.length;
      return { ...step, reply_prefix };
    });
    return { ...turn, reply: { ...reply, steps, text: replyText(reply), error: null,
      status: reply.status === "streaming" ? "stopped" : reply.status } };
  }
  const selected = copy(turns[selectedTurn]!);
  const serial = JSON.stringify(turns.map((turn, index) => index === selectedTurn ? selected : copy(turn)));
  if (new TextEncoder().encode(serial).length > MAX_BYTES) return null;
  return JSON.parse(serial) as Turn[];
}

export function openChatHandoff({ runId, step, turns, selected, consent, destination = "microscope", imported = false }: {
  runId: string; step: number; turns: Turn[]; selected: TokenRef; consent: ChatConsent;
  destination?: ChatDestination; imported?: boolean;
}): { key: string } | { error: string } {
  const chosen = turns[selected.turn];
  if (chosen?.role !== "model" || !chosen.reply.steps[selected.step]) return { error: "There is no recorded choice for this token." };
  const copied = copyTranscript(turns, selected.turn);
  if (!copied) return { error: "This conversation is too large to keep for a microscope visit. A shorter conversation will fit." };
  const turn = copied[selected.turn];
  if (turn?.role !== "model") return { error: "There is no recorded reply at this point." };
  const { reply } = turn;
  const generation = reply.generation;
  const revision = generation?.run_id === runId && generation.step === step &&
    revisionPattern.test(generation.revision ?? "") ? generation.revision : null;
  const key = Array.from(crypto.getRandomValues(new Uint8Array(16)), word => word.toString(16).padStart(2, "0")).join("");
  const originalMessage = copied.slice(0, selected.turn).findLast(item => item.role === "you")?.text ?? null;
  clearChatHandoff();
  current = freeze({
    key, expires: Date.now() + CHAT_HANDOFF_MS, access: sessionGeneration(), consent: { scope: consent.scope, confirmed: consent.confirmed },
    point: { runId, step, revision, generation, prompt: reply.prompt, originalMessage, replyText: replyText(reply),
      replyStatus: reply.status, canonicalPrefix: reply.canonicalPrefix === true || (reply.status === "done" && chosen.reply.text !== null),
      measurement: reply.measurement,
      event: reply.steps[selected.step]!, window: recordedWindow(reply, selected.step),
      replyNumber: turns.reduce((total, item, at) => at < selected.turn && item.role === "model" ? total + 1 : total, 1), stopReason: reply.stopReason },
    turns: copied, selected: { ...selected }, destination, imported,
  });
  expiry = setTimeout(clearChatHandoff, CHAT_HANDOFF_MS);
  window.addEventListener("pagehide", clearChatHandoff);
  document.addEventListener("visibilitychange", clearExpiredChatHandoff);
  notify();
  return { key };
}

/** The checked manifest proves the vocabulary used by these already recorded IDs. */
export function promptFromChat(point: RecordedChatPoint, manifest: ModelManifest): Extract<PromptInput, { kind: "ids" }> | null {
  const { window, revision } = point;
  const digest = manifest.tokeniser?.sha256;
  if (!window || window.ids.length > MAX_CHAT_PROMPT_IDS || !revision || manifest.revision !== revision ||
      manifest.run_id !== point.runId || manifest.step !== point.step || !revisionPattern.test(digest ?? "")) return null;
  return { kind: "ids", ids: window.ids, tokeniser_sha256: digest, supplied_window: { first: window.first, total: window.total } };
}
