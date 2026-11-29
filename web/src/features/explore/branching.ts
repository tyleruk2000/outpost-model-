/**
 * Step through's text: the prompt, the tokens generated after it one step at a time,
 * and which of them the person chose (forced) rather than the model's draw.
 *
 * Pure functions over a `BranchState`, so the step-through screen only has to say
 * what happened (a step arrived, a candidate was clicked) and these keep the rest in
 * order: a step at index i replaces step i and everything after it, and a branch at
 * step i drops it and the steps after it until the forced step comes back.
 */

import type { GenStep, Token } from "../../api/types";
import type { TokenMark } from "../../components/TokenStrip";

/** The settings and request boundary used for this draw, kept with the generated token across a branch or undo. */
export interface WrittenStep extends GenStep {
  draw?: { from: number; temperature: number; top_k: number | null; seed: number; cache: boolean };
}

export interface BranchState {
  /** The prompt as typed: what each request sends first. */
  prompt: string;
  /** Every token of the prompt (not cut to the context): the start of what each request sends. */
  promptTokens: Token[];
  /** The generated steps, in order; `steps[i].index` is i. */
  steps: WrittenStep[];
  /** Step index to the token id the person chose there. */
  forced: Record<number, number>;
}

export function startState(prompt: string, promptTokens: Token[]): BranchState {
  return { prompt, promptTokens, steps: [], forced: {} };
}

/** `forced` with only the indexes `keep` says yes to. */
function keepForced(forced: Record<number, number>, keep: (index: number, id: number) => boolean): Record<number, number> {
  const kept: Record<number, number> = {};
  for (const [key, id] of Object.entries(forced)) {
    const index = Number(key);
    if (keep(index, id)) kept[index] = id;
  }
  return kept;
}

/**
 * `state` with `step` in its place, at `step.index` (at most one past the last
 * step): the steps after it are dropped, since they followed from what it replaced.
 * The step stays marked as forced only if it is the token that was forced there.
 */
export function applyStep(state: BranchState, step: WrittenStep): BranchState {
  const index = Math.min(step.index, state.steps.length);
  const placed = { ...step, index };
  return {
    ...state,
    steps: [...state.steps.slice(0, index), placed],
    forced: keepForced(state.forced, (at, id) => at < index || (at === index && id === step.token.id)),
  };
}

/**
 * Branch at step `index` with `tokenId`: the steps before it stay, it and the steps
 * after it go (step `index` is asked for again, with the token forced), and the
 * forced token is recorded.
 */
export function branchAt(state: BranchState, index: number, tokenId: number): BranchState {
  return {
    ...state,
    steps: state.steps.slice(0, index),
    forced: { ...keepForced(state.forced, (at) => at < index), [index]: tokenId },
  };
}

/**
 * The prompt followed by the generated tokens' text, up to and including step
 * `upTo` (every step if left out). For reading, and for a checkpoint with another
 * tokeniser, which cannot take these ids: a token that is part of a character
 * shows as "\ufffd" here.
 */
export function textOf(state: BranchState, upTo?: number): string {
  const steps = upTo === undefined ? state.steps : state.steps.slice(0, upTo + 1);
  return state.prompt + steps.map((step) => step.token.text).join("");
}

/**
 * The token ids of the prompt and the steps, up to and including step `upTo` (every
 * step if left out): what the next request sends. Sending ids rather than text keeps
 * the tokens exactly as generated; the text would not always be cut back into them.
 */
export function idsOf(state: BranchState, upTo?: number): number[] {
  const steps = upTo === undefined ? state.steps : state.steps.slice(0, upTo + 1);
  return [...state.promptTokens.map((token) => token.id), ...steps.map((step) => step.token.id)];
}

/** The prompt's tokens, then each step's token. */
export function tokensOf(state: BranchState): Token[] {
  return [...state.promptTokens, ...state.steps.map((step) => step.token)];
}

/** The generated tokens' marks in `tokensOf(state)`: "forced" where the person chose, "generated" elsewhere. */
export function marksOf(state: BranchState): Record<number, TokenMark> {
  const marks: Record<number, TokenMark> = {};
  const offset = state.promptTokens.length;
  for (const step of state.steps) marks[offset + step.index] = state.forced[step.index] === step.token.id ? "forced" : "generated";
  return marks;
}

/**
 * The seed for step `index`. Every request starts the random generator afresh from
 * its seed, so asking for each step with the same seed would draw the same random
 * number every time; adding the step's index gives each step its own draw, and the
 * same steps again on the same seed give the same text.
 */
export function stepSeed(seed: number, index: number): number {
  return seed + index;
}
