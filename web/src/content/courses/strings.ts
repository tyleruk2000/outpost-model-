/**
 * Every string a step shows as prose, in reading order, each with a key the lesson
 * screen uses to find it, and which glossary links each one carries.
 *
 * A step is one screen, so each step links a word to the glossary at its first use on
 * that step: the step's own `terms`, and every word in `FIRST_USE_TERMS` (the words a
 * beginner meets before anything explains them), linked in the first string that uses it.
 */
import { FIRST_USE_TERMS } from "../firstUseTerms";
import type { Step, Terms } from "./types";

export interface StepString {
  key: string;
  text: string;
}

/** The step's prose, in the order the screen shows it (feedback last). */
export function stepStrings(step: Step): StepString[] {
  const strings: StepString[] = step.text.map((text, index) => ({ key: `text.${index}`, text }));
  if (step.further) strings.push({ key: "further", text: step.further.text });
  const exercise = step.exercise;
  if (!exercise) return strings;
  if ("prompt" in exercise) strings.push({ key: "prompt", text: exercise.prompt });
  if (exercise.kind === "doit") strings.push({ key: "task", text: exercise.task });
  if ("hint" in exercise) strings.push({ key: "hint", text: exercise.hint });
  if ("afterwards" in exercise) strings.push({ key: "afterwards", text: exercise.afterwards });
  if ("why" in exercise) strings.push({ key: "why", text: exercise.why });
  if ("options" in exercise) (exercise.options ?? []).forEach((option, index) => strings.push({ key: `option.${index}.why`, text: option.why }));
  return strings;
}

/** Every first-use word with its glossary entry, for course text shown outside a step (lesson summaries). */
export const COMMON: Terms = FIRST_USE_TERMS.flatMap(({ term, words }) => words.map(word => [word, term] as const));
const escape = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const patterns = new Map<string, RegExp>();
/** Whether `text` uses `word` as a whole word, any case. Each word's pattern is made once, and only for
 * text that holds its letters at all: making the 55 first-use words' Unicode patterns for every string
 * of a step was most of the first lesson screen's drawing time (74 of 154 ms under the tests). */
const wordAt = (word: string, text: string) => {
  if (!text.toLowerCase().includes(word.toLowerCase())) return -1;
  let pattern = patterns.get(word);
  if (!pattern) patterns.set(word, pattern = new RegExp(`(?<![\\p{L}\\p{N}_-])${escape(word)}(?![\\p{L}\\p{N}_-])`, "iu"));
  return text.search(pattern);
};

/**
 * Which terms each of the step's strings links: each glossary entry once per step, in
 * the first string (in reading order, before feedback) that uses one of its words.
 */
export function termsByString(step: Step): Map<string, Terms> {
  const strings = stepStrings(step);
  const linked = new Set<string>();
  const result = new Map<string, Terms>();
  for (const { key, text } of strings) {
    // When several words name one entry ("token", "tokens"), the one used first is linked.
    const first = new Map<string, { word: string; term: string; at: number }>();
    for (const [word, term] of [...(step.terms ?? []), ...COMMON]) {
      const entry = term.toLowerCase();
      const at = linked.has(entry) ? -1 : wordAt(word, text);
      if (at < 0) continue;
      const found = first.get(entry);
      if (!found || at < found.at) first.set(entry, { word, term, at });
    }
    for (const entry of first.keys()) linked.add(entry);
    result.set(key, [...first.values()].map(({ word, term }) => [word, term] as const));
  }
  return result;
}
