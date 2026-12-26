/**
 * Reveals for the context-window lesson's last two steps. How much text a window holds:
 * a text's characters beside the tokens the person's own tokeniser makes of it
 * (`POST /api/tokenisers/{id}/encode`). The reply budget against the context: the newest
 * run writes after a prompt at temperature 0 (`POST /api/generate`), and each step's
 * `computed_positions` plus `reused_positions` is how many tokens the lab's sampler ran
 * through the model for that token (`server/modellab/model/sampling.py` `_next_logits`):
 * the whole text so far while it fits, the last `block_size` once it does not.
 */
import type { ReactNode } from "react";
import { ApiError } from "../../../api/client";
import type { GenStep, Token } from "../../../api/types";
import type { Option, Reveal } from "../../../content/courses/types";
import { generate } from "../../explore/index.generate";
import { allTokens, contextLength, encode, savedStep, TOKENISER_TYPES, type CourseLab } from "../labData";
import { savedAt } from "../widgets/Odds";

type Of<K extends Reveal["kind"]> = Extract<Reveal, { kind: K }>;

export interface ContextChars {
  kind: "context-chars"; chars: number; tokens: number; window: number;
  tokeniser: string; vocab: number;
  /** The newest run's own context, when it reads this tokeniser and its context is not `window`. */
  runWindow: number | null;
}
/** For each budget: the tokens so far when its last token was written (`sent`), and how many of them the model read. */
export interface Budget { kind: "budget"; window: number; prompt: number; reads: { budget: number; sent: number; read: number; from: string }[]; source: string }

const count = (value: number) => value.toLocaleString("en-GB");

export async function contextCharsData(reveal: Of<"context-chars">, lab: CourseLab, signal: AbortSignal): Promise<ContextChars> {
  const tokeniser = lab.tokeniser!;
  const tokens = (await encode(tokeniser, reveal.text, signal)).tokens.length;
  if (tokens === 0) throw new Error("Your tokeniser made no tokens of this text.");
  const own = lab.run && lab.tokeniserIsRuns !== false && lab.run.config.tokeniser_id === tokeniser.id ? contextLength(lab.run) : null;
  return {
    kind: "context-chars", chars: Array.from(reveal.text).length, tokens, window: reveal.window,
    tokeniser: TOKENISER_TYPES[tokeniser.type] ?? tokeniser.type, vocab: tokeniser.vocab_size,
    runWindow: own !== null && own !== reveal.window ? own : null,
  };
}

/** About how many characters of the text `window` tokens hold, at the text's own characters a token. */
const held = (data: ContextChars, window: number) => Math.round(window * data.chars / data.tokens);

export function contextCharsView(data: ContextChars, guess: string): { title: string; body: ReactNode } {
  // A window as long as the text or longer holds all of it, not more: the rate a token
  // is only said of text like this beyond that.
  const fits = data.tokens <= data.window;
  return {
    title: fits
      ? `${count(data.window)} of your tokens hold all ${count(data.chars)} characters of the sample's opening`
      : `${count(data.window)} of your tokens hold about ${count(held(data, data.window))} characters of the sample's opening`,
    body: <>
      <p>You predicted {guess.trim()} characters.</p>
      <p>Your {data.tokeniser} tokeniser with a vocabulary of {count(data.vocab)} cut the text's {count(data.chars)} characters into {count(data.tokens)} tokens: {(data.chars / data.tokens).toFixed(2)} characters a token on average. {fits
        ? `The whole text, ${count(data.tokens)} tokens, fits in a window of ${count(data.window)} with ${count(data.window - data.tokens)} tokens to spare; at that rate ${count(data.window)} tokens would hold about ${count(held(data, data.window))} characters of text like this.`
        : `So a window of ${count(data.window)} tokens holds about ${count(held(data, data.window))} characters of text like this, and the whole text, ${count(data.tokens)} tokens, does not fit in ${count(data.window)}: a model with that window reads only its last ${count(data.window)}.`}</p>
      {data.runWindow !== null && <p>Your newest run's window is {count(data.runWindow)} tokens: {data.tokens <= data.runWindow
        ? `the whole text fits in it, with ${count(data.runWindow - data.tokens)} tokens to spare.`
        : `about ${count(held(data, data.runWindow))} characters of this text.`}</p>}
      <p className="course-feedback__source">Counted just now with your tokeniser. Characters are counted as written, a space or a full stop each one.</p>
    </>,
  };
}

export async function budgetData(reveal: Of<"budget">, lab: CourseLab, signal: AbortSignal): Promise<Budget> {
  const run = lab.run!;
  const [small, large] = reveal.budgets;
  const prompt = (await allTokens(run, reveal.prompt, signal)).tokens;
  const steps: GenStep[] = [];
  try {
    await generate({ run_id: run.id, step: savedStep(run), text: reveal.prompt, max_new_tokens: large, temperature: 0 }, step => { steps.push(step); }, signal);
  } catch (error) {
    if (error instanceof ApiError && error.code === "private_training_data")
      throw new Error("Your newest model was trained on private data, so this step does not have it write. Explore can have it write, after you confirm private data there.");
    throw error;
  }
  const all: Token[] = [...prompt, ...steps.map(step => step.token)];
  const reads = [small, large].map(budget => {
    const step = steps[budget - 1];
    if (!step) throw new Error(`Your model wrote ${count(steps.length)} tokens, not ${count(budget)}.`);
    const sent = prompt.length + budget - 1;
    const read = step.computed_positions + step.reused_positions;
    if (!(read >= 1 && read <= sent)) throw new Error("This model's writing does not say how many tokens it read.");
    return { budget, sent, read, from: all.slice(sent - read, Math.min(sent, sent - read + 6)).map(token => token.text).join("") };
  });
  return { kind: "budget", window: contextLength(run), prompt: prompt.length, reads, source: savedAt(run) };
}

/** Text with its spaces and new lines made visible, as the tokeniser screens show them. */
const marked = (text: string) => text.replace(/ /g, "␣").replace(/\n/g, "↵");

const ordinal =(value: number) => `${count(value)}${value % 100 >= 11 && value % 100 <= 13 ? "th" : ["th", "st", "nd", "rd"][value % 10] ?? "th"}`;

export function budgetView(data: Budget, picked: Option | undefined, why: ReactNode): { title: string; body: ReactNode } {
  const last = data.reads.at(-1)!;
  // The right option holds when no count went past the context, which the sampler
  // guarantees; checked here so a count that broke it could not be called a match.
  const within = data.reads.every(item => item.read <= data.window);
  const verdict = picked ? picked.right === within ? "Your prediction matches: " : "Your prediction does not match: " : "";
  return {
    title: `${verdict}writing its ${ordinal(last.budget)} token, your model read ${count(last.read)} tokens`,
    body: <>
      {picked && <p>You predicted “{picked.text}”.</p>}
      <p>The sample's opening is {count(data.prompt)} tokens with your run's tokeniser, and your model reads at most {count(data.window)}.</p>
      <ul className="course-feedback__list" aria-label="What your model read">
        {data.reads.map(item => <li key={item.budget}>For its {ordinal(item.budget)} new token the text so far was {count(item.sent)} tokens: {item.read >= item.sent
          ? "it read all of them."
          : `it read the last ${count(item.read)}, and the first ${count(item.sent - item.read)} no longer fitted.`}</li>)}
      </ul>
      {last.read >= last.sent && <p>Your model's context, {count(data.window)} tokens, is longer than the text grew here, so nothing fell out of it: it read more for its {ordinal(last.budget)} token only because there was more to read, and it could never read more than {count(data.window)}.</p>}
      {last.read < last.sent && <p>For its {ordinal(last.budget)} token it was reading from “{marked(last.from)}”…{last.sent - last.read >= data.prompt ? ", a part it wrote itself: none of the sample's opening was left in what it read." : "."}{/[ \n]/.test(last.from) ? " ␣ marks a space and ↵ a new line." : ""}</p>}
      {picked && <p>{why}</p>}
      <p className="course-feedback__source">Written just now once, {count(last.budget)} tokens at temperature 0 (the likeliest token each time); a budget of {count(data.reads[0]!.budget)} stops the same writing after its first {count(data.reads[0]!.budget)}. The counts are the tokens the lab's sampler ran through your model for each one (server/modellab/model/sampling.py). {data.source} Nothing is saved.</p>
    </>,
  };
}
