/**
 * The evaluation lesson's own fixed words: outcomes, scorers, run states, how a call ended,
 * and the sentences a run's record supports (its progress, its load, the seed an interval
 * uses). The shared pass-rate sentences are `components/passRateWords.ts`'s; nothing here
 * reads an interval or chooses a verdict, and nothing says "significant" or "better".
 */
import { formatCount, formatDate } from "../../components/format";
import { plural } from "../../components/passRateWords";
import type { Ended, Load, Outcome, RunState, RunSummary, ScorerId, SettingReport } from "./evaluationApi";

export const OUTCOME_WORDS: Record<Outcome, string> = {
  right: "right",
  "wrong-answer": "wrong answer",
  "no-answer": "no answer found",
};

export const SCORER_NAMES: Record<ScorerId, string> = {
  strict: "Strict answer line",
  tolerant: "Tolerant answer line",
  anywhere: "Right number anywhere",
  "exact-text": "Exact text",
};

/** What each code scorer counts as right (`server/modellab/evaluation/scorers.py`). */
export const SCORER_RULES: Record<ScorerId, string> = {
  strict: "The reply’s last line of the form “Answer: 58”, with nothing else on it: no brackets, units or commas. No such line is no answer found.",
  tolerant: "The last “Answer:” anywhere in the reply, also read through angle brackets, a $ sign, bold marks, thousands commas or a unit after the number.",
  anywhere: "Any number in the reply that equals the expected one, the Agents lab’s rule. It never finds no answer, so it passes a reply whose working holds the right number even when its last line is wrong.",
  "exact-text": "For a case whose answer is text: the tolerant answer line’s text, trimmed and compared without regard to capitals.",
};

export const STATE_WORDS: Record<RunState, string> = {
  running: "Running",
  stopping: "Stopping after the call in flight",
  complete: "Complete",
  stopped: "Stopped",
  failed: "Failed",
  interrupted: "Interrupted: the lab stopped while this run was going",
};

/**
 * Where the count of looks at the held-out cases is shown: what it does not see. The count is
 * kept in the set's own file (`SetStore.look`), so the same cases in another set start their
 * own count (the phase 3 review, "What the counter does not see").
 */
export const LOOKS_ARE_THIS_SETS = "The count is this set’s own: another set holding the same cases (a second copy of the garden set, or this set made again after it was deleted) starts its own count at 0, and its held-out run is answered from the saved replies.";

/** How a call ended, in words (the Gateway's `upstream.send` outcomes). */
export const ENDED_WORDS: Record<Ended, string> = {
  ok: "answered",
  timed_out: "timed out",
  not_answering: "Ollama was not answering",
  refused: "refused",
  server_error: "Ollama answered with an error",
  too_large: "the reply was too large",
  bad_reply: "the reply could not be read",
};

const one = (value: number) => value.toLocaleString("en-GB", { maximumFractionDigits: 1, minimumFractionDigits: 1 });

/** A setting in words: "qwen3:0.6b, prompt steps, temperature 0.7". */
export function settingLabel(setting: Pick<SettingReport, "model" | "prompt" | "temperature">): string {
  return `${setting.model}, prompt ${setting.prompt}, temperature ${setting.temperature}`;
}

/** A run as the page names it: when it started and the end of its id, which its folder and Storage name. */
export function runLabel(run: { id: string; started: string; spec: { cases: unknown } }): string {
  return `Run of ${formatDate(run.started)}${run.spec.cases === "held-out" ? ", held-out cases" : ""} (${run.id.slice(-6)})`;
}

/** "118 of 320 calls; 64 from the saved replies, 54 sent; 2 did not end ok." */
export function progressLine(summary: Pick<RunSummary, "held" | "calls" | "from_store" | "sent" | "not_ok">): string {
  const parts = [`${formatCount(summary.held)} of ${formatCount(summary.calls)} ${summary.calls === 1 ? "call" : "calls"}`,
    `${formatCount(summary.from_store)} from the saved replies, ${formatCount(summary.sent)} sent`];
  const notOk = summary.not_ok.length;
  return `${parts.join("; ")}${notOk ? `; ${formatCount(notOk)} did not end ok` : ""}.`;
}

/**
 * The machine's load beside a run's times (`os.getloadavg` and the core count, at the start
 * and the end), and what a load above the core count means for its times.
 */
export function loadSentence(start: Load | null, end: Load | null): string | null {
  const parts: string[] = [];
  if (start?.load_1m != null) parts.push(`at the start ${one(start.load_1m)}`);
  if (end?.load_1m != null) parts.push(`at the end ${one(end.load_1m)}`);
  if (!parts.length) return null;
  const cores = start?.cores ?? end?.cores ?? null;
  const busy = cores != null && [start?.load_1m, end?.load_1m].some(load => load != null && load > cores);
  return `The machine’s one-minute load average was ${parts.join(", ")}${cores != null ? ` on ${cores} cores` : ""}.${busy
    ? " That is above the core count, so other work was waiting for the processor and this run’s times may be slower than this computer gives when it is quiet." : ""}`;
}

/** The calls marked as sent while other lab work was using Ollama, counted (each line names it). */
export function otherWorkSentence(count: number): string | null {
  if (!count) return null;
  return `${formatCount(count)} ${count === 1 ? "call was" : "calls were"} sent while other lab work was also using Ollama; their times shared the model with that work.`;
}

/** The calls left out of every figure because they did not end ok. */
export function notOkSentence(count: number): string {
  return count ? `${formatCount(count)} ${count === 1 ? "call" : "calls"} did not end ok and ${count === 1 ? "is" : "are"} left out of every count and pass rate.`
    : "Every call held ended ok, so none is left out.";
}

/** Which outcome of a case each pass rate and interval uses, and over which cases. */
export function seedSentence(seeds: readonly number[], finished: { cases: number; planned: number }): string {
  const over = `${formatCount(finished.cases)} of the ${formatCount(finished.planned)} planned tuning ${plural("case", finished.planned)}, the ones every setting has finished`;
  if (!seeds.length) return `Nothing is scored on ${over}.`;
  const which = seeds.length === 1 ? `seed ${seeds[0]}` : `seeds ${seeds.slice(0, -1).join(", ")} and ${seeds.at(-1)}, by setting`;
  return `Each pass rate and its interval takes one outcome per case, at the setting’s smallest seed (${which}), because calls of one case at several seeds are not independent. They are over ${over}.`;
}

/**
 * The design's spike (`docs/superpowers/specs/2026-12-28-evaluation-lesson-design.md`, "The
 * spike"): 20 generated garden problems, two prompts, two models, seeds 1 and 2, temperature
 * 0.7, so 40 replies a row, measured once on 28 December 2026 on the owner's Mac while it was
 * very busy. A test checks each row against the design's table.
 */
export const SPIKE = {
  when: "28 December 2026",
  rows: [
    { model: "qwen3:0.6b", prompt: "short", strict: 0, tolerant: 19, anywhere: 32, calls: 40 },
    { model: "qwen3:0.6b", prompt: "steps", strict: 0, tolerant: 8, anywhere: 33, calls: 40 },
    { model: "qwen3:1.7b", prompt: "short", strict: 4, tolerant: 12, anywhere: 40, calls: 40 },
    { model: "qwen3:1.7b", prompt: "steps", strict: 21, tolerant: 21, anywhere: 21, calls: 40 },
  ],
  prompts: {
    short: "Solve the problem. End with a line 'Answer: <number>'.",
    steps: "Solve the problem step by step, one short line per step. End with a line 'Answer: <number>'.",
  },
} as const;

/**
 * Reply endings from the spike on which the scorers disagree, each with every scorer's
 * outcome (`server/tests/fixtures/evaluation_spike_endings.json`, which keeps only the last
 * line of each reply; a test checks each against it).
 */
export const SPIKE_ENDINGS: readonly { ending: string; expected: number; strict: Outcome; tolerant: Outcome; anywhere: Outcome }[] = [
  { ending: "Answer: <58>", expected: 58, strict: "no-answer", tolerant: "right", anywhere: "right" },
  { ending: "Answer: <number> 16.5", expected: 16.5, strict: "no-answer", tolerant: "no-answer", anywhere: "right" },
  { ending: "Answer: <number>", expected: 106, strict: "no-answer", tolerant: "no-answer", anywhere: "wrong-answer" },
];
