/**
 * The evaluation lesson's own fixed words: outcomes, scorers, run states, how a call ended,
 * and the sentences a run's record supports (its progress, its load, the seed an interval
 * uses). The shared pass-rate sentences are `components/passRateWords.ts`'s; nothing here
 * reads an interval or chooses a verdict, and nothing says "significant" or "better".
 */
import { formatCount, formatDate } from "../../components/format";
import { plural } from "../../components/passRateWords";
import type { Ended, JudgeStatement, LabLooks, Load, Outcome, RunState, RunSummary, ScorerId, SettingReport, Verdict } from "./evaluationApi";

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
 * Where the count of looks at the held-out cases is shown: what it follows and what removes it
 * (`server/modellab/evaluation/looks.py`, phase 5). It replaced phase 4's sentence saying the
 * count was the set's own.
 */
export const LOOKS_FOLLOW_CASES = "The count follows each case’s question, not its expected answer or the set: the same cases in another set, a case renamed or respaced, a case whose expected answer is corrected, or this set made again after it was deleted, carry their count. Deleting a set, or every set, keeps it; only resetting the lab’s data removes it. A case whose question is reworded (beyond capitals and spacing) still counts as another case, and starts at 0. Two held-out cases that ask the same question are one case in this count, and a look at both counts once.";

const times = (n: number) => n === 1 ? "once" : n === 2 ? "twice" : `${formatCount(n)} times`;

/**
 * How often a set's held-out cases have been looked at anywhere in this lab, in words, from
 * the server's `lab_looks` (never a 0 for a count that could not be read).
 */
export function labLooksSentence(looks: LabLooks | undefined): string {
  if (!looks) return "The lab’s count of looks at these held-out cases was not sent.";
  if (looks.error) return `${looks.error.message}${looks.error.hint ? ` ${looks.error.hint}` : ""}`;
  if (!looks.cases) return "This set has no held-out cases.";
  const one = looks.tuning_elsewhere === 1;
  const elsewhere = looks.tuning_elsewhere
    ? ` ${formatCount(looks.tuning_elsewhere)} of them ${one ? "is" : "are"} also ${one ? "a tuning case" : "tuning cases"} of another set, or ${one ? "was" : "were"} in a tuning run’s plan in this lab (in a set kept now or deleted since), so ${one ? "its outcome" : "their outcomes"} may have been seen without a look: ${one ? "it is" : "they are"} not unseen.` : "";
  if (!looks.looked) return `None of these ${formatCount(looks.cases)} held-out cases has been looked at anywhere in this lab.${elsewhere}`;
  const every = "counting every set that holds them";
  if (looks.looked < looks.cases) {
    return `${formatCount(looks.looked)} of these ${formatCount(looks.cases)} held-out cases ${looks.looked === 1 ? "has" : "have"} been looked at in this lab, ${every}; the most looked at, ${times(looks.most)}.${elsewhere}`;
  }
  const each = looks.least === looks.most ? `each ${times(looks.most)}` : `from ${formatCount(looks.least)} to ${formatCount(looks.most)} times each`;
  const who = looks.cases === 1 ? "The one held-out case has" : `All ${formatCount(looks.cases)} of these held-out cases have`;
  return `${who} been looked at in this lab, ${every}: ${looks.cases === 1 ? times(looks.most) : each}.${elsewhere}`;
}

/** The judge's statements, each chosen by the server only when the run's own counts show it (`report.judge_report`). */
export function judgeStatement(s: JudgeStatement): string {
  switch (s.id) {
    case "lenient": return `With prompt ${s.prompt}, this judge called ${formatCount(s.k)} of the ${formatCount(s.m)} replies the code scorer marks not right correct.`;
    case "self-disagreement": return `With prompt ${s.prompt}, asked twice at temperature ${s.temperature ?? "(not recorded)"}, this judge gave a different verdict on ${formatCount(s.k)} of ${formatCount(s.m)} replies.`;
    case "wording-not-turned": return `Turning the question round (${s.plain} against ${s.inverted}) did not turn the verdict round on ${formatCount(s.k)} of ${formatCount(s.m)} replies.`;
    case "first-both": return `With prompt ${s.prompt}, this judge picked the first reply in both orders on ${formatCount(s.k)} of ${formatCount(s.m)} pairs.`;
    case "second-both": return `With prompt ${s.prompt}, this judge picked the second reply in both orders on ${formatCount(s.k)} of ${formatCount(s.m)} pairs.`;
    case "order-unchanged": return `With prompt ${s.prompt}, on these ${formatCount(s.m)} pairs the order did not change the choice.`;
  }
}

export const VERDICT_WORDS: Record<Verdict, string> = { right: "correct", "wrong-answer": "not correct", "no-verdict": "no verdict" };

/** A number to three decimals, for variances and standard errors. */
export const three = (value: number) => value.toLocaleString("en-GB", { maximumFractionDigits: 3, minimumFractionDigits: 3 });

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
