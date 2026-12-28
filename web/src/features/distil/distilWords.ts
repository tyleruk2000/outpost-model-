/**
 * The distillation screen's sentences and worked-out figures, written by code from the numbers
 * it is given (the recorded result in `distilRecorded.json`, a person's own result, the
 * overview's measured training times), so a test can recompute each one. The comparisons'
 * words are the shared `pairedWords` sentences, never this file's own reading of an interval.
 */
import { formatCount } from "../../components/format";
import type { Paired } from "../../components/passRateStats";
import { pairedWords } from "../../components/passRateWords";
import type { Candidate, Rate, StudentRecord, TrainingTime } from "./distilApi";

export const OF = "query";

/** A rate as a count: "175 of 210". */
export const kOfN = (rate: Pick<Rate, "k" | "n">) => `${formatCount(rate.k)} of ${formatCount(rate.n)}`;

/** A share as a percentage with one decimal below 10 and none above: "28%", "4.6%". */
export function percentOf(part: number, whole: number): string {
  if (whole <= 0) return "not counted";
  const share = (100 * part) / whole;
  return share < 10 ? `${share.toFixed(1)}%` : `${Math.round(share)}%`;
}

/** "61, 66 and 74". */
export function listWords(items: (string | number)[]): string {
  const words = items.map(item => typeof item === "number" ? formatCount(item) : item);
  if (words.length <= 1) return words.join("");
  return `${words.slice(0, -1).join(", ")} and ${words.at(-1)}`;
}

const NUMBER_WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];
export const countWord = (n: number) => NUMBER_WORDS[n] ?? formatCount(n);

/**
 * Where the GPT student stands against another model over its seeds, from the paired verdicts:
 * "on each of three seeds" only when every seed's verdict is the same, else seed by seed. Never
 * "always": three seeds of one setting are not every seed.
 */
export function overSeeds(verdicts: Record<string, Paired>, a: string, b: string): string {
  const seeds = Object.keys(verdicts).sort((x, y) => Number(x) - Number(y));
  if (seeds.length === 0) return `No seed of ${a} was scored.`;
  const first = verdicts[seeds[0]!]!.verdict;
  const same = seeds.every(seed => verdicts[seed]!.verdict === first);
  if (same && (first === "a-more" || first === "b-more")) {
    // The shared sentence for the verdict, then how many seeds it held on.
    const each = seeds.length === 1 ? "That is its one seed; another may differ."
      : `That held on each of ${countWord(seeds.length)} seeds of one setting; another seed may differ.`;
    return `${pairedWords(first, { a, b, unit: "cases", of: OF })} ${each}`;
  }
  return seeds.map(seed => `Seed ${seed}: ${pairedWords(verdicts[seed]!.verdict, { a, b, unit: "cases", of: OF })}`).join(" ");
}

// ---- training time, from the overview's measured times ----

export interface TrainingEstimate {
  /** Seconds for one arm and seed, the least and most of the measurements scaled to these updates. */
  low: number;
  high: number;
  /** Seconds for the whole job: every arm and seed in turn. */
  jobLow: number;
  jobHigh: number;
  arms: number;
  /** The measurements it rests on. */
  basis: TrainingTime[];
  /** One arm's high estimate passes the per-arm limit. */
  overArmLimit: boolean;
  overJobLimit: boolean;
}

/**
 * An honest time for a student: each measured seed of the same preset (the overview's
 * `estimates.training`, one busy Mac on 28 December 2026), as seconds per update, times these
 * updates. Null when no measurement of this preset exists. Not a promise: the basis is shown
 * beside it.
 */
export function trainingEstimate(times: TrainingTime[], candidates: Candidate[], candidate: Candidate, steps: number,
  arms: number, limits: { student_seconds: number; training_job_seconds: number }): TrainingEstimate | null {
  const stepsOf = new Map(candidates.map(entry => [entry.name, entry]));
  const basis = times.filter(time => stepsOf.get(time.candidate)?.preset === candidate.preset);
  const perUpdate = basis.flatMap(time => time.seconds.map(seconds => seconds / stepsOf.get(time.candidate)!.steps));
  if (perUpdate.length === 0 || steps <= 0) return null;
  const low = Math.min(...perUpdate) * steps;
  const high = Math.max(...perUpdate) * steps;
  return { low, high, jobLow: low * arms, jobHigh: high * arms, arms, basis,
    overArmLimit: high > limits.student_seconds, overJobLimit: high * arms > limits.training_job_seconds };
}

/** "about 15 minutes", "about 40 seconds", "about 2.5 hours". */
export function aboutTime(seconds: number): string {
  if (seconds < 90) return `about ${Math.max(1, Math.round(seconds))} seconds`;
  const minutes = seconds / 60;
  if (minutes < 90) return `about ${Math.round(minutes)} minutes`;
  return `about ${(minutes / 60).toFixed(1)} hours`;
}

/** A range of times: "about 6 to 15 minutes". */
export function timeRange(low: number, high: number): string {
  const a = aboutTime(low), b = aboutTime(high);
  if (a === b) return a;
  const unitA = a.slice(a.lastIndexOf(" ") + 1), unitB = b.slice(b.lastIndexOf(" ") + 1);
  const from = unitA === unitB ? a.slice(0, a.lastIndexOf(" ")) : a;
  return `${from} to ${b.replace("about ", "")}`;
}

// ---- states in words ----

export const SET_STATE_WORDS: Record<string, string> = {
  running: "being written", stopping: "stopping after the call in flight", stopped: "stopped", complete: "complete",
  failed: "failed", left_running: "left running when the lab stopped",
};

export const STUDENT_STATE_WORDS: Record<string, string> = {
  queued: "waiting to start", training: "training", stopping: "stopping between updates", complete: "trained",
  stopped: "stopped", failed: "failed", left_running: "left training when the lab stopped",
};

export const ARM_WORDS = { hard: "hard labels", soft: "soft targets" } as const;

/** The arms of a student's plan, in words: "hard labels, seeds 0, 1 and 2; soft targets, seed 0". */
export function planWords(plan: StudentRecord["plan"]): string {
  const by = (arm: "hard" | "soft") => plan.filter(entry => entry.arm === arm).map(entry => entry.seed);
  return (["hard", "soft"] as const).filter(arm => by(arm).length)
    .map(arm => `${ARM_WORDS[arm]}, ${by(arm).length === 1 ? "seed" : "seeds"} ${listWords(by(arm))}`).join("; ");
}

/** How often the authored test split has been read in this lab, in words. */
export function readsWords(reads: number | null, students: number | null): string {
  if (reads === null) return "The lab cannot read its count of reads of the test split.";
  if (reads === 0) return "The test split has not been read in this lab yet.";
  return `The test split has been read ${reads === 1 ? "once" : reads === 2 ? "twice" : `${formatCount(reads)} times`} in this lab, by ${formatCount(students ?? 0)} ${students === 1 ? "student" : "students"}.`;
}
