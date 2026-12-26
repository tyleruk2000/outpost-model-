/**
 * "Your" tokeniser and "your" model, as the course's live widgets and computed answers
 * read them: the newest GPT run that has a saved step, and its own tokeniser; with no
 * such run, the newest ready tokeniser. A lesson that names a tokeniser (`Lesson.tokeniser`,
 * the one its do-it step made) uses that one instead: the tokeniser the course's do-it
 * passed on, as its progress records it (`found`), while it is still ready, else the
 * newest of that type and size, so a lab that already held other runs, or made a newer
 * tokeniser of another kind, still shows the lesson's own. With none of that type and
 * size it uses no other (`tokeniserWanted`): the lesson's IDs and pieces would not match
 * one of another kind, so the step says what it needs instead. A lesson about training
 * (`Lesson.run === "scratch"`) reads the newest run trained from scratch instead, finished
 * first, as the server's `run_finished` check does, with that run's own tokeniser.
 * Every widget says which one it used.
 */
import { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "../../api/client";
import { runsQuery } from "../../api/queries";
import type { EncodeResult, InspectResult, Neighbour, OneStepResult, RunInfo, RunMetrics, TokeniserInfo } from "../../api/types";
import type { Lesson } from "../../content/courses/types";
import type { CourseProgress } from "./api";
import { newest } from "../../components/newest";
import { tokenisersQuery } from "../../api/tokeniserQueries";

export interface CourseLab {
  run: RunInfo | undefined;
  tokeniser: TokeniserInfo | undefined;
  /** False when `tokeniser` is the lesson's own and the run reads a different one. */
  tokeniserIsRuns?: boolean;
  /**
   * The newest GPT run with a saved step that started from random weights (not a
   * fine-tune), finished ones first, for the lessons about training.
   */
  scratchRun?: RunInfo | undefined;
  /** True when `run` is `scratchRun` because the lesson reads runs trained from scratch. */
  scratch?: boolean;
  /** Every finished GPT run trained from scratch with a saved step, newest first: the runs course 2 compares (the `scratch_runs_finished` check counts the same). */
  scratchRuns?: RunInfo[];
  /** The tokeniser the lesson names, when the lab holds ready tokenisers but none of that type and size (`tokeniser` is then undefined). */
  tokeniserWanted?: { type: string; vocab_size: number };
}

/** What a lesson asks of the lab: its own tokeniser, and which run it reads. */
export type LabWish = Pick<Lesson, "tokeniser" | "run">;

const saved = (run: RunInfo) => run.kind === "gpt" && (run.steps_available ?? run.checkpoints).length > 0;

/** The tokeniser the course's latest passed do-it found (`tokeniser_ready`), from its progress. */
export function madeTokeniser(progress: CourseProgress | undefined): string | undefined {
  const found = Object.values(progress?.steps ?? {}).filter(step => step.done && step.found?.kind === "tokeniser");
  return found.sort((a, b) => a.at.localeCompare(b.at)).at(-1)?.found?.id;
}

/** `made`: the ID of the tokeniser the course's do-it passed on (`madeTokeniser`). */
export function pickLab(runs: readonly RunInfo[], tokenisers: readonly TokeniserInfo[], wish?: LabWish, made?: string): CourseLab {
  const prefer = wish?.tokeniser;
  const fromScratch = runs.filter(item => saved(item) && item.config.native_fine_tuning == null);
  const scratchRun = newest(fromScratch.filter(item => item.status === "finished")) ?? newest(fromScratch);
  const run = wish?.run === "scratch" ? scratchRun : newest(runs.filter(saved));
  const ready = tokenisers.filter(item => item.status === "ready");
  const own = run ? ready.find(item => item.id === run.config.tokeniser_id) : undefined;
  const fits = prefer ? ready.filter(item => item.type === prefer.type && item.vocab_size === prefer.vocab_size) : [];
  const tokeniser = prefer ? fits.find(item => item.id === made) ?? newest(fits) : own ?? newest(ready);
  // Newest first, as the server lists them: by time, then by id.
  const scratchRuns = fromScratch.filter(item => item.status === "finished")
    .sort((a, b) => a.created_at === b.created_at ? (a.id < b.id ? 1 : -1) : a.created_at < b.created_at ? 1 : -1);
  return {
    run, tokeniser, tokeniserIsRuns: !run || !tokeniser || tokeniser.id === run.config.tokeniser_id, scratchRun, scratch: wish?.run === "scratch", scratchRuns,
    ...(prefer && !tokeniser && ready.length > 0 ? { tokeniserWanted: { type: prefer.type, vocab_size: prefer.vocab_size } } : {}),
  };
}

/** `progress`: the course's own, so a lesson that names a tokeniser reads the one its do-it passed on. */
export function useCourseLab(wish?: LabWish, progress?: CourseProgress) {
  const runs = useQuery(runsQuery);
  const tokenisers = useQuery(tokenisersQuery);
  const queries = [runs, tokenisers];
  const type = wish?.tokeniser?.type, size = wish?.tokeniser?.vocab_size, reads = wish?.run;
  const made = madeTokeniser(progress);
  const lab = useMemo(() => runs.data && tokenisers.data
    ? pickLab(runs.data, tokenisers.data, { ...(type && size ? { tokeniser: { type, vocab_size: size } } : {}), ...(reads ? { run: reads } : {}) }, made)
    : undefined, [runs.data, tokenisers.data, type, size, reads, made]);
  return {
    lab,
    pending: queries.some(query => query.isPending),
    error: queries.find(query => query.isError)?.error ?? null,
    retry: () => { for (const query of queries) if (query.isError) void query.refetch(); },
  };
}

export const TOKENISER_TYPES: Record<string, string> = { char: "character", word: "whole-word", bpe: "byte-pair" };

export function encode(tokeniser: TokeniserInfo, text: string, signal?: AbortSignal) {
  return api.post<EncodeResult>(`/api/tokenisers/${encodeURIComponent(tokeniser.id)}/encode`, { text }, { signal });
}

/** The run's next-token chances after `prompt`, at `temperature` (and keeping the `topK` likeliest, if given), from its latest saved step. */
export function odds(run: RunInfo, prompt: string, temperature = 1, signal?: AbortSignal, topK: number | null = null) {
  return api.post<InspectResult>("/api/inspect", { run_id: run.id, step: savedStep(run), text: prompt, parts: ["odds"], temperature, ...(topK === null ? {} : { top_k: topK }) }, { signal });
}

/** The prompt as the run reads it: the tokens kept (cut to its context) and whether it was cut. */
export function readPrompt(run: RunInfo, prompt: string, signal?: AbortSignal) {
  return api.post<InspectResult>("/api/inspect", { run_id: run.id, text: prompt, parts: [] }, { signal });
}

/** Every token of `text` as the run's own model cuts it, before any cut to its context. */
export function allTokens(run: RunInfo, text: string, signal?: AbortSignal) {
  return api.post<EncodeResult>(`/api/runs/${encodeURIComponent(run.id)}/encode`, { text, step: null }, { signal });
}

export const contextLength = (run: RunInfo) => Number(run.config.block_size);

/**
 * The run's latest saved step as the lab's list of runs last reported it (null: the
 * server's latest). The widgets name it in every reading, so a run still training cannot
 * save a newer step between two readings that are compared, and the caption's "as saved
 * after update N" is the step every number came from.
 */
export const savedStep = (run: RunInfo): number | null => (run.steps_available ?? run.checkpoints).at(-1) ?? null;

/** The run's next-token chances for a prompt given as token IDs (used as they are), from its latest saved step. */
export function oddsOfIds(run: RunInfo, ids: readonly number[], signal?: AbortSignal) {
  return api.post<InspectResult>("/api/inspect", { run_id: run.id, step: savedStep(run), ids, parts: ["odds"] }, { signal });
}

/** The rows of the run's embedding table for these token IDs, from its latest saved step (`embeddings.token`). */
export function embeddingRows(run: RunInfo, ids: readonly number[], signal?: AbortSignal) {
  return api.post<InspectResult>("/api/inspect", { run_id: run.id, step: savedStep(run), ids, parts: ["embeddings"] }, { signal });
}

/** The tokens whose embedding rows point most nearly the same way as `id`'s, at the run's latest saved step. */
export function nearest(run: RunInfo, id: number, k: number, signal?: AbortSignal) {
  return api.post<Neighbour[]>(`/api/runs/${encodeURIComponent(run.id)}/neighbours`, { token_id: id, k, step: savedStep(run) }, { signal });
}

/** Every update the run recorded: its loss and learning rate among them. */
export function runMetrics(run: RunInfo, signal?: AbortSignal) {
  return api.get<RunMetrics>(`/api/runs/${encodeURIComponent(run.id)}/metrics`, { signal });
}

/**
 * The full checkpoint (one with the optimiser's state) to replay an update from: the
 * latest before the run's own last update, so the update replayed is one the run really
 * took (One step from checkpoint N takes the run's update N + 1); the latest when there
 * is none before it; null when the run has none yet.
 */
export function replayFrom(run: RunInfo): number | null {
  const before = run.checkpoints.filter(step => step < run.step);
  return before.at(-1) ?? run.checkpoints.at(-1) ?? null;
}

/** One update of the run, taken in memory on the server from `replayFrom`'s checkpoint: nothing is written to the run. */
export function oneUpdate(run: RunInfo, signal?: AbortSignal) {
  return api.post<OneStepResult>(`/api/runs/${encodeURIComponent(run.id)}/one-step`,
    { step: replayFrom(run), seed: null, steps: 1, weight: "largest" }, { signal });
}

/** Where the run's first update is taken again from: its saved step 0, or (with none) the starting weights its settings make (null). */
export const firstBatchFrom = (run: RunInfo): 0 | null => run.checkpoints.includes(0) ? 0 : null;

/** The run's first update, taken again in memory: its batch and every position's penalty before any training. Nothing is written to the run. */
export function firstBatch(run: RunInfo, signal?: AbortSignal) {
  return api.post<OneStepResult>(`/api/runs/${encodeURIComponent(run.id)}/one-step`,
    { step: firstBatchFrom(run), seed: null, steps: 1, weight: "largest" }, { signal });
}
