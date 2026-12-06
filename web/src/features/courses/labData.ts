/**
 * "Your" tokeniser and "your" model, as the course's live widgets and computed answers
 * read them: the newest GPT run that has a saved step, and its own tokeniser; with no
 * such run, the newest ready tokeniser. A lesson that names a tokeniser (`Lesson.tokeniser`,
 * the one its do-it step made) uses the newest of that type and size instead, so a lab
 * that already held other runs still shows the lesson's own. Every widget says which one it used.
 */
import { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "../../api/client";
import { runsQuery } from "../../api/queries";
import type { EncodeResult, InspectResult, RunInfo, TokeniserInfo } from "../../api/types";
import type { Lesson } from "../../content/courses/types";
import { newest } from "../../components/newest";
import { tokenisersQuery } from "../tokenisers/queries";

export interface CourseLab {
  run: RunInfo | undefined;
  tokeniser: TokeniserInfo | undefined;
  /** False when `tokeniser` is the lesson's own and the run reads a different one. */
  tokeniserIsRuns?: boolean;
  /** The newest GPT run with a saved step that started from random weights (not a fine-tune), for the lessons about training. */
  scratchRun?: RunInfo | undefined;
}

export function pickLab(runs: readonly RunInfo[], tokenisers: readonly TokeniserInfo[], prefer?: Lesson["tokeniser"]): CourseLab {
  const run = newest(runs.filter(item => item.kind === "gpt" && (item.steps_available ?? item.checkpoints).length > 0));
  const ready = tokenisers.filter(item => item.status === "ready");
  const own = run ? ready.find(item => item.id === run.config.tokeniser_id) : undefined;
  const lessons = prefer ? newest(ready.filter(item => item.type === prefer.type && item.vocab_size === prefer.vocab_size)) : undefined;
  const tokeniser = lessons ?? own ?? newest(ready);
  const scratchRun = newest(runs.filter(item => item.kind === "gpt" && item.config.native_fine_tuning == null && (item.steps_available ?? item.checkpoints).length > 0));
  return { run, tokeniser, tokeniserIsRuns: !run || !tokeniser || tokeniser.id === run.config.tokeniser_id, scratchRun };
}

export function useCourseLab(prefer?: Lesson["tokeniser"]) {
  const runs = useQuery(runsQuery);
  const tokenisers = useQuery(tokenisersQuery);
  const queries = [runs, tokenisers];
  const type = prefer?.type, size = prefer?.vocab_size;
  const lab = useMemo(() => runs.data && tokenisers.data
    ? pickLab(runs.data, tokenisers.data, type && size ? { type, vocab_size: size } : undefined) : undefined, [runs.data, tokenisers.data, type, size]);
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

/** The run's next-token chances after `prompt`, at `temperature`, from its latest saved step. */
export function odds(run: RunInfo, prompt: string, temperature = 1, signal?: AbortSignal) {
  return api.post<InspectResult>("/api/inspect", { run_id: run.id, text: prompt, parts: ["odds"], temperature }, { signal });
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
