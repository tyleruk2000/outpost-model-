/**
 * The same candidate next tokens followed across a run's saved steps: for the
 * attention panel's prompt, each candidate's chance at every step read
 * (`POST /api/runs/{id}/timeline/chances`). The candidates are the five likeliest at
 * the timeline's last step that opens, so the same IDs are followed back to the first. Each
 * chance comes from a softmax over the whole vocabulary, as Explore's odds do; the
 * rest of the vocabulary's share is shown beside them. Read only when asked, since it
 * opens every step's file once more.
 */

import { useMemo, useState } from "react";
import type { QueryKey } from "@tanstack/react-query";
import { ApiError, api } from "../../api/client";
import type { TimelineChances, TimelineChancesRequest, Token } from "../../api/types";
import { Explained } from "../../components/ControlHelp";
import { formatCount, formatProbability } from "../../components/format";
import { LineChart } from "../../components/LineChart";
import { ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { pieceName } from "../learning/index.trainingExample";
import { runPath } from "../../api/runQueries";
import { framesInOrder, listSteps, type TimelineSource, type TimelineText, useTimeline } from "./timelineHelpers";

export interface ChancesFrame {
  chances: number[];
  others: number;
}

/** One answer, with the step whose likeliest tokens became the candidates and the later steps that could not be opened for that. */
export type ChancesAnswer = TimelineChances & { chosen_at: number; passed_over: number[] };

export type ChancesMeta = Pick<ChancesAnswer, "tokens" | "position" | "truncated" | "candidates" | "candidate_tokens" | "chosen_at" | "passed_over">;

function textKey(prompt: TimelineText): string {
  return "ids" in prompt ? `ids:${prompt.ids.join(",")}` : `text:${prompt.text}`;
}

export function chancesKey(runId: string, prompt: TimelineText): QueryKey {
  return ["runs", runId, "timeline", "chances", textKey(prompt)];
}

/** Whether `error` says the step asked for could not be opened (its file is gone or unreadable). */
function notOpened(error: unknown): boolean {
  return error instanceof ApiError && error.code === "checkpoint_not_found";
}

/**
 * The first request asks the timeline's last step alone which candidates are likeliest;
 * if that step cannot be opened, the step before it, and so on back to the first.
 * Every request after it, that one's included, names those candidates and the prompt's ids.
 */
export function chancesSource(runId: string, prompt: TimelineText, covered: number[]): TimelineSource<ChancesAnswer, ChancesFrame, ChancesMeta> {
  const path = `${runPath(runId)}/timeline/chances`;
  const choose = async (signal: AbortSignal): Promise<ChancesMeta> => {
    const passed: number[] = [];
    for (const step of [...covered].reverse()) {
      try {
        const first = await api.post<TimelineChances>(path, { ...prompt, position: null, steps: [step] } satisfies TimelineChancesRequest, { signal });
        return { ...first, chosen_at: step, passed_over: passed.reverse() };
      } catch (error) {
        // Any other refusal (the prompt, the run) is the same at every step.
        if (!notOpened(error) || step === covered[0]) throw error;
        passed.push(step);
      }
    }
    throw new Error("The timeline has no steps to read.");
  };
  return {
    fetch: async (steps, meta, signal) => {
      const known = meta ?? await choose(signal);
      const body: TimelineChancesRequest = { ids: known.tokens.map((token) => token.id), position: known.position, candidates: known.candidates, steps };
      const answer = await api.post<TimelineChances>(path, body, { signal });
      return { ...answer, chosen_at: known.chosen_at, passed_over: known.passed_over };
    },
    split: ({ tokens, position, truncated, candidates, candidate_tokens, chosen_at, passed_over, steps, chances, others }) => ({
      meta: { tokens, position, truncated, candidates, candidate_tokens, chosen_at, passed_over },
      frames: steps.map((step, k) => [step, { chances: chances[k] ?? [], others: others[k] ?? 0 }]),
    }),
  };
}

/**
 * A candidate named as every other screen names a token (`pieceName`). The character
 * and whole-word tokenisers give ID 0 to the unknown token, written as U+FFFD; a
 * byte-pair tokeniser has none, and its ID 0 is a byte.
 */
export function candidateName(token: Token): string {
  return pieceName({ ...token, kind: token.id === 0 && token.text === "\uFFFD" ? "unknown" : "piece" });
}

function Chances({ runId, prompt, covered, step }: { runId: string; prompt: TimelineText; covered: number[]; step: number | undefined }) {
  const query = useTimeline(chancesKey(runId, prompt), chancesSource(runId, prompt, covered), covered);
  const frames = useMemo(() => (query.data ? framesInOrder(query.data) : []), [query.data]);
  const meta = query.data?.meta;
  const series = useMemo(
    () => (meta ? meta.candidate_tokens.map((token, c) => ({
      name: `${candidateName(token)} (ID ${token.id})`,
      points: frames.map(({ step: x, frame }) => ({ x, y: frame.chances[c] ?? 0 })),
      dots: true,
      dash: c % 2 ? "6 3" : undefined,
    })) : []),
    [meta, frames],
  );
  if (query.isError) return <ErrorState error={query.error} retry={() => void query.refetch()} />;
  if (!meta) return <Loading label="Reading the chances at each step" />;
  const at = frames.find((one) => one.step === step);
  return (
    <div className="timeline-view">
      <p className="timeline__figures">
        After the last token of the prompt, the five tokens likeliest at step {formatCount(meta.chosen_at)}, followed back through every step read.
        {meta.passed_over.length > 0 ? ` ${capitalised(listSteps(meta.passed_over, formatCount))} could not be opened, so the candidates were chosen at the latest step that could.` : ""}
        {meta.truncated ? " The prompt was longer than the model's context, so only its last tokens were read." : ""}
        {query.data && !query.data.complete ? ` Read ${formatCount(frames.length)} of ${formatCount(covered.length)} steps.` : ""}
      </p>
      {step === undefined ? null : at ? (
        <TableScroll label="Chances at this step">
          <table className="data-table teaching-table">
            <caption>Step {formatCount(step)}</caption>
            <thead><tr><th scope="col">Token</th><th scope="col" className="data-table__num">ID</th><th scope="col" className="data-table__num">Chance</th></tr></thead>
            <tbody>
              {meta.candidate_tokens.map((token, c) => (
                <tr key={token.id}><td>{candidateName(token)}</td><td className="data-table__num">{token.id}</td><td className="data-table__num">{formatProbability(at.frame.chances[c] ?? 0)}</td></tr>
              ))}
              <tr><td colSpan={2}>Every other token</td><td className="data-table__num">{formatProbability(at.frame.others)}</td></tr>
            </tbody>
          </table>
        </TableScroll>
      ) : (
        <p className="timeline__note" role="status">
          {query.data?.missing.includes(step) ? `Step ${formatCount(step)}'s file could not be opened, so it has no chances.` : `The chances at step ${formatCount(step)} have not been read yet.`}
        </p>
      )}
      {frames.length > 0 ? (
        <LineChart series={series} xLabel="Step" yLabel="Chance" markers={step === undefined ? [] : [{ x: step, label: `step ${formatCount(step)}` }]}
          height={180} formatY={formatProbability} />
      ) : null}
    </div>
  );
}

function capitalised(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

export function ChancesPanel({ runId, prompt, covered, step }: { runId: string; prompt: TimelineText; covered: number[]; step: number | undefined }) {
  const [asked, setAsked] = useState<TimelineText | null>(null);
  const current = asked !== null && textKey(asked) === textKey(prompt);
  return current ? <Chances runId={runId} prompt={asked} covered={covered} step={step} /> : (
    <Explained action="runs.timeline.chances">
      {control => <button {...control} type="button" className="button" disabled={covered.length === 0} onClick={() => setAsked(prompt)}>
        Follow the next-token chances
      </button>}
    </Explained>
  );
}
