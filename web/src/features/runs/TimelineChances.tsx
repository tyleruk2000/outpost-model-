/**
 * The same candidate next tokens followed across a run's saved steps: for the
 * attention panel's prompt, each candidate's chance at every step read
 * (`POST /api/runs/{id}/timeline/chances`). The candidates are the five likeliest at
 * the timeline's last step, so the same IDs are followed back to the first. Each
 * chance comes from a softmax over the whole vocabulary, as Explore's odds do; the
 * rest of the vocabulary's share is shown beside them. Read only when asked, since it
 * opens every step's file once more.
 */

import { useMemo, useState } from "react";
import type { QueryKey } from "@tanstack/react-query";
import { api } from "../../api/client";
import type { TimelineChances, TimelineChancesRequest, Token } from "../../api/types";
import { Explained } from "../../components/ControlHelp";
import { formatCount, formatProbability } from "../../components/format";
import { LineChart } from "../../components/LineChart";
import { ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { pieceName } from "../learning/TrainingExample";
import { runPath } from "./queries";
import { framesInOrder, type TimelineSource, type TimelineText, useTimeline } from "./timelineHelpers";

export interface ChancesFrame {
  chances: number[];
  others: number;
}

export type ChancesMeta = Pick<TimelineChances, "tokens" | "position" | "truncated" | "candidates" | "candidate_tokens">;

function textKey(prompt: TimelineText): string {
  return "ids" in prompt ? `ids:${prompt.ids.join(",")}` : `text:${prompt.text}`;
}

export function chancesKey(runId: string, prompt: TimelineText): QueryKey {
  return ["runs", runId, "timeline", "chances", textKey(prompt)];
}

/**
 * The first request asks the timeline's last step alone which candidates are likeliest;
 * every request after it, that one's included, names those candidates and the prompt's ids.
 */
export function chancesSource(runId: string, prompt: TimelineText, last: number): TimelineSource<TimelineChances, ChancesFrame, ChancesMeta> {
  const path = `${runPath(runId)}/timeline/chances`;
  return {
    fetch: async (steps, meta, signal) => {
      let known = meta;
      if (!known) {
        const first = await api.post<TimelineChances>(path, { ...prompt, position: null, steps: [last] } satisfies TimelineChancesRequest, { signal });
        known = first;
      }
      const body: TimelineChancesRequest = { ids: known.tokens.map((token) => token.id), position: known.position, candidates: known.candidates, steps };
      return api.post<TimelineChances>(path, body, { signal });
    },
    split: ({ tokens, position, truncated, candidates, candidate_tokens, steps, chances, others }) => ({
      meta: { tokens, position, truncated, candidates, candidate_tokens },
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
  const last = covered.at(-1) ?? 0;
  const query = useTimeline(chancesKey(runId, prompt), chancesSource(runId, prompt, last), covered);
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
        After the last token of the prompt, the five tokens likeliest at step {formatCount(last)}, followed back through every step read.
        {meta.truncated ? " The prompt was longer than the model's context, so only its last tokens were read." : ""}
        {query.data && !query.data.complete ? ` Read ${formatCount(frames.length)} of ${formatCount(covered.length)} steps.` : ""}
      </p>
      {step === undefined ? null : at ? (
        <TableScroll label="Chances at this step">
          <table className="table">
            <caption>Step {formatCount(step)}</caption>
            <thead><tr><th scope="col">Token</th><th scope="col">ID</th><th scope="col">Chance</th></tr></thead>
            <tbody>
              {meta.candidate_tokens.map((token, c) => (
                <tr key={token.id}><td>{candidateName(token)}</td><td className="num">{token.id}</td><td className="num">{formatProbability(at.frame.chances[c] ?? 0)}</td></tr>
              ))}
              <tr><td colSpan={2}>Every other token</td><td className="num">{formatProbability(at.frame.others)}</td></tr>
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
