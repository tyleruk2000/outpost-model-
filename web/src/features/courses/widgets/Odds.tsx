/**
 * The newest run's next-token chances after a prompt, as bars: the model's own chances
 * (`odds.raw`), or, at another temperature, the chances the lab would pick from
 * (`odds.adjusted`), from `POST /api/inspect` on the run's latest saved step.
 */
import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import type { Candidate, RunInfo } from "../../../api/types";
import { BarList } from "../../../components/BarList";
import { ErrorState, Loading } from "../../../components/StateViews";
import { odds } from "../labData";

/** A token's text as a learner can read it: quoted, with a new line shown as ↵. */
export const shownToken = (text: string) => `“${text.replace(/\n/g, "↵")}”`;

export const percent = (value: number) => value >= 0.1 ? `${(value * 100).toFixed(1)}%` : value >= 0.001 ? `${(value * 100).toFixed(2)}%` : `${(value * 100).toPrecision(2)}%`;

/** Which saved step of the run the lab reads: its latest. */
export function savedAt(run: RunInfo): string {
  const saved = (run.steps_available ?? run.checkpoints).at(-1);
  return saved === undefined ? "" : `From your newest run, as saved after update ${saved.toLocaleString("en-GB")}.`;
}

export function oddsQuery(run: RunInfo, prompt: string, temperature: number, topK: number | null = null) {
  return {
    queryKey: ["courses", "odds", run.id, run.step, prompt, temperature, topK] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) => odds(run, prompt, temperature, signal, topK),
    staleTime: Infinity,
    retry: false,
  };
}

/** Candidates at temperature 1 are the model's own chances; at any other temperature, the reshaped ones. */
export const chancesAt = (result: { odds?: { raw: Candidate[]; adjusted: Candidate[] } }, temperature: number) =>
  (temperature === 1 ? result.odds?.raw : result.odds?.adjusted) ?? [];

/** A logit as the lab shows it: two decimals, with a true minus sign. */
const score = (logit: number) => logit.toFixed(2).replace("-", "−");

/**
 * The likeliest next tokens as bars. A tiny model's chances can all be a few per cent, so
 * a bar a chance of 1 long would leave them invisible: the longest bar is the largest
 * chance shown, and a line under the bars says so, with each true chance written beside its bar.
 */
export function OddsBars({ candidates, count = 10, label, scores = false }: { candidates: Candidate[]; count?: number; label: string; scores?: boolean }) {
  const shown = candidates.slice(0, count);
  const largest = Math.max(0, ...shown.map(candidate => candidate.prob));
  return <div className="course-odds__bars">
    <BarList label={label} format={percent}
      items={shown.map(candidate => ({ key: candidate.id, value: candidate.prob,
        label: <><span className="course-token">{shownToken(candidate.text)}</span>{scores ? <span className="course-odds__score num">score {score(candidate.logit)}</span> : null}</> }))} />
    {shown.length > 0 && <p className="course-odds__scale">{largest >= 0.9995
      ? "Scale: the longest bar is a chance of 1. The number beside each bar is its true chance."
      : `Scale: the longest bar is the largest chance shown, ${percent(largest)}, not a chance of 1. The number beside each bar is its true chance.`}</p>}
  </div>;
}

export function OddsWidget({ run, prompt, temperatures, topKs, scores = false }: {
  run: RunInfo; prompt: string; temperatures?: readonly number[]; topKs?: readonly number[]; scores?: boolean;
}) {
  const [temperature, setTemperature] = useState(temperatures?.includes(1) ? 1 : temperatures?.[0] ?? 1);
  const [topK, setTopK] = useState<number | null>(null);
  const result = useQuery(oddsQuery(run, prompt, temperature, topK));
  // With top-k, the chances the lab would pick from: every token past the k likeliest at exactly 0.
  const shown = (data: Parameters<typeof chancesAt>[0]) => topK === null ? chancesAt(data, temperature) : data.odds?.adjusted ?? [];
  return <figure className="course-widget course-odds">
    <figcaption>Your model's ten likeliest next tokens after {shownToken(prompt)}{temperatures ? `, at temperature ${temperature}` : ""}{topK !== null ? `, with top-k ${topK}: the chances the lab would pick from` : ""}.
      {" "}{savedAt(run)}</figcaption>
    {temperatures && <div className="course-odds__temperatures" role="group" aria-label="Temperature">
      {temperatures.map(value => <button key={value} type="button" className="button button--small" data-no-explain="view"
        aria-pressed={value === temperature} onClick={() => setTemperature(value)}>{value}</button>)}
    </div>}
    {topKs && <div className="course-odds__temperatures" role="group" aria-label="Top-k">
      {[null, ...topKs].map(value => <button key={value ?? "all"} type="button" className="button button--small" data-no-explain="view"
        aria-pressed={value === topK} onClick={() => setTopK(value)}>{value === null ? "Off: every token" : `Top-k ${value}`}</button>)}
    </div>}
    {result.isPending ? <Loading label="Asking your model" /> : result.isError ? <ErrorState error={result.error} retry={() => void result.refetch()} />
      : <OddsBars candidates={shown(result.data)} scores={scores} label={topK === null ? `Next-token chances at temperature ${temperature}` : `Next-token chances with top-k ${topK}`} />}
    {result.data && <p className="course-widget__note">These are 10 of {result.data.arch.vocab_size.toLocaleString("en-GB")} chances; all of them add up to 1.
      {scores ? " Each score is the model's raw output for that token. A score can be any number, even below 0; softmax turns every score into a chance above 0, and a higher score always into a higher chance." : ""}</p>}
  </figure>;
}
