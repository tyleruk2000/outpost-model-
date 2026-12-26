/**
 * Pieces of the comparison of runs shared by a comparison of runs made here
 * (`CompareRuns.tsx`) and one that includes runs on other machines
 * (`FleetComparison.tsx`): the live losses of local runs, a setting's value in the
 * form's words, a titled section, the loss chart and the samples side by side.
 */

import { useQueries, useQueryClient } from "@tanstack/react-query";
import { type ReactNode, useId, useMemo, useState } from "react";
import { Link } from "react-router";
import { useLiveEvents } from "../../api/events";
import type { LabEvent, RunLosses, SettingField } from "../../api/types";
import { ContextHelp } from "../../components/ContextHelp";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { formatCount, formatLearningRate } from "../../components/format";
import { LineChart } from "../../components/LineChart";
import { switchIsOn } from "../train/index.form";
import { type LossAxis, lossSeries, nearestEval } from "./compare";
import { formatLoss, lossesQuery } from "../../api/runQueries";

export /** Each run's losses, kept live: `run.step` and `run.eval` rows for these runs are appended to the cached copies. */
function useRunLosses(ids: string[]) {
  const client = useQueryClient();
  const queries = useQueries({ queries: ids.map((id) => lossesQuery(id)) });
  useLiveEvents((event: LabEvent) => {
    if ((event.type !== "run.step" && event.type !== "run.eval") || !ids.includes(event.run_id)) return;
    client.setQueryData<RunLosses>(lossesQuery(event.run_id).queryKey, (losses) => {
      if (!losses) return losses;
      if (event.type === "run.step") {
        const last = losses.steps[losses.steps.length - 1];
        return last && event.step <= last.step ? losses : { ...losses, steps: [...losses.steps, { step: event.step, loss: event.loss }] };
      }
      const last = losses.evals[losses.evals.length - 1];
      if (last && event.step <= last.step) return losses;
      const row = { step: event.step, train_loss: event.train_loss, val_loss: event.val_loss, sample: event.sample };
      return { ...losses, evals: [...losses.evals, row] };
    });
  });
  return queries;
}

export /** A setting's value as the table shows it: a switch as on or off, in the form's sense. */
function formatSetting(field: SettingField | undefined, value: unknown): string {
  if (value === undefined || value === null) return "not set";
  if (field?.type === "switch" && typeof value === "boolean") return switchIsOn(field, String(value)) ? "on" : "off";
  if (typeof value === "string") return value === "" ? "(empty)" : value.replace(/\n/g, "↵");
  if (field?.name === "learning_rate" && typeof value === "number") return formatLearningRate(value);
  return typeof value === "object" ? JSON.stringify(value) : String(value);
}

export function Section({ title, id, children }: { title: string; id?: string; children: ReactNode }) {
  return (
    <section className="compare-section" aria-label={title} id={id}>
      <h2 className="section__title">{title}</h2>
      {children}
    </section>
  );
}

/** One chart of every run's training and validation loss (or one chart each when the runs'
 * sampled evaluation windows differ), by step or by tokens seen. */
export function LossChart({ labels, keys, losses, comparable, children }: {
  labels: string[]; keys: string[]; losses: RunLosses[]; comparable: boolean;
  /** More about these losses, inside the section after its note. */
  children?: ReactNode;
}) {
  const [axis, setAxis] = useState<LossAxis>("step");
  const name = useId();
  const axisHelp = useExplained("runs.compare.axis");
  const tokensKnown = losses.every((one) => one.tokens_per_step !== null);
  const shown = tokensKnown ? axis : "step";
  const series = useMemo(
    () =>
      lossSeries(
        labels.map((label, index) => ({ label, losses: losses[index] as RunLosses })),
        shown,
      ),
    [labels, losses, shown],
  );
  return (
    <Section title="Loss" id="compare-loss">
      <div className="context-help-row">
        <p className="run-chart__note">To judge which run predicted better, compare the same next-token targets on the same text.</p>
        <ContextHelp term="comparing loss">
          <p>Switching between Steps and Tokens seen changes only the horizontal axis. The loss still averages the penalty per token. Different tokenisers can divide the same text into different targets.</p>
          <Link to="/guides/manual-training-requests#4-explicitly-start-a-pair-with-one-difference">Run a matched pair with one changed setting</Link>
        </ContextHelp>
      </div>
      <fieldset className="compare-axis">
        <legend className="compare-axis__legend">Across</legend>
        <label>
          <input type="radio" data-explain="runs.compare.axis" aria-describedby={axisHelp.help.describedId} name={name} checked={shown === "step"} onChange={() => setAxis("step")} />
          Steps
        </label>
        <label>
          <input type="radio" data-explain="runs.compare.axis" aria-describedby={axisHelp.help.describedId} name={name} checked={shown === "tokens"} disabled={!tokensKnown} onChange={() => setAxis("tokens")} />
          Tokens seen
        </label>
      </fieldset>
      <ControlHelp {...axisHelp.help} />
      {comparable ? <LineChart series={series} xLabel={shown === "tokens" ? "Tokens seen" : "Step"} yLabel="Loss" height={300} />
        : <>
          <p>The runs used different sampled windows or their exact populations are unavailable. Each chart shows its own run’s observations.</p>
          <div className="compare-model-grid">
            {labels.map((label, index) => <section key={keys[index]} className="compare-model-card" aria-label={`Observed loss for ${label}`}>
              <h3>{label}</h3>
              <LineChart series={series.slice(index * 2, index * 2 + 2)}
                xLabel={shown === "tokens" ? "Tokens seen" : "Step"} yLabel="Loss" height={280} />
            </section>)}
          </div>
        </>}
      <p className="run-chart__note">
        Each run has its own colour and line pattern, named in the list under the chart. The fainter line is its training loss, the line with a dot at each
        evaluation its validation loss, both measured at its evaluations.{" "}
        {tokensKnown
          ? "By tokens seen, each step counts its batch size × context length, so runs with different batches line up by how much text they have read."
          : "One of these runs is of a kind without a batch size and context length, so they can only be lined up by step."}
      </p>
      {children}
    </Section>
  );
}

/** One compared run as the samples show it: its label and where its details are. */
export interface SampleRun {
  key: string;
  label: string;
  href: string;
}

/** Each run's stored sample at the evaluation nearest a chosen step, side by side. */
export function SampleSet({ runs, losses }: { runs: SampleRun[]; losses: RunLosses[] }) {
  const steps = useMemo(() => [...new Set(losses.flatMap((one) => one.evals.map((row) => row.step)))].sort((a, b) => a - b), [losses]);
  // null follows the latest evaluation; a number holds one in place.
  const [chosen, setChosen] = useState<number | null>(null);
  const sliderId = useId();
  if (steps.length === 0) return <p className="section__note">The first samples are written at the first evaluation.</p>;
  const index = chosen === null ? steps.length - 1 : Math.min(chosen, steps.length - 1);
  const step = steps[index] as number;
  return (
    <>
      <Explained id="runs.compare.sample_step">
        {control => <div className="sample__controls">
        <label htmlFor={sliderId}>Evaluation step</label>
        <input
          {...control}
          id={sliderId}
          className="sample__slider"
          type="range"
          min={0}
          max={steps.length - 1}
          step={1}
          value={index}
          aria-valuetext={`Step ${step}`}
          onChange={(event) => {
            const next = Number(event.target.value);
            setChosen(next >= steps.length - 1 ? null : next);
          }}
        />
        <span className="sample__step num">Step {formatCount(step)}</span>
      </div>}
      </Explained>
      <div className="compare-samples">
        {runs.map((run, runIndex) => {
          const row = nearestEval((losses[runIndex] as RunLosses).evals, step);
          return (
            <figure key={run.key} className="compare-samples__one">
              <figcaption className="compare-samples__caption">
                <span className="data-table__mono">{run.label}</span>{" "}
                {row ? (
                  <span className="sample__meta">
                    step {formatCount(row.step)} · validation loss {formatLoss(row.val_loss)}
                  </span>
                ) : (
                  <span className="sample__meta">no evaluation yet</span>
                )}
              </figcaption>
              {row ? <pre className="sample__text">{row.sample}</pre> : null}
              {/* The run's Samples tile, opened, holds each evaluation's recorded generation settings. */}
              <Link to={run.href}>Open run details</Link>
            </figure>
          );
        })}
      </div>
      <p className="run-chart__note">
        Each stored continuation comes from that run’s evaluation nearest the chosen step. The comparison records do not include generation settings for these samples.
        Open run details to read the recorded settings where available. The same written prompt can produce different token IDs or fit different context lengths.
        These samples are not a matched-input test, and reading them does not generate new text.
      </p>
    </>
  );
}

