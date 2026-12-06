/**
 * Runs side by side (`/runs/compare?ids=a,b,c`): one chart of every run's training
 * and validation loss, by step or by tokens seen; the final losses with the speed and
 * peak memory each run recorded; only the settings (and the data) that differ; and
 * the samples at the nearest matching evaluations. Everything comes from each run's
 * `/losses` (never the much larger `/metrics`) and the run itself.
 *
 * `CompareView` is the comparison alone, so the experiment page can show it for its
 * two runs.
 */

import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { isEncoderRun } from "../embeddings/minilmApi";
import { ComparePhases } from "./WhereTimeGoes";
import { useQueries, useQuery, useQueryClient } from "@tanstack/react-query";
import { type ReactNode, useId, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router";
import { useLiveEvents } from "../../api/events";
import type { LabEvent, RunInfo, RunLosses, SettingField } from "../../api/types";
import { ContextHelp } from "../../components/ContextHelp";
import { RunTrainingByHand } from "../../components/RunTrainingByHand";
import { ExplainPanel } from "../../components/ExplainPanel";
import { formatBytes, formatCount, formatLearningRate } from "../../components/format";
import { LineChart } from "../../components/LineChart";
import { Page } from "../../components/Page";
import { SeeElsewhere } from "../../components/SeeElsewhere";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { evaluateEncoderPath } from "../embeddings/scratchLinks";
import { switchIsOn } from "../train/form";
import { kindsQuery } from "../train/queries";
import { type LossAxis, lossSeries, nearestEval, runLabel, settingsDiff, trainedOnDiff, matchedLossWindows } from "./compare";
import { formatLoss, isActive, lossesQuery, runQuery, shortId } from "./queries";
import { RunStatusWord } from "./RunStatusWord";
import { SavedModelComparison } from "./SavedModelComparison";

const speeds = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 0 });

/** Each run's losses, kept live: `run.step` and `run.eval` rows for these runs are appended to the cached copies. */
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

/** A setting's value as the table shows it: a switch as on or off, in the form's sense. */
function formatSetting(field: SettingField | undefined, value: unknown): string {
  if (value === undefined || value === null) return "not set";
  if (field?.type === "switch" && typeof value === "boolean") return switchIsOn(field, String(value)) ? "on" : "off";
  if (typeof value === "string") return value === "" ? "(empty)" : value.replace(/\n/g, "↵");
  if (field?.name === "learning_rate" && typeof value === "number") return formatLearningRate(value);
  return typeof value === "object" ? JSON.stringify(value) : String(value);
}

function Section({ title, id, children }: { title: string; id?: string; children: ReactNode }) {
  return (
    <section className="compare-section" aria-label={title} id={id}>
      <h2 className="section__title">{title}</h2>
      {children}
    </section>
  );
}

function LossSection({ runs, losses }: { runs: RunInfo[]; losses: RunLosses[] }) {
  const [axis, setAxis] = useState<LossAxis>("step");
  const name = useId();
  const axisHelp = useExplained("runs.compare.axis");
  const comparable = matchedLossWindows(runs);
  const tokensKnown = losses.every((one) => one.tokens_per_step !== null);
  const shown = tokensKnown ? axis : "step";
  const series = useMemo(
    () =>
      lossSeries(
        runs.map((run, index) => ({ label: runLabel(run), losses: losses[index] as RunLosses })),
        shown,
      ),
    [runs, losses, shown],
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
            {runs.map((run, index) => <section key={run.id} className="compare-model-card" aria-label={`Observed loss for ${runLabel(run)}`}>
              <h3>{runLabel(run)}</h3>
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
    </Section>
  );
}

function FinalLosses({ runs, losses }: { runs: RunInfo[]; losses: RunLosses[] }) {
  const after = (run: RunInfo) => (isActive(run) ? "when it ends" : "not recorded");
  return (
    <TableScroll label="Final losses and speed">
      <table className="data-table">
        <caption className="compare-caption">Final losses and speed</caption>
        <thead>
          <tr>
            <th scope="col">Run</th>
            <th scope="col">Status</th>
            <th scope="col" className="data-table__num">
              Steps
            </th>
            <th scope="col" className="data-table__num">
              Training loss
            </th>
            <th scope="col" className="data-table__num">
              Validation loss
            </th>
            <th scope="col" className="data-table__num">
              Lowest validation loss
            </th>
            <th scope="col" className="data-table__num">
              Mean speed
            </th>
            <th scope="col" className="data-table__num">
              Peak memory
            </th>
            <th scope="col" className="data-table__num">
              Peak GPU memory
            </th>
          </tr>
        </thead>
        <tbody>
          {runs.map((run, index) => {
            const { evals } = losses[index] as RunLosses;
            const last = evals[evals.length - 1];
            const best = evals.reduce<(typeof evals)[number] | undefined>((low, row) => (low === undefined || row.val_loss < low.val_loss ? row : low), undefined);
            const summary = run.hardware_summary ?? null;
            const none = <span className="data-table__meta">{after(run)}</span>;
            return (
              <tr key={run.id}>
                <th scope="row" className="data-table__mono">
                  <Link to={`/runs/${run.id}`}>{runLabel(run)}</Link>
                </th>
                <td>
                  <RunStatusWord status={run.status} />
                </td>
                <td className="data-table__num">
                  {formatCount(run.step)} / {formatCount(run.total_steps)}
                </td>
                <td className="data-table__num">{last ? formatLoss(last.train_loss) : "none yet"}</td>
                <td className="data-table__num">{last ? formatLoss(last.val_loss) : "none yet"}</td>
                <td className="data-table__num">{best ? `${formatLoss(best.val_loss)} at step ${formatCount(best.step)}` : "none yet"}</td>
                <td className="data-table__num">{summary?.mean_tokens_per_s != null ? `${speeds.format(summary.mean_tokens_per_s)} tokens/s` : summary ? "not read" : none}</td>
                <td className="data-table__num">{summary?.peak_rss_bytes != null ? formatBytes(summary.peak_rss_bytes) : summary ? "not read" : none}</td>
                <td className="data-table__num">
                  {summary?.peak_gpu_bytes != null ? formatBytes(summary.peak_gpu_bytes) : summary ? (summary.device === "cpu" ? "no GPU used" : "not read") : none}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </TableScroll>
  );
}

function SettingsThatDiffer({ runs, fields }: { runs: RunInfo[]; fields: SettingField[] }) {
  const defaults = Object.fromEntries(fields.map((field) => [field.name, field.default]));
  const settings = settingsDiff(runs, defaults);
  const data = trainedOnDiff(runs).rows;
  if (settings.length === 0 && data.length === 0) {
    return <p className="section__note">Every setting is the same, and so is what the runs trained on, as far as each run recorded it.</p>;
  }
  return (
    <TableScroll label="Settings that differ">
      <table className="data-table">
        <caption className="compare-caption">Settings that differ</caption>
        <thead>
          <tr>
            <th scope="col">Setting</th>
            {runs.map((run) => (
              <th key={run.id} scope="col" className="data-table__mono">
                {runLabel(run)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {settings.map((row) => {
            const field = fields.find((one) => one.name === row.name);
            return (
              <tr key={row.name}>
                <th scope="row">{field?.label ?? row.name}</th>
                {row.values.map((value, index) => (
                  <td key={(runs[index] as RunInfo).id} className="data-table__mono">
                    {formatSetting(field, value)}
                  </td>
                ))}
              </tr>
            );
          })}
          {data.map((row) => (
            <tr key={row.label}>
              <th scope="row">{row.label}</th>
              {row.values.map((value, index) => (
                <td key={(runs[index] as RunInfo).id} className="data-table__mono">
                  {value}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </TableScroll>
  );
}

function Samples({ runs, losses }: { runs: RunInfo[]; losses: RunLosses[] }) {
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
            <figure key={run.id} className="compare-samples__one">
              <figcaption className="compare-samples__caption">
                <span className="data-table__mono">{runLabel(run)}</span>{" "}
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
              <Link to={`/runs/${run.id}#samples`}>Open run details</Link>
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

export interface CompareViewProps {
  ids: string[];
  offerTerminalLesson?: boolean;
}

/** The comparison of these runs, in this order. */
export function CompareView({ ids, offerTerminalLesson = false }: CompareViewProps) {
  const runQueries = useQueries({ queries: ids.map((id) => runQuery(id)) });
  const kinds = useQuery(kindsQuery);
  const failedRun = runQueries.find((query) => query.isError);
  if (failedRun) return <ErrorState error={failedRun.error} retry={() => void failedRun.refetch()} />;
  if (runQueries.some((query) => query.data === undefined)) return <Loading label="Loading the runs" />;
  const runs = runQueries.map((query) => query.data as RunInfo);
  const encoders = runs.filter((run) => isEncoderRun(run));
  const two = offerTerminalLesson && runs.length === 2 ? <SavedModelComparison key={`saved-${ids.join(",")}`} left={runs[0]!} right={runs[1]!} /> : null;
  if (encoders.length) {
    return two ?? <Empty
      title="Evaluate an encoder using its own checkpoints"
      hint="Text generators predict the next token. Encoders learn which passages help answer a question. Compare the same question and passages at two checkpoints from one encoder run."
      action={<ul>{encoders.map((run) => <li key={run.id}>
        <Link to={evaluateEncoderPath(run.id, run.checkpoints.at(-1))}>Evaluate this encoder · {shortId(run.id)}</Link>
      </li>)}</ul>}
    />;
  }
  // The catalogue can be read in parallel. Only the GPT loss requests wait for run identity.
  const fields = kinds.data?.find((kind) => kind.id === runs[0]?.kind)?.settings.fields;
  return <>
    {two}
    <CompareLosses ids={ids} runs={runs} fields={kinds.isPending ? null : fields ?? []} />
    {offerTerminalLesson && runs.every(run => run.kind === "gpt") && <RunTrainingByHand key={ids.join(",")} stage="comparison" />}
  </>;
}

function CompareLosses({ ids, runs, fields }: { ids: string[]; runs: RunInfo[]; fields: SettingField[] | null }) {
  const lossQueries = useRunLosses(ids);
  const warnings = trainedOnDiff(runs).warnings;

  const failedLosses = lossQueries.find((query) => query.isError && query.data === undefined);
  let lossParts: ReactNode;
  if (failedLosses) lossParts = <ErrorState error={failedLosses.error} retry={() => void failedLosses.refetch()} />;
  else if (lossQueries.some((query) => query.data === undefined)) lossParts = <Loading label="Loading the losses" />;
  else {
    const losses = lossQueries.map((query) => query.data as RunLosses);
    lossParts = losses.every((one) => one.evals.length === 0) ? (
      <Empty title="No evaluations yet" hint="The losses and samples appear here from each run's first evaluation." />
    ) : (
      <>
        <LossSection runs={runs} losses={losses} />
        <Section title="Final losses">
          <FinalLosses runs={runs} losses={losses} />
          <p className="run-chart__note">
            The latest evaluation of each run. Speed and peak memory are kept when a run ends; runs trained before the lab recorded them say so.
          </p>
        </Section>
        <Section title="Samples" id="compare-samples">
          <Samples runs={runs} losses={losses} />
        </Section>
      </>
    );
  }

  return (
    <div className="compare">
      {warnings.length > 0 ? (
        <aside className="note compare-warnings" role="note" aria-label="Before you compare">
          <p className="compare-warnings__title">Before you compare</p>
          <ul>
            {warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </aside>
      ) : null}
      {lossParts}
      <ComparePhases runs={runs} />
      <section className="compare-section">
        <h2 className="section__title">Settings that differ</h2>
        {fields === null ? <Loading label="Loading the setting names" /> : <SettingsThatDiffer runs={runs} fields={fields} />}
      </section>
    </div>
  );
}

/** The ids in the address, each once, in order. */
function idsFrom(value: string | null): string[] {
  return [...new Set((value ?? "").split(",").map((id) => id.trim()).filter(Boolean))];
}

export function CompareRuns() {
  const [params] = useSearchParams();
  const ids = idsFrom(params.get("ids"));
  return (
    <Page title="Compare runs" lede="Losses, settings and samples of several runs side by side.">
      {ids.length < 2 ? (
        <>
          <Empty
            title="Choose two or more runs"
            hint="Tick the runs to compare in the list of runs, then press Compare selected."
            action={
              <Link className="button button--primary" to="/runs">
                Choose runs
              </Link>
            }
          />
          <RunTrainingByHand stage="comparison" />
        </>
      ) : (
        <CompareView ids={ids} offerTerminalLesson />
      )}
      <SeeElsewhere topic="comparison" />
      <ExplainPanel topic="compare_runs" />
    </Page>
  );
}
