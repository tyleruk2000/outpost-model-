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

import { isEncoderRun } from "../embeddings/index.minilm";
import { ComparePhases } from "./WhereTimeGoes";
import { useQueries, useQuery } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { Link, useSearchParams } from "react-router";
import type { RunInfo, RunLosses, SettingField } from "../../api/types";
import { RunTrainingByHand } from "../../components/RunTrainingByHand";
import { ExplainPanel } from "../../components/ExplainPanel";
import { formatBytes, formatCount } from "../../components/format";
import { Page } from "../../components/Page";
import { useRecordNames } from "../../components/recordNames";
import { SeeElsewhere } from "../../components/SeeElsewhere";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { evaluateEncoderPath } from "../embeddings";
import { kindsQuery } from "../../api/trainQueries";
import { compareLabels, matchedLossWindows, parseCompareIds, settingsDiff, trainedOnDiff } from "./compare";
import { formatSetting, LossChart, SampleSet, Section, useRunLosses } from "./compareParts";
import { FleetComparisonView } from "./FleetComparison";
import { formatLoss, isActive, runQuery, shortId } from "../../api/runQueries";
import { RunStatusWord } from "./RunStatusWord";
import { SavedModelComparison } from "./SavedModelComparison";

const speeds = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 0 });

function LossSection({ runs, labels, losses }: { runs: RunInfo[]; labels: string[]; losses: RunLosses[] }) {
  return <LossChart labels={labels} keys={runs.map((run) => run.id)} losses={losses} comparable={matchedLossWindows(runs)} />;
}

function Samples({ runs, labels, losses }: { runs: RunInfo[]; labels: string[]; losses: RunLosses[] }) {
  return <SampleSet runs={runs.map((run, index) => ({ key: run.id, label: labels[index] as string, href: `/runs/${run.id}#samples` }))} losses={losses} />;
}

function FinalLosses({ runs, labels, losses }: { runs: RunInfo[]; labels: string[]; losses: RunLosses[] }) {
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
                  <Link to={`/runs/${run.id}`}>{labels[index]}</Link>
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

function SettingsThatDiffer({ runs, labels, fields }: { runs: RunInfo[]; labels: string[]; fields: SettingField[] }) {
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
            {runs.map((run, index) => (
              <th key={run.id} scope="col" className="data-table__mono">
                {labels[index]}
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
  // The dataset and tokeniser lists only name the runs: until they arrive, or if they fail, runs are named by what their records hold.
  const { shared, labels } = compareLabels(runs, useRecordNames());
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
        <LossSection runs={runs} labels={labels} losses={losses} />
        <Section title="Final losses">
          <FinalLosses runs={runs} labels={labels} losses={losses} />
          <p className="run-chart__note">
            The latest evaluation of each run. Speed and peak memory are kept when a run ends; runs trained before the lab recorded them say so.
          </p>
        </Section>
        <Section title="Samples" id="compare-samples">
          <Samples runs={runs} labels={labels} losses={losses} />
        </Section>
      </>
    );
  }

  return (
    <div className="compare">
      {shared !== null && <p className="section__note">Every run here trained on {shared}, so each is named by its short id.</p>}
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
        {fields === null ? <Loading label="Loading the setting names" /> : <SettingsThatDiffer runs={runs} labels={labels} fields={fields} />}
      </section>
    </div>
  );
}

export function CompareRuns() {
  const [params] = useSearchParams();
  // Each id once, in order: a run here, or `m:<machine>:<run>` for a run sent to a machine.
  const parsed = parseCompareIds(params.get("ids"));
  const ids = parsed.entries.map((entry) => entry.key);
  return (
    <Page title="Compare runs" lede="Losses, settings and samples of several runs side by side.">
      {parsed.error !== null ? (
        <>
          <ErrorState error={new Error(parsed.error)} />
          <p><Link to="/runs">Choose runs in the list of runs</Link></p>
        </>
      ) : ids.length < 2 ? (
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
      ) : parsed.entries.some((entry) => entry.machine !== null) ? (
        <FleetComparisonView entries={parsed.entries} />
      ) : (
        <CompareView ids={ids} offerTerminalLesson />
      )}
      <SeeElsewhere topic="comparison" />
      <ExplainPanel topic="compare_runs" />
    </Page>
  );
}
