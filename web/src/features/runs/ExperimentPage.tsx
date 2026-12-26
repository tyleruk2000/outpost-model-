/**
 * A guided experiment's own page (`/experiments/<id>`): the question, what to look
 * for, the two runs' status (live), then, once both have finished, this pair's result
 * beside the one measured when the catalogue was written (three seeds on the built-in
 * sample), why it happens, and the comparison of the two runs with a link to the
 * panel the experiment names. A run that failed, was stopped or has been deleted is
 * said plainly, with what that means for the comparison.
 *
 * The wording comes from the experiment's record (a copy of the catalogue's when it
 * was started); the measured numbers from the catalogue entry it was started from.
 */

import { useQueries, useQuery } from "@tanstack/react-query";
import { Link, useParams } from "react-router";
import { ApiError } from "../../api/client";
import { runsQuery } from "../../api/queries";
import type { ExperimentRecord, Measured, MeasuredCheck, RunInfo, RunLosses } from "../../api/types";
import { RunTrainingByHand } from "../../components/RunTrainingByHand";
import { ExplainPanel } from "../../components/ExplainPanel";
import { type RecordNames, useRecordNames } from "../../components/recordNames";
import { formatCount } from "../../components/format";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { capitalised, describeCheck, measureName, spread } from "../train/Experiments";
import { catalogueQuery } from "../../api/trainQueries";
import { typeLabel } from "../../api/tokeniserQueries";
import { ordinal } from "../train/queue";
import { brokenMeasureOf, checkHolds, isRiseMeasure, measureOf } from "./compare";
import { ComparePhases } from "./WhereTimeGoes";
import { CompareView } from "./CompareRuns";
import { experimentQuery, formatLoss, lossesQuery, shortId } from "../../api/runQueries";
import { RunStatusWord } from "./RunStatusWord";
import "./runs.css";

type Role = "baseline" | "variant";
const ROLE_NAMES: Record<Role, string> = { baseline: "Baseline", variant: "Variant" };

/** The panel a `where` names, on this page: the corresponding section of the comparison below. */
function whereAnchor(where: string): string | null {
  if (/time per training step|where the time goes/i.test(where)) return "#where-the-time-goes";
  if (/sample/i.test(where)) return "#compare-samples";
  if (/loss/i.test(where)) return "#compare-loss";
  return null;
}

/** The runs of the record, each as fresh as the run list has it (the layout keeps its step live). */
function useExperimentRuns(record: ExperimentRecord | undefined): RunInfo[] {
  const listed = useQuery(runsQuery);
  return (record?.runs ?? []).map((run) => listed.data?.find((one) => one.id === run.id) ?? run);
}

function roleOf(run: RunInfo, index: number): Role {
  return run.experiment?.role ?? (index === 0 ? "baseline" : "variant");
}

/** What a run that did not finish means for the comparison; null for one that finished or is still on its way. */
function unfinished(run: RunInfo, role: Role, calibrated: boolean): string | null {
  const who = `The ${role}`;
  const where = `at step ${formatCount(run.step)} of ${formatCount(run.total_steps)}`;
  const shorter = calibrated ? `Its losses end there, so the two runs are compared over different lengths of training, and its numbers are not comparable with the measured result, which is after ${formatCount(run.total_steps)} steps. It can carry on from its last checkpoint on its own page.` : "The comparison uses the work recorded up to that point.";
  if (run.status === "stopped") return `${who} was stopped ${where}. ${shorter}`;
  if (run.status === "interrupted") return `${who} was cut off ${where} when the lab stopped. ${shorter}`;
  if (run.status === "failed") {
    const why = run.error ? `: ${run.error.message}` : ".";
    const meaning =
      calibrated && run.error?.code === "loss_not_finite"
        ? "Breaking down can be the result itself. The calibration uses the losses recorded before the failure. The same rules are used for your pair below."
        : "The comparison covers only the completed work it recorded.";
    return `${who} failed at step ${formatCount(run.step)}${why.endsWith(".") ? why : `${why}.`} ${meaning}`;
  }
  return null;
}

function StatusTable({ runs }: { runs: RunInfo[] }) {
  return (
    <TableScroll label="The two runs">
      <table className="data-table">
        <caption className="compare-caption">The two runs</caption>
        <thead>
          <tr>
            <th scope="col">Part</th>
            <th scope="col">Run</th>
            <th scope="col">Status</th>
            <th scope="col">Steps</th>
          </tr>
        </thead>
        <tbody>
          {runs.map((run, index) => (
            <tr key={run.id}>
              <th scope="row">{ROLE_NAMES[roleOf(run, index)]}</th>
              <td className="data-table__mono">
                <Link to={`/runs/${run.id}`}>{run.id}</Link>
              </td>
              <td>
                <span className="run-row__status">
                  <RunStatusWord status={run.status} />
                  {run.status === "queued" && run.queue_position ? (
                    <span className="run-row__queue">{run.queue_position === 1 ? "next in the queue" : `${ordinal(run.queue_position)} in the queue`}</span>
                  ) : null}
                </span>
              </td>
              <td className="num">
                step {formatCount(run.step)} of {formatCount(run.total_steps)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </TableScroll>
  );
}

function checksOf(measured: Measured): MeasuredCheck[] {
  return measured.check === null ? [] : Array.isArray(measured.check) ? measured.check : [measured.check];
}

/** What a check's numbers were in this pair, naming which run is the changed one. */
function checkNumbers(check: MeasuredCheck, baseline: number | null, variant: number | null): string {
  if (check.op === "baseline_above") return `your baseline's is ${formatLoss(baseline as number)}`;
  if (check.op === "variant_above") return `your variant's is ${formatLoss(variant as number)}`;
  return `your variant's ${formatLoss(variant as number)} against your baseline's ${formatLoss(baseline as number)}`;
}

function datasetOf(run: RunInfo, names: RecordNames): string {
  const record = run.config.trained_on as { dataset_name?: string } | undefined;
  const id = run.config.dataset_id;
  return record?.dataset_name ?? names.dataset(id) ?? (typeof id === "string" ? `dataset ${shortId(id)}` : "an unknown dataset");
}

/** "character tokeniser 3e7327", or "tokeniser 3e7327" when the lab no longer lists it: never the full id. */
function tokeniserOf(run: RunInfo, names: RecordNames): string {
  const id = run.config.tokeniser_id;
  if (typeof id !== "string") return "an unknown tokeniser";
  const listed = names.tokeniser(id);
  return `${listed ? `${typeLabel(listed.type).toLowerCase()} ` : ""}tokeniser ${shortId(id)}`;
}

interface YourResultProps {
  measured: Measured;
  baseline: RunInfo;
  variant: RunInfo;
  /** The run that broke down (`loss_not_finite`), judged as the calibration judges one; null when both finished. */
  broken: Role | null;
}

function YourResult({ measured, baseline, variant, broken }: YourResultProps) {
  const names = useRecordNames();
  const [b, v] = useQueries({ queries: [lossesQuery(baseline.id), lossesQuery(variant.id)] });
  let body;
  if (b?.isError || v?.isError) body = <ErrorState error={b?.error ?? v?.error} retry={() => void (b?.isError ? b.refetch() : v?.refetch())} />;
  else if (b?.data === undefined || v?.data === undefined) body = <Loading label="Loading the losses" />;
  else {
    const baseLosses = b.data as RunLosses;
    const variantLosses = v.data as RunLosses;
    const ofBaseline = (metric: string) => (broken === "baseline" ? brokenMeasureOf : measureOf)(metric, baseLosses);
    const ofVariant = (metric: string) => (broken === "variant" ? brokenMeasureOf : measureOf)(metric, variantLosses);
    const yours = (role: Role, metric: string) => {
      const losses = role === "baseline" ? baseLosses : variantLosses;
      const value = (role === "baseline" ? ofBaseline : ofVariant)(metric);
      if (value === null) return <span className="data-table__meta">not worked out here</span>;
      if (value === Number.POSITIVE_INFINITY) return <span className="data-table__meta">No evaluation (∞ in the calibration check)</span>;
      if (broken === role && isRiseMeasure(metric) && losses.steps.length < 2) {
        return <span className="data-table__meta">{formatLoss(value)} by convention ({losses.steps.length === 0 ? "no step losses" : "one step loss"})</span>;
      }
      return formatLoss(value);
    };
    const brokenRun = broken === "baseline" ? baseline : broken === "variant" ? variant : null;
    const checks = checksOf(measured);
    const seed = baseline.config.seed;
    body = (
      <>
        {brokenRun ? (
          <p>
            The {broken} broke down at step {formatCount(brokenRun.step)}. The calibration counts a missing evaluation measure as infinite for the check.
            A rise takes two step losses to observe. The calibration returns zero when there are fewer.
          </p>
        ) : null}
        <TableScroll label="Measured and your results">
          <table className="data-table">
            <caption className="compare-caption">
              When this was measured: the mean over three seeds, with the lowest and highest in brackets. Your runs: one seed each.
            </caption>
            <thead>
              <tr>
                <th scope="col">Measure</th>
                <th scope="col" className="data-table__num">
                  Measured, baseline
                </th>
                <th scope="col" className="data-table__num">
                  Measured, variant
                </th>
                <th scope="col" className="data-table__num">
                  Your baseline
                </th>
                <th scope="col" className="data-table__num">
                  Your variant
                </th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(measured.numbers).map(([metric, pair]) => (
                <tr key={metric}>
                  <th scope="row">{capitalised(measureName(metric))}</th>
                  <td className="data-table__num">{spread(metric, pair.baseline)}</td>
                  <td className="data-table__num">{spread(metric, pair.variant)}</td>
                  <td className="data-table__num">{yours("baseline", metric)}</td>
                  <td className="data-table__num">{yours("variant", metric)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </TableScroll>
        <p>
          <strong>When this was measured:</strong> {measured.summary} ({measured.settings})
        </p>
        <p>
          <strong>Your runs:</strong> {datasetOf(baseline, names)}, {tokeniserOf(baseline, names)}
          {variant.config.tokeniser_id !== baseline.config.tokeniser_id ? ` for the baseline and ${tokeniserOf(variant, names)} for the variant` : null}
          {typeof seed === "number" ? `, seed ${seed}` : ""}. A number marked “not worked out here” needs more than the losses (the samples' words, the
          gradients, the time or a loss per character).
        </p>
        {checks.length > 0 ? (
          <>
            <p>What held in all three measured seeds, and whether it holds for yours:</p>
            <ul className="experiment-checks">
              {checks.map((check) => {
                const holds = checkHolds(check, ofBaseline, ofVariant);
                const verdict =
                  holds === null
                    ? `In your two runs it cannot be checked here: the ${measureName(check.metric)} is not worked out from the losses.`
                    : `In your two runs it ${holds ? "holds" : "does not hold"}: ${checkNumbers(check, ofBaseline(check.metric), ofVariant(check.metric))}.`;
                return (
                  <li key={`${check.metric}${check.op}${check.value}`}>
                    In every seed, {describeCheck(check)}. {verdict}
                  </li>
                );
              })}
            </ul>
          </>
        ) : (
          <p>No difference held in all three measured seeds, so there is nothing to check this pair against beyond the numbers above.</p>
        )}
      </>
    );
  }
  return (
    <section className="compare-section" aria-label="Your result beside the measured one">
      <h2 className="section__title">Your result beside the measured one</h2>
      {body}
    </section>
  );
}

export function ExperimentPage() {
  const { id = "" } = useParams();
  const record = useQuery(experimentQuery(id));
  const catalogue = useQuery(catalogueQuery);
  const runs = useExperimentRuns(record.data);

  if (record.isPending) {
    return (
      <Page title="Experiment">
        <Loading label="Loading the experiment" />
      </Page>
    );
  }
  if (record.isError) {
    const missing = record.error instanceof ApiError && record.error.status === 404 && record.error.code === "experiment_not_found";
    return (
      <Page title="Experiment">
        <ErrorState error={record.error} retry={missing ? undefined : () => void record.refetch()} />
        {missing && <Link to="/train/experiments">Browse guided experiments</Link>}
      </Page>
    );
  }

  const experiment = record.data;
  const entry = catalogue.data?.find((one) => one.id === experiment.catalogue_id);
  const lede = (
    <>
      Experiment <span className="run-lede__id">{experiment.id}</span>
    </>
  );
  if (runs.length === 0) {
    return (
      <Page title={experiment.title} lede={lede}>
        <p className="experiment-question">{experiment.question}</p>
        <Empty
          title="Both runs have been deleted"
          hint="There is nothing left to compare. Start the experiment again from the Train screen."
          action={
            <Link className="button button--primary" to="/train/experiments">
              Guided experiments
            </Link>
          }
        />
        <ExplainPanel topic="experiments" />
      </Page>
    );
  }

  const roles = runs.map(roleOf);
  const baseline = runs[roles.indexOf("baseline")];
  const variant = runs[roles.indexOf("variant")];
  const storagePair = experiment.catalogue_id === "local_against_nas";
  const notes = runs.map((run, index) => unfinished(run, roles[index] as Role, !!entry?.measured)).filter((note): note is string => note !== null);
  for (const [index, runId] of experiment.run_ids.entries()) {
    if (!runs.some((run) => run.id === runId)) {
      notes.push(`The ${index === 0 ? "baseline" : "variant"} (run ${shortId(runId)}) has been deleted, so there is nothing to compare the other run with.`);
    }
  }
  const bothFinished = baseline?.status === "finished" && variant?.status === "finished";
  // A pair where one run broke down (the loss stopped being a number) and the other
  // finished is judged too, as the calibration judges such a pair.
  const brokeDown = (run: RunInfo | undefined) => run?.status === "failed" && run.error?.code === "loss_not_finite";
  const broken: Role | null =
    brokeDown(variant) && baseline?.status === "finished" ? "variant" : brokeDown(baseline) && variant?.status === "finished" ? "baseline" : null;
  const resultReady = bothFinished || broken !== null;
  const anchor = runs.length >= 2 || storagePair ? whereAnchor(experiment.where) : null;

  return (
    <Page title={experiment.title} lede={lede}>
      <p className="experiment-question">{experiment.question}</p>
      <section className="compare-section" aria-label="What to look for">
        <h2 className="section__title">What to look for</h2>
        <p className="section__note">{experiment.look_for}</p>
        <p className="section__note">
          Where to look: {anchor ? <a href={anchor}>{experiment.where}</a> : experiment.where}, below. Each run's own page has the rest (the weights and gradients, the
          speed).
        </p>
      </section>
      <StatusTable runs={runs} />
      {notes.length > 0 ? (
        <aside className="note" role="note" aria-label="About this comparison">
          {notes.map((note) => (
            <p key={note}>{note}</p>
          ))}
        </aside>
      ) : null}
      {storagePair ? (
        <p className="section__note">This pair measures your storage locations. Compare the milliseconds per step and check how many completed steps each timing record covers.</p>
      ) : resultReady && baseline?.kind === "gpt" && variant?.kind === "gpt" ? (
        entry?.measured ? (
          <YourResult measured={entry.measured} baseline={baseline} variant={variant} broken={broken} />
        ) : catalogue.isError ? (
          <ErrorState error={catalogue.error} retry={() => void catalogue.refetch()} />
        ) : catalogue.isPending ? (
          <Loading label="Loading the measured result" />
        ) : (
          <p className="section__note">There is no measured result for this experiment to put yours beside.</p>
        )
      ) : notes.length === 0 ? (
        <p className="section__note">The result is compared here once both runs have finished; the charts below fill in as they train.</p>
      ) : null}
      <section className="compare-section" aria-label="Why it happens">
        <h2 className="section__title">Why it happens</h2>
        <p className="section__note">{experiment.why}</p>
      </section>
      {runs.length >= 2 ? <CompareView ids={runs.map((run) => run.id)} /> : storagePair ? <ComparePhases runs={runs} /> : null}
      {runs.every(run => run.kind === "gpt") && <RunTrainingByHand key={experiment.id} stage="comparison" />}
      <div className="explain-pair">
        <ExplainPanel topic="experiments" />
        <ExplainPanel topic="compare_runs" />
      </div>
    </Page>
  );
}
