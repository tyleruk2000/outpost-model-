import { useMemo, useState, type ReactNode } from "react";
import { Link } from "react-router";
import type { RunEvalRow, RunInfo, RunMetrics, RunStepRow } from "../../../api/types";
import { formatValue } from "../../../components/chart";
import { formatCount, formatLearningRate } from "../../../components/format";
import { GlossaryTerm } from "../../../components/GlossaryTerm";
import { LineChart, type ChartMarker } from "../../../components/LineChart";
import { ProcessFlow } from "../../../components/processFlow/ProcessFlow";
import { Empty, ErrorState, Loading } from "../../../components/StateViews";
import { TableScroll } from "../../../components/TableScroll";
import { guideHref } from "../../../content/guideSlugs";
import { Hardware, LayerStats, WhereTimeGoes } from "../../runs/index.measurements";
import { LearningRateChart, LossChart, SpeedCharts, UpdateSpeedChart } from "../../runs/RunCharts";
import { useRunMetrics } from "../../runs/metrics";
import { archiveOffline } from "../../../components/ArchiveNotice";
import { microscopeSearch } from "../paths";
import "../../runs/runs.css";
import { evaluatedAt, perplexity, retainedWork } from "./evidence";
import { RecentWork } from "./RecentWork";
import { useRecentUpdates } from "./recentUpdates";
import { usePlaybackReadiness } from "../timeline/readiness";
import "./trainingMeasurements.css";
import { weightMeasurementFlow } from "./weightMeasurementFlow";
import { deviceWords, measurementDevice, overflowWords, precisionSentence, type MeasurementDevice } from "./weightUpdateScope";

interface Props {
  run: RunInfo;
  step: number;
  comparisonStep?: number | undefined;
  vocabSize: number;
  /** The model's unique parameters (a tied table once), for the bytes the MPS measurement copies. */
  parameters?: number | undefined;
}

/** Whether the update's row holds a weight measurement, recorded or unavailable. */
const measured = (row: RunStepRow) => row.weight_update_norm !== undefined || row.weight_update_unavailable !== undefined;

/** A reading to read, or with `exact` every recorded digit; a learning rate (`rate`) always as a plain decimal. */
function Reading({ value, exact = false, rate = false }: { value: number | undefined; exact?: boolean; rate?: boolean }) {
  const written = (reading: number) => rate ? formatLearningRate(reading, { exact }) : exact ? String(reading) : formatValue(reading);
  return value !== undefined && Number.isFinite(value)
    ? <span className="num">{written(value)}</span> : <>Unavailable</>;
}

function Prediction({ label, loss }: { label: string; loss: number }) {
  const value = perplexity("gpt", loss);
  return <li>{label} <Reading value={loss} /> nats per token · perplexity <Reading value={value ?? undefined} /></li>;
}

function EvaluatedLoss({ row }: { row: RunEvalRow }) {
  return <ul className="training-measurements__values">
    <Prediction label="Sampled training loss" loss={row.train_loss} />
    <Prediction label="Held-back validation loss" loss={row.val_loss} />
  </ul>;
}

function clippingLimit(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : undefined;
}

function MeasurementsAt({ marker, metrics, config, isComparison = false }: {
  marker: ChartMarker; metrics: RunMetrics; config: RunInfo["config"]; isComparison?: boolean;
}) {
  const { steps, evals } = metrics;
  const step = marker.x;
  const batch = step > 0 ? steps.find(row => row.step === step) : undefined;
  const evaluation = evaluatedAt(evals, step);
  const tokens = useMemo(() => retainedWork(steps, step), [steps, step]);
  const title = `${isComparison ? "Compared saved step" : "Saved step"} ${formatCount(step)}`;
  const limit = clippingLimit(batch?.grad_clip);
  const configuredLimit = batch?.grad_clip === undefined ? clippingLimit(config.grad_clip) : undefined;
  return <section className="training-measurements__save" aria-label={title}>
    <h3>{title}</h3>
    <div>
      <h4>Prediction quality</h4>
      {step === 0 ? <p>The saved weights precede the first update.</p>
        : batch ? <>
          <p>Practice batch for the update ending at step {formatCount(step)}.</p>
          <ul className="training-measurements__values"><Prediction label="Batch loss" loss={batch.loss} /></ul>
        </> : <p>The update ending at this step has no retained batch reading.</p>}
      {evaluation.exact ? <>
        <p>Evaluation at saved step {formatCount(step)}.</p>
        <EvaluatedLoss row={evaluation.exact} />
      </> : <>
        <p>No evaluation was recorded at step {formatCount(step)}.</p>
        {[evaluation.earlier, evaluation.later].map((row, index) => row && <div key={row.step}>
          <p>{index === 0 ? "Earlier" : "Later"} evaluation at step {formatCount(row.step)}.</p>
          <EvaluatedLoss row={row} />
        </div>)}
      </>}
    </div>
    <div>
      <h4>Learning controls and movement</h4>
      {batch ? <>
        <ul className="training-measurements__values">
          <li>Learning rate <Reading value={batch.lr} rate /></li>
          <li>Gradient norm before clipping <Reading value={batch.grad_norm} /></li>
          {limit !== undefined ? <li>{limit === 0 ? "Clipping was off."
            : batch.grad_norm > limit ? <>Clipped at <Reading value={limit} />.</>
              : <>Clipping limit <Reading value={limit} />. The norm stayed within it.</>}</li>
            : <li>{configuredLimit !== undefined && <>Configured clipping limit <Reading value={configuredLimit} />. </>}
              The limit used for this update is unavailable in its row.</li>}
          {batch.weight_update_norm !== undefined
            ? <li>Weight movement <Reading value={batch.weight_update_norm} /> {deviceWords(measurementDevice(batch))}</li>
            : <li>{batch.weight_update_unavailable === "non_finite"
              ? `Weight movement was unavailable because the calculation was not finite ${deviceWords(measurementDevice(batch))}.${
                measurementDevice(batch) === "mps" ? ` On MPS a calculation is also not finite when the changes overflow FP32. ${overflowWords()}` : ""}`
              : "Weight movement was not recorded."}</li>}
        </ul>
      </> : <p>{step === 0 ? "Learning rate and gradients are recorded when an update happens. Weight movement requires the optional measurement, on the CPU or MPS."
        : "This step has no retained update controls or weight-movement reading."}</p>}
    </div>
    <div>
      <h4>Work done</h4>
      {tokens.total !== null ? <p><strong>{formatCount(tokens.total)}</strong> input positions processed through this save.</p>
        : <p>Exact input positions unavailable.{tokens.recorded > 0 && tokens.subtotal !== null
          ? ` The retained counts cover ${formatCount(tokens.recorded)} of ${formatCount(step)} updates and sum to ${formatCount(tokens.subtotal)} input positions.` : ""}</p>}
      {batch && <p>Speed for this update <Reading value={batch.tokens_per_s} /> input positions per second.</p>}
      {batch?.epoch !== undefined && batch.epochs_done !== undefined
        ? <p>Pass {formatCount(batch.epoch)} · <Reading value={batch.epochs_done} /> passes’ worth of updates completed.</p>
        : step > 0 && (config.sampling === "random" || config.sampling === undefined)
          ? <p>The run settings describe random windows. Windows can repeat or overlap.</p>
          : null}
    </div>
  </section>;
}

function Detail({ label, children }: { label: string; children: ReactNode }) {
  const [opened, setOpened] = useState(false);
  return <details className="training-measurements__detail" onToggle={event => setOpened(event.currentTarget.open)}>
    <summary>{label}</summary>
    {opened && <div className="training-measurements__detail-body">{children}</div>}
  </details>;
}

function WeightMovement({ steps, markers }: { steps: RunStepRow[]; markers: ChartMarker[] }) {
  const points = useMemo(() => steps.flatMap(row =>
    row.weight_update_norm !== undefined && Number.isFinite(row.weight_update_norm)
      ? [{ x: row.step, y: row.weight_update_norm }] : []), [steps]);
  const devices = useMemo(() => (["cpu", "mps"] as MeasurementDevice[])
    .filter(device => steps.some(row => measured(row) && measurementDevice(row) === device)), [steps]);
  return <div className="run-chart">
    <h3>Weight movement</h3>
    <p className="run-chart__note">Each point combines the changes AdamW actually made in one update.
      A larger distance means the numbers moved further. Use the loss and held-back checks to judge the result.</p>
    {points.length ? <LineChart series={[{ name: "Recorded weight movement", points, colour: 6, dots: true }]}
      xLabel="Step" yLabel="Weight movement (L2 distance)" selectedMarkers={markers} height={180} />
      : <Empty title="No weight movements recorded" hint="For a new GPT run on the CPU or MPS, turn on Measure weight updates under Where it runs on Train." />}
    {devices.map(device => <p key={device} className="run-chart__note">{precisionSentence(device)}</p>)}
    <p className="run-chart__note">The optional measurement holds a copy of each unique parameter, including a shared array once.
      The update interval includes the time spent taking the measurement. The raw rows give the measurement time separately.
      {devices.includes("mps") && " On MPS the interval also includes the waits the measurement adds for the graphics processor to finish its queued work, and the run's Hardware readings count the copy in MPS allocated memory."}</p>
    <Link to="/train">Open training settings</Link>
  </div>;
}

const LEARNING_RATE = "Learning rate";
interface NumericRow { source: string; step: number; name: string; value: number | string | undefined }

function NumericRows({ metrics, markers }: { metrics: RunMetrics; markers: ChartMarker[] }) {
  const selected = new Set(markers.map(marker => marker.x));
  const rows: NumericRow[] = [];
  for (const step of selected) {
    const update = step > 0 ? metrics.steps.find(row => row.step === step) : undefined;
    if (update) {
      const values: [string, number | string | undefined][] = [
        ["Batch loss (nats per token)", update.loss], [LEARNING_RATE, update.lr],
        ["Gradient norm before clipping", update.grad_norm], ["Clipping limit", update.grad_clip],
        ["Input positions", update.input_tokens], ["Step duration (s)", update.step_duration_s],
        ["Input positions per second", update.tokens_per_s], ["Pass", update.epoch], ["Passes completed", update.epochs_done],
        ["Weight movement (L2 distance)", update.weight_update_norm], ["Weight measurement time (s)", update.weight_update_measure_s],
        ["Weight measurement device", !measured(update) ? undefined
          : update.weight_update_device === undefined ? "CPU, FP64 (from before the device was recorded)"
          : deviceWords(measurementDevice(update)).slice(1, -1)],
        ["Copying before the update (s)", update.weight_update_copy_s], ["Comparing after the update (s)", update.weight_update_compare_s],
      ];
      rows.push(...values.map(([name, value]) => ({ source: "Update", step, name, value })));
    }
  }
  const evaluations = new Map<number, RunEvalRow>();
  for (const step of selected) {
    const { exact, earlier, later } = evaluatedAt(metrics.evals, step);
    for (const row of exact ? [exact] : [earlier, later]) if (row) evaluations.set(row.step, row);
  }
  for (const row of evaluations.values()) {
    rows.push({ source: "Evaluation", step: row.step, name: "Sampled training loss (nats per token)", value: row.train_loss });
    rows.push({ source: "Evaluation", step: row.step, name: "Held-back validation loss (nats per token)", value: row.val_loss });
  }
  return <>
    <p>Perplexity is <code>exp(mean cross-entropy in nats per token)</code>. It describes uncertainty in next-token predictions.
      A different tokeniser changes what one token means and changes the comparison.</p>
    <p>Weight movement is <code>√sum((after − before)²)</code> across the actual optimiser parameters, with tied weights counted once.
      A difference between two saved models covers the whole interval between those saves.</p>
    <p>The total input positions add the recorded inputs of each retained update. This includes repeated positions and excludes evaluation.</p>
    {rows.length ? <TableScroll label="Recorded numeric rows">
      <table className="data-table">
        <caption className="visually-hidden">Recorded numeric rows</caption>
        <thead><tr><th scope="col">Source</th><th scope="col">Measured step</th><th scope="col">Reading</th><th scope="col">Value</th></tr></thead>
        <tbody>{rows.map(row => <tr key={`${row.source}-${row.step}-${row.name}`}>
          <td>{row.source}</td><td className="num">{row.step}</td><th scope="row">{row.name}</th>
          <td>{typeof row.value === "string" ? row.value : <Reading value={row.value} exact rate={row.name === LEARNING_RATE} />}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll> : <p>There are no retained numeric rows at or around these saves.</p>}
    <ul className="training-measurements__values">
      <li><Link to="/guides/source/server/modellab/training/loop.py">Read the training loop</Link></li>
      <li><Link to={guideHref("docs/manual-training-requests.md")}>Run training from a terminal</Link></li>
    </ul>
  </>;
}

/** How the selected update's weight movement was measured, step by step. */
function HowMeasured({ row, parameters }: { row: RunStepRow; parameters: number | undefined }) {
  const flow = useMemo(() => weightMeasurementFlow(row, parameters), [row, parameters]);
  if (!flow) return null;
  return <ProcessFlow label={`How the weight movement of the update ending at step ${formatCount(row.step)} was measured`} record={flow} />;
}

function Measurements({ run, step, comparisonStep, vocabSize, parameters }: Props) {
  const query = useRunMetrics(run.id);
  usePlaybackReadiness(query.isError ? "failed" : query.isPending ? "pending" : "ready");
  const updates = useRecentUpdates(run.id, run.status === "running");
  const markers: ChartMarker[] = useMemo(() => [
    { x: step, label: "Selected save" },
    ...(comparisonStep !== undefined && comparisonStep !== step ? [{ x: comparisonStep, label: "Compared save" }] : []),
  ], [step, comparisonStep]);

  if (query.isPending) return <Loading label="Loading the training measurements" />;
  const metrics = query.data;
  if (!metrics) return <ErrorState error={query.error} retry={() => void query.refetch()} />;
  const { steps, evals } = metrics;
  const firstLimit = clippingLimit(steps[0]?.grad_clip);
  const recordedLimit = firstLimit !== undefined && steps.every(row => row.grad_clip === firstLimit) ? firstLimit : undefined;
  const configuredLimit = steps.length > 0 && steps.every(row => row.grad_clip === undefined)
    ? clippingLimit(run.config.grad_clip) : undefined;
  const selectedUpdate = step > 0 ? steps.find(row => row.step === step) : undefined;
  const returnSearch = microscopeSearch({ step, ...(comparisonStep !== undefined ? { compare: comparisonStep } : {}) });
  return <>
    {query.isError && <ErrorState error={query.error} retry={() => void query.refetch()} />}
    <p>Loss is −ln of the chance the model gave each real next token, averaged;
      it is measured in <GlossaryTerm term="Nat">nats</GlossaryTerm>. Lower means the real tokens were given higher chances.
      {" "}<GlossaryTerm term="Perplexity">Perplexity</GlossaryTerm> is e (2.718…) raised to the loss: about as unsure as choosing evenly among that many tokens.</p>
    <div className="training-measurements__saves">
      {markers.map((marker, index) => <MeasurementsAt key={marker.x} marker={marker} metrics={metrics}
        config={run.config} isComparison={index === 1} />)}
    </div>
    <RecentWork run={run} updates={updates} />
    <Detail label="Prediction quality charts">
      <p>Use the arrow keys on a chart or point to a reading. Dashed lines show the selected saves.
        Evaluation dots stay at the steps where the lab measured them.</p>
      <LossChart steps={steps} evals={evals} checkpoints={run.checkpoints} savedSteps={archiveOffline(run) ? [] : run.steps_available}
        vocabSize={vocabSize} selectedMarkers={markers} />
    </Detail>
    <Detail label="Learning controls and weight charts">
      <LearningRateChart steps={steps} selectedMarkers={markers} />
      <SpeedCharts steps={steps} gradClip={recordedLimit ?? configuredLimit ?? null} configuredClip={configuredLimit !== undefined}
        selectedMarkers={markers} includeSpeed={false} />
      <WeightMovement steps={steps} markers={markers} />
      <LayerStats evals={evals} selectedMarkers={markers} />
    </Detail>
    {selectedUpdate && measured(selectedUpdate) && <Detail label="How the measurement was made">
      <HowMeasured row={selectedUpdate} parameters={parameters} />
    </Detail>}
    <Detail label="Processor, memory and timing">
      <UpdateSpeedChart steps={steps} selectedMarkers={markers} />
      <p>Processor and memory readings are sampled while the lab runs. Their step label is the latest reported update when the sample was taken.</p>
      <Hardware run={run} steps={steps} selectedMarkers={markers} includeSpeed={false} />
      <h3>Where the time goes</h3>
      <WhereTimeGoes run={run} compact selectedMarkers={markers} />
    </Detail>
    <Detail label="Raw measurements and equations">
      <NumericRows metrics={metrics} markers={markers} />
    </Detail>
    <Link to={`/runs/${run.id}?${returnSearch}`}>Open this run</Link>
  </>;
}

export function TrainingMeasurementsPanel(props: Props) {
  return <section className="training-measurements" aria-label="Training measurements">
    <h2>Training measurements</h2>
    <p>Read the predictions, adjustments and work the lab recorded around the selected save.</p>
    <p><Link to={guideHref("docs/read-training-measurements.md")}>Read the training measurements guide</Link></p>
    {props.run.kind === "gpt" ? <Measurements {...props} />
      : <Empty title="Training measurements in the microscope use GPT runs"
        hint="Open the encoder run to read its contrastive batch loss and saved ranking checks." />}
  </section>;
}
