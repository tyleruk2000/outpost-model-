/**
 * One training step in slow motion (`/runs/<id>/one-step`): a real step of the run's
 * own training loop, taken in memory on the server from a full checkpoint (or the
 * fresh weights a new run starts from), stopped between its parts to show the
 * numbers, in five stages down the page:
 *
 * 1. the batch: windows of the training text, inputs above targets, shifted by one;
 * 2. forward: the loss, and the loss at each position shaded over the targets;
 * 3. backward: each tensor's gradient norm, from the output back to the embeddings,
 *    and the total against the clipping limit;
 * 4. the update: one weight's AdamW update written out with every number labelled;
 * 5. after: the loss on the same batch once the weights have moved, and each step's
 *    losses so far.
 *
 * Each stage has its code beside it, the line that does it marked, and its teaching
 * text. "Step again" asks for one more step (the server keeps the stepped model, so
 * only the new one is taken); "New batch" changes the seed. The state is the address
 * (see `oneStep.ts`), so a reload or a shared link shows the same step.
 */

import { type QueryKey, useQuery } from "@tanstack/react-query";
import { type FormEvent, type KeyboardEvent, type ReactNode, useEffect, useId, useMemo, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router";
import { ApiError } from "../../api/client";
import { useLiveEvents } from "../../api/events";
import type { ExcerptName, OneStepRequest, OneStepResult, RunInfo } from "../../api/types";
import { BarList } from "../../components/BarList";
import { CodeExcerpt, excerptQuery } from "../../components/CodeExcerpt";
import { ExplainPanel } from "../../components/ExplainPanel";
import { formatCount, formatProbability } from "../../components/format";
import { HeatLegend, stepOf } from "../../components/Heatmap";
import { LineChart } from "../../components/LineChart";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { TokenStrip } from "../../components/TokenStrip";
import type { ExplainTopic } from "../../content/explain";
import { kindsQuery } from "../train/queries";
import { historyPoints, learningRateLine, MAX_STEPS, oneStepQuery, readRequest, sameWeight, scheduleOf, shownAverage, totalFromLayers, writeRequest, written } from "./oneStep";
import { formatLoss, isActive, runQuery, shortId } from "./queries";
import { UpdateArithmetic } from "./UpdateArithmetic";

const STAGES = [
  { id: "batch", title: "1. The batch" },
  { id: "forward", title: "2. Forward: the loss" },
  { id: "backward", title: "3. Backward: the gradients" },
  { id: "update", title: "4. The update" },
  { id: "after", title: "5. After the step" },
] as const;
type StageId = (typeof STAGES)[number]["id"];

/** Elements whose own arrow keys must not move between stages. */
const OWN_ARROWS = "input, select, textarea, [contenteditable], pre, [data-own-arrows]";

function stageAnchor(id: StageId): string {
  return `one-step-${id}`;
}

/** A query key's request, for keeping the last answer on screen while the next step of the same start loads. */
function requestOf(key: QueryKey | undefined): OneStepRequest | undefined {
  return key?.[3] as OneStepRequest | undefined;
}

function prefersReducedMotion(): boolean {
  return typeof window.matchMedia === "function" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

// ---------------------------------------------------------------- code beside the numbers

/** An excerpt with the line holding `mark` marked (the first such line), once the code has loaded. */
function StageCode({ name, mark, caption }: { name: ExcerptName; mark: string; caption: string }) {
  const code = useQuery(excerptQuery(name));
  let line: number | undefined;
  if (code.data) {
    const at = code.data.code.split("\n").findIndex((text) => text.includes(mark));
    if (at >= 0) line = code.data.start_line + at;
  }
  return (
    <figure className="one-step-code">
      <figcaption className="one-step-code__caption">{caption}</figcaption>
      <CodeExcerpt name={name} highlightLine={line} />
    </figure>
  );
}

function Stage({ id, children, code, topic }: { id: StageId; children: ReactNode; code: ReactNode; topic: ExplainTopic }) {
  const stage = STAGES.find((one) => one.id === id);
  return (
    <section className="one-step-stage" aria-labelledby={`${stageAnchor(id)}-title`} id={stageAnchor(id)}>
      <h2 className="section__title one-step-stage__title" id={`${stageAnchor(id)}-title`} tabIndex={-1}>
        {stage?.title}
      </h2>
      <div className="one-step-stage__grid">
        <div className="one-step-stage__numbers">{children}</div>
        <div className="one-step-stage__code">{code}</div>
      </div>
      <ExplainPanel topic={topic} />
    </section>
  );
}

// ---------------------------------------------------------------- the five stages

function BatchStage({ result }: { result: OneStepResult }) {
  return (
    <Stage id="batch" topic="one_step_batch" code={<StageCode name="get_batch" mark="targets = torch.stack" caption="The targets: the same windows, one token further on" />}>
      <p className="one-step__text">
        {result.batch.length} of the batch's {formatCount(result.batch_size)} windows, {formatCount(result.batch[0]?.inputs.length ?? 0)} tokens each. Under each input is its target: the
        token that came next.
      </p>
      {result.batch.map((window, index) => (
        <div key={index} className="one-step-window" data-own-arrows="">
          <h3 className="one-step-window__title">Window {index + 1}</h3>
          <p className="one-step-window__row-label">Inputs</p>
          <TokenStrip tokens={window.inputs} label={`Window ${index + 1}, inputs`} />
          <p className="one-step-window__row-label">Targets</p>
          <TokenStrip tokens={window.targets} label={`Window ${index + 1}, targets`} />
        </div>
      ))}
    </Stage>
  );
}

function ForwardStage({ result, vocab }: { result: OneStepResult; vocab: number | null }) {
  const [chosen, setChosen] = useState<{ window: number; position: number } | null>(null);
  const rows = result.forward.per_position;
  const highest = Math.max(...rows.flat(), 0);
  const domain: [number, number] = [0, highest > 0 ? highest : 1];
  const average = shownAverage(rows);
  const window = chosen ? result.batch[chosen.window] : undefined;
  const loss = chosen ? rows[chosen.window]?.[chosen.position] : undefined;
  return (
    <Stage id="forward" topic="one_step_forward" code={<StageCode name="loss" mark="loss = F.cross_entropy" caption="The loss: cross-entropy over every position, averaged" />}>
      <dl className="facts one-step-facts">
        <dt>Loss of the step</dt>
        <dd className="num">{formatLoss(result.forward.loss)}</dd>
        <dt>Averaged over</dt>
        <dd>
          {formatCount(result.batch_size)} windows × {formatCount(rows[0]?.length ?? 0)} positions = {formatCount(result.batch_size * (rows[0]?.length ?? 0))} guesses
        </dd>
        <dt>The {rows.length} windows shown</dt>
        <dd>
          <span className="num">{formatLoss(average)}</span> on average
        </dd>
        {vocab ? (
          <>
            <dt>Knowing nothing, ln V</dt>
            <dd>
              <span className="num">{formatLoss(Math.log(vocab))}</span> (a vocabulary of {formatCount(vocab)})
            </dd>
          </>
        ) : null}
      </dl>
      {result.dropout > 0 ? <p className="one-step__text">This run has dropout ({result.dropout}): it was on for this pass, as in training.</p> : null}
      <p className="one-step__text">Each target is shaded by its loss. Choose one (or focus a strip and use the arrow keys, then Enter) to read it.</p>
      <HeatLegend domain={domain} format={formatLoss} caption="loss at the position" />
      {result.batch.map((one, index) => (
        <div key={index} className="one-step-window" data-own-arrows="">
          <h3 className="one-step-window__title">Window {index + 1}, targets by loss</h3>
          <TokenStrip
            tokens={one.targets}
            label={`Window ${index + 1}, targets shaded by their loss`}
            showIds={false}
            shades={(rows[index] ?? []).map((value) => ({ step: stepOf(value, domain), note: `loss ${formatLoss(value)}, probability ${formatProbability(Math.exp(-value))}` }))}
            selected={chosen?.window === index ? chosen.position : undefined}
            onSelect={(position) => setChosen({ window: index, position })}
          />
        </div>
      ))}
      <p className="one-step__readout" aria-live="polite">
        {chosen && window && loss !== undefined ? (
          <>
            Window {chosen.window + 1}, position {chosen.position + 1}: after <code>{JSON.stringify(window.inputs[chosen.position]?.text ?? "")}</code> the target was{" "}
            <code>{JSON.stringify(window.targets[chosen.position]?.text ?? "")}</code>. Its loss is <span className="num">{formatLoss(loss)}</span>, so the model gave it a
            probability of e<sup>−{formatLoss(loss)}</sup> = <span className="num">{formatProbability(Math.exp(-loss))}</span>.
          </>
        ) : (
          "No position chosen."
        )}
      </p>
    </Stage>
  );
}

const norms = new Intl.NumberFormat("en-GB", { maximumSignificantDigits: 4 });
function formatNorm(value: number): string {
  return value !== 0 && Math.abs(value) < 1e-3 ? written(value) : norms.format(value);
}

function BackwardStage({ result }: { result: OneStepResult }) {
  const { layers, total_norm: total, clip_at: limit, clipped } = result.backward;
  const chosen = layers.findIndex((layer) => layer.name === result.update.parameter);
  const summed = totalFromLayers(layers.map((layer) => layer.grad_norm));
  let clipping: ReactNode;
  if (limit <= 0) clipping = "Clipping is switched off for this run (grad_clip 0): the gradients went to AdamW as they were.";
  else if (clipped)
    clipping = (
      <>
        <strong>Clipped this step.</strong> The total, {formatNorm(total)}, is over the limit of {formatNorm(limit)}, so every gradient was multiplied by {formatNorm(limit)} / ({formatNorm(total)} +
        0.000001) = <span className="num">{written(limit / (total + 1e-6))}</span> before the update.
      </>
    );
  else
    clipping = (
      <>
        <strong>Not clipped this step.</strong> The total, {formatNorm(total)}, is within the limit of {formatNorm(limit)}, so the gradients went to AdamW as they were.
      </>
    );
  return (
    <Stage id="backward" topic="one_step_backward" code={<StageCode name="training_step" mark="loss.backward()" caption="Backpropagation: every weight's gradient at once" />}>
      <div className="one-step-total one-step-bars">
        <BarList
          label="The total gradient norm against the clipping limit"
          items={[
            { key: "total", label: "Total gradient norm", value: total },
            { key: "limit", label: "Clipping limit, grad_clip", value: limit },
          ]}
          format={formatNorm}
        />
        <p className="one-step__text">{clipping}</p>
        <p className="one-step__text">
          The total is √(the sum of the {layers.length} norms below, each squared) = <span className="num">{formatNorm(summed)}</span>.
        </p>
      </div>
      <h3 className="one-step-window__title">Each tensor's gradient norm, before clipping, from the output back to the embeddings</h3>
      <div className="one-step-bars" data-own-arrows="">
        <BarList
          label="Gradient norm of each parameter tensor, from the output back to the embeddings"
          items={layers.map((layer) => ({
            key: layer.name,
            label: (
              <span className="one-step-layer">
                <code>{layer.name}</code>
                {layer.note ? <span className="one-step-layer__note">{layer.note}</span> : null}
              </span>
            ),
            value: layer.grad_norm ?? 0,
          }))}
          format={formatNorm}
          selected={chosen >= 0 ? chosen : undefined}
        />
      </div>
      {chosen >= 0 ? <p className="one-step__text">Marked: {result.update.parameter}, the tensor of the weight worked through in the next stage.</p> : null}
    </Stage>
  );
}

function WeightPicker({ result, request, onChoose }: { result: OneStepResult; request: OneStepRequest; onChoose: (weight: OneStepRequest["weight"]) => void }) {
  const id = useId();
  const [mode, setMode] = useState<"largest" | "chosen">(request.weight === "largest" ? "largest" : "chosen");
  const [parameter, setParameter] = useState(result.update.parameter);
  const [index, setIndex] = useState<string[]>(result.update.index.map(String));
  const shape = result.parameters.find((one) => one.name === parameter)?.shape ?? [];
  const choose = (name: string) => {
    setParameter(name);
    setIndex((result.parameters.find((one) => one.name === name)?.shape ?? []).map(() => "0"));
  };
  const valid = index.length === shape.length && index.every((text, at) => /^\d+$/.test(text) && Number(text) < (shape[at] ?? 0));
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (mode === "largest") onChoose("largest");
    else if (valid) onChoose({ parameter, index: index.map(Number) });
  };
  return (
    <form className="one-step-picker" onSubmit={submit} aria-label="Which weight to work through">
      <fieldset className="one-step-picker__modes">
        <legend className="field__label">Which weight</legend>
        <label>
          <input type="radio" name={`${id}-mode`} checked={mode === "largest"} onChange={() => setMode("largest")} /> The weight with the largest gradient
        </label>
        <label>
          <input type="radio" name={`${id}-mode`} checked={mode === "chosen"} onChange={() => setMode("chosen")} /> A weight of my choosing
        </label>
      </fieldset>
      {mode === "chosen" ? (
        <div className="one-step-picker__weight">
          <label className="field">
            <span className="field__label">Parameter</span>
            <select className="field__input field__input--mono" value={parameter} onChange={(event) => choose(event.target.value)}>
              {result.parameters.map((one) => (
                <option key={one.name} value={one.name}>
                  {one.name} ({one.shape.join(" × ")})
                </option>
              ))}
            </select>
          </label>
          {shape.map((size, at) => (
            <label key={at} className="field">
              <span className="field__label">{shape.length === 1 ? "Index" : `Index ${at + 1}`}, 0 to {size - 1}</span>
              <input
                className="field__input field__input--short field__input--mono"
                type="number"
                min={0}
                max={size - 1}
                step={1}
                value={index[at] ?? "0"}
                onChange={(event) => setIndex((now) => now.map((text, which) => (which === at ? event.target.value : text)))}
              />
            </label>
          ))}
        </div>
      ) : null}
      <button type="submit" className="button" disabled={mode === "chosen" && !valid}>
        Show this weight
      </button>
    </form>
  );
}

function UpdateStage({ result, request, run, onChoose }: { result: OneStepResult; request: OneStepRequest; run: RunInfo; onChoose: (weight: OneStepRequest["weight"]) => void }) {
  const { update } = result;
  const schedule = scheduleOf(run.config);
  const learningRate = schedule ? learningRateLine(result.step, schedule, update.lr) : null;
  const warming = schedule !== null && result.step < schedule.warmup;
  const shape = result.parameters.find((one) => one.name === update.parameter)?.shape ?? [];
  return (
    <Stage
      id="update"
      topic="one_step_update"
      code={
        <>
          <StageCode name="training_step" mark="optimiser.step()" caption="The update: clip, then AdamW moves every weight" />
          <StageCode name="optimiser" mark={update.decayed ? '{"params": decayed' : '{"params": not_decayed'} caption={update.decayed ? "This weight's group: decayed" : "This weight's group: not decayed"} />
          <StageCode
            name="lr_schedule"
            mark={warming ? "return base_lr * step / warmup_steps" : "return final_lr +"}
            caption={warming ? "This step's learning rate: warming up" : "This step's learning rate: the cosine decay"}
          />
        </>
      }
    >
      <WeightPicker key={`${update.parameter}:${update.index.join(",")}:${request.weight === "largest"}`} result={result} request={request} onChoose={onChoose} />
      <h3 className="one-step-window__title">
        <code>
          {update.parameter}[{update.index.join(", ")}]
        </code>
        {request.weight === "largest" ? ", the weight with the largest gradient" : ""}
      </h3>
      <dl className="facts one-step-facts">
        <dt>In a tensor of shape</dt>
        <dd className="num">{shape.join(" × ")}</dd>
        <dt>Value before, w</dt>
        <dd className="num">{written(update.value)}</dd>
        <dt>Gradient</dt>
        <dd className="num">{written(update.grad)}</dd>
        <dt>Gradient after clipping, g</dt>
        <dd className="num">{written(update.grad_after_clip)}</dd>
        <dt>Its updates, with this one, t</dt>
        <dd className="num">{formatCount(update.t)}</dd>
        <dt>Learning rate at step {formatCount(result.step)}</dt>
        <dd className="num">{written(update.lr)}</dd>
        <dt>Weight decay, λ</dt>
        <dd>
          <span className="num">{written(update.weight_decay)}</span>{" "}
          {update.decayed ? "(a tensor of two or more dimensions: decayed)" : "(a one-dimensional tensor, a bias or a layer-norm scale or shift: not decayed)"}
        </dd>
      </dl>
      <UpdateArithmetic result={result} learningRate={learningRate} />
    </Stage>
  );
}

function AfterStage({ result, controls }: { result: OneStepResult; controls: ReactNode }) {
  const { loss_before: before, loss_after: after } = result.after;
  const fall = before - after;
  const points = historyPoints(result);
  return (
    <Stage id="after" topic="one_step_after" code={<StageCode name="evaluate" mark="model.eval()" caption="Measured as an evaluation measures: dropout off, no gradients" />}>
      <dl className="facts one-step-facts">
        <dt>Loss on this batch before the update</dt>
        <dd className="num">{formatLoss(before)}</dd>
        <dt>After it</dt>
        <dd className="num">{formatLoss(after)}</dd>
        <dt>{fall >= 0 ? "It fell by" : "It rose by"}</dt>
        <dd>
          <span className="num">{formatLoss(Math.abs(fall))}</span> ({formatProbability(Math.abs(fall) / before)} of it)
        </dd>
      </dl>
      {result.dropout > 0 ? (
        <p className="one-step__text">
          With dropout on, the loss before is measured again with it off, so before and after compare like with like: {formatLoss(before)} here against {formatLoss(result.forward.loss)}{" "}
          in the forward pass.
        </p>
      ) : null}
      {controls}
      <h3 className="one-step-window__title">
        {points.length === 1 ? "One step taken" : `${points.length} steps taken`}, each on its own batch
      </h3>
      <div data-own-arrows="">
        <LineChart
          series={[
            { name: "Before the update", points: points.map((point) => ({ x: point.step, y: point.before })), dots: true },
            { name: "After the update", points: points.map((point) => ({ x: point.step, y: point.after })), dots: true, dash: "6 3" },
          ]}
          xLabel="Step"
          yLabel="Loss on the step's batch"
          formatY={formatLoss}
          height={200}
        />
      </div>
      <div data-own-arrows="">
        <TableScroll label="Each step's loss before and after its update">
          <table className="data-table">
            <caption className="visually-hidden">Each step's loss before and after its update</caption>
            <thead>
              <tr>
                <th scope="col" className="data-table__num">
                  Step
                </th>
                <th scope="col" className="data-table__num">
                  Before
                </th>
                <th scope="col" className="data-table__num">
                  After
                </th>
                <th scope="col" className="data-table__num">
                  Fall
                </th>
              </tr>
            </thead>
            <tbody>
              {points.map((point) => (
                <tr key={point.step}>
                  <th scope="row" className="data-table__num">
                    {formatCount(point.step)}
                  </th>
                  <td className="data-table__num">{formatLoss(point.before)}</td>
                  <td className="data-table__num">{formatLoss(point.after)}</td>
                  <td className="data-table__num">{formatLoss(point.before - point.after)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </TableScroll>
      </div>
    </Stage>
  );
}

// ---------------------------------------------------------------- waiting, and why there is nothing to show

/** While the step is taken: the training text's encoding progress, if the server has to encode it first. */
function Waiting({ run, label }: { run: RunInfo; label: string }) {
  const [progress, setProgress] = useState<{ split: string; done: number; total: number } | null>(null);
  useLiveEvents((event) => {
    if (event.type !== "encoding.progress") return;
    if (event.dataset_id !== run.config.dataset_id || event.tokeniser_id !== run.config.tokeniser_id) return;
    setProgress({ split: event.split, done: event.done, total: event.total });
  });
  if (!progress) return <Loading label={label} />;
  const split = progress.split === "train" ? "training" : progress.split === "val" ? "validation" : progress.split;
  return (
    <div className="one-step-waiting" role="status" aria-live="polite">
      <p className="one-step__text">
        Cutting the {split} text into this tokeniser's ids first (done once, then kept): {formatCount(progress.done)} of {formatCount(progress.total)} characters.
      </p>
      <progress className="one-step-waiting__bar" max={progress.total || 1} value={progress.done} aria-label={`Encoding the ${split} text`} />
    </div>
  );
}

function StartLinks({ run }: { run: RunInfo }) {
  const base = `/runs/${encodeURIComponent(run.id)}/one-step`;
  return (
    <ul className="one-step-starts">
      <li>
        <Link to={base}>From fresh weights</Link>
      </li>
      {run.checkpoints.map((step) => (
        <li key={step}>
          <Link to={`${base}?step=${step}`}>From the checkpoint at step {formatCount(step)}</Link>
        </li>
      ))}
    </ul>
  );
}

// ---------------------------------------------------------------- the page

export function OneStep() {
  const { id = "" } = useParams();
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const request = useMemo(() => readRequest(params), [params]);
  const run = useQuery(runQuery(id));
  const kinds = useQuery(kindsQuery);
  const [stage, setStage] = useState(0);

  const info = run.data;
  const kind = info ? kinds.data?.find((one) => one.id === info.kind) : undefined;
  const offered = kind?.abilities?.includes("one_step") ?? false;
  const snapshot = info !== undefined && request.step !== null && !info.checkpoints.includes(request.step) && (info.snapshots ?? []).includes(request.step);
  const missing = info !== undefined && request.step !== null && !info.checkpoints.includes(request.step) && !snapshot;
  const ready = info !== undefined && kinds.isSuccess && offered && !snapshot && !missing;

  const step = useQuery({
    ...oneStepQuery(id, request),
    enabled: ready,
    // While the next step of the same start (or another weight) loads, the last answer stays on screen.
    placeholderData: (previous: OneStepResult | undefined, previousQuery: { queryKey: QueryKey } | undefined) => {
      const before = requestOf(previousQuery?.queryKey);
      return before && before.step === request.step && before.seed === request.seed ? previous : undefined;
    },
  });

  const go = (change: Partial<OneStepRequest>, replace = true) => {
    const next = { ...request, ...change };
    const query = writeRequest(next);
    navigate({ search: query ? `?${query}` : "" }, { replace });
  };

  const moveTo = (index: number) => {
    const next = Math.max(0, Math.min(STAGES.length - 1, index));
    setStage(next);
    const target = STAGES[next];
    const heading = target ? document.getElementById(`${stageAnchor(target.id)}-title`) : null;
    heading?.focus({ preventScroll: true });
    heading?.closest("section")?.scrollIntoView?.({ behavior: prefersReducedMotion() ? "auto" : "smooth", block: "start" });
  };
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    if ((event.target as HTMLElement).closest(OWN_ARROWS)) return;
    event.preventDefault();
    moveTo(stage + (event.key === "ArrowRight" ? 1 : -1));
  };
  // Focus inside a stage makes it the current one, so Next and Previous go on from there.
  const onFocus = () => {
    const active = document.activeElement;
    const section = active instanceof HTMLElement ? active.closest<HTMLElement>(".one-step-stage") : null;
    const at = STAGES.findIndex((one) => section?.id === stageAnchor(one.id));
    if (at >= 0 && at !== stage) setStage(at);
  };

  const title = `One step · run ${shortId(id)}`;
  useEffect(() => setStage(0), [request.step, request.seed]);

  if (run.isPending) {
    return (
      <Page title={title}>
        <Loading label="Loading the run" />
      </Page>
    );
  }
  if (run.isError) {
    const gone = run.error instanceof ApiError && run.error.code === "run_not_found";
    return (
      <Page title={title}>
        <ErrorState error={run.error} retry={gone ? undefined : () => void run.refetch()} />
        {gone ? <Link to="/runs">Back to every run</Link> : null}
      </Page>
    );
  }

  const runInfo = run.data;
  const runLink = <Link to={`/runs/${encodeURIComponent(id)}`}>run {shortId(id)}</Link>;
  const lede = (
    <>
      A real training step of {runLink}, taken apart: on the CPU, in memory, without changing the run.
    </>
  );

  let body: ReactNode;
  if (kinds.isPending) body = <Loading label="Checking what this model can show" />;
  else if (kinds.isError) body = <ErrorState error={kinds.error} retry={() => void kinds.refetch()} />;
  else if (!offered) {
    body = (
      <Empty
        title="Not for this kind of model"
        hint={`A ${kind?.name ?? runInfo.kind} model cannot show one training step in slow motion: this view follows the hand-written GPT's own training loop, step by step. Open a run of the hand-written GPT.`}
      />
    );
  } else if (snapshot) {
    body = (
      <Empty
        title={`Step ${formatCount(request.step ?? 0)} is a snapshot`}
        hint="A snapshot holds the weights alone. A training step also needs AdamW's running averages of every weight's gradients, which only a full checkpoint keeps. Start from fresh weights or from one of the run's full checkpoints:"
        action={<StartLinks run={runInfo} />}
      />
    );
  } else if (missing) {
    body = <Empty title={`The run has no checkpoint at step ${formatCount(request.step ?? 0)}`} hint="It may have been removed, or the run carried on from an earlier one. Start from:" action={<StartLinks run={runInfo} />} />;
  } else {
    body = <Steps run={runInfo} request={request} step={step} go={go} stage={stage} moveTo={moveTo} />;
  }

  return (
    <Page title={title} lede={lede}>
      <div className="one-step" onKeyDown={onKeyDown} onFocus={onFocus}>
        {runInfo.status === "queued" ? (
          <p className="note">This run is waiting to train. It has no checkpoints yet, but one step from its fresh weights works now.</p>
        ) : isActive(runInfo) ? (
          <p className="note">This run is training. One step reads the checkpoints it has saved so far into a copy in memory, and does not touch the run.</p>
        ) : null}
        {offered ? <Controls run={runInfo} request={request} go={go} /> : null}
        {body}
      </div>
    </Page>
  );
}

/** Where to start from and which batch; changing either starts afresh. */
function Controls({ run, request, go }: { run: RunInfo; request: OneStepRequest; go: (change: Partial<OneStepRequest>, replace?: boolean) => void }) {
  const startId = useId();
  const seedId = useId();
  const [seed, setSeed] = useState(request.seed === null ? "" : String(request.seed));
  useEffect(() => setSeed(request.seed === null ? "" : String(request.seed)), [request.seed]);
  const starts = request.step === null || run.checkpoints.includes(request.step) ? run.checkpoints : [...run.checkpoints, request.step].sort((a, b) => a - b);
  const useSeed = (event: FormEvent) => {
    event.preventDefault();
    go({ seed: /^\d+$/.test(seed) ? Number(seed) : null, steps: 1 }, false);
  };
  return (
    <div className="one-step-controls">
      <label className="field" htmlFor={startId}>
        <span className="field__label">Start from</span>
        <select
          id={startId}
          className="field__input"
          value={request.step === null ? "fresh" : String(request.step)}
          onChange={(event) => go({ step: event.target.value === "fresh" ? null : Number(event.target.value), steps: 1 }, false)}
        >
          <option value="fresh">Fresh weights, as the run began</option>
          {starts.map((one) => (
            <option key={one} value={one} disabled={!run.checkpoints.includes(one)}>
              {run.checkpoints.includes(one) ? `The checkpoint at step ${formatCount(one)}` : `Step ${formatCount(one)} (a snapshot: no optimiser state)`}
            </option>
          ))}
        </select>
      </label>
      <form className="one-step-controls__seed" onSubmit={useSeed}>
        <label className="field" htmlFor={seedId}>
          <span className="field__label">Batch seed (empty: the run's own next batch)</span>
          <input id={seedId} className="field__input field__input--short field__input--mono" inputMode="numeric" value={seed} onChange={(event) => setSeed(event.target.value)} />
        </label>
        <button type="submit" className="button">
          Use this batch
        </button>
      </form>
      <button type="button" className="button" onClick={() => go({ seed: request.seed === null ? 1 : request.seed + 1, steps: 1 }, false)}>
        New batch
      </button>
      {request.seed !== null ? (
        <button type="button" className="button" onClick={() => go({ seed: null, steps: 1 }, false)}>
          The run's own batch
        </button>
      ) : null}
    </div>
  );
}

interface StepsProps {
  run: RunInfo;
  request: OneStepRequest;
  step: ReturnType<typeof useQuery<OneStepResult>>;
  go: (change: Partial<OneStepRequest>, replace?: boolean) => void;
  stage: number;
  moveTo: (index: number) => void;
}

function Steps({ run, request, step, go, stage, moveTo }: StepsProps) {
  const result = step.data;
  if (step.isError && !result) {
    const code = step.error instanceof ApiError ? step.error.code : null;
    return (
      <div className="one-step-error">
        <ErrorState error={step.error} retry={code === "too_many_steps" || code === "bad_weight" ? undefined : () => void step.refetch()} />
        {code === "too_many_steps" ? (
          <button type="button" className="button" onClick={() => go({ steps: 1 })}>
            Start again with one step
          </button>
        ) : null}
        {code === "bad_weight" ? (
          <button type="button" className="button" onClick={() => go({ weight: "largest" })}>
            Show the weight with the largest gradient
          </button>
        ) : null}
        {code === "checkpoint_not_found" ? <StartLinks run={run} /> : null}
      </div>
    );
  }
  if (!result) return <Waiting run={run} label="Taking the step" />;

  const updating = step.isFetching;
  const shownSteps = result.steps;
  const vocab = result.parameters.find((one) => one.name === "tok_emb.weight")?.shape[0] ?? null;
  const from = result.from_step === null ? "fresh weights" : `the checkpoint at step ${formatCount(result.from_step)}`;
  const batch = result.seed === null ? "the run's own batches" : `batches from seed ${result.seed}${shownSteps > 1 ? ` onwards` : ""}`;
  const stepAgain = (
    <div className="one-step-again">
      <button type="button" className="button button--primary" disabled={request.steps >= MAX_STEPS || updating} onClick={() => go({ steps: request.steps + 1 })}>
        Step again
      </button>
      {request.steps > 1 ? (
        <button type="button" className="button" disabled={updating} onClick={() => go({ steps: 1 })}>
          Back to the first step
        </button>
      ) : null}
      {request.steps >= MAX_STEPS ? <span className="one-step__text">This page takes at most {MAX_STEPS} steps from one start.</span> : null}
    </div>
  );

  return (
    <>
      <p className="one-step__summary" aria-live="polite">
        Step <span className="num">{formatCount(result.step)}</span> of the run{shownSteps > 1 ? `, the last of ${formatCount(shownSteps)} taken here` : ""}, from {from} on {batch}.
        {result.from_step !== null && result.seed === null && shownSteps === 1 ? " It is the very step the run took next." : ""}
      </p>
      {!result.deterministic && result.note ? <p className="note">{result.note}</p> : null}
      {updating ? (
        <p className="one-step__updating" role="status">
          {request.steps > shownSteps ? `Taking step ${formatCount((result.from_step ?? 0) + request.steps)}…` : "Updating…"}
        </p>
      ) : null}
      {step.isError ? <ErrorState error={step.error} retry={() => void step.refetch()} /> : null}
      <nav className="one-step-nav" aria-label="Stages of the step">
        <ol className="one-step-nav__stages">
          {STAGES.map((one, index) => (
            <li key={one.id}>
              <a
                href={`#${stageAnchor(one.id)}`}
                aria-current={index === stage ? "step" : undefined}
                onClick={(event) => {
                  event.preventDefault();
                  moveTo(index);
                }}
              >
                {one.title}
              </a>
            </li>
          ))}
        </ol>
        <div className="one-step-nav__buttons">
          <button type="button" className="button button--small" disabled={stage === 0} onClick={() => moveTo(stage - 1)}>
            Previous stage
          </button>
          <button type="button" className="button button--small" disabled={stage === STAGES.length - 1} onClick={() => moveTo(stage + 1)}>
            Next stage
          </button>
          <span className="one-step-nav__keys">or the ← and → keys</span>
        </div>
        {stepAgain}
      </nav>
      <div className="one-step-stages" aria-busy={updating || undefined}>
        <BatchStage result={result} />
        <ForwardStage key={`${result.step}:${result.seed}`} result={result} vocab={vocab} />
        <BackwardStage result={result} />
        <UpdateStage result={result} request={request} run={run} onChoose={(weight) => (sameWeight(weight, request.weight) ? undefined : go({ weight }))} />
        <AfterStage result={result} controls={stepAgain} />
      </div>
    </>
  );
}
