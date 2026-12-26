/**
 * The five stages of one step in slow motion (see `OneStep.tsx`), each with its
 * numbers, its code with the line that does it marked, and its teaching text; and
 * the weight picker of the update stage.
 */

import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { useQuery } from "@tanstack/react-query";
import { type FormEvent, type ReactNode, useId, useState } from "react";
import type { ExcerptName, OneStepRequest, OneStepResult, RunInfo } from "../../api/types";
import { BarList } from "../../components/BarList";
import { CodeExcerpt, excerptQuery } from "../../components/CodeExcerpt";
import { ExplainPanel } from "../../components/ExplainPanel";
import { formatCount, formatProbability } from "../../components/format";
import { HeatLegend, stepOf } from "../../components/Heatmap";
import { LineChart } from "../../components/LineChart";
import { TableScroll } from "../../components/TableScroll";
import { TokenStrip } from "../../components/TokenStrip";
import type { ExplainTopic } from "../../content/explain";
import { agreement, clipFactorLine, historyPoints, learningRateLine, scheduleOf, shownAverage, totalNormLine, written } from "./oneStepHelpers";
import { formatLoss } from "../../api/runQueries";
import { SumLineView, UpdateArithmetic } from "./UpdateArithmetic";
import { partNumber } from "../../components/partNumbers";

export const STAGES = [
  { id: "batch", title: "1. The batch" },
  { id: "forward", title: "2. Forward: the loss" },
  { id: "backward", title: "3. Backward: the gradients" },
  { id: "update", title: "4. The update" },
  { id: "after", title: "5. After the step" },
] as const;
export type StageId = (typeof STAGES)[number]["id"];

export function stageAnchor(id: StageId): string {
  return `one-step-${id}`;
}

// ---------------------------------------------------------------- code beside the numbers

/** An excerpt with the line holding `mark` marked (the first such line), once the code has loaded. */
function StageCode({ name, mark, caption }: { name: ExcerptName; mark: string; caption: string }) {
  const code = useQuery(excerptQuery(name));
  let line: number | undefined;
  if (code.data) {
    const at = code.data.code.split("\n").findIndex((text) => text.includes(mark));
    if (at >= 0) line = code.data.line_numbers?.[at] ?? code.data.start_line + at;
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

export function BatchStage({ result }: { result: OneStepResult }) {
  return (
    <Stage id="batch" topic="one_step_batch" code={<StageCode name="get_batch" mark="targets = torch.stack" caption="The targets: the same windows, one token further on" />}>
      <p className="one-step__text">
        {result.batch.length} of the batch's {formatCount(result.batch_size)} windows, {formatCount(result.batch[0]?.inputs.length ?? 0)} tokens each. Under each input is its target: the
        token that came next.
      </p>
      {result.batch.map((window, index) => (
        <div key={index} className="one-step-window" data-own-arrows="">
          <h3 className="one-step-window__title">Window {partNumber(index)}</h3>
          <p className="one-step-window__row-label">Inputs</p>
          <TokenStrip tokens={window.inputs} label={`Window ${partNumber(index)}, inputs`} />
          <p className="one-step-window__row-label">Targets</p>
          <TokenStrip tokens={window.targets} label={`Window ${partNumber(index)}, targets`} />
        </div>
      ))}
    </Stage>
  );
}

export function ForwardStage({ result, vocab }: { result: OneStepResult; vocab: number | null }) {
  // The first target starts chosen, so the worked sum (loss = −ln of its probability)
  // is on screen with real numbers before anything is pressed.
  const [chosen, setChosen] = useState<{ window: number; position: number } | null>(
    () => (result.batch[0]?.targets.length ?? 0) > 0 ? { window: 0, position: 0 } : null);
  // One explanation for every window's strip, drawn once after them.
  const targetHelp = useExplained("runs.one_step.target");
  const rows = result.forward.per_position;
  const highest = Math.max(...rows.flat(), 0);
  const domain: [number, number] = [0, highest > 0 ? highest : 1];
  const average = shownAverage(rows);
  const window = chosen ? result.batch[chosen.window] : undefined;
  const loss = chosen ? rows[chosen.window]?.[chosen.position] : undefined;
  return (
    <Stage id="forward" topic="one_step_forward" code={<StageCode name="loss" mark="F.cross_entropy(" caption="The loss: cross-entropy over every position, averaged" />}>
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
            <dt>Uniform guess, ln V</dt>
            <dd>
              <span className="num">{formatLoss(Math.log(vocab))}</span> with equal probability for each of {formatCount(vocab)} tokens
            </dd>
          </>
        ) : null}
      </dl>
      {result.dropout > 0 ? <p className="one-step__text">This run has dropout ({result.dropout}): it was on for this pass, as in training.</p> : null}
      <p className="one-step__text">Each target is shaded by its loss. Choose one (or focus a strip and use the arrow keys, then Enter) to read it.</p>
      <HeatLegend domain={domain} format={formatLoss} caption="loss at the position" />
      {result.batch.map((one, index) => (
        <div key={index} className="one-step-window" data-own-arrows="">
          <h3 className="one-step-window__title">Window {partNumber(index)}, targets by loss</h3>
          <TokenStrip
            tokens={one.targets}
            label="Targets shaded by their loss in window"
            qualifier={partNumber(index)}
            explain="runs.one_step.target"
            sharedHelp={targetHelp.help.describedId}
            showIds={false}
            shades={(rows[index] ?? []).map((value) => ({ step: stepOf(value, domain), note: `loss ${formatLoss(value)}, probability ${formatProbability(Math.exp(-value))}` }))}
            selected={chosen?.window === index ? chosen.position : undefined}
            onSelect={(position) => setChosen({ window: index, position })}
          />
        </div>
      ))}
      {result.batch.length > 0 ? <ControlHelp {...targetHelp.help} /> : null}
      <p className="one-step__readout" aria-live="polite">
        {chosen && window && loss !== undefined ? (
          <>
            Window {partNumber(chosen.window)}, position {partNumber(chosen.position)}: after <code>{JSON.stringify(window.inputs[chosen.position]?.text ?? "")}</code> the target was{" "}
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

export function BackwardStage({ result }: { result: OneStepResult }) {
  const { layers, total_norm: total, clip_at: limit, clipped } = result.backward;
  const chosen = layers.findIndex((layer) => layer.name === result.update.parameter);
  const totalLine = totalNormLine(layers, total);
  const sameTotal = agreement(totalLine.result, total);
  let clipping: ReactNode;
  if (limit <= 0) clipping = <p className="one-step__text">Clipping is switched off for this run (grad_clip 0): the gradients went to AdamW as they were.</p>;
  else if (clipped)
    clipping = (
      <>
        <p className="one-step__text">
          <strong>Clipped this step.</strong> The total, {written(total)}, is over the limit of {written(limit)}, so every gradient was multiplied by this factor before the update:
        </p>
        <ol className="update-arithmetic__lines">
          <SumLineView line={clipFactorLine(result.backward)} />
        </ol>
      </>
    );
  else
    clipping = (
      <p className="one-step__text">
        <strong>Not clipped this step.</strong> The total, {written(total)}, is within the limit of {written(limit)}, so the gradients went to AdamW as they were.
      </p>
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
          format={written}
        />
        {clipping}
        <details className="one-step-details">
          <summary>
            The total from the {layers.length} norms listed below: <span className="num">{written(totalLine.result)}</span>
          </summary>
          <ol className="update-arithmetic__lines">
            <SumLineView line={totalLine} />
          </ol>
          <p className="one-step__text">
            The loop measures it from every gradient number itself: {written(total)}
            {sameTotal.kind === "same" ? ", the same to the figures shown." : `, ${written(sameTotal.difference)} away, most likely from rounding each norm to the figures shown.`}
          </p>
        </details>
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
          format={written}
          selected={chosen >= 0 ? chosen : undefined}
        />
      </div>
      {chosen >= 0 ? <p className="one-step__text">Marked: {result.update.parameter}, the tensor of the weight worked through in the next stage.</p> : null}
    </Stage>
  );
}

function WeightPicker({ result, request, onChoose }: { result: OneStepResult; request: OneStepRequest; onChoose: (weight: OneStepRequest["weight"]) => void }) {
  const id = useId();
  const modeHelp = useExplained("runs.one_step.which_weight");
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
          <input type="radio" data-explain="runs.one_step.which_weight" aria-describedby={modeHelp.help.describedId} name={`${id}-mode`} checked={mode === "largest"} onChange={() => setMode("largest")} /> The weight with the largest gradient
        </label>
        <label>
          <input type="radio" data-explain="runs.one_step.which_weight" aria-describedby={modeHelp.help.describedId} name={`${id}-mode`} checked={mode === "chosen"} onChange={() => setMode("chosen")} /> A weight of my choosing
        </label>
        <ControlHelp {...modeHelp.help} />
      </fieldset>
      {mode === "chosen" ? (
        <div className="one-step-picker__weight">
          <Explained id="runs.one_step.parameter">
            {control => <label className="field">
              <span className="field__label">Parameter</span>
              <select {...control} className="field__input field__input--mono" value={parameter} onChange={(event) => choose(event.target.value)}>
                {result.parameters.map((one) => (
                  <option key={one.name} value={one.name}>
                    {one.name} ({one.shape.join(" × ")})
                  </option>
                ))}
              </select>
            </label>}
          </Explained>
          {shape.map((size, at) => (
            <Explained key={at} id="runs.one_step.index">
              {control => <label className="field">
              <span className="field__label">{shape.length === 1 ? "Index" : `Index ${at + 1}`}</span>
              {/* Read as the box's description, not its name. */}
              <span className="field__help" aria-hidden="true" id={`${id}-range-${at}`}>0 to {size - 1}</span>
              <input
                {...control}
                aria-describedby={`${control["aria-describedby"]} ${id}-range-${at}`}
                className="field__input field__input--short field__input--mono"
                type="number"
                min={0}
                max={size - 1}
                step={1}
                value={index[at] ?? "0"}
                onChange={(event) => setIndex((now) => now.map((text, which) => (which === at ? event.target.value : text)))}
              />
            </label>}
            </Explained>
          ))}
        </div>
      ) : null}
      <Explained action="runs.one_step.show_weight">
        {control => <button {...control} type="submit" className="button" disabled={mode === "chosen" && !valid}>
          Show this weight
        </button>}
      </Explained>
    </form>
  );
}

export function UpdateStage({ result, request, run, onChoose }: { result: OneStepResult; request: OneStepRequest; run: RunInfo; onChoose: (weight: OneStepRequest["weight"]) => void }) {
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

export function AfterStage({ result, controls }: { result: OneStepResult; controls: ReactNode }) {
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
