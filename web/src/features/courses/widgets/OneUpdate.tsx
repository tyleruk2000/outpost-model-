/**
 * One real update of the person's run, part by part: on a press, the server takes the
 * run's update again in memory from the full checkpoint before it (`replayFrom`, `POST
 * /api/runs/{id}/one-step`, the loop's own `get_batch`, `compute_gradients` and
 * `update_weights`; nothing is written to the run), and the widget steps through what it
 * reports: the batch, the forward pass and its loss, the gradients, one weight's update
 * (the weight with the largest gradient). The loss on the same batch afterwards is the
 * step's prediction to reveal (`exercises/handsonReveals.tsx`).
 */
import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";
import type { OneStepResult, RunInfo } from "../../../api/types";
import { BarList } from "../../../components/BarList";
import { Explained } from "../../../components/ControlHelp";
import { ErrorState, Loading } from "../../../components/StateViews";
import { replayFrom, oneUpdate } from "../labData";
import { shownToken } from "./Odds";

/** The parts drawn; the loss on the batch afterwards is left to the step's prediction to reveal. */
export const PARTS = ["The batch", "Forward pass and loss", "Backward pass: gradients", "One weight's update"] as const;
/** How many positions of the first window the batch and loss parts show. */
const POSITIONS = 8;
/** How many tensors' gradients are drawn, largest first. */
const TENSORS = 6;

/** A number as the server sent it, to `digits` significant figures, with a true minus sign. */
export const figure = (value: number, digits = 4) => Number(value.toPrecision(digits)).toString().replace("-", "−");

export function oneUpdateQuery(run: RunInfo) {
  return {
    queryKey: ["courses", "one-update", run.id, replayFrom(run)] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) => oneUpdate(run, signal),
    staleTime: Infinity,
    retry: false,
  };
}

export function OneUpdateWidget({ run, onRan }: { run: RunInfo; onRan: () => void }) {
  const [asked, setAsked] = useState(false);
  const [part, setPart] = useState(0);
  const result = useQuery({ ...oneUpdateQuery(run), enabled: asked });
  const from = replayFrom(run);
  if (from === null) return <p className="course-widget__note">Your run has no full checkpoint yet. Check again when its first is saved.</p>;
  return <figure className="course-widget course-update">
    {!result.data && <Explained action="courses.update.take">
      {control => <button {...control} type="button" className="button button--primary" disabled={asked && result.isPending}
        onClick={() => { setAsked(true); onRan(); }}>Take one real update</button>}
    </Explained>}
    {asked && result.isPending && <Loading label="Taking one update of your run on this computer" />}
    {result.isError && <ErrorState error={result.error} retry={() => void result.refetch()} />}
    {result.data && <>
      <div className="course-update__nav" role="group" aria-label="Parts of the update">
        <button type="button" className="button button--small" data-no-explain="view" disabled={part === 0} onClick={() => setPart(part - 1)}>Previous part</button>
        <span className="course-update__where" aria-live="polite">Part <span className="num">{part + 1}</span> of <span className="num">{PARTS.length}</span>: {PARTS[part]}</span>
        <button type="button" className="button button--small" data-no-explain="view" disabled={part === PARTS.length - 1} onClick={() => setPart(part + 1)}>Next part</button>
      </div>
      <ol className="course-update__marks" aria-hidden="true">{PARTS.map((name, index) => <li key={name} data-state={index === part ? "current" : index < part ? "done" : "todo"} />)}</ol>
      <Part result={result.data} part={part} replayed={from < run.step} />
    </>}
    <figcaption>{from < run.step
      ? `Your run's update ${from + 1}, taken again now on a copy in memory from its checkpoint at update ${from}, with the batch the run drew for it; your run is not changed.`
      : `An update after your run's last, taken now on a copy in memory from its checkpoint at update ${from}; your run is not changed.`}
      {result.data?.note ? ` ${result.data.note}` : ""} <Link to={`/runs/${run.id}/one-step?step=${from}`}>Open it in One step</Link> for every number.</figcaption>
  </figure>;
}

/** `replayed`: the update is one the run really took, so its batch is the one the run drew for it. */
function Part({ result, part, replayed }: { result: OneStepResult; part: number; replayed: boolean }) {
  const window = result.batch[0];
  const penalties = result.forward.per_position[0] ?? [];
  const update = result.update;
  switch (part) {
    case 0: return <div className="course-update__part">
      <p>{result.batch_size} windows of {window?.inputs.length ?? 0} tokens of your training text: {replayed ? "the batch your run drew for this update" : "the batch your run would have drawn next"}. In the first, each token is above the one that really came next:</p>
      <ol className="course-update__pairs" aria-label="The first window: each input token and the real next token">
        {window?.inputs.slice(0, POSITIONS).map((token, index) => <li key={index}>
          <span className="course-token">{shownToken(token.text)}</span><span aria-hidden="true">↓</span><span className="visually-hidden"> then </span>
          <span className="course-token">{shownToken(window.targets[index]!.text)}</span>
        </li>)}
      </ol>
    </div>;
    case 1: return <div className="course-update__part">
      <p>The model gave every position its chances, and each was scored −ln p on the real next token. The first window's first {Math.min(POSITIONS, penalties.length)}:</p>
      <ol className="course-update__pairs" aria-label="Penalty at each position of the first window">
        {window?.targets.slice(0, POSITIONS).map((token, index) => <li key={index}>
          <span className="course-token">{shownToken(token.text)}</span><span className="num">{penalties[index] === undefined ? "?" : figure(penalties[index]!, 3)}</span>
        </li>)}
      </ol>
      <p className="course-update__big">Loss on the whole batch, the average of every penalty: <span className="num">{figure(result.forward.loss)}</span></p>
    </div>;
    case 2: {
      const largest = [...result.backward.layers].filter(layer => layer.grad_norm !== null).sort((a, b) => b.grad_norm! - a.grad_norm!).slice(0, TENSORS);
      return <div className="course-update__part">
        <p>Working back from the loss gave every weight a gradient. The {largest.length} tensors of weights with the largest gradients, by size:</p>
        <BarList label="Gradient size of each tensor, largest first" format={value => figure(value, 3)}
          items={largest.map(layer => ({ key: layer.name, value: layer.grad_norm, label: <span className="course-token">{layer.name}</span> }))} />
        <p>All together the gradient's size was <span className="num">{figure(result.backward.total_norm)}</span>. {result.backward.clip_at > 0
          ? <>The run clips it to <span className="num">{figure(result.backward.clip_at)}</span>, so {result.backward.clipped ? "this one was scaled down to that size." : "this one was used as it was."}</>
          : "This run does not clip it."}</p>
      </div>;
    }
    default: return <div className="course-update__part">
      <p>The weight with the largest gradient, <span className="course-token">{update.parameter}[{update.index.join(", ")}]</span>:</p>
      <dl className="course-facts">
        <div><dt>Before</dt><dd className="num">{figure(update.value, 6)}</dd></div>
        <div><dt>Its gradient</dt><dd className="num">{figure(update.grad, 4)}</dd></div>
        <div><dt>Learning rate</dt><dd className="num">{figure(update.lr, 4)}</dd></div>
        <div><dt>After</dt><dd className="num">{figure(update.new_value, 6)}</dd></div>
        <div><dt>Moved by</dt><dd className="num">{figure(update.new_value - update.value, 4)}</dd></div>
      </dl>
      <p className="course-widget__note">AdamW moves a weight against the running average of its gradients, divided by their running size, times the learning rate, so its step is usually near the learning rate or below it, whatever the gradient's size{update.decayed ? "; weight decay also shrinks the weight a little" : ""}. One step writes out the sum.</p>
    </div>;
  }
}
