/**
 * The run's saved checkpoints, each with its losses and links to open it in Explore and Chat, and, for a model
 * that offers it, to take one training step from it in slow motion (or from the fresh weights the run began with).
 */

import { memo } from "react";
import { Link } from "react-router";
import type { RunEvalRow } from "../../api/types";
import { formatCount } from "../../components/format";
import { oneStepPath } from "./oneStepHelpers";
import { formatLoss } from "./queries";
import { TableScroll } from "../../components/TableScroll";
import { evaluateEncoderPath, inspectEncoderPath } from "../embeddings/scratchLinks";

export interface CheckpointListProps {
  runId: string;
  checkpoints: number[];
  evals: RunEvalRow[];
  /** When the next checkpoint is due, for the empty state. */
  interval: number | null;
  /** Whether the run's kind offers one step in slow motion (`one_step`). */
  oneStep?: boolean;
  offline?: boolean;
  embedding?: boolean;
}

export const CheckpointList = memo(function CheckpointList({ runId, checkpoints, evals, interval, oneStep = false, offline = false, embedding = false }: CheckpointListProps) {
  if (embedding) return checkpoints.length ? <ul className="encoder-checkpoints" aria-label="Encoder checkpoints">
    {[...checkpoints].reverse().map(step => <li key={step}>
      <strong>{step === 0 ? "Update 0 · starting weights" : `Update ${formatCount(step)}`}</strong>
      {offline ? <span>Saved weights disconnected</span> : <span className="checkpoints__links">
        <Link to={inspectEncoderPath(runId, step)}>Inspect encoder at update {step}</Link>
        <Link to={evaluateEncoderPath(runId, step)}>Evaluate this encoder at update {step}</Link>
      </span>}
    </li>)}
  </ul> : <p className="run-chart__note">No encoder checkpoint yet. The run saves its starting weights before the first update.</p>;
  const fresh = oneStep ? (
    <p className="run-chart__note">
      <Link to={oneStepPath(runId, null)}>Open one step from fresh weights</Link>: the run's first training step, taken apart.
    </p>
  ) : null;
  if (checkpoints.length === 0) {
    return (
      <>
        <p className="run-chart__note">
          No checkpoint yet.{" "}
          {interval ? `The first is saved at step ${formatCount(interval)}, or sooner if the run stops or ends.` : "One is saved when the run stops or ends."}
        </p>
        {fresh}
      </>
    );
  }
  const evalAt = new Map(evals.map((row) => [row.step, row]));
  const query = (step: number) => `run=${encodeURIComponent(runId)}&step=${step}`;
  return (
    <>
    {fresh}
    <TableScroll label="Checkpoints">
      <table className="data-table">
        <caption className="visually-hidden">Checkpoints</caption>
        <thead>
          <tr>
            <th scope="col" className="data-table__num">
              Step
            </th>
            <th scope="col" className="data-table__num">
              Training loss
            </th>
            <th scope="col" className="data-table__num">
              Validation loss
            </th>
            <th scope="col">Open</th>
          </tr>
        </thead>
        <tbody>
          {[...checkpoints].reverse().map((step) => {
            const row = evalAt.get(step);
            return (
              <tr key={step}>
                <th scope="row" className="data-table__num">
                  {formatCount(step)}
                </th>
                <td className="data-table__num">{row ? formatLoss(row.train_loss) : "–"}</td>
                <td className="data-table__num">{row ? formatLoss(row.val_loss) : "–"}</td>
                <td>
                  {offline ? "Saved weights disconnected" : <span className="checkpoints__links">
                    <Link to={`/explore?${query(step)}`}>Open step {step} in Explore</Link>
                    <Link to={`/chat?${query(step)}`}>Chat with step {step}</Link>
                    {oneStep ? <Link to={oneStepPath(runId, step)}>Open one step from step {step}</Link> : null}
                  </span>}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </TableScroll>
    </>
  );
});
