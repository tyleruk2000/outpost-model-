/** The run's saved checkpoints, each with its losses and links to open it in Explore and Chat. */

import { memo } from "react";
import { Link } from "react-router";
import type { RunEvalRow } from "../../api/types";
import { formatCount } from "../../components/format";
import { formatLoss } from "./queries";
import { TableScroll } from "../../components/TableScroll";

export interface CheckpointListProps {
  runId: string;
  checkpoints: number[];
  evals: RunEvalRow[];
  /** When the next checkpoint is due, for the empty state. */
  interval: number | null;
}

export const CheckpointList = memo(function CheckpointList({ runId, checkpoints, evals, interval }: CheckpointListProps) {
  if (checkpoints.length === 0) {
    return (
      <p className="run-chart__note">
        No checkpoint yet.{" "}
        {interval ? `The first is saved at step ${formatCount(interval)}, or sooner if the run stops or ends.` : "One is saved when the run stops or ends."}
      </p>
    );
  }
  const evalAt = new Map(evals.map((row) => [row.step, row]));
  const query = (step: number) => `run=${encodeURIComponent(runId)}&step=${step}`;
  return (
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
                  <span className="checkpoints__links">
                    <Link to={`/explore?${query(step)}`}>Open step {step} in Explore</Link>
                    <Link to={`/chat?${query(step)}`}>Chat with step {step}</Link>
                  </span>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </TableScroll>
  );
});
