/**
 * The run's saved checkpoints, each with its losses and links to open it in Explore and Chat, and, for a model
 * that offers it, to take one training step from it in slow motion (or from the fresh weights the run began with).
 */

import { fineTunePath } from "../fineTuning/nativeApi";
import { memo } from "react";
import { Link } from "react-router";
import type { RunEvalRow } from "../../api/types";
import { formatCount } from "../../components/format";
import { oneStepPath } from "./oneStepHelpers";
import { formatLoss } from "../../api/runQueries";
import { TableScroll } from "../../components/TableScroll";
import { evaluateEncoderPath, inspectEncoderPath } from "../embeddings/scratchLinks";
import { microscopePath, microscopeSearch } from "../microscope/paths";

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
  initialSaveState?: "waiting" | "ended";
  /** Checkpoints the run recorded saving whose files are gone (deleted or retired). */
  removed?: number[];
}

export const CheckpointList = memo(function CheckpointList({ runId, checkpoints, evals, interval, oneStep = false, offline = false, embedding = false, initialSaveState, removed = [] }: CheckpointListProps) {
  if (embedding) return checkpoints.length ? <ul className="encoder-checkpoints" aria-label="Encoder checkpoints">
    {[...checkpoints].reverse().map(step => <li key={step}>
      <strong>{step === 0 ? "Update 0 · starting weights" : `Update ${formatCount(step)}`}</strong>
      {offline ? <span>Saved weights disconnected</span> : <span className="checkpoints__links">
        <Link to={inspectEncoderPath(runId, step)}>Inspect encoder at update {step}</Link>
        <Link to={evaluateEncoderPath(runId, step)}>Evaluate this encoder at update {step}</Link>
      </span>}
      <Link to={microscopePath(runId, step)}>Open step {step} in Model microscope</Link>
    </li>)}
  </ul> : <p className="run-chart__note">No encoder checkpoint yet. The run saves its starting weights before the first update.</p>;
  const fresh = oneStep ? (
    <p className="run-chart__note">
      <Link to={oneStepPath(runId, null)}>Open one step from fresh weights</Link>{" "}to calculate one update on a newly built copy.
    </p>
  ) : null;
  if (checkpoints.length === 0 && removed.length === 0) {
    let note = "No checkpoint yet. One is saved when the run stops or ends.";
    if (initialSaveState === "waiting") {
      note = "No checkpoint yet. Starting weights appear once the run saves them before its first update.";
    } else if (initialSaveState === "ended") {
      note = "This run ended with no saved starting weights.";
    } else if (interval) {
      note = `No checkpoint yet. The first is saved at step ${formatCount(interval)}, or sooner if the run stops or ends.`;
    }
    return (
      <>
        <p className="run-chart__note">{note}</p>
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
      <table className="data-table checkpoints-table">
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
          {[...new Set([...checkpoints, ...removed])].sort((a, b) => b - a).map((step) => {
            const row = evalAt.get(step);
            if (!checkpoints.includes(step)) return (
              <tr key={step}>
                <th scope="row" className="data-table__num">{formatCount(step)}</th>
                <td className="data-table__num">{row ? formatLoss(row.train_loss) : "–"}</td>
                <td className="data-table__num">{row ? formatLoss(row.val_loss) : "–"}</td>
                <td>Saved during training; the file is no longer among the run's saves, so it cannot be opened.</td>
              </tr>
            );
            return (
              <tr key={step}>
                <th scope="row" className="data-table__num">
                  {step === 0 ? "0 · starting weights" : formatCount(step)}
                </th>
                <td className="data-table__num">{row ? formatLoss(row.train_loss) : "–"}</td>
                <td className="data-table__num">{row ? formatLoss(row.val_loss) : "–"}</td>
                <td>
                  <span className="checkpoints__links">
                    {offline ? "Saved weights disconnected" : <>
                      <Link to={`/microscope?${microscopeSearch({ runId, step, view: "architecture" })}`}>Open architecture at step {step}</Link>
                      <Link to={fineTunePath(runId, step, "checkpoint")}>Fine-tune from step {step}</Link>
                      <Link to={`/explore?${query(step)}`}>Open step {step} in Explore</Link>
                      <Link to={`/chat?${query(step)}`}>Chat with step {step}</Link>
                      {oneStep ? <Link to={oneStepPath(runId, step)}>Open one step from step {step}</Link> : null}
                    </>}
                    <Link to={microscopePath(runId, step)}>Open step {step} in Model microscope</Link>
                  </span>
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
