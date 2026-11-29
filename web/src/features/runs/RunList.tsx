/**
 * Every run, newest first: its status and place in the queue, how far it has got,
 * its last validation loss, the experiment it belongs to, any parts removed and the
 * disk its folder takes. All of it comes with the run itself (the layout keeps step
 * and losses live), so the list never downloads a run's metrics.
 *
 * Ticking two or more runs and pressing "Compare selected" opens them side by side
 * (`/runs/compare?ids=a,b`).
 */

import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useNavigate } from "react-router";
import { runsQuery } from "../../api/queries";
import type { RunInfo } from "../../api/types";
import { ExplainPanel } from "../../components/ExplainPanel";
import { formatBytes, formatCount, formatDate } from "../../components/format";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { switchesOn } from "../train/form";
import { kindsQuery } from "../train/queries";
import { experimentPath } from "../train/queries";
import { ordinal } from "../train/queue";
import { comparePath, describeShape, formatLoss } from "./queries";
import { RunStatusWord } from "./RunStatusWord";

/** A queued run's place in words: "next in the queue", "second in the queue". */
export function queueWords(position: number): string {
  return position === 1 ? "next in the queue" : `${ordinal(position)} in the queue`;
}

function Progress({ run }: { run: RunInfo }) {
  const fraction = run.total_steps > 0 ? Math.min(1, run.step / run.total_steps) : 0;
  return (
    <span className="progress">
      <span className="progress__bar" role="progressbar" aria-label="Steps taken" aria-valuemin={0} aria-valuemax={run.total_steps} aria-valuenow={run.step}>
        <span className="progress__fill" style={{ inlineSize: `${fraction * 100}%` }} />
      </span>
      <span className="progress__text">
        {formatCount(run.step)} / {formatCount(run.total_steps)}
      </span>
    </span>
  );
}

export function RunList() {
  const runs = useQuery(runsQuery);
  const navigate = useNavigate();
  const [chosen, setChosen] = useState<string[]>([]);
  // Only runs still listed count: one deleted elsewhere drops out of the choice.
  const selected = chosen.filter((id) => runs.data?.some((run) => run.id === id));
  const toggle = (id: string, on: boolean) => setChosen((ids) => (on ? [...ids.filter((one) => one !== id), id] : ids.filter((one) => one !== id)));
  // The kinds' forms say which settings are break-it switches, to mark a run built with parts removed.
  const kinds = useQuery(kindsQuery);
  const removed = (run: RunInfo) => switchesOn(kinds.data?.find((kind) => kind.id === run.kind)?.settings.fields ?? [], run.config);
  const trainLink = (
    <Link className="button button--primary" to="/train">
      Train a model
    </Link>
  );

  let content;
  if (runs.isPending) content = <Loading label="Loading runs" />;
  else if (runs.isError) content = <ErrorState error={runs.error} retry={() => void runs.refetch()} />;
  else if (runs.data.length === 0)
    content = <Empty title="No runs yet" hint="A run trains a model from a dataset and a tokeniser, and records every step here." action={trainLink} />;
  else
    content = (
      <>
      <div className="compare-bar">
        <button type="button" className="button" disabled={selected.length < 2} onClick={() => navigate(comparePath(runs.data.filter((run) => selected.includes(run.id)).map((run) => run.id)))}>
          Compare selected
        </button>
        <span className="compare-bar__note" aria-live="polite">
          {selected.length < 2 ? `Choose at least two runs to compare their losses, settings and samples${selected.length === 1 ? " (1 chosen)" : ""}.` : `${selected.length} runs chosen.`}
        </span>
      </div>
      <div className="table-scroll">
      <table className="data-table">
        <caption className="visually-hidden">Training runs</caption>
        <thead>
          <tr>
            <th scope="col">
              <span className="visually-hidden">Compare</span>
            </th>
            <th scope="col">Run</th>
            <th scope="col">Status</th>
            <th scope="col">Steps</th>
            <th scope="col" className="data-table__num">
              Last validation loss
            </th>
            <th scope="col">Model</th>
            <th scope="col" className="data-table__num">
              Disk
            </th>
            <th scope="col">Started</th>
          </tr>
        </thead>
        <tbody>
          {runs.data.map((run) => (
            <tr key={run.id}>
              <td className="run-row__pick">
                <input type="checkbox" aria-label={`Compare run ${run.id}`} checked={selected.includes(run.id)} onChange={(event) => toggle(run.id, event.target.checked)} />
              </td>
              <th scope="row" className="data-table__mono">
                <Link to={run.id}>{run.id}</Link>
                {run.experiment ? (
                  <span className="run-row__experiment">
                    <Link to={experimentPath(run.experiment.id)}>{run.experiment.name}</Link>, {run.experiment.role}
                  </span>
                ) : null}
              </th>
              <td>
                <span className="run-row__status">
                  <RunStatusWord status={run.status} />
                  {run.status === "queued" && run.queue_position ? <span className="run-row__queue">{queueWords(run.queue_position)}</span> : null}
                  {run.status === "failed" && run.error ? <span className="run-row__error">{run.error.message}</span> : null}
                </span>
              </td>
              <td>
                <Progress run={run} />
              </td>
              <td className="data-table__num">
                {run.last_val_loss !== null ? formatLoss(run.last_val_loss) : <span className="data-table__meta">none yet</span>}
              </td>
              <td className="data-table__meta">
                {describeShape(run.config)}
                {removed(run).length > 0 ? <span className="run-row__removed">Parts removed: {removed(run).join(", ")}</span> : null}
              </td>
              <td className="data-table__num">
                {typeof run.disk_bytes === "number" ? formatBytes(run.disk_bytes) : <span className="data-table__meta">not measured</span>}
              </td>
              <td className="data-table__meta">{formatDate(run.created_at)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      </div>
      </>
    );

  return (
    <Page title="Runs" lede="Training runs, live as they train, and the checkpoints they save." actions={runs.data?.length ? trainLink : null}>
      {content}
      <ExplainPanel topic="training_loop" />
    </Page>
  );
}
