/** Every run, newest first: its status, how far it has got and its last validation loss. */

import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router";
import { runsQuery } from "../../api/queries";
import type { RunInfo } from "../../api/types";
import { ExplainPanel } from "../../components/ExplainPanel";
import { formatCount, formatDate } from "../../components/format";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { useRunMetrics } from "./metrics";
import { describeShape, formatLoss } from "./queries";
import { RunStatusWord } from "./RunStatusWord";

/** The last evaluation's validation loss, kept live like the run view's. */
function LastValidationLoss({ id }: { id: string }) {
  const metrics = useRunMetrics(id);
  if (metrics.isPending) return <span className="data-table__meta">…</span>;
  if (metrics.isError) return <span className="data-table__meta" title={metrics.error.message}>not read</span>;
  const last = metrics.data.evals[metrics.data.evals.length - 1];
  return last ? <>{formatLoss(last.val_loss)}</> : <span className="data-table__meta">none yet</span>;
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
      <table className="data-table">
        <caption className="visually-hidden">Training runs</caption>
        <thead>
          <tr>
            <th scope="col">Run</th>
            <th scope="col">Status</th>
            <th scope="col">Steps</th>
            <th scope="col" className="data-table__num">
              Last validation loss
            </th>
            <th scope="col">Model</th>
            <th scope="col">Started</th>
          </tr>
        </thead>
        <tbody>
          {runs.data.map((run) => (
            <tr key={run.id}>
              <th scope="row" className="data-table__mono">
                <Link to={run.id}>{run.id}</Link>
              </th>
              <td>
                <span className="run-row__status">
                  <RunStatusWord status={run.status} />
                  {run.status === "failed" && run.error ? <span className="run-row__error">{run.error.message}</span> : null}
                </span>
              </td>
              <td>
                <Progress run={run} />
              </td>
              <td className="data-table__num">
                <LastValidationLoss id={run.id} />
              </td>
              <td className="data-table__meta">{describeShape(run.config)}</td>
              <td className="data-table__meta">{formatDate(run.created_at)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    );

  return (
    <Page title="Runs" lede="Training runs, live as they train, and the checkpoints they save." actions={runs.data?.length ? trainLink : null}>
      {content}
      <ExplainPanel topic="training_loop" />
    </Page>
  );
}
