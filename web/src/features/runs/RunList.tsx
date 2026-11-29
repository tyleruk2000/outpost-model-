/**
 * Every run, newest first: its status, how far it has got and its last validation
 * loss. All of it comes with the run itself (the layout keeps step and losses live),
 * so the list never downloads a run's metrics.
 */

import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router";
import { runsQuery } from "../../api/queries";
import type { RunInfo } from "../../api/types";
import { ExplainPanel } from "../../components/ExplainPanel";
import { formatCount, formatDate } from "../../components/format";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { switchesOn } from "../train/form";
import { kindsQuery } from "../train/queries";
import { describeShape, formatLoss } from "./queries";
import { RunStatusWord } from "./RunStatusWord";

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
                {run.last_val_loss !== null ? formatLoss(run.last_val_loss) : <span className="data-table__meta">none yet</span>}
              </td>
              <td className="data-table__meta">
                {describeShape(run.config)}
                {removed(run).length > 0 ? <span className="run-row__removed">Parts removed: {removed(run).join(", ")}</span> : null}
              </td>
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
