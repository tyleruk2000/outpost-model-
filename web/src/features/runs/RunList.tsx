import { chatTuningPath } from "../tuning/chatTuningPaths";
/**
 * Every run, newest first: its status and place in the queue, how far it has got,
 * its last validation loss, the experiment it belongs to, any parts removed and the
 * disk its folder takes. All of it comes with the run itself (the layout keeps step
 * and losses live), so the list never downloads a run's metrics.
 *
 * A table on a wide screen; on a phone each run is a stacked item with its figures
 * named, which reads better than a table scrolled sideways.
 *
 * Ticking two or more runs and pressing "Compare selected" opens them side by side
 * (`/runs/compare?ids=a,b`), oldest first, so an experiment's baseline comes before
 * its variant.
 */

import { GlossaryTerm } from "../../components/GlossaryTerm";
import { useQuery } from "@tanstack/react-query";
import { useCallback, useLayoutEffect, useRef, useState } from "react";
import { Link, useLocation, useNavigate } from "react-router";
import { runsQuery } from "../../api/queries";
import type { RunInfo } from "../../api/types";
import { ControlHelp, useExplained } from "../../components/ControlHelp";
import { ExplainPanel } from "../../components/ExplainPanel";
import { formatBytes, formatCount, formatDate } from "../../components/format";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { inputEvidence } from "../embeddings/index.scratch";
import { isEncoderRun, miniLMInput } from "../embeddings/index.minilm";
import { evaluateEncoderPath } from "../embeddings";
import { archiveOffline } from "../../components/ArchiveNotice";
import { switchesOn } from "../train/index.form";
import { experimentPath, kindsQuery } from "../../api/trainQueries";
import { guideHref } from "../../content/guideSlugs";
import { ordinal } from "../train/index.queue";
import { comparePath, describeShape, formatLoss, stoppedByLab, trainedOnName } from "../../api/runQueries";
import { RunStatusWord } from "./RunStatusWord";
import { SentRuns } from "../fleet/SentRuns";
import { useNarrowScreen } from "../../components/useNarrowScreen";

/** A queued run's place in words: "next in the queue", "second in the queue". */
export function queueWords(position: number): string {
  return position === 1 ? "next in the queue" : `${ordinal(position)} in the queue`;
}

/**
 * When a queued run at `position` (or an unknown place) starts, in words. Not "when the
 * run training now ends": a queued run can wait while nothing trains (an auxiliary task
 * holds the training slot, or the queue is held after a stop for low disk; worker.py).
 */
export function queueStart(position: number | null | undefined): string {
  return position === 1 ? "starts when the lab is next free to train" : "waits for the runs ahead of it";
}

/** The chosen runs, oldest first: the order they were made in, so a baseline comes before its variant. */
export function oldestFirst(runs: RunInfo[], ids: string[]): string[] {
  return runs
    .filter((run) => ids.includes(run.id))
    .sort((a, b) => a.created_at.localeCompare(b.created_at) || a.id.localeCompare(b.id))
    .map((run) => run.id);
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

/** What each row shows, worked out once per run. */
interface RowProps {
  run: RunInfo;
  /** The labels of the break-it switches the run has on. */
  removed: string[];
  chosen: boolean;
  onChoose: (on: boolean) => void;
  /** The id of the Compare box's explanation, drawn once above the list. */
  helpId: string;
}

/** Each box is named "Compare" followed by its run's id, so the boxes are told apart from each other. */
const runNameId = (run: RunInfo) => `run-name-${run.id}`;

function ChooseBox({ run, chosen, onChoose, helpId }: Pick<RowProps, "run" | "chosen" | "onChoose" | "helpId">) {
  if (isEncoderRun(run)) return null;
  return <>
    <span hidden id={`run-compare-${run.id}`}>Compare</span>
    <input type="checkbox" data-explain="runs.list.compare" data-run-focus={`choose-${run.id}`} aria-labelledby={`run-compare-${run.id} ${runNameId(run)}`}
      aria-describedby={helpId} checked={chosen} onChange={(event) => onChoose(event.target.checked)} />
  </>;
}

/** What the run learnt from, so runs are told apart by more than their ids. */
function TrainedOn({ run }: { run: RunInfo }) {
  const name = isEncoderRun(run) ? null : trainedOnName(run.config);
  if (!name) return null;
  return <span className="run-row__experiment">Trained on {name}</span>;
}

/** Who sent the run here, for a run another lab sent over the fleet API; nothing for a run made here. */
export function SentBy({ run }: { run: RunInfo }) {
  if (!run.sent_by) return null;
  return <span className="run-row__experiment">Sent by {run.sent_by.name || "another lab"}</span>;
}

function Experiment({ run }: { run: RunInfo }) {
  if (!run.experiment) return null;
  return (
    <span className="run-row__experiment">
      <Link to={experimentPath(run.experiment.id)} data-run-focus={`experiment-${run.id}`}>{run.experiment.name}</Link>, {run.experiment.role}
    </span>
  );
}

function Status({ run }: { run: RunInfo }) {
  return (
    <span className="run-row__status">
      <RunStatusWord status={run.status} />
      {run.archived && <span className="run-row__archive">Archived{run.archive_connected === false ? " · archive not connected" : ""}</span>}
      {run.status === "queued" && run.queue_position ? <span className="run-row__queue">{queueWords(run.queue_position)}</span> : null}
      {/* A stop the lab made (low disk) gives its reason, as a failure does. */}
      {(run.status === "failed" || stoppedByLab(run)) && run.error ? <span className="run-row__error">{run.error.message}</span> : null}
    </span>
  );
}

function LastLoss({ run }: { run: RunInfo }) {
  if (run.kind === "gpt2_lora") return <Link to={`/train/fine-tune?origin=local&gpt2_run=${run.id}`}>Open GPT-2 fine-tuning</Link>;
  if (run.kind === "chat_tuning") return <Link to={chatTuningPath(run.id, run.checkpoints.at(-1))}>Open chat model lesson</Link>;
  if (isEncoderRun(run)) {
    const step = run.checkpoints.at(-1);
    return step === undefined || archiveOffline(run) ? <span className="data-table__meta">Evaluation unavailable</span> :
      <Link data-run-focus={`eval-${run.id}`} to={evaluateEncoderPath(run.id, step)}>Open evaluation</Link>;
  }
  return run.last_val_loss !== null ? <>{formatLoss(run.last_val_loss)}</> : <span className="data-table__meta">none yet</span>;
}

function Model({ run, removed }: Pick<RowProps, "run" | "removed">) {
  if (run.kind === "gpt2_lora") return <>Local GPT-2 adapter</>;
  if (run.kind === "chat_tuning") return <>Qwen3 adapter lesson</>;
  if (isEncoderRun(run)) {
    const label = inputEvidence(run)?.corpus_label ?? miniLMInput(run)?.corpus_label;
    return <>{run.kind === "minilm" ? "MiniLM encoder" : "Scratch encoder"}{label && <> · <span className="data-table__meta">{label}</span></>}</>;
  }
  return (
    <>
      {describeShape(run.config)}
      {removed.length > 0 ? <span className="run-row__removed">Parts removed: {removed.join(", ")}</span> : null}
    </>
  );
}

function Disk({ run }: { run: RunInfo }) {
  return typeof run.disk_bytes === "number"
    ? <>{formatBytes(run.disk_bytes)}{run.archived && <span className="data-table__meta">Includes last recorded archive size</span>}</>
    : <span className="data-table__meta">not measured</span>;
}

function RunRow({ run, removed, chosen, onChoose, helpId }: RowProps) {
  return (
    <tr>
      <td className="run-row__pick">
        <ChooseBox run={run} chosen={chosen} onChoose={onChoose} helpId={helpId} />
      </td>
      <th scope="row" className="data-table__mono">
        <Link to={run.id} id={runNameId(run)} data-run-focus={`open-${run.id}`}>{run.id}</Link>
        <TrainedOn run={run} />
        <SentBy run={run} />
        <Experiment run={run} />
      </th>
      <td>
        <Status run={run} />
      </td>
      <td>
        <Progress run={run} />
      </td>
      <td className="data-table__num">
        <LastLoss run={run} />
      </td>
      <td className="run-row__model">
        <Model run={run} removed={removed} />
      </td>
      <td className="data-table__num">
        <Disk run={run} />
      </td>
      <td className="data-table__meta">{formatDate(run.created_at)}</td>
    </tr>
  );
}

function RunItem({ run, removed, chosen, onChoose, helpId }: RowProps) {
  return (
    <li className="run-item">
      <div className="run-item__head">
        <ChooseBox run={run} chosen={chosen} onChoose={onChoose} helpId={helpId} />
        <Link className="run-item__id" to={run.id} id={runNameId(run)} data-run-focus={`open-${run.id}`}>
          {run.id}
        </Link>
        <Status run={run} />
      </div>
      <TrainedOn run={run} />
      <SentBy run={run} />
      <Experiment run={run} />
      <dl className="run-item__facts">
        <div>
          <dt>{isEncoderRun(run) ? "Updates" : "Steps"}</dt>
          <dd>
            <Progress run={run} />
          </dd>
        </div>
        <div>
          <dt>{isEncoderRun(run) ? "Search evaluation" : "Last validation loss"}</dt>
          <dd className="num">
            <LastLoss run={run} />
          </dd>
        </div>
        <div>
          <dt>Model</dt>
          <dd>
            <Model run={run} removed={removed} />
          </dd>
        </div>
        <div>
          <dt>Disk</dt>
          <dd className="num">
            <Disk run={run} />
          </dd>
        </div>
        <div>
          <dt>Started</dt>
          <dd>{formatDate(run.created_at)}</dd>
        </div>
      </dl>
    </li>
  );
}

export function RunList() {
  const runs = useQuery(runsQuery);
  const navigate = useNavigate();
  const { state } = useLocation();
  const deletedRun = typeof state?.deletedRun === "string" ? state.deletedRun : null;
  const deletion = useRef<HTMLParagraphElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const focusBeforeResize = useRef<HTMLElement | null>(null);
  const captureFocus = useCallback(() => {
    const current = document.activeElement;
    focusBeforeResize.current = current instanceof HTMLElement && list.current?.contains(current) ? current : null;
  }, []);
  const narrow = useNarrowScreen(captureFocus);
  useLayoutEffect(() => {
    const old = focusBeforeResize.current;
    focusBeforeResize.current = null;
    if (!old || !list.current || old.isConnected || document.activeElement !== document.body) return;
    const matching = Array.from(list.current.querySelectorAll<HTMLElement>("[data-run-focus]"))
      .find((element) => element.dataset.runFocus === old.dataset.runFocus);
    (matching ?? list.current).focus();
  }, [narrow]);
  useLayoutEffect(() => {
    if (deletedRun) deletion.current?.focus();
  }, [deletedRun]);
  const [chosen, setChosen] = useState<string[]>([]);
  const compareHelp = useExplained("runs.list.compare");
  // Only runs still listed count: one deleted elsewhere drops out of the choice.
  const selected = chosen.filter((id) => runs.data?.some((run) => run.id === id && !isEncoderRun(run)));
  const choose = (id: string) => (on: boolean) => setChosen((ids) => (on ? [...ids.filter((one) => one !== id), id] : ids.filter((one) => one !== id)));
  // The kinds' forms say which settings are break-it switches, to mark a run built with parts removed.
  const kinds = useQuery(kindsQuery);
  const removedOf = (run: RunInfo) => switchesOn(kinds.data?.find((kind) => kind.id === run.kind)?.settings.fields ?? [], run.config);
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
  else {
    const rows = runs.data.map((run) => ({ run, removed: removedOf(run), chosen: selected.includes(run.id), onChoose: choose(run.id), helpId: compareHelp.help.describedId }));
    const note =
      selected.length < 2
        ? `Choose at least two runs to compare their losses, settings and samples${selected.length === 1 ? " (1 chosen)" : ""}.`
        : `${selected.length} runs chosen.`;
    content = (
      <>
        <div className="compare-bar">
          <button type="button" className="button" data-no-explain="navigation" disabled={selected.length < 2} onClick={() => navigate(comparePath(oldestFirst(runs.data, selected)))}>
            Compare selected
          </button>
          <span className="compare-bar__note" aria-live="polite">
            {note}
          </span>
        </div>
        {runs.data.some(run => !isEncoderRun(run)) && <ControlHelp {...compareHelp.help} />}
        {runs.data.some(run => run.last_val_loss !== null) &&
          <p className="note run-list__loss-note">
            <strong>Validation loss</strong> is the run's average penalty for its next-token guesses on held-back text, which it never trains on
            {" "}(<Link to={guideHref("docs/glossary.md", "loss")}>loss</Link>, in <Link to={guideHref("docs/glossary.md", "nat-nats")}>nats</Link> per <GlossaryTerm term="Token">token</GlossaryTerm>). Lower is better, but only
            between runs trained on the same <GlossaryTerm term="Dataset">dataset</GlossaryTerm> with the same <GlossaryTerm term="Tokeniser">tokeniser</GlossaryTerm>: a different text or a different way of cutting it into tokens changes what is being guessed.
          </p>}
        <div ref={list} tabIndex={-1} role="group" aria-label="Run list">
          {narrow ? (
            <ul className="run-items" aria-label="Training runs">
              {rows.map((row) => (
                <RunItem key={row.run.id} {...row} />
              ))}
            </ul>
          ) : (
            <TableScroll label="Training runs">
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
                      {runs.data.some(run => isEncoderRun(run)) ? "Validation loss or evaluation" : "Last validation loss"}
                    </th>
                    <th scope="col">Model</th>
                    <th scope="col" className="data-table__num">
                      Disk
                    </th>
                    <th scope="col">Started</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((row) => (
                    <RunRow key={row.run.id} {...row} />
                  ))}
                </tbody>
              </table>
            </TableScroll>
          )}
        </div>
      </>
    );
  }

  return (
    <Page title="Runs" guide="runs" lede="Watch experiments you have started and reopen their results. To start a new one, go to Train." actions={runs.data?.length ? trainLink : null}>
      <p><Link to="/learn/follow">Follow one example through the model</Link> · See why each stage exists, using the same saved inputs.</p>
      {deletedRun ? <p className="note" ref={deletion} role="status" tabIndex={-1}>Deleted run {deletedRun}.</p> : null}
      {content}
      <SentRuns />
      <ExplainPanel topic="training_loop" />
    </Page>
  );
}
