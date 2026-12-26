/**
 * The Runs screen's "Sent to other machines" (task 11 of the fleet plan): each run this
 * lab sent to a machine, from this lab's own records (`GET /api/fleet/runs`), which
 * contacts no machine. Each item links to the copy's page, where following happens.
 *
 * With nothing sent (and while the list loads) nothing is drawn here, so the Runs screen
 * is as it was, with one request more, to this lab's own list. A list that cannot be read
 * says so in this section only. What a machine reported (its name, the status, the step)
 * is shown as text, cleaned and cut.
 */

import { useQuery } from "@tanstack/react-query";
import { useLayoutEffect, useRef } from "react";
import { Link, useLocation } from "react-router";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { ErrorState } from "../../components/StateViews";
import { RUN_STATUS_LABELS } from "../../api/runQueries";
import { type RemoteRunView, remoteRunPath, remoteRunsQuery } from "./api";
import { stateWords } from "./fleetWords";
import { shown, when } from "./MachineCard";
import { reportedCount, stepText } from "./remoteRows";
import "./fleet.css";

const NAME = 80;

function SentRun({ view }: { view: RemoteRunView }) {
  const name = shown(view.machine_name, NAME) ?? "a machine";
  const status = typeof view.status === "string" && view.status in RUN_STATUS_LABELS
    ? RUN_STATUS_LABELS[view.status] : view.status === null || view.status === undefined ? "Status not reported" : "Status not one this lab knows";
  const heard = when(reportedCount(view.heard_at));
  const state = view.machine_removed ? null
    : typeof view.last_state === "string" && view.last_state !== "reachable"
      ? stateWords(view.last_state, {}, { machineName: name, serverWords: { message: "", hint: "" } }).title : null;
  return (
    <li className="fleet-sent__item">
      <Link to={remoteRunPath(view.machine, view.run_id)}>Copy of run {view.run_id}</Link>
      <span className="fleet-sent__facts">
        on {name}{view.machine_removed ? " (removed from this lab)" : ""} · {status} · {stepText(view.step, view.total_steps)}
        {" · "}{heard === null ? "not heard from yet" : `last heard ${heard}`}{state ? ` · ${state}` : ""}
      </span>
    </li>
  );
}

export function SentRuns() {
  const runs = useQuery(remoteRunsQuery);
  const { state } = useLocation();
  const forgotten = typeof state?.forgottenCopy === "string" ? state.forgottenCopy : null;
  const note = useRef<HTMLParagraphElement>(null);
  useLayoutEffect(() => { if (forgotten) note.current?.focus(); }, [forgotten]);

  const forgottenNote = forgotten ? <p className="note" ref={note} role="status" tabIndex={-1}>{forgotten}</p> : null;
  // Nothing sent (or not known yet): the Runs screen stays as it was.
  if (runs.isPending || (runs.isSuccess && runs.data.length === 0)) return forgottenNote;

  let content;
  if (runs.isError) content = <ErrorState error={runs.error} retry={() => void runs.refetch()} />;
  else {
    content = (
      <ul className="fleet-sent" aria-label="Runs sent to other machines">
        {runs.data.map(view => <SentRun key={`${view.machine}-${view.run_id}`} view={view} />)}
      </ul>
    );
  }
  return <>
    {forgottenNote}
    <section className="fleet-remote" aria-labelledby="runs-sent">
      <h2 className="section__title" id="runs-sent">Sent to other machines</h2>
      <p className="fleet-card__hint">
        Each is a <GlossaryTerm term="Remote run">remote run</GlossaryTerm>: it trains on that machine, and this lab keeps a copy of its rows as
        fetched. This list is this lab's own record; no machine is asked until you open a copy.
      </p>
      {content}
    </section>
  </>;
}
