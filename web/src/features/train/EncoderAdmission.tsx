import { useQueryClient } from "@tanstack/react-query";
import { useLayoutEffect, useRef, useState } from "react";
import { Link, useLocation, useNavigate } from "react-router";
import { ApiError } from "../../api/client";
import { runsQuery } from "../../api/queries";
import type { RunConfig, RunInfo } from "../../api/types";
import { ControlHelp, useExplained } from "../../components/ControlHelp";
import { ErrorState, Loading } from "../../components/StateViews";
import { runQuery, RUN_STATUS_LABELS } from "../../api/runQueries";
import { startRun } from "../../api/trainQueries";
import { ordinal } from "./queue";
import { shortId } from "../../components/recordNames";

interface Selection { kind?: "embedding" | "minilm"; id: string; label: string; config: RunConfig }
interface Attempt extends Selection { previous: Set<string> }
type Admission =
  | { status: "idle" }
  | { status: "pending"; selection: Selection }
  | { status: "uncertain"; attempt: Attempt; error?: unknown }
  | { status: "checking" | "not-found"; attempt: Attempt }
  | { status: "found"; runs: RunInfo[]; recovered: boolean }
  | { status: "refused"; error: unknown };

function matches(run: RunInfo, selection: Selection) {
  return typeof run?.id === "string" && !!run.id && run.kind === (selection.kind ?? "embedding") &&
    Array.isArray(run.checkpoints) && typeof run.status === "string" && run.status in RUN_STATUS_LABELS &&
    run.config?.pair_bundle_id === selection.id &&
    Object.entries(selection.config).every(([name, value]) =>
      (selection.kind === "minilm" && name === "confirm_private") || run.config[name] === value);
}

/** Keep the outstanding write with Train, even while either form or corpus changes. */
export function useEncoderAdmission() {
  const client = useQueryClient();
  const navigate = useNavigate();
  const location = useLocation();
  const currentView = useRef(location);
  const operation = useRef<AbortController | null>(null);
  const [state, setState] = useState<Admission>({ status: "idle" });
  const pending = state.status === "pending";
  const blocked = state.status !== "idle" && state.status !== "refused";

  useLayoutEffect(() => { currentView.current = location; }, [location]);
  useLayoutEffect(() => () => {
    operation.current?.abort();
    operation.current = null;
  }, []);

  async function start(selection: Selection) {
    if (blocked || operation.current) return;
    const controller = new AbortController();
    operation.current = controller;
    setState({ status: "pending", selection });
    let attempt: Attempt | null = null;
    try {
      const previous = await runsQuery.queryFn({ signal: controller.signal });
      if (operation.current !== controller) return;
      attempt = { ...selection, previous: new Set(previous.map(run => run.id)) };
      // A server write can complete after leaving Train. The signal is for the catalogue read.
      const run = await startRun({ kind: selection.kind ?? "embedding", config: selection.config });
      if (operation.current !== controller) return;
      if (!matches(run, selection)) throw new Error("The admission receipt did not match the chosen settings.");
      client.setQueryData(runQuery(run.id).queryKey, run);
      const view = currentView.current;
      const params = new URLSearchParams(view.search);
      if (view.pathname.replace(/\/$/, "") === "/train" && params.get("kind") === (selection.kind ?? "embedding") && params.get("bundle") === selection.id) {
        void navigate(runAddress(run));
      } else {
        setState({ status: "found", runs: [run], recovered: false });
      }
    } catch (error) {
      if (operation.current !== controller) return;
      const refused = error instanceof ApiError && error.status >= 400 && error.status < 500 && error.code !== "server_error";
      setState(attempt && !refused ? { status: "uncertain", attempt } : { status: "refused", error });
    } finally {
      if (operation.current === controller) {
        operation.current = null;
        void client.invalidateQueries({ queryKey: runsQuery.queryKey, exact: true });
      }
    }
  }

  async function reconcile() {
    if ((state.status !== "uncertain" && state.status !== "not-found") || operation.current) return;
    const { attempt } = state;
    const controller = new AbortController();
    operation.current = controller;
    setState({ status: "checking", attempt });
    try {
      const listed = await runsQuery.queryFn({ signal: controller.signal });
      if (operation.current !== controller) return;
      const runs = listed.filter(run => !attempt.previous.has(run.id) && matches(run, attempt));
      client.setQueryData(runsQuery.queryKey, listed);
      for (const run of runs) client.setQueryData(runQuery(run.id).queryKey, run);
      setState(runs.length ? { status: "found", runs, recovered: true } : { status: "not-found", attempt });
    } catch (error) {
      if (operation.current === controller) setState({ status: "uncertain", attempt, error });
    } finally {
      if (operation.current === controller) operation.current = null;
    }
  }

  return { state, pending, blocked, start, reconcile, clear: () => setState({ status: "idle" }) };
}

export type EncoderAdmission = ReturnType<typeof useEncoderAdmission>;
const runAddress = (run: RunInfo) => `/runs/${encodeURIComponent(run.id)}`;

export function EncoderAdmissionNotice({ admission }: { admission: EncoderAdmission }) {
  const { state } = admission;
  const focus = useRef<HTMLAnchorElement | HTMLButtonElement | null>(null);
  const another = useExplained("train.encoder.set_up_another", "action");
  const check = useExplained("train.encoder.check_run", "action");
  const checked = useExplained("train.encoder.checked_runs", "action");
  useLayoutEffect(() => {
    if (state.status === "found" || state.status === "not-found") focus.current?.focus();
  }, [state]);
  if (state.status === "idle") return null;

  if (state.status === "refused") return <ErrorState error={state.error} />;
  if (state.status === "pending") {
    return <section aria-label="Encoder admission" className="corpus-stack scratch-inset">
      <Loading label="Confirming encoder admission" />
      <p>Waiting for a receipt for {state.selection.label}. The request still belongs to that corpus if you change the selection.</p>
    </section>;
  }
  if (state.status === "found") {
    return <section aria-label="Encoder admission" className="corpus-stack scratch-inset">
      <p role="status">{state.recovered
        ? "Runs lists new encoders with the same corpus and settings. Open a matching run to review its status."
        : "The lab accepted the encoder run."}</p>
      <ul className="corpus-list">
        {state.runs.map((run, index) => <li key={run.id}>
          <Link ref={index === 0 ? element => { focus.current = element; } : undefined} to={runAddress(run)}>
            {state.recovered ? "Open matching run" : "Open accepted run"} {shortId(run.id, "run")}
          </Link>
          {" · "}{run.status === "queued" && run.queue_position
            ? `${ordinal(run.queue_position)} in the queue` : RUN_STATUS_LABELS[run.status] ?? run.status}
        </li>)}
      </ul>
      {!state.recovered && <>
        <button type="button" className="button" data-action="train.encoder.set_up_another"
          aria-describedby={another.help.describedId} onClick={admission.clear}>Set up another encoder</button>
        <ControlHelp {...another.help} />
      </>}
    </section>;
  }
  return <section aria-label="Encoder admission" className="corpus-stack scratch-inset">
    <p role="alert">The lab could not confirm the start. A run may already be queued.</p>
    <p>Check Runs for a new encoder using {state.attempt.label} and the requested settings.</p>
    {state.status === "checking" && <Loading label="Checking Runs for the encoder" />}
    {state.status === "uncertain" && state.error !== undefined && <ErrorState error={state.error} />}
    {state.status === "not-found" && <p role="status">No matching run was visible when checked. A run may still appear. Review Runs before allowing another start.</p>}
    {state.status === "not-found" && <p>I’ve checked Runs lets you start again. If the earlier start did go through, that makes a second encoder run.</p>}
    <div className="corpus-actions">
      <button type="button" className="button" disabled={state.status === "checking"} data-action="train.encoder.check_run"
        aria-describedby={check.help.describedId} onClick={() => void admission.reconcile()}>
        Check for the encoder run
      </button>
      {state.status === "not-found" && <button type="button" className="button" data-action="train.encoder.checked_runs"
        aria-describedby={checked.help.describedId}
        ref={element => { focus.current = element; }} onClick={admission.clear}>I’ve checked Runs</button>}
    </div>
    <ControlHelp {...check.help} />
    {state.status === "not-found" && <ControlHelp {...checked.help} />}
  </section>;
}
