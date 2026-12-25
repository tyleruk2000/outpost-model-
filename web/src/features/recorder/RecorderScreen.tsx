import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef } from "react";
import { Link, useSearchParams } from "react-router";
import { api } from "../../api/client";
import { useLiveEvents } from "../../api/events";
import { Page } from "../../components/Page";
import { Explained } from "../../components/ControlHelp";
import { ErrorState, Loading } from "../../components/StateViews";
import { CaptureDetail } from "./CaptureDetail";
import { CompareView } from "../outpostChat/CompareView";
import { RecorderQuestion } from "./RecorderQuestion";
import { RecorderSetup } from "./RecorderSetup";
import { turnPath, useRecorderStatus } from "./queries";
import type { OperationKind, RecorderOperation, RecorderStatus, SubmitAction } from "./types";
import "./recorder.css";
import { focusIsLost } from "../../components/focusKeeper";

const jobs: Record<OperationKind, string> = {
  model_assets: "Preparing Qwen3 and Ollama", prepare: "Preparing images", start: "Starting the instance", check: "Checking isolation", stop: "Stopping the instance",
  import: "Importing a document", turn: "Recording a turn",
};

/** What a running Prepare is doing (server/modellab/recorder/runtime.py prepare, _build). */
const preparing = "Prepare builds the Outpost image from the local Outpost checkout, unless Docker already has one built from the pinned commit, "
  + "then the recorder helper with no network. "
  + "Building Outpost can connect out to Docker Hub, the npm registry, GitHub and Hugging Face. Docker fetches what it has not cached, "
  + "and its builder may still ask Docker Hub about the base image and build syntax it has; the lab has not measured when it does. "
  + "The lab does not read Docker’s build progress, so there is no progress bar. Prepare cannot be stopped from the lab: "
  + "each image build is given up to 20 minutes and fails after that. Closing this page leaves it running.";

export function RecorderScreen() {
  const client = useQueryClient();
  const status = useRecorderStatus();
  const [params] = useSearchParams();
  const view = params.get("view") ?? (params.has("session") ? "captures" : "setup");
  const refresh = () => void client.invalidateQueries({ queryKey: ["recorder"] });
  useLiveEvents(event => {
    if (event.type === "recorder.operation") refresh();
  }, { onResync: refresh });
  const action = useMutation({
    networkMode: "always", retry: false,
    mutationFn: ({ path, body }: { path: string; body?: unknown }) => api.post<{ operation: RecorderOperation }>(path, body),
    onSuccess: ({ operation }) => {
      client.setQueryData<RecorderStatus>(["recorder", "status"], old => old && { ...old, operation });
      refresh();
    },
    onError: refresh,
  });
  const submit: SubmitAction = (path, body) => action.mutate({ path, body });
  const current = status.data;
  const operation = current?.operation;
  const receipt = action.data?.operation;
  const busy = action.isPending || operation?.state === "running";
  // The pressed button is disabled while its operation runs, which drops keyboard focus to
  // the page. Move it to the operation's status instead, unless the person has moved on.
  const operationStatus = useRef<HTMLDivElement>(null);
  const shownId = operation?.id;
  useEffect(() => {
    if (!receipt || shownId !== receipt.id) return;
    if (focusIsLost()) {
      operationStatus.current?.focus();
    }
  }, [receipt, shownId]);
  return <Page title="Outpost recorder" lede="Outpost is a separate app that answers questions about your documents by asking a local model. Watch the exact messages it sends and the reply it turns into an answer."
    actions={<Link to="/guides/outpost-recorder">Recorder guide</Link>}>
    <div className="recorder">
      <nav className="rec-nav" aria-label="Recorder views">{[["setup", "Set up", "/recorder"], ["ask", "Ask Outpost", "/recorder?view=ask"],
        ["captures", "Inspect captures", "/recorder?view=captures"], ["compare", "Compare models", "/recorder?view=compare"]].map(([id, label, to]) =>
          <Link key={id} aria-current={view === id ? "page" : undefined} to={to!}>{label}</Link>)}</nav>
      {status.isPending && <Loading label="Loading the recorder" />}
      {status.isError && <ErrorState error={status.error} retry={() => void status.refetch()} />}
      {action.isError && <ErrorState error={action.error} />}
      {receipt && receipt.id !== operation?.id && receipt.session_id && receipt.turn_id && <p>
        The latest operation has changed. <Link to={`/recorder?session=${encodeURIComponent(receipt.session_id)}&turn=${encodeURIComponent(receipt.turn_id)}`}>Inspect the turn you submitted</Link>
      </p>}
      {current && <>{operation && <div className="rec-operation" aria-live="polite" tabIndex={-1} ref={operationStatus}>
        <strong>{jobs[operation.kind]} · {operation.state}</strong>
        {operation.kind === "prepare" && operation.state === "running" && <p>{preparing}</p>}
        {operation.error && <p role="alert">{operation.error}</p>}
        {operation.session_id && operation.turn_id && <Link to={`/recorder?session=${encodeURIComponent(operation.session_id)}&turn=${encodeURIComponent(operation.turn_id)}`}>Inspect this turn</Link>}
        {operation.kind === "turn" && operation.state === "running" && operation.session_id && operation.turn_id && <>
          <p>{operation.cancel_requested ? "Stop requested. Waiting for Outpost’s saved reply state." : "Stop reply asks Outpost to stop generation. Closing this page leaves the turn running."}</p>
          <Explained action="recorder.turn.stop">
            {control => <button className="button" {...control} disabled={operation.cancel_requested || action.isPending} onClick={() => submit(turnPath(operation.session_id!, operation.turn_id!) + "/cancel")}>Stop reply</button>}
          </Explained></>}
      </div>}
        {view === "ask" ? <RecorderQuestion sid={current.runtime.state === "running" ? current.runtime.session_id ?? "" : ""} busy={busy || status.isError} submit={submit} />
          : view === "captures" ? <CaptureDetail status={current} /> : view === "compare" ? <CompareView status={current} /> : <RecorderSetup status={current} busy={busy || status.isError} submit={submit} />}
      </>}
    </div>
  </Page>;
}
