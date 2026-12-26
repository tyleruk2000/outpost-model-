import { useRef, useState, type ComponentType } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link, useLocation, useSearchParams } from "react-router";
import { readOnlyRunsQuery } from "../../api/queries";
import type { RunInfo } from "../../api/types";
import { Explained } from "../../components/ControlHelp";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import {
  authoriseChatHandoff, chatReturnPath, exploreChatPath, readChatHandoffKey, revokeChatHandoff, useChatHandoff, type ChatHandoff,
} from "../chat/chatHandoff";
import { MissingChatHandoff } from "../chat/HistoricalChat";
import { PortableReplyExport } from "../chat/PortableReplyActions";
import { matchesRecordedChatConsent, RecordedChatConsent } from "../chat/RecordedChatConsent";
import { RecordedChatEvidence } from "../chat/RecordedChatEvidence";
import { savedSteps } from "../explore/state";
import { archiveOffline } from "../../components/ArchiveNotice";
import type { SavedSource } from "./embeddings/embeddingsApi";
import { microscopeSearch, readMicroscopeRoute } from "./paths";
import { stepTitle } from "./stepLabels";
import type { FramePins } from "./timeline/savedFrames";

const views = {
  prompt: "Prompt inspector",
  architecture: "Architecture",
  tensors: "Saved tensors",
  embeddings: "Embedding maps",
};
type View = keyof typeof views;
type Row = { source: SavedSource; row: number };
export interface RecordedWorkspaceProps {
  receipt: ChatHandoff;
  run: RunInfo;
  compare?: number;
  comparisonUnavailable: boolean;
  view: View;
  requestedTensor?: string;
  requestedTensorRow?: Row;
  openTensorRow: (source: SavedSource, row: number) => void;
  entry: string;
  pins: FramePins;
  reopenComparison: (step: number) => void;
}

function isView(view: string | undefined): view is View {
  return typeof view === "string" && Object.hasOwn(views, view);
}

function recordedSearch(key: string, view: View, compare?: number | "invalid", tensor?: string) {
  return microscopeSearch({ reply: key, view, compare, tensor });
}

function Active({ receipt, Workspace }: { receipt: ChatHandoff; Workspace: ComponentType<RecordedWorkspaceProps> }) {
  const [search, setSearch] = useSearchParams();
  const { key: entry } = useLocation();
  const catalogue = useQuery(readOnlyRunsQuery);
  const pins = useRef<FramePins>(new Map());
  const rowLink = useRef<Row>(undefined);
  const [attempt, setAttempt] = useState(0);
  const { point } = receipt;
  const requested = readMicroscopeRoute(search);
  const view = isView(requested.view) ? requested.view : "prompt";
  const run = catalogue.data?.find(candidate => candidate.id === point.runId);
  const steps = run ? savedSteps(run) : [];
  const other = steps.filter(step => step !== point.step);
  const compare = typeof requested.compare === "number" && other.includes(requested.compare) ? requested.compare : undefined;
  const invalidB = requested.compare !== undefined && compare !== requested.compare;
  const linkedRow = view === "tensors" && requested.tensor === "tok_emb.weight" &&
    (rowLink.current?.source.step === point.step || rowLink.current?.source.step === compare) ? rowLink.current : undefined;
  const ordinary = microscopeSearch({ runId: point.runId, step: point.step, view });

  function selectComparison(next?: number) {
    if (!authoriseChatHandoff(receipt)) return;
    pins.current = new Map();
    rowLink.current = undefined;
    setSearch(recordedSearch(receipt.key, view, next, requested.tensor), { replace: true });
  }
  function reopenComparison(step: number) {
    if (step !== compare || !authoriseChatHandoff(receipt)) return;
    pins.current = new Map();
    rowLink.current = undefined;
    setAttempt(value => value + 1);
  }
  function openTensorRow(source: SavedSource, row: number) {
    if (source.run_id !== point.runId || (source.step !== point.step && source.step !== compare) ||
      !Number.isSafeInteger(row) || row < 0 || !authoriseChatHandoff(receipt)) return;
    rowLink.current = { source, row };
    setSearch(recordedSearch(receipt.key, "tensors", compare, "tok_emb.weight"), { replace: true });
  }

  return <RecordedChatConsent receipt={receipt} run={run}>
    <RecordedChatEvidence point={point} imported={receipt.imported} actions={<>
      <Link className="button" to={chatReturnPath(receipt.key)}>Return to recorded reply</Link>
      <Link className="button" to={exploreChatPath(receipt.key)}>Open this token in Explore</Link>
      <Link className="button" to={"/microscope?" + ordinary} replace onClick={() => revokeChatHandoff(receipt)}>Leave recorded reply</Link>
    </>} />
    <PortableReplyExport receipt={receipt} />
    {catalogue.isPending ? <Loading label="Loading the original training run" /> : catalogue.isError
      ? <ErrorState error={catalogue.error} retry={() => void catalogue.refetch()} /> : <>
        {!point.revision ? <Empty title="Exact saved model unavailable"
          hint="The stream did not identify a revision the microscope can check. The recorded choice stays above." />
          : !run || !steps.includes(point.step) || archiveOffline(run) || run.checkpoint_operation_pending
            ? <Empty title="Original saved step unavailable"
              hint="The recorded choice stays above. New calculations need the original saved weights."
              action={<Explained action="microscope.saved.refresh">
                {control => <button {...control} className="button button--small" type="button" onClick={() => void catalogue.refetch()}>Refresh saved steps</button>}
              </Explained>} />
            : run.kind !== "gpt" ? <Empty title="This model kind cannot be reconstructed here"
              hint="These microscope views open GPT saves. The recorded choice stays above." /> : <>
              <div className="microscope-selectors">
                <p>A is fixed to the original saved weights. Leave the recorded reply to choose a different primary save or use playback.</p>
                <Explained id="microscope.recorded.compare">
                  {control => <label className="field">
                    <span className="field__label">Compare with</span>
                    <select {...control} className="field__input" value={requested.compare ?? ""} disabled={!other.length && !invalidB}
                      onChange={event => selectComparison(event.target.value === "" ? undefined : Number(event.target.value))}>
                      <option value="">No comparison</option>
                      {invalidB && <option value={requested.compare} disabled>Requested comparison unavailable</option>}
                      {other.map(step => <option key={step} value={step}>{stepTitle(run, step)}</option>)}
                    </select>
                  </label>}
                </Explained>
                <p>If you choose B, its prediction answers a new question about the same input IDs. The recorded choice stays with A.</p>
              </div>
              <nav className="microscope-views" aria-label="Microscope views">
                {(Object.entries(views) as [View, string][]).map(([target, label]) => <Link className="button" key={target}
                  to={{ search: recordedSearch(receipt.key, target, requested.compare).toString() }} replace
                  aria-current={view === target ? "page" : undefined}
                  onClick={() => { rowLink.current = undefined; }}>{label}</Link>)}
              </nav>
              {invalidB && <Empty title="Requested comparison unavailable" hint="Clear the comparison or choose an available saved step." />}
              {matchesRecordedChatConsent(receipt, run) && <Workspace receipt={receipt} run={run} compare={compare} comparisonUnavailable={invalidB} view={view}
                requestedTensor={requested.tensor} requestedTensorRow={linkedRow} openTensorRow={openTensorRow}
                entry={entry + ":" + attempt} pins={pins.current} reopenComparison={reopenComparison} />}
            </>}
      </>}
  </RecordedChatConsent>;
}

export function RecordedMicroscope({ Workspace }: { Workspace: ComponentType<RecordedWorkspaceProps> }) {
  const [search] = useSearchParams();
  const stored = useChatHandoff();
  const receipt = stored?.key === readChatHandoffKey(search) ? stored : null;
  return <Page title="Model microscope" lede="Follow a recorded Chat choice through its saved model.">
    {receipt ? <Active key={receipt.key} receipt={receipt} Workspace={Workspace} /> : <MissingChatHandoff />}
  </Page>;
}
