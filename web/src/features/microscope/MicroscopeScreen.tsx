import { systemQuery } from "../../api/queries";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { SavedSourceProtection, uniqueProtectionSources, type ProtectionSource } from "./SavedSourceProtection";
import { isEncoderRun } from "../embeddings/index.minilm";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { formatCount } from "../../components/format";
import { lazy, Suspense, useCallback, useEffect, useId, useImperativeHandle, useMemo, useRef, useState, type RefObject } from "react";
import { Link, useLocation, useNavigationType, useSearchParams } from "react-router";
import { ApiError } from "../../api/client";
import { readOnlyRunsQuery } from "../../api/queries";
import type { PrivateModelWarning, RunInfo, SavedModelFormat } from "../../api/types";
import { Explained } from "../../components/ControlHelp";
import { Page } from "../../components/Page";
import { runPrivacyWarning, usePrivateModelConsent } from "../../components/PrivateModelConsent";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { authoriseChatHandoff, promptFromChat, revokeChatHandoff, type ChatHandoff } from "../chat/chatHandoff";
import { matchesRecordedChatConsent } from "../chat";
import { accessRequired, sessionGeneration, useAccessRequired } from "../../api/accessSession";
import { inspectEncoderPath } from "../embeddings";
import { chooseRun, savedSteps } from "../explore/index.state";
import { RUN_STATUS_LABELS, shortId } from "../../api/runQueries";
import { archiveOffline } from "../../components/ArchiveNotice";
import type { SavedSource as EmbeddingSource } from "./embeddings/embeddingsApi";
import { observeStep } from "./modelState";
import { defaultMode, microscopeSearch, readMicroscopeRoute, type AddressMode, type MicroscopeRoute, type StageId } from "./paths";
import { ReadingModes, type ReadingMode } from "../learning";

const modeNames: Record<AddressMode, ReadingMode> = { learn: "Learn", explore: "Explore", inspect: "Inspect" };
const addressModes: Record<ReadingMode, AddressMode> = { Learn: "learn", Explore: "explore", Inspect: "inspect" };
import { MicroscopeViewIndex } from "./ViewIndex";
import { SavedModelLesson } from "./SavedModelLesson";
import { ProcessDiagram, StageConnections } from "./ProcessDiagram";
import { RecordedMicroscope, type RecordedWorkspaceProps } from "./RecordedMicroscope";
import { SavedComparison, SavedSources, SavedState } from "./SavedState";
import { canReadSavedEvidence, MicroscopeSelectionContext, type MicroscopeSelectionPair } from "./selection";
import { stepTitle } from "./stepLabels";
import { useSavedObservations } from "./useSavedObservations";
import { TensorPanel, type TensorWindowDraft } from "./tensors/TensorPanel";
import type { Camera } from "./embeddings/plotCamera";
import type { OperationDraft } from "./architecture/OperationPanel";
import type { PromptObservation, SavedWeightCell } from "./prompt/promptApi";
import type { CatalogueRead } from "./tensors/tensorApi";
import type { PromptPlaybackDraft } from "./prompt/PromptPanel";
import { readRecordedPrompt } from "./prompt/recordedPrompt";
import { readPlaybackFrames } from "./timeline/framesApi";
import { PlaybackReadinessContext, usePlaybackReadiness } from "./timeline/readiness";
import { SavedPlayback } from "./timeline/SavedPlayback";
import { useRemovedSaves } from "../runs/index.saves";
import { frameHistory, MAX_PLAYBACK_SAVES, playbackSteps, type FramePins } from "./timeline/savedFrames";
import { useSavedPlayback, type PlaybackFrame, type PlaybackPosition, type PlaybackReadiness } from "./timeline/useSavedPlayback";
import "./microscope.css";

const TITLE = "Model microscope";
// What each reading mode shows on this screen (SavedModelLesson.tsx and the `hidden`
// view below): Learn and Explore explain; Inspect also opens the view chosen above.
const MODES_INTRO = "Three ways to read the same save. Switching changes only what is explained and shown; nothing is run again.";
const MODE_WORDS = {
  Learn: "The idea first: what the chosen stage does and why, drawn with this save's own sizes, then on to the next stage in order, with a link to a real training example.",
  Explore: <>How the parts connect: what goes into the chosen stage and what comes out, through this model's layers and <GlossaryTerm term="Attention heads">heads</GlossaryTerm>.</>,
  Inspect: "The exact saved numbers: the save's identity and settings, and the detailed view chosen above. Anything not recorded says so.",
} as const;

const LEDE = "See inside a model you trained. Choose a run and one of its saved steps: a copy of the model’s weights, the numbers training adjusts, at one moment. Then pick a view below; Model stages is the place to start.";
const viewLabels = {
  architecture: "Architecture", tensors: "Saved tensors", targets: "Training data and targets",
  "token-frequencies": "Token frequencies", embeddings: "Embedding maps", debugger: "Training debugger",
  prompt: "Prompt inspector", metrics: "Training measurements",
};
/** One plain sentence per view, shown under the view index for the open view, so a newcomer can tell what it shows. */
export const viewBlurbs: Record<NonNullable<MicroscopeRoute["view"]> | "stages", string> = {
  stages: "The nine stages from saved text to a weight update, with what goes in and comes out of each.",
  architecture: "How this model is built: its layers and parts with their sizes, as a map you can open piece by piece.",
  tensors: "The model’s weights read straight from the saved file, one named table of numbers at a time.",
  targets: "A real stretch of training text cut into tokens, with the next token the model is asked to predict at each position.",
  "token-frequencies": "How often each vocabulary token appears in the text the run trained on, or in its held-back text.",
  embeddings: "Each token’s row of learned numbers drawn as a dot on a flat map, so you can see which rows are alike and how they move between saves.",
  debugger: "Replays the next training update from a full saved checkpoint, stage by stage: the batch, the prediction, the loss, the gradients and the weight change.",
  prompt: "Type your own text and see what this save predicts next, how it spreads attention over the tokens and the values inside it.",
  metrics: "The loss, learning rate and other measurements the run recorded around this save.",
};
const ArchitecturePanel = lazy(() => import("./architecture/ArchitecturePanel").then(module => ({ default: module.ArchitecturePanel })));
const TargetPanel = lazy(() => import("./targets/TargetPanel").then(module => ({ default: module.TargetPanel })));
const TokenFrequencyPanel = lazy(() => import("./tokenFrequencies/TokenFrequencyPanel")
  .then(module => ({ default: module.TokenFrequencyPanel })));
const EmbeddingsPanel = lazy(() => import("./embeddings/EmbeddingsPanel").then(module => ({ default: module.EmbeddingsPanel })));
const DebuggerPanel = lazy(() => import("./debugger/DebuggerPanel").then(module => ({ default: module.DebuggerPanel })));
const PromptPanel = lazy(() => import("./prompt/PromptPanel").then(module => ({ default: module.PromptPanel })));
const TrainingMeasurementsPanel = lazy(() => import("./metrics/TrainingMeasurementsPanel")
  .then(module => ({ default: module.TrainingMeasurementsPanel })));
const promptStages = {
  ids: "Follow these tokens into a prediction", embeddings: "Follow your token lookup",
  layers: "Follow attention for your text", predictions: "Follow a prediction from your text",
} as const;

const privateRefusal: PrivateModelWarning = {
  code: "private_training_data", dataset_id: "", dataset_name: "",
  message: "The server says this run uses private training data. Any weights trained on it may retain parts of its writing.",
};

function ChooseModel({ runs, steps, selection, onChange, onStep, onCompare }: {
  runs: RunInfo[];
  steps: number[];
  selection: MicroscopeRoute;
  onChange: (selection: MicroscopeRoute) => void;
  onStep: (step: number) => void;
  onCompare: (compare: number | undefined) => void;
}) {
  const run = runs.find(entry => entry.id === selection.runId);
  const { runId, step, compare } = selection;
  const validStep = typeof step === "number" && steps.includes(step);
  const validComparison = typeof compare === "number" && steps.includes(compare);
  return <div className="microscope-selectors" role="group" aria-label="Choose saved weights">
    <Explained id="microscope.choose.run">
      {control => <label className="field">
        <span className="field__label">Training run</span>
        <select {...control} className="field__input" value={runId ?? ""} onChange={event => onChange({
          runId: event.target.value || undefined, panel: selection.panel, view: selection.view,
        })}>
          <option value="">Choose a training run</option>
          {runId && !run && <option value={runId} disabled>Requested run unavailable</option>}
          {runs.map(entry => <option key={entry.id} value={entry.id}>
            {shortId(entry.id)} · {entry.kind === "gpt" ? "GPT" : entry.kind === "embedding" ? "Scratch encoder" : entry.kind === "minilm" ? "MiniLM encoder" : entry.kind} · {RUN_STATUS_LABELS[entry.status]}
          </option>)}
        </select>
      </label>}
    </Explained>
    {run && run.kind === "gpt" && <>
      <Explained id="microscope.choose.step">
        {control => <label className="field">
          <span className="field__label">Saved step</span>
          <select {...control} className="field__input" value={step ?? ""} disabled={steps.length === 0}
            onChange={event => onStep(Number(event.target.value))}>
            {!validStep && <option value={step ?? ""} disabled>{step === undefined ? "Waiting for a save" : "Requested step unavailable"}</option>}
            {steps.map(saved => <option key={saved} value={saved}>{stepTitle(run, saved)}</option>)}
          </select>
        </label>}
      </Explained>
      <Explained id="microscope.choose.compare">
        {control => <label className="field">
          <span className="field__label">Compare with</span>
          <select {...control} className="field__input" value={compare ?? ""} disabled={compare === undefined && (!validStep || steps.length < 2)}
            onChange={event => onCompare(event.target.value === "" ? undefined : Number(event.target.value))}>
            <option value="">No comparison</option>
            {compare !== undefined && !validComparison && <option value={compare} disabled>Requested comparison unavailable</option>}
            {validComparison && compare === step && <option value={compare}>Same save as primary</option>}
            {steps.filter(saved => saved !== step).map(saved => <option key={saved} value={saved}>{stepTitle(run, saved)}</option>)}
          </select>
        </label>}
      </Explained>
    </>}
  </div>;
}

function NoModel({ hasRuns }: { hasRuns: boolean }) {
  return <section className="microscope-empty">
    <div>
      <h2>{hasRuns ? "Choose a saved model" : "No saved model yet"}</h2>
      <p>{hasRuns ? "Pick a run above. A saved step is a copy of the weights at one moment in training."
        : "Once you have trained a model, this page opens one of its saves so you can see how text becomes numbers, the weights it learned and what it predicts next."}</p>
      {!hasRuns && <p>A saved step is a copy of the weights, the numbers training adjusts, at one moment in training.
        To see the starting numbers, keep Save starting weights on when you train.</p>}
    </div>
    <ol className="microscope-empty__path">
      <li><strong>Train</strong><span>Start with your text</span></li>
      <li><strong>Save a step</strong><span>Keep a copy of the weights</span></li>
      <li><strong>Inspect</strong><span>Open that exact save here</span></li>
    </ol>
    <div className="microscope-empty__actions">
      <Link className="button button--primary" to="/train">Train a model</Link>
      <Link to="/train/lesson">Try a short training experiment</Link>
    </div>
  </section>;
}

function OffOrMissing({ run, selection, steps, refresh }: {
  run: RunInfo;
  selection: MicroscopeRoute;
  steps: number[];
  refresh: () => void;
}) {
  const { step } = selection;
  const openRun = <Link to={`/runs/${encodeURIComponent(run.id)}`}>Open the training run</Link>;
  if (run.kind !== "gpt") return <Empty title={isEncoderRun(run) ? "This model has its own inspector" : "This model kind is unavailable here"}
    hint="The model microscope reads saved GPT weights. Choose a GPT run to use its lessons with a saved model."
    action={isEncoderRun(run) ? <Link to={inspectEncoderPath(run.id, typeof step === "number" ? step : steps.at(-1))}>{run.kind === "minilm" ? "Inspect MiniLM" : "Inspect the scratch encoder"}</Link> : openRun} />;
  if (archiveOffline(run)) return <Empty title="Saved weights disconnected"
    hint="Reconnect the recorded storage to open this run's saved steps."
    action={<Link to="/storage">Open Storage</Link>} />;
  if (run.checkpoint_operation_pending) return <Empty title="A saved-weights operation is pending"
    hint="Open Runs to check the pending operation before opening a saved step here." action={openRun} />;
  if (selection.format === "invalid") return <Empty title="Requested saved format unavailable"
    hint="Choose a saved step, or return to the run to open an available file." action={openRun} />;
  if (step !== undefined) return <Empty title="Requested step unavailable"
    hint="The requested step does not name a saved checkpoint or snapshot for this run. Choose a different saved step or refresh the list."
    action={<Explained action="microscope.saved.refresh">
      {control => <button {...control} className="button button--small" type="button" onClick={refresh}>Refresh saved steps</button>}
    </Explained>} />;
  return <Empty title="No saved weights yet"
    hint={run.status === "queued" ? "This run is queued. Saved weights appear here once the run makes its first save."
      : run.status === "running" || run.status === "paused" ? "The run has not made a save yet. Earlier saves can be opened here as soon as they appear."
        : "This run ended without a saved checkpoint or snapshot."}
    action={openRun} />;
}

const REOPEN_CODES = new Set(["checkpoint_changed", "checkpoint_not_found", "checkpoint_revision_unavailable", "model_state_identity_mismatch"]);

function ObservationError({ error, step, retry, reopen }: {
  error: unknown;
  step: number;
  retry: () => void;
  reopen?: (step: number) => void;
}) {
  const code = error instanceof ApiError ? error.code : undefined;
  const busy = code === "model_state_busy";
  const needsReopen = code !== undefined && REOPEN_CODES.has(code);
  return <div>
    <ErrorState error={error} retry={busy || needsReopen ? undefined : retry} />
    {busy && <div className="microscope-reopen">
      <p>The earlier read can finish after you leave its view. Try the same saved selection again in a moment.</p>
      <p>A patching map on <Link to="/intervene">Swap one activation</Link> holds the same slot until it finishes, stops, or passes its time limit of 75 seconds.</p>
      <Explained action="microscope.saved.retry">
        {control => <button {...control} className="button button--small" type="button" onClick={retry}>Try selected save again</button>}
      </Explained>
    </div>}
    {needsReopen && reopen && <div className="microscope-reopen">
      <p>Reopen this step to check the currently available file, or choose a different save.</p>
      <Explained action="microscope.saved.reopen">
        {control => <button {...control} className="button button--small" type="button" onClick={() => reopen(step)}>{`Reopen step ${step}`}</button>}
      </Explained>
    </div>}
  </div>;
}

type TensorRowLink = Readonly<{ source: EmbeddingSource; row: number }>;
type NavigationOptions = {
  position?: PlaybackPosition;
  frame?: PlaybackFrame;
  reopen?: number;
  replace?: boolean;
};
type FrameNavigation = Pick<NavigationOptions, "position" | "frame"> & { entry: string };

interface SelectedProps {
  run: RunInfo;
  step: number;
  pinnedFormat?: SavedModelFormat;
  compare?: number;
  comparisonChoice: MicroscopeRoute["compare"];
  comparisonUnavailable: boolean;
  stage: StageId;
  view: MicroscopeRoute["view"];
  /** The reading mode the address names, if any, and how to change it (absent for a recorded Chat point). */
  mode?: AddressMode;
  onMode?: (mode: AddressMode) => void;
  requestedTensor?: string;
  requestedTensorRow?: TensorRowLink;
  onClearTensorRow: () => void;
  openTensorRow: (source: EmbeddingSource, row: number) => void;
  onStage: (stage: StageId) => void;
  pins: FramePins;
  entry: string;
  frameNavigation?: FrameNavigation;
  move: (step: number, options?: NavigationOptions) => string | void;
  manualStep?: RefObject<((step: number) => void) | null>;
  /** Changes only the comparison, carrying the typed prompt as a step change does. */
  moveCompare?: (compare: number | undefined) => string | void;
  manualCompare?: RefObject<((compare: number | undefined) => void) | null>;
  reopenSelection: (step: number) => void;
  comparisonMatches: boolean;
  /**
   * Whether playback and the save's file details are shown, and its setter. Folded
   * when the person arrived without naming a step (from the menu): a newcomer starts
   * with the stages, not the file. Absent for a recorded Chat point, which shows them.
   */
  saveTools?: { open: boolean; setOpen: (open: boolean) => void };
}

function PanelReady() {
  usePlaybackReadiness("ready");
  return null;
}

function VerifiedWorkspace({ run, step, pinnedFormat, compare, comparisonChoice, comparisonUnavailable, stage, view, mode, onMode, requestedTensor,
  requestedTensorRow, openTensorRow, onStage, pins, confirmed, onPrivateRefusal, entry, frameNavigation,
  move, manualStep, moveCompare, manualCompare, reopenSelection, comparisonMatches, recorded, authorise, saveTools }: SelectedProps & {
  confirmed: boolean;
  onPrivateRefusal: (value: boolean) => void;
  recorded?: ChatHandoff;
  authorise?: () => boolean;
}) {
  const saveToolsId = useId();
  const saveToolsOpen = saveTools?.open ?? true;
  const setSaveToolsOpen = saveTools?.setOpen ?? (() => undefined);
  // The mode is in the address (?mode=), beside the stage (?panel=) that is the reading's
  // position, so a reload or a shared link reopens the same reading. With none named, the
  // stages open in Learn and a view in Inspect, as before the mode was kept there.
  const readingMode = modeNames[mode ?? defaultMode(view)];
  // "Show the saved architecture map" goes away once Inspect shows the map, so focus moves
  // to what it revealed rather than being lost with the button. A mode button keeps focus.
  const revealView = useRef(false);
  const shownView = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!revealView.current || readingMode !== "Inspect") return;
    revealView.current = false;
    shownView.current?.focus();
  }, [readingMode]);
  const [panelState, setPanelState] = useState<{ id: string; status: PlaybackReadiness }>();
  const [projectionFrames, setProjectionFrames] = useState<readonly PlaybackFrame[]>();
  const managedProtection = useQuery(systemQuery).data?.saved_source_protection === true;
  const drafts = useMemo(() => ({
    prompt: { current: undefined as PromptPlaybackDraft | undefined },
    tensor: { current: undefined as TensorWindowDraft | undefined },
    revision: undefined as string | undefined,
    component: { current: undefined as { id: string; expires: number } | undefined },
    operation: { current: undefined as OperationDraft | undefined },
    catalogue: { current: undefined as CatalogueRead | undefined },
    weight: { current: undefined as { cell: SavedWeightCell; expires: number } | undefined },
    resumeOperation: { current: false },
    diagram: { current: undefined as { mode: 2 | 3; camera: Camera } | undefined },
  }), [run.id, step, comparisonChoice, confirmed]);
  const promptDraft = drafts.prompt;
  const tensorDraft = drafts.tensor;
  const promptPlayback = useRef<PromptPlaybackDraft | undefined>(undefined);
  const frameInput = useRef<{
    origin: string; destination: string; tokeniser: string; draft: PromptPlaybackDraft; operation?: OperationDraft;
  } | undefined>(undefined);
  const [promptDeadline, setPromptDeadline] = useState<number>();
  const [operationDeadline, setOperationDeadline] = useState<number>();
  useEffect(() => {
    if (operationDeadline === undefined) return;
    const discard = () => {
      if (Date.now() < operationDeadline) return;
      if (drafts.operation.current?.expires === operationDeadline) drafts.operation.current = undefined;
      if (drafts.weight.current?.expires === operationDeadline) {
        drafts.weight.current = undefined;
        drafts.resumeOperation.current = false;
      }
      setOperationDeadline(current => current === operationDeadline ? undefined : current);
    };
    const timer = window.setTimeout(discard, Math.max(0, operationDeadline - Date.now()));
    window.addEventListener("focus", discard);
    return () => { window.clearTimeout(timer); window.removeEventListener("focus", discard); };
  }, [drafts, operationDeadline]);
  const [retainedPositionCount, setRetainedPositionCount] = useState<number>();
  const [promptGeneration, setPromptGeneration] = useState(0);
  const [promptExpired, setPromptExpired] = useState(false);
  const [tensorDeadline, setTensorDeadline] = useState<number>();
  const [tensorGeneration, setTensorGeneration] = useState(0);
  const trackTensorDeadline = useCallback((deadline: number) => {
    if (deadline > Date.now()) {
      setTensorDeadline(deadline);
    } else if (tensorDraft.current?.expires === deadline) {
      tensorDraft.current = undefined;
      setTensorDeadline(undefined);
      setTensorGeneration(value => value + 1);
    }
  }, [tensorDraft]);
  useEffect(() => {
    if (!tensorDeadline) return;
    const expire = () => trackTensorDeadline(tensorDeadline);
    const timer = window.setTimeout(expire, Math.max(0, tensorDeadline - Date.now()));
    window.addEventListener("focus", expire);
    return () => { window.clearTimeout(timer); window.removeEventListener("focus", expire); };
  }, [tensorDeadline, trackTensorDeadline]);
  const forgetPrompt = useCallback(() => {
    promptDraft.current = undefined;
    promptPlayback.current = undefined;
    frameInput.current = undefined;
    setPromptDeadline(undefined);
    setRetainedPositionCount(undefined);
    setPromptExpired(false);
  }, [promptDraft]);
  const { progress, waitingFor, verifyAgain } = useSavedObservations({
    runId: run.id, step, compare, confirmPrivate: confirmed, pins, onPrivateRefusal, entry, frame: frameNavigation?.frame,
    catalogueFormats: `${run.checkpoints.includes(step)}:${compare === undefined ? "" : run.checkpoints.includes(compare)}`,
    primaryRevision: recorded?.point.revision ?? undefined,
    primaryFormat: recorded?.point.generation?.format ?? pinnedFormat,
    authorise,
  });
  const primaryResult = progress?.primary;
  const comparisonResult = progress?.comparison;
  const primary = primaryResult && "observation" in primaryResult ? primaryResult.observation : undefined;
  const comparison = comparisonResult && "observation" in comparisonResult ? comparisonResult.observation : undefined;
  const recordedInput = recorded && primary ? promptFromChat(recorded.point, primary.manifest) : null;
  const checkingComparison = primary !== undefined && compare !== undefined && comparisonResult === undefined;
  const selection = primary ? Object.freeze({ primary: primary.selection, comparison: comparison?.selection, authorise }) : null;
  const canInspectSave = !comparisonUnavailable && primary && (compare === undefined || comparison);
  const removedSteps = useRemovedSaves(run, !!canInspectSave);
  const verifiedRevision = canInspectSave ? JSON.stringify([primary.selection, comparison?.selection]) : undefined;
  const refusedSource = comparisonUnavailable || (primaryResult && "error" in primaryResult) || (comparisonResult && "error" in comparisonResult);
  const transfer = frameInput.current;
  if (transfer && (refusedSource || (entry !== transfer.origin && entry !== transfer.destination))) frameInput.current = undefined;
  if (refusedSource || (verifiedRevision && drafts.revision !== verifiedRevision)) {
    // A timeline step may explicitly carry the input. Only this destination can
    // consume it, after verification, and never with the previous model's output.
    const arriving = frameInput.current;
    const build = primary?.manifest.architecture;
    const compatible = arriving && arriving.destination === entry && verifiedRevision && build &&
      arriving.draft.expires > Date.now() && arriving.tokeniser === primary.manifest.tokeniser.sha256 &&
      (arriving.draft.retained?.ids.length ?? 0) <= build.block_size &&
      (arriving.draft.kind === "prediction" || arriving.draft.layer < build.n_layer) &&
      (arriving.draft.kind !== "attention" || arriving.draft.head < build.n_head);
    drafts.prompt.current = compatible ? arriving.draft : undefined;
    if (arriving?.destination === entry) frameInput.current = undefined;
    drafts.tensor.current = undefined;
    drafts.component.current = compatible && arriving.operation ? { id: arriving.operation.node, expires: arriving.draft.expires } : undefined;
    drafts.operation.current = compatible ? arriving.operation : undefined;
    drafts.catalogue.current = undefined;
    drafts.weight.current = undefined;
    drafts.resumeOperation.current = false;
    drafts.diagram.current = undefined;
    drafts.revision = verifiedRevision;
  }
  const saved = savedSteps(run).filter(value => !recorded || value === step || value === compare);
  const frameLabels = saved.map(step => ({ step, label: stepTitle(run, step) }));
  const activeProjection = useRef<MicroscopeSelectionPair | null>(null);
  const projectionVisit = useMemo(() => Symbol(), [entry]);
  if (view !== "embeddings") activeProjection.current = null;
  else if (canInspectSave && selection) activeProjection.current = selection;
  const projectionPair = activeProjection.current;
  const panelId = JSON.stringify([entry, view, selection?.primary.revision, selection?.comparison?.revision, confirmed]);
  const reportPanel = useCallback((status: PlaybackReadiness) => {
    setPanelState(current => current?.id === panelId && current.status === status ? current : { id: panelId, status });
  }, [panelId]);
  const expectedFormat = frameNavigation?.frame?.format;
  const formatChanged = expectedFormat === "checkpoint" ? !run.checkpoints.includes(step) :
    expectedFormat === "snapshot" && !(run.snapshots ?? []).includes(step);
  const hasError = formatChanged || comparisonUnavailable || (primaryResult && "error" in primaryResult) ||
    (comparisonResult && "error" in comparisonResult);
  const readiness = hasError ? "failed" : !canInspectSave ? "pending" : view === undefined ? "ready" :
    panelState?.id === panelId ? panelState.status : "pending";
  const playback = useSavedPlayback({
    scope: JSON.stringify([run.id, view, confirmed]), navigation: entry, position: frameNavigation?.position,
    readiness, open: (frame, position) => move(frame.step, { frame, position, replace: frame.step === step }),
  });
  const pausePlayback = playback.pause;
  // Playback moves between saves; it never changes the stage. A stage change is the
  // person choosing what to read (a tab, or Back), so like a reading-mode change it
  // pauses playback and the stage they chose holds still. Play resumes from this step.
  const shownStage = useRef(stage);
  useEffect(() => {
    if (shownStage.current === stage) return;
    shownStage.current = stage;
    pausePlayback();
  }, [pausePlayback, stage]);
  const expirePrompt = useCallback((deadline: number) => {
    const currentDeadline = promptDraft.current?.expires ?? promptPlayback.current?.expires ?? frameInput.current?.draft.expires;
    if (currentDeadline !== deadline) return;
    pausePlayback();
    forgetPrompt();
    setPromptGeneration(previous => previous + 1);
    setPromptExpired(true);
  }, [forgetPrompt, pausePlayback, promptDraft]);
  const rememberPrompt = useCallback((draft: PromptPlaybackDraft | undefined) => {
    // A queued change can reach us before its overdue timer after suspension.
    // Complete expiry while the old exact deadline still identifies the draft.
    if (draft && draft.expires <= Date.now()) {
      expirePrompt(draft.expires);
      return;
    }
    promptDraft.current = draft;
    setRetainedPositionCount(draft?.retained?.ids.length);
    setPromptDeadline(draft?.expires ?? promptPlayback.current?.expires);
    if (draft) setPromptExpired(false);
  }, [expirePrompt, promptDraft]);
  function rememberOperation(value: PromptObservation, expires: number, text: string) {
    const previous = promptDraft.current;
    const { input, primary } = value;
    const old = previous?.observation?.value.input;
    const operation = primary.evidence.kind === "operation" ? primary.evidence.view : undefined;
    const same = old && old.position === input.position && old.first === input.first && old.total === input.total &&
      old.ids.length === input.ids.length && old.ids.every((id, index) => id === input.ids[index]);
    const sameSelectors = previous?.kind === "prediction" ||
      ((operation?.layer === undefined || operation.layer === previous?.layer) &&
        (previous?.kind !== "attention" || operation?.head === undefined || operation.head === previous.head));
    rememberPrompt({
      kind: "prediction", feature: 0, activationFeatures: primary.source.architecture.use_mlp,
      ...previous,
      text, expires, suffix: false, position: String(input.position),
      layer: operation?.layer ?? previous?.layer ?? 0, head: operation?.head ?? previous?.head ?? 0,
      retained: { kind: "ids", ids: input.ids, tokeniser_sha256: primary.source.tokeniser.sha256,
        supplied_window: { first: input.first, total: input.total } },
      observation: same && sameSelectors ? previous?.observation : undefined,
    });
  }
  // This workspace remains mounted while the selected frame is still being read.
  useEffect(() => {
    if (!promptDeadline) return;
    const timer = window.setTimeout(() => expirePrompt(promptDeadline), Math.max(0, promptDeadline - Date.now()));
    return () => window.clearTimeout(timer);
  }, [expirePrompt, promptDeadline]);
  useEffect(() => {
    if (!playback.playing) promptPlayback.current = undefined;
  }, [playback.playing]);
  const exactProjectionFrames = projectionFrames?.filter(frame => saved.includes(frame.step));
  const playSteps = playbackSteps(saved, step);
  const projectionSteps = playbackSteps(exactProjectionFrames?.map(frame => frame.step) ?? [], step);
  function pauseOrPlay() {
    if (playback.playing) {
      playback.pause();
    } else if (view === "embeddings") {
      const cohort = projectionSteps.map(step => exactProjectionFrames!.find(frame => frame.step === step)!);
      void playback.start(async () => cohort);
    } else {
      const probe = promptDraft.current;
      promptPlayback.current = view === "prompt" && probe?.retained && probe.expires > Date.now()
        ? { ...probe, observation: undefined } : undefined;
      const initialArms = new Map(pins);
      void playback.start(async signal => {
        try {
          const frames = await readPlaybackFrames(run.id, playSteps, confirmed, signal);
          return frames.map(frame => ({ ...frame, revision: initialArms.get(`${run.id}:${frame.step}`) }));
        } catch (error) {
          if (!signal.aborted && error instanceof ApiError && error.code === "private_training_data") onPrivateRefusal(true);
          throw error;
        }
      });
    }
  }
  function reopen(selectedStep: number) {
    if (recorded && selectedStep === step) return;
    if (selectedStep === step || selectedStep === compare) reopenSelection(selectedStep);
    else if (!recorded) frameHistory.reopenExtra(run.id, selectedStep);
  }
  const actions = { onReopen: reopen, onPrivateRefusal };
  const weightLink = drafts.weight.current;
  const linkedWeight = weightLink && weightLink.expires > Date.now() &&
    weightLink.cell.name === requestedTensor ? weightLink.cell : undefined;
  const rowRevision = requestedTensorRow?.source.revision;
  const linkedRow = rowRevision === primary?.selection.revision ||
    (recorded && rowRevision === comparison?.selection.revision) ? requestedTensorRow?.row : undefined;

  async function pinStep(selectedStep: number, signal: AbortSignal) {
    if (!canReadSavedEvidence(authorise, signal)) throw new DOMException("Inspection ended.", "AbortError");
    const key = `${run.id}:${selectedStep}`;
    const revision = recorded
      ? (selectedStep === step ? recorded.point.revision : selectedStep === compare ? pins.get(key) : undefined)
      : pins.get(key) ?? frameHistory.extra(run.id, selectedStep);
    if (recorded && !revision) throw new ApiError({ status: 409, code: "checkpoint_revision_unavailable",
      message: "Choose a verified comparison save first." });
    const format = selectedStep === step ? recorded?.point.generation?.format ?? pinnedFormat : undefined;
    const observed = await observeStep(run.id, selectedStep, confirmed, revision ?? undefined, signal, undefined, format);
    if (!canReadSavedEvidence(authorise, signal)) throw new DOMException("Inspection ended.", "AbortError");
    if (!recorded) frameHistory.pinExtra(run.id, selectedStep, observed.selection.revision);
    return observed.selection;
  }
  const architecturePath = canInspectSave
    ? `/microscope?${microscopeSearch({ runId: run.id, step, compare, format: pinnedFormat, panel: stage, view: "architecture" })}` : undefined;
  const frequencyPath = canInspectSave && stage === "tokeniser"
    ? `/microscope?${microscopeSearch({ runId: run.id, step, compare, format: pinnedFormat, panel: stage, view: "token-frequencies" })}` : undefined;
  const promptLabel = promptStages[stage as keyof typeof promptStages];
  const promptLink = canInspectSave && promptLabel ? {
    label: promptLabel,
    path: `/microscope?${microscopeSearch({ runId: run.id, step, compare, format: pinnedFormat, panel: stage, view: "prompt" })}`,
  } : undefined;
  const notice = playback.status === "inventory" ? "Checking which saved files belong to this playback." :
    playback.status === "opening" ? "Checking the selected save and its open view." :
    comparisonMatches ? "The comparison save matches the primary at this frame." :
    playback.endedAt !== undefined && view !== "embeddings" && saved.at(-1) !== playback.endedAt
      ? "Reached the end of this group. Play again to continue through the saved steps." :
      view === "embeddings" && !projectionFrames ? "Analyse chosen saves below to play their exact embedding frames." :
      saved.length > MAX_PLAYBACK_SAVES ? "Each playback group contains up to 120 consecutive saves. The chooser lists every save." : undefined;
  const retainedPositions = canInspectSave && promptDraft.current?.retained && promptDraft.current.expires > Date.now()
    ? retainedPositionCount : undefined;
  function chooseStep(next: number) {
    carryPrompt(() => move(next));
  }
  function chooseCompare(next: number | undefined) {
    if (moveCompare) carryPrompt(() => moveCompare(next));
  }
  // The typed prompt and its retained IDs follow the learner to another selection of
  // the same run; the destination checks the tokeniser before it uses them.
  function carryPrompt(go: () => string | void) {
    playback.pause();
    const draft = promptDraft.current;
    const destination = go();
    const operation = view === "architecture" ? drafts.operation.current : undefined;
    const carry = view === "prompt" || (view === "architecture" && draft?.retained !== undefined);
    frameInput.current = carry && canInspectSave && destination && draft && draft.expires > Date.now()
      ? { origin: entry, destination, tokeniser: primary.manifest.tokeniser.sha256, draft: { ...draft, observation: undefined },
          operation: operation?.receipt ? { ...operation, receipt: undefined } : undefined }
      : undefined;
  }
  // The outer saved-step picker and the timeline enter the same verified workspace.
  useImperativeHandle(manualStep, () => chooseStep);
  useImperativeHandle(manualCompare, () => chooseCompare);
  const protectionSources = managedProtection && canInspectSave ? uniqueProtectionSources([
    { ...primary.selection, format: primary.manifest.format },
    ...(comparison ? [{ ...comparison.selection, format: comparison.manifest.format }] : []),
    ...(view === "embeddings" ? (exactProjectionFrames ?? []).flatMap<ProtectionSource>(frame => frame.revision
      ? [{ runId: run.id, step: frame.step, format: frame.format, revision: frame.revision, confirmPrivate: confirmed }] : []) : []),
  ]) : undefined;
  return <MicroscopeSelectionContext.Provider value={selection}>
    {protectionSources && <SavedSourceProtection key={JSON.stringify([entry, view, protectionSources])}
      sources={protectionSources} authorise={authorise} />}
    {!recorded && saveTools && <div className="microscope-save-tools">
      <button type="button" className="button button--small" aria-expanded={saveTools.open} aria-controls={saveToolsId}
        onClick={() => setSaveToolsOpen(!saveToolsOpen)}>Play through saved steps and check this save</button>
      <span className="learning-source">
        {saveTools.open ? "Step through this run's saves in order, or read and verify this save's file."
          : `This run has ${formatCount(frameLabels.length)} ${frameLabels.length === 1 ? "save" : "saves"}. Playback, the file's size and a fresh check are here; none is needed to start.`}
      </span>
    </div>}
    <div id={saveToolsId} className="microscope-save-tools__body">
    {!recorded && (!saveTools || saveTools.open) && <SavedPlayback frames={frameLabels} step={step} playing={playback.playing} notice={notice} removed={removedSteps}
      playDisabled={readiness !== "ready" || (view === "embeddings" && projectionSteps.length < 2)}
      onStep={chooseStep} toggle={pauseOrPlay} />}
    {playback.error !== undefined && <ErrorState error={playback.error} />}
    {view === "prompt" && promptExpired && <p role="status">The retained prompt has expired. Enter another input to follow it.</p>}
    {!progress && <Loading label={waitingFor === "primary"
      ? "Waiting for an earlier saved model read to finish" : "Checking selected saved step"} />}
    {primaryResult && "error" in primaryResult &&
      <ObservationError error={primaryResult.error} step={step} retry={verifyAgain} reopen={recorded ? undefined : reopen} />}
    {primary && <SavedState run={run} manifest={primary.manifest} folded={!!saveTools && !saveTools.open && !recorded}
      onRefresh={checkingComparison || view ? undefined : () => {
      playback.pause();
      verifyAgain();
    }} />}
    </div>
    {checkingComparison && <Loading label={waitingFor === "comparison"
      ? "Waiting for an earlier saved model read to finish" : "Checking comparison step"} />}
    {compare !== undefined && comparisonResult && "error" in comparisonResult && <>
      <h2 className="microscope-comparison-error">Could not verify comparison step {compare}</h2>
      <ObservationError error={comparisonResult.error} step={compare} retry={verifyAgain} reopen={reopen} />
    </>}
    {!recorded && canInspectSave && <>
      <ReadingModes mode={readingMode} change={next=>{playback.pause();onMode?.(addressModes[next]);}}
        intro={MODES_INTRO} purposes={MODE_WORDS} />
      <SavedModelLesson manifest={primary.manifest} comparison={comparison?.manifest} mode={readingMode} stage={stage} onStage={onStage}
        prompt={promptDraft.current && promptDraft.current.expires > Date.now() &&
          promptDraft.current.observation?.source === JSON.stringify([selection?.primary,selection?.comparison])
          ? promptDraft.current.observation.value : undefined}/>
      {view === "architecture" && readingMode !== "Inspect" && <p><button className="button" type="button" data-no-explain="view"
        onClick={() => { revealView.current = true; onMode?.("inspect"); }}>Show the saved architecture map</button></p>}
    </>}
    {!recorded && view && canInspectSave && <StageConnections stage={stage} manifest={primary.manifest}
      positions={retainedPositions} />}
    <div hidden={!recorded && !!view && readingMode !== "Inspect"} ref={shownView} tabIndex={-1} data-shown-view={view}>
    {view === undefined
      ? <>
        <ProcessDiagram stage={stage} onChange={onStage} manifest={primary?.manifest} run={run}
          positions={retainedPositions}
          architecturePath={architecturePath} frequencyPath={frequencyPath} promptLink={promptLink} />
        {primary && comparison && <SavedComparison run={run} primary={primary.manifest} comparison={comparison.manifest} format={primary.selection.format} />}
        {primary && <SavedSources key={primary.selection.revision} primary={primary} comparison={comparison} />}
      </>
      : view !== "embeddings" && canInspectSave && <Suspense fallback={<Loading label={`Opening ${viewLabels[view].toLowerCase()}`} />}>
        <PlaybackReadinessContext.Provider value={reportPanel}>
        <div onSubmitCapture={() => playback.pause()} onChangeCapture={view === "prompt" ? playback.pause : undefined}>
        {view === "tensors" && (requestedTensorRow && linkedRow === undefined
          ? <><Empty title="Requested tensor row unavailable" hint="Return to the embedding map to choose a verified saved row." />
            <PanelReady /></>
          : <TensorPanel generation={tensorGeneration} {...actions} requestedTensor={requestedTensor} requestedRow={linkedRow}
            requestedCell={linkedWeight} catalogueDraft={drafts.catalogue}
            playbackDraft={recorded ? undefined : tensorDraft} onDeadline={recorded ? undefined : trackTensorDeadline} />)}
        {view === "architecture" && <ArchitecturePanel {...actions} trail={{
          selected: drafts.component.current && drafts.component.current.expires > Date.now() ? drafts.component.current.id : undefined,
          select: id => { drafts.component.current = { id, expires: recorded?.expires ?? Date.now() + 15 * 60_000 }; },
          catalogue: drafts.catalogue,
          operation: drafts.operation,
          operationDeadline: recorded ? undefined : setOperationDeadline,
          resumeFocus: drafts.resumeOperation,
          diagram: drafts.diagram,
          prompt: !recorded && promptDraft.current && promptDraft.current.expires > Date.now() ? promptDraft.current : undefined,
          recorded: recorded ? { input: recordedInput, expires: recorded.expires } : undefined,
          retained: rememberOperation,
          openWeight: (cell, expires) => {
            drafts.weight.current = { cell, expires };
            drafts.resumeOperation.current = true;
          },
          inspect: choice => {
            const remembered = promptDraft.current;
            const previous = remembered && remembered.expires > Date.now() ? remembered : undefined;
            rememberPrompt({ text: "", suffix: false, position: "", feature: 0,
              expires: Date.now() + 15 * 60_000, activationFeatures: primary.manifest.architecture.use_mlp,
              ...previous, ...choice, observation: undefined });
          },
        }} />}
        {view === "targets" && <TargetPanel {...actions} />}
        {view === "token-frequencies" && <TokenFrequencyPanel {...actions} />}
        {view === "debugger" && <DebuggerPanel {...actions} />}
        {view === "prompt" && (recorded
          ? recordedInput
            ? <PromptPanel {...actions} architecture={primary.manifest.architecture} read={readRecordedPrompt}
              recorded={recordedInput} />
            : <Empty title="Exact recorded input unavailable"
              hint="This input needs verified retained IDs that fit the prompt inspector's 128-token limit. The recorded choice stays above." />
          : <PromptPanel key={promptGeneration} {...actions} architecture={primary.manifest.architecture} playbackDraft={promptDraft}
            onPlaybackDraftChange={rememberPrompt} onPlaybackDraftExpiry={expirePrompt} onStopPlayback={pausePlayback}
            playback={playback.activeFrame ? promptPlayback.current : undefined}
            initialView={stage === "layers" ? "attention" : stage === "embeddings" ? "activations" : "prediction"} />)}
        {view === "metrics" && <TrainingMeasurementsPanel run={run} step={primary.manifest.step}
          comparisonStep={comparison?.manifest.step} vocabSize={primary.manifest.architecture.vocab_size}
          parameters={primary.manifest.architecture.parameter_count} />}
        </div>
        </PlaybackReadinessContext.Provider>
      </Suspense>}
    {view === "embeddings" && projectionPair && <Suspense fallback={<Loading label="Opening embedding maps" />}>
      <div hidden={!canInspectSave}>
        <MicroscopeSelectionContext.Provider value={projectionPair}>
          <PlaybackReadinessContext.Provider value={reportPanel}>
            <EmbeddingsPanel {...actions} onReopen={recorded ? undefined : reopen}
              openTensorRow={openTensorRow} pinStep={pinStep} availableSteps={frameLabels}
              workspace={{ visit: projectionVisit, checking: !canInspectSave, invalid: Boolean(hasError),
                onFrames: setProjectionFrames, pause: playback.pause }} />
          </PlaybackReadinessContext.Provider>
        </MicroscopeSelectionContext.Provider>
      </div>
    </Suspense>}
    </div>
  </MicroscopeSelectionContext.Provider>;
}

function SelectedWorkspace(props: SelectedProps) {
  const [refused, setRefused] = useState(false);
  const locked = useAccessRequired();
  const generation = sessionGeneration();
  const authorise = useCallback(() => !accessRequired() && sessionGeneration() === generation, [generation]);
  const recorded = runPrivacyWarning(props.run);
  const warning = recorded ? {
    ...recorded,
    message: `This run uses the private dataset “${recorded.dataset_name}”. Any weights trained on it may retain parts of its writing.`,
  } : refused ? privateRefusal : undefined;
  const consent = usePrivateModelConsent(props.run.id, warning);
  const { requestedTensorRow, onClearTensorRow } = props;
  useEffect(() => {
    if (consent.blocked && requestedTensorRow) onClearTensorRow();
  }, [consent.blocked, onClearTensorRow, requestedTensorRow]);
  return <>
    {consent.notice}
    {locked ? <Empty title="Access required" hint="Unlock the lab to inspect a saved model." /> : consent.blocked ? props.view === undefined
      ? <ProcessDiagram stage={props.stage} onChange={props.onStage} />
      : <Empty title={props.view === "tensors" ? "Private saved tensors" : `Private ${viewLabels[props.view].toLowerCase()}`}
        hint={props.view === "tensors" ? "Confirm access above to inspect this model's saved arrays."
          : "Confirm access above to inspect this saved model."} />
      : <VerifiedWorkspace key={JSON.stringify([consent.scope, consent.confirmed, generation])} authorise={authorise} {...props}
        confirmed={consent.confirmed} onPrivateRefusal={setRefused} />}
  </>;
}

function RecordedWorkspace({ receipt, reopenComparison, ...props }: RecordedWorkspaceProps) {
  const client = useQueryClient();
  const authorise = useCallback(() => {
    if (!authoriseChatHandoff(receipt)) return false;
    const run = client.getQueryData<RunInfo[]>(readOnlyRunsQuery.queryKey)?.find(item => item.id === receipt.point.runId);
    if (!run || matchesRecordedChatConsent(receipt, run)) return true;
    revokeChatHandoff(receipt);
    return false;
  }, [client, receipt]);
  const revoke = useCallback(() => revokeChatHandoff(receipt), [receipt]);
  return <VerifiedWorkspace {...props} recorded={receipt} step={receipt.point.step} confirmed={receipt.consent.confirmed}
    authorise={authorise} onPrivateRefusal={revoke} comparisonChoice={props.compare} comparisonMatches={false} stage="predictions"
    onClearTensorRow={() => undefined} onStage={() => undefined} move={() => undefined} reopenSelection={reopenComparison} />;
}

export function MicroscopeScreen() {
  const [search] = useSearchParams();
  return search.has("reply") ? <RecordedMicroscope Workspace={RecordedWorkspace} /> : <SavedMicroscope />;
}

function SavedMicroscope() {
  const [search, setSearch] = useSearchParams();
  // Read once, before the address is completed: did the person ask for a saved step?
  const [saveToolsOpen, setSaveToolsOpen] = useState(() => search.has("step"));
  const location = useLocation();
  const navigationType = useNavigationType();
  const screenId = useId();
  const catalogue = useQuery(readOnlyRunsQuery);
  const previous = useRef<string | undefined>(undefined);
  const entryCount = useRef(0);
  const manualStep = useRef<((step: number) => void) | null>(null);
  const manualCompare = useRef<((compare: number | undefined) => void) | null>(null);
  const rowLink = useRef<TensorRowLink | undefined>(undefined);
  const [, updateRowLink] = useState(0);
  const asked = readMicroscopeRoute(search);
  // With no run in the address, open the newest GPT run with saved weights, as Explore
  // and Chat do, so a learner with a trained model never meets an empty-looking page.
  const newest = asked.runId === undefined && catalogue.data
    ? chooseRun(catalogue.data.filter(item => item.kind === "gpt"), null) : undefined;
  const requested = newest ? { ...asked, runId: newest.id } : asked;
  const run = catalogue.data?.find(item => item.id === requested.runId);
  const steps = run ? savedSteps(run) : [];
  // Record the newest available save as soon as one is chosen by default. Later
  // run events can add choices but cannot move the step the address now names.
  // The router applies that recorded address in a transition, so a run event can
  // render this history entry again before it arrives: keep the same default then.
  const defaultStep = useRef<{ key: string; runId: string; step: number } | undefined>(undefined);
  let latest = steps.at(-1);
  if (requested.step === undefined && requested.format === undefined && requested.runId !== undefined) {
    const held = defaultStep.current;
    if (held?.key === location.key && held.runId === requested.runId && steps.includes(held.step)) latest = held.step;
    else if (latest !== undefined) defaultStep.current = { key: location.key, runId: requested.runId, step: latest };
  }
  const step = requested.step ?? (requested.format === undefined ? latest : "invalid");
  const pinnedFormat = typeof step === "number" && requested.format !== "invalid" ? requested.format : undefined;
  const view = requested.view;
  const stageForView: Partial<Record<NonNullable<MicroscopeRoute["view"]>, StageId>> = {
    architecture: "layers", tensors: "update", targets: "loss", "token-frequencies": "tokeniser",
    embeddings: "embeddings", debugger: "gradients", prompt: "predictions", metrics: "loss",
  };
  const stage = requested.panel ?? (view && stageForView[view]) ?? "text";
  const current = search.toString();
  const selection = { ...requested, step };
  const canonical = microscopeSearch(selection).toString();
  const frameNavigation = (location.state as { savedFrame?: FrameNavigation } | null)?.savedFrame;
  const entry = frameNavigation?.entry ?? `${screenId}:${location.key}`;
  const previousPins = previous.current && navigationType !== "POP" ? frameHistory.find(previous.current) : undefined;
  const pinKeys = [selection.step, selection.compare].filter((value): value is number => typeof value === "number")
    .map(value => `${selection.runId}:${value}`);
  const pins = frameNavigation ? frameHistory.find(entry)
    : frameHistory.open(entry, new Map([...previousPins ?? []].filter(([key]) => pinKeys.includes(key))));
  const requestedTensorRow = view === "tensors" && requested.tensor === "tok_emb.weight"
    && rowLink.current?.source.run_id === run?.id && rowLink.current?.source.step === step
    ? rowLink.current : undefined;
  const clearTensorRow = useCallback(() => {
    rowLink.current = undefined;
    updateRowLink(version => version + 1);
  }, []);
  useEffect(() => {
    previous.current = entry;
    if (canonical !== current || (selection.runId && !frameNavigation)) {
      setSearch(canonical, { replace: true, state: { ...location.state, savedFrame: frameNavigation ?? { entry } } });
    }
  }, [canonical, current, entry, frameNavigation, location.state, selection.runId, setSearch]);
  useEffect(() => {
    if (!requestedTensorRow) rowLink.current = undefined;
  }, [current, requestedTensorRow]);

  function change(next: MicroscopeRoute, options: NavigationOptions = {}) {
    const wanted = [next.step, next.compare].filter((value): value is number => typeof value === "number")
      .map(value => `${next.runId}:${value}`);
    const inherited = new Map([...pins ?? []].filter(([key]) => wanted.includes(key)));
    const entry = `${screenId}:selection:${++entryCount.current}`;
    const reopens = options.reopen !== undefined && next.runId !== undefined
      ? { runId: next.runId, step: options.reopen } : undefined;
    const nextPins = frameHistory.open(entry, inherited, reopens);
    if (next.runId && options.frame?.revision) frameHistory.pin(nextPins, next.runId, options.frame.step, options.frame.revision);
    const oldFrame = frameNavigation?.frame;
    const keepFrame = next.runId === requested.runId && next.step === oldFrame?.step && options.reopen !== next.step;
    const frame = options.frame ?? (keepFrame ? oldFrame : undefined);
    setSearch(microscopeSearch(next), { replace: options.replace, state: { savedFrame: { entry, frame, position: options.position } } });
    return entry;
  }
  // A stage is another view of the same verified save, so it stays in this history
  // entry's frame: a new entry would read the save again, and the server refuses a
  // read while an earlier one (say from a quick key press) is still running.
  const onStage = (panel: StageId) => setSearch(microscopeSearch({ ...selection, panel }),
    { state: { ...location.state, savedFrame: frameNavigation ?? { entry } } });
  // A mode is another way to read the same verified save: it keeps this entry's frame, as a
  // stage does, and replaces the entry rather than adding one, as the Tiny laboratory's does.
  const onMode = (mode: AddressMode) => setSearch(microscopeSearch({ ...selection, mode }),
    { replace: true, state: { ...location.state, savedFrame: frameNavigation ?? { entry } } });
  const moveStep = (next: number, options?: NavigationOptions) =>
    change({ ...selection, step: next, format: next === step ? selection.format : undefined }, options);
  function openTensorRow(source: EmbeddingSource, row: number) {
    if (source.run_id !== run?.id || !steps.includes(source.step) || !Number.isSafeInteger(row) || row < 0) return;
    // The numerical row link is held in this workspace only, outside navigation history.
    rowLink.current = { source, row };
    change({ runId: source.run_id, step: source.step, format: source.format, view: "tensors", tensor: "tok_emb.weight" }, {
      frame: { step: source.step, revision: source.revision, format: source.format },
    });
  }
  const compare = selection.compare;
  const canCompare = typeof compare === "number" && steps.includes(compare) && compare !== step;
  const comparisonMatches = typeof compare === "number" && compare === step && steps.includes(compare);
  const comparisonUnavailable = compare !== undefined && !canCompare && !comparisonMatches;
  const canOpen = run?.kind === "gpt" && requested.format !== "invalid" && typeof step === "number" && steps.includes(step) &&
    !archiveOffline(run) && !run.checkpoint_operation_pending;
  return <Page title={TITLE} lede={LEDE}>
      <p><Link to="/learn/follow">Follow one example through the model</Link> · See why each stage exists, using the same saved inputs.</p>
    {catalogue.isPending ? <Loading label="Loading training runs" /> : catalogue.isError
      ? <ErrorState error={catalogue.error} retry={() => void catalogue.refetch()} />
      : <>
        {!!catalogue.data.length && <ChooseModel runs={catalogue.data} steps={steps} selection={selection} onChange={change}
          onStep={next => {
            if (manualStep.current) manualStep.current(next);
            else moveStep(next);
          }}
          onCompare={next => {
            if (manualCompare.current) manualCompare.current(next);
            else change({ ...selection, compare: next });
          }} />}
        {/* A view opens in its own mode (Inspect for a view, Learn for the stages), as it did before the mode was kept. */}
        <MicroscopeViewIndex view={view} searchFor={target => microscopeSearch({ ...selection, view: target, mode: undefined }).toString()} />
        <p className="microscope-here" aria-live="polite">
          You are in <strong>{view ? viewLabels[view] : "Model stages"}</strong>
          {run && typeof step === "number" && steps.includes(step) ? <> for run <code>{shortId(run.id)}</code> at saved step {step}</> : null}.
        </p>
        <p className="microscope-view-blurb">{viewBlurbs[view ?? "stages"]}</p>
        {canOpen ? <>
          {comparisonUnavailable && <Empty title="Requested comparison unavailable"
            hint="Clear this comparison, or choose another saved step when one is available." />}
          {pins ? <SelectedWorkspace key={run.id} run={run} step={step} pinnedFormat={pinnedFormat} compare={canCompare ? compare : undefined} comparisonChoice={compare}
            comparisonUnavailable={comparisonUnavailable} stage={stage} view={view} mode={requested.mode} onMode={onMode}
            requestedTensor={requested.tensor}
            onStage={onStage} pins={pins} requestedTensorRow={requestedTensorRow} onClearTensorRow={clearTensorRow}
            openTensorRow={openTensorRow} entry={entry} frameNavigation={frameNavigation} comparisonMatches={comparisonMatches}
            manualStep={manualStep} move={moveStep} manualCompare={manualCompare}
            moveCompare={next => change({ ...selection, compare: next })} saveTools={{ open: saveToolsOpen, setOpen: setSaveToolsOpen }}
            reopenSelection={step => change(selection, { reopen: step })} />
            : <Empty title="Saved history entry expired" hint="Reopen this step to check the currently available file."
              action={<Explained action="microscope.saved.reopen">
                {control => <button {...control} className="button button--small" type="button" onClick={() => change(selection, { reopen: step })}>
                  {`Reopen step ${step}`}</button>}
              </Explained>} />}
        </> : <>
          {run ? <OffOrMissing run={run} selection={selection} steps={steps} refresh={() => void catalogue.refetch()} />
            : requested.runId ? <Empty title="Requested run unavailable" hint="Choose a run from the list, or train a new model."
              action={<Link to="/train">Train a model</Link>} />
              : <NoModel hasRuns={catalogue.data.length > 0} />}
          {requested.runId && view === undefined && <ProcessDiagram stage={stage} onChange={onStage} />}
        </>}
      </>}
  </Page>;
}
