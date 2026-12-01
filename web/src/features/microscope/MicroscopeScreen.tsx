import { useQuery } from "@tanstack/react-query";
import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router";
import { ApiError } from "../../api/client";
import { readOnlyRunsQuery } from "../../api/queries";
import type { PrivateModelWarning, RunInfo } from "../../api/types";
import { Page } from "../../components/Page";
import { runPrivacyWarning, usePrivateModelConsent } from "../../components/PrivateModelConsent";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { inspectEncoderPath } from "../embeddings/scratchLinks";
import { savedSteps } from "../explore/state";
import { RUN_STATUS_LABELS, shortId } from "../runs/queries";
import { archiveOffline } from "../storage/ArchiveNotice";
import type { SavedSource as EmbeddingSource } from "./embeddings/embeddingsApi";
import { observeStep } from "./modelState";
import { microscopeSearch, microscopeViews, readMicroscopeRoute, type MicroscopeRoute, type StageId } from "./paths";
import { ProcessDiagram } from "./ProcessDiagram";
import { SavedComparison, SavedSources, SavedState } from "./SavedState";
import { MicroscopeSelectionContext } from "./selection";
import { stepTitle } from "./stepLabels";
import { useSavedObservations, type RevisionPins } from "./useSavedObservations";
import { TensorPanel } from "./tensors/TensorPanel";
import "./microscope.css";

const TITLE = "Model microscope";
const LEDE = "Open one saved model and follow what happens from text to a weight update.";
const viewLabels = {
  architecture: "Architecture", tensors: "Saved tensors", targets: "Training data and targets",
  "token-frequencies": "Token frequencies", embeddings: "Embedding maps", debugger: "Training debugger",
  prompt: "Prompt inspector", metrics: "Training measurements",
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

function ChooseModel({ runs, steps, selection, onChange }: {
  runs: RunInfo[];
  steps: number[];
  selection: MicroscopeRoute;
  onChange: (selection: MicroscopeRoute) => void;
}) {
  const run = runs.find(entry => entry.id === selection.runId);
  const { runId, step, compare } = selection;
  const validStep = typeof step === "number" && steps.includes(step);
  const validComparison = typeof compare === "number" && steps.includes(compare) && compare !== step;
  return <div className="microscope-selectors" role="group" aria-label="Choose saved weights">
    <label className="field">
      <span className="field__label">Training run</span>
      <select className="field__input" value={runId ?? ""} onChange={event => onChange({
        runId: event.target.value || undefined, panel: selection.panel, view: selection.view,
      })}>
        <option value="">Choose a training run</option>
        {runId && !run && <option value={runId} disabled>Requested run unavailable</option>}
        {runs.map(entry => <option key={entry.id} value={entry.id}>
          {shortId(entry.id)} · {entry.kind === "gpt" ? "GPT" : entry.kind === "embedding" ? "Scratch encoder" : entry.kind} · {RUN_STATUS_LABELS[entry.status]}
        </option>)}
      </select>
    </label>
    {run && run.kind === "gpt" && <>
      <label className="field">
        <span className="field__label">Saved step</span>
        <select className="field__input" value={step ?? ""} disabled={steps.length === 0}
          onChange={event => {
            const next = Number(event.target.value);
            onChange({ ...selection, step: next, compare: next === compare ? undefined : compare });
          }}>
          {!validStep && <option value={step ?? ""} disabled>{step === undefined ? "Waiting for a save" : "Requested step unavailable"}</option>}
          {steps.map(saved => <option key={saved} value={saved}>{stepTitle(run, saved)}</option>)}
        </select>
      </label>
      <label className="field">
        <span className="field__label">Compare with</span>
        <select className="field__input" value={compare ?? ""} disabled={compare === undefined && (!validStep || steps.length < 2)}
          onChange={event => onChange({ ...selection, compare: event.target.value === "" ? undefined : Number(event.target.value) })}>
          <option value="">No comparison</option>
          {compare !== undefined && !validComparison && <option value={compare} disabled>Requested comparison unavailable</option>}
          {steps.filter(saved => saved !== step).map(saved => <option key={saved} value={saved}>{stepTitle(run, saved)}</option>)}
        </select>
      </label>
    </>}
  </div>;
}

function NoModel({ hasRuns }: { hasRuns: boolean }) {
  return <section className="microscope-empty">
    <div>
      <h2>{hasRuns ? "Choose a saved model" : "No saved model yet"}</h2>
      <p>{hasRuns ? "Pick a run above. A saved step is a copy of the weights at one moment in training."
        : "A saved step is a copy of the weights at one moment in training. To see the starting numbers, keep Save starting weights on when you train."}</p>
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
  if (run.kind !== "gpt") return <Empty title={run.kind === "embedding" ? "This model has its own inspector" : "This model kind is unavailable here"}
    hint="The model microscope reads saved GPT weights. Choose a GPT run to use its lessons with a saved model."
    action={run.kind === "embedding" ? <Link to={inspectEncoderPath(run.id, typeof step === "number" ? step : steps.at(-1))}>Inspect the scratch encoder</Link> : openRun} />;
  if (archiveOffline(run)) return <Empty title="Saved weights disconnected"
    hint="Reconnect the recorded storage to open this run's saved steps."
    action={<Link to="/storage">Open Storage</Link>} />;
  if (run.checkpoint_operation_pending) return <Empty title="A saved-weights operation is pending"
    hint="Open Runs to check the pending operation before opening a saved step here." action={openRun} />;
  if (step !== undefined) return <Empty title="Requested step unavailable"
    hint="The requested step does not name a saved checkpoint or snapshot for this run. Choose a different saved step or refresh the list."
    action={<button className="button button--small" type="button" onClick={refresh}>Refresh saved steps</button>} />;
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
  reopen: (step: number) => void;
}) {
  const needsReopen = error instanceof ApiError && REOPEN_CODES.has(error.code);
  return <div>
    <ErrorState error={error} retry={needsReopen ? undefined : retry} />
    {needsReopen && <div className="microscope-reopen">
      <p>Reopen this step to check the currently available file, or choose a different save.</p>
      <button className="button button--small" type="button" onClick={() => reopen(step)}>Reopen step {step}</button>
    </div>}
  </div>;
}

type TensorRowLink = Readonly<{ source: EmbeddingSource; row: number }>;

interface SelectedProps {
  run: RunInfo;
  step: number;
  compare?: number;
  comparisonUnavailable: boolean;
  stage: StageId;
  view: MicroscopeRoute["view"];
  requestedTensor?: string;
  requestedTensorRow?: TensorRowLink;
  onClearTensorRow: () => void;
  openTensorRow: (source: EmbeddingSource, row: number) => void;
  onStage: (stage: StageId) => void;
  pins: RevisionPins;
}

function VerifiedWorkspace({ run, step, compare, comparisonUnavailable, stage, view, requestedTensor,
  requestedTensorRow, openTensorRow, onStage, pins, confirmed, onPrivateRefusal }: SelectedProps & {
  confirmed: boolean;
  onPrivateRefusal: (value: boolean) => void;
}) {
  const { progress, verifyAgain, reopen } = useSavedObservations({
    runId: run.id, step, compare, confirmPrivate: confirmed, pins, onPrivateRefusal,
  });
  const primaryResult = progress?.primary;
  const comparisonResult = progress?.comparison;
  const primary = primaryResult && "observation" in primaryResult ? primaryResult.observation : undefined;
  const comparison = comparisonResult && "observation" in comparisonResult ? comparisonResult.observation : undefined;
  const checkingComparison = primary !== undefined && compare !== undefined && comparisonResult === undefined;
  const selection = primary ? Object.freeze({ primary: primary.selection, comparison: comparison?.selection }) : null;
  const canInspectSave = !comparisonUnavailable && primary && (compare === undefined || comparison);
  const actions = { onReopen: reopen, onPrivateRefusal };
  const linkedRow = requestedTensorRow?.source.revision === primary?.selection.revision ? requestedTensorRow?.row : undefined;

  async function pinStep(selectedStep: number, signal: AbortSignal) {
    const key = `${run.id}:${selectedStep}`;
    const observed = await observeStep(run.id, selectedStep, confirmed, pins.get(key), signal);
    signal.throwIfAborted();
    pins.set(key, observed.selection.revision);
    return observed.selection;
  }
  const architecturePath = canInspectSave && stage === "layers"
    ? `/microscope?${microscopeSearch({ runId: run.id, step, compare, panel: stage, view: "architecture" })}` : undefined;
  const frequencyPath = canInspectSave && stage === "tokeniser"
    ? `/microscope?${microscopeSearch({ runId: run.id, step, compare, panel: stage, view: "token-frequencies" })}` : undefined;
  const promptLabel = promptStages[stage as keyof typeof promptStages];
  const promptLink = canInspectSave && promptLabel ? {
    label: promptLabel,
    path: `/microscope?${microscopeSearch({ runId: run.id, step, compare, panel: stage, view: "prompt" })}`,
  } : undefined;
  return <MicroscopeSelectionContext.Provider value={selection}>
    {!progress && <Loading label="Checking selected saved step" />}
    {primaryResult && "error" in primaryResult &&
      <ObservationError error={primaryResult.error} step={step} retry={verifyAgain} reopen={reopen} />}
    {primary && <SavedState run={run} manifest={primary.manifest} onRefresh={checkingComparison || view ? undefined : verifyAgain} />}
    {checkingComparison && <Loading label="Checking comparison step" />}
    {compare !== undefined && comparisonResult && "error" in comparisonResult && <>
      <h2 className="microscope-comparison-error">Could not verify comparison step {compare}</h2>
      <ObservationError error={comparisonResult.error} step={compare} retry={verifyAgain} reopen={reopen} />
    </>}
    {view === undefined
      ? <>
        <ProcessDiagram stage={stage} onChange={onStage} manifest={primary?.manifest} run={run}
          architecturePath={architecturePath} frequencyPath={frequencyPath} promptLink={promptLink} />
        {primary && comparison && <SavedComparison run={run} primary={primary.manifest} comparison={comparison.manifest} />}
        {primary && <SavedSources key={primary.selection.revision} primary={primary} comparison={comparison} />}
      </>
      : canInspectSave && <Suspense fallback={<Loading label={`Opening ${viewLabels[view].toLowerCase()}`} />}>
        {view === "tensors" && (requestedTensorRow && linkedRow === undefined
          ? <Empty title="Requested tensor row unavailable" hint="Return to the embedding map to choose a verified saved row." />
          : <TensorPanel {...actions} requestedTensor={requestedTensor} requestedRow={linkedRow} />)}
        {view === "architecture" && <ArchitecturePanel {...actions} />}
        {view === "targets" && <TargetPanel {...actions} />}
        {view === "token-frequencies" && <TokenFrequencyPanel {...actions} />}
        {view === "embeddings" && <EmbeddingsPanel {...actions} openTensorRow={openTensorRow} pinStep={pinStep}
          availableSteps={savedSteps(run).map(saved => ({ step: saved, label: stepTitle(run, saved) }))} />}
        {view === "debugger" && <DebuggerPanel {...actions} />}
        {view === "prompt" && <PromptPanel {...actions} architecture={primary.manifest.architecture}
          initialView={stage === "layers" ? "attention" : stage === "embeddings" ? "activations" : "prediction"} />}
        {view === "metrics" && <TrainingMeasurementsPanel run={run} step={primary.manifest.step}
          comparisonStep={comparison?.manifest.step} vocabSize={primary.manifest.architecture.vocab_size} />}
      </Suspense>}
  </MicroscopeSelectionContext.Provider>;
}

function SelectedWorkspace(props: SelectedProps) {
  const [refused, setRefused] = useState(false);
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
    {consent.blocked ? props.view === undefined
      ? <ProcessDiagram stage={props.stage} onChange={props.onStage} />
      : <Empty title={props.view === "tensors" ? "Private saved tensors" : `Private ${viewLabels[props.view].toLowerCase()}`}
        hint={props.view === "tensors" ? "Confirm access above to inspect this model's saved arrays."
          : "Confirm access above to inspect this saved model."} />
      : <VerifiedWorkspace key={JSON.stringify([props.step, props.compare, consent.scope, consent.confirmed])} {...props}
        confirmed={consent.confirmed} onPrivateRefusal={setRefused} />}
  </>;
}

export function MicroscopeScreen() {
  const [search, setSearch] = useSearchParams();
  const catalogue = useQuery(readOnlyRunsQuery);
  const [pins] = useState<RevisionPins>(() => new Map());
  const rowLink = useRef<TensorRowLink | undefined>(undefined);
  const [, updateRowLink] = useState(0);
  const requested = readMicroscopeRoute(search);
  const run = catalogue.data?.find(item => item.id === requested.runId);
  const steps = run ? savedSteps(run) : [];
  // Record the newest available save as soon as one is chosen by default. Later
  // run events can add choices but cannot move the step the address now names.
  const step = requested.step ?? steps.at(-1);
  const stage = requested.panel ?? "text";
  const view = requested.view;
  const current = search.toString();
  const selection = { ...requested, step };
  const canonical = microscopeSearch(selection).toString();
  const requestedTensorRow = view === "tensors" && requested.tensor === "tok_emb.weight"
    && rowLink.current?.source.run_id === run?.id && rowLink.current?.source.step === step
    ? rowLink.current : undefined;
  const clearTensorRow = useCallback(() => {
    rowLink.current = undefined;
    updateRowLink(version => version + 1);
  }, []);
  useEffect(() => {
    if (canonical !== current) setSearch(canonical, { replace: true });
  }, [canonical, current, setSearch]);
  useEffect(() => {
    if (!requestedTensorRow) rowLink.current = undefined;
  }, [current, requestedTensorRow]);

  const change = (next: MicroscopeRoute) => setSearch(microscopeSearch(next));
  const onStage = (panel: StageId) => change({ ...selection, panel });
  function openTensorRow(source: EmbeddingSource, row: number) {
    if (source.run_id !== run?.id || !steps.includes(source.step) || !Number.isSafeInteger(row) || row < 0) return;
    // The numerical row link is held in this workspace only, outside navigation history.
    pins.set(`${source.run_id}:${source.step}`, source.revision);
    rowLink.current = { source, row };
    change({ runId: source.run_id, step: source.step, view: "tensors", tensor: "tok_emb.weight" });
  }
  const compare = selection.compare;
  const canCompare = typeof compare === "number" && steps.includes(compare) && compare !== step;
  const comparisonUnavailable = compare !== undefined && !canCompare;
  const canOpen = run?.kind === "gpt" && typeof step === "number" && steps.includes(step) &&
    !archiveOffline(run) && !run.checkpoint_operation_pending;
  return <Page title={TITLE} lede={LEDE}>
    {catalogue.isPending ? <Loading label="Loading training runs" /> : catalogue.isError
      ? <ErrorState error={catalogue.error} retry={() => void catalogue.refetch()} />
      : <>
        {!!catalogue.data.length && <ChooseModel runs={catalogue.data} steps={steps} selection={selection} onChange={change} />}
        <nav className="microscope-views" aria-label="Microscope views">
          {[undefined, ...microscopeViews].map(target => <Link className="button" key={target ?? "stages"}
            to={{ search: microscopeSearch({ ...selection, view: target }).toString() }}
            aria-current={view === target ? "page" : undefined}>{target ? viewLabels[target] : "Model stages"}</Link>)}
        </nav>
        {canOpen ? <>
          {comparisonUnavailable && <Empty title="Requested comparison unavailable"
            hint="Clear this comparison, or choose another saved step when one is available." />}
          <SelectedWorkspace key={run.id} run={run} step={step} compare={canCompare ? compare : undefined}
            comparisonUnavailable={comparisonUnavailable} stage={stage} view={view} requestedTensor={requested.tensor}
            onStage={onStage} pins={pins} requestedTensorRow={requestedTensorRow} onClearTensorRow={clearTensorRow}
            openTensorRow={openTensorRow} />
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
