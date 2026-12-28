import { FeedForwardDiagram } from "./FeedForwardDiagram";
import { createContext, useContext, useEffect, useId, useLayoutEffect, useRef, useState, type RefObject } from "react";
import { Explained } from "../../../components/ControlHelp";
import { Link, useSearchParams } from "react-router";
import { ApiError } from "../../../api/client";
import { ContextHelp } from "../../../components/ContextHelp";
import { Empty, ErrorState, Loading } from "../../../components/StateViews";
import { formatCount } from "../../../components/format";
import { readChatHandoffKey } from "../../chat/chatHandoff";
import { guideHref } from "../../../content/guideSlugs";
import { microscopeSearch, type StageId } from "../paths";
import { canReadSavedEvidence, useMicroscopeSelection, type MicroscopeSelectionPair } from "../selection";
import { usePlaybackReadiness } from "../timeline/readiness";
import type { SavedArchitecture } from "../modelState";
import type { PromptPlaybackDraft } from "../prompt/PromptPanel";
import type { PromptObservation, SavedWeightCell } from "../prompt/promptApi";
import { readCatalogue, type CatalogueRead } from "../tensors/tensorApi";
import { OperationPanel, type OperationDraft, type RecordedOperation } from "./OperationPanel";
import { operationChoices } from "./operations";
import { homeCamera, type Camera } from "../embeddings/plotCamera";
import { ArchitectureSpatialMap } from "./ArchitectureSpatialMap";
import { ArchitectureMap } from "./ArchitectureMap";
import { architecturePath, buildArchitecture, type ArchitectureModel, type ArchitectureNode, type ArchitectureTensor } from "./architectureModel";
import "./architecture.css";

const reopening = new Set([
  "checkpoint_changed", "checkpoint_not_found", "checkpoint_revision_unavailable", "tensor_identity_mismatch",
]);

export type ComponentInspection = { kind: "prediction" | "attention" | "activations"; layer: number; head: number };
interface ComponentTrail {
  selected?: string;
  resumeFocus?: RefObject<boolean>;
  diagram?: RefObject<{ mode: 2 | 3; camera: Camera } | undefined>;
  prompt?: PromptPlaybackDraft;
  operation?: RefObject<OperationDraft | undefined>;
  operationDeadline?: (deadline: number) => void;
  recorded?: RecordedOperation;
  retained?: (receipt: PromptObservation, expires: number, text: string) => void;
  openWeight?: (cell: SavedWeightCell, expires: number) => void;
  catalogue?: RefObject<CatalogueRead | undefined>;
  select?: (node: string) => void;
  inspect?: (choice: ComponentInspection) => void;
  opened?: ReadonlySet<string>;
  setOpened?: (node: string, open: boolean) => void;
}
const ComponentTrailContext = createContext<ComponentTrail>({});
interface Actions {
  trail?: ComponentTrail;
  onReopen: (step: number) => void;
  onPrivateRefusal: (refused: true) => void;
}

const stateLabels = { off: "Off", "pass-through": "Pass-through", unused: "Stored but unused" };
const exploreLabels = {
  tokens: "See input tokens in Explore",
  embeddings: "Calculate embeddings in Explore",
  attention: "Calculate attention in Explore",
  layers: "Calculate hidden rows in Explore",
  odds: "Calculate scores in Explore",
} as const;

function TensorReference({ entry, pair }: { entry: ArchitectureTensor; pair: MicroscopeSelectionPair }) {
  const [address] = useSearchParams();
  const reply = readChatHandoffKey(address);
  const { nativeName, tensor, shared } = entry;
  const search = microscopeSearch({
    runId: pair.primary.runId, step: pair.primary.step, format: pair.primary.format, compare: pair.comparison?.step, view: "tensors", tensor: tensor.name, reply,
  });
  return <li className="architecture-array">
    <details>
      <summary><code>{nativeName}</code></summary>
      <div className="architecture-array__metadata">
        {nativeName !== tensor.name ? <small>Alias for <code>{tensor.name}</code></small>
          : tensor.aliases.length > 0 && <small>Shared with <code>{tensor.aliases.join(", ")}</code></small>}
        <span>{tensor.shape.join(" × ")} · {tensor.dtype}</span>
        <span>{formatCount(tensor.elements)} values · {formatCount(tensor.payload_bytes)} bytes{shared && " in the shared array"}</span>
      </div>
    </details>
    <Link to={`/microscope?${search}`} replace={reply !== null}>Open {tensor.name} in Saved tensors</Link>
  </li>;
}

function Component({ node, pair, base, build, actions }: {
  node: ArchitectureNode; pair: MicroscopeSelectionPair; base: string; build: SavedArchitecture; actions: Actions;
}) {
  const trail = useContext(ComponentTrailContext);
  const id = `${base}-${node.id}`;
  const open = trail.opened?.has(node.id) ?? false;
  const { runId, step, format } = pair.primary;
  const [address] = useSearchParams();
  const example = address.has("reply") ? undefined : node.explore;
  const examplePath = example && `/explore?${new URLSearchParams({ run: runId, step: String(step), panel: example })}`;
  const block = /^block-(\d+)/.exec(node.id);
  const head = /-head-(\d+)$/.exec(node.id);
  const attention = !!head || /-(attention|qkv|mask|heads|attn-out)$/.test(node.id);
  const stage: StageId = block ? "layers" : node.id === "output" ? "predictions" : node.id === "input" ? "ids" : "embeddings";
  const promptPath = microscopeSearch({ runId, step, format, compare: pair.comparison?.step, panel: stage, view: "prompt" });
  const kind = attention ? "attention" : stage === "layers" || stage === "embeddings" ? "activations" : "prediction";
  return <details className="architecture-component" open={open} onToggle={event => {
    if (event.target === event.currentTarget && event.currentTarget.open !== open) {
      trail.setOpened?.(node.id, event.currentTarget.open);
    }
  }}>
    <summary id={id} onClick={() => { if (!open) trail.select?.(node.id); }}>
      {node.title}
      {node.state !== "active" && <small>{stateLabels[node.state]}</small>}
    </summary>
    {open && <div className="architecture-component__content">
      <p>{node.what}</p>
      <dl className="architecture-component__facts">
        <div><dt>Why it matters</dt><dd>{node.why}</dd></div>
        <div><dt>Input</dt><dd>{node.input}</dd></div>
        <div><dt>Output</dt><dd>{node.output}</dd></div>
        <div><dt>What changes</dt><dd>{node.changes}</dd></div>
        <div><dt>Unique parameters</dt><dd>{formatCount(node.total.parameters)}</dd></div>
        <div><dt>Unique weight data</dt><dd>{formatCount(node.total.bytes)} bytes</dd></div>
      </dl>
      {/-feed-forward$/.test(node.id) && node.state === "active" && <FeedForwardDiagram node={node} build={build} />}
      {trail.selected === node.id && operationChoices(node.id).operations.length > 0 &&
        <OperationPanel node={node.id} build={build} pair={pair} draft={trail.operation}
          prompt={trail.prompt} recorded={trail.recorded} onDeadline={trail.operationDeadline} onRetain={trail.retained}
          onOpenWeight={trail.openWeight} onReopen={actions.onReopen} onPrivateRefusal={actions.onPrivateRefusal} />}
      {node.headRows && <div className="architecture-component__coordinates">
        <strong>Coordinates in the joint projection</strong>
        <p>These zero-based rows in the weight matrix and matching indices in the bias vector belong to this head.</p>
        <ul>
          {node.headRows.map(([first, last], index) => <li key={first}>
            {["Query", "Key", "Value"][index]} {first}–{last}
          </li>)}
        </ul>
      </div>}
      {node.tensors.length > 0 && <ul className="architecture-arrays" aria-label="Saved arrays">
        {node.tensors.map(entry => <TensorReference key={entry.nativeName} entry={entry} pair={pair} />)}
      </ul>}
      {!address.has("reply") && (example || block || node.id === "token" || node.id === "position") && node.state !== "off" &&
        <p><Link to={`/microscope?${promptPath}`} onClick={event => {
          if (!event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey) {
            trail.select?.(node.id);
            trail.inspect?.({ kind, layer: Number(block?.[1] ?? 0), head: Number(head?.[1] ?? 0) });
          }
        }}>Inspect this component with a prompt</Link></p>}
      {example && examplePath && <p><Link to={examplePath}>{exploreLabels[example]}</Link>. Explore reads the currently available file for step {step} independently.</p>}
      {!address.has("reply") && /^block-\d+$/.test(node.id) && node.state === "active" &&
        <p>To test whether an answer depends on what this layer writes, copy its vectors from one prompt’s run into another’s on{" "}
          <Link to={`/intervene?${new URLSearchParams({ run: runId, step: String(step) })}`}>Swap one activation</Link>.</p>}
      {node.children.length > 0 && <div className="architecture-components architecture-components--nested">
        {node.children.map(child => <Component key={child.id} base={base} node={child} pair={pair} build={build} actions={actions} />)}
      </div>}
    </div>}
  </details>;
}

/**
 * Whether focus is where closing the dialog left it: lost (on the page itself), still
 * in the closed dialog, or on `restored`, the element that had focus before it opened,
 * which the browser returns focus to. Anywhere else, the person has moved it since.
 */
function focusLeftBehind(dialog: HTMLDialogElement | null, restored: Element | null) {
  const active = document.activeElement;
  return !active || active === document.body || active === restored || !!dialog?.contains(active);
}

function Architecture({ model, pair, actions }: { model: ArchitectureModel; pair: MicroscopeSelectionPair; actions: Actions }) {
  const base = useId();
  const trail = useContext(ComponentTrailContext);
  const expanded = useRef<HTMLDialogElement>(null);
  const opener = useRef<HTMLButtonElement | null>(null);
  const focusedBeforeOpening = useRef<Element | null>(null);
  const revealOnClose = useRef<string | undefined>(undefined);
  const [showDialog, setShowDialog] = useState(false);
  const diagramDraft = trail.diagram;
  const [diagram, setDiagram] = useState(() => diagramDraft?.current ?? { mode: 2 as 2 | 3, camera: homeCamera });
  const { mode, camera } = diagram;
  function moveDiagram(next: typeof diagram) {
    if (diagramDraft) diagramDraft.current = next;
    setDiagram(next);
  }
  const [selected, setSelected] = useState(trail.selected);
  const [opened, changeOpened] = useState(() =>
    new Set(trail.selected ? architecturePath(model.nodes, trail.selected).map(node => node.id) : []));
  const [focus, requestFocus] = useState(() => trail.resumeFocus?.current && trail.selected ? { id: trail.selected } : undefined);
  const { shape, total } = model;
  const { resumeFocus } = trail;

  function select(id: string) {
    setSelected(id);
    trail.select?.(id);
  }

  function setOpened(id: string, open: boolean) {
    changeOpened(current => {
      if (current.has(id) === open) return current;
      const next = new Set(current);
      if (open) next.add(id);
      else next.delete(id);
      return next;
    });
  }

  function showComponent(id: string) {
    const path = architecturePath(model.nodes, id);
    if (!path.length) return;
    select(id);
    changeOpened(current => new Set([...current, ...path.map(node => node.id)]));
    requestFocus({ id });
  }

  useLayoutEffect(() => {
    if (focus) {
      document.getElementById(`${base}-${focus.id}`)?.focus();
      if (resumeFocus) resumeFocus.current = false;
    }
  }, [base, focus, resumeFocus]);

  function expand(trigger: HTMLButtonElement) {
    opener.current = trigger;
    focusedBeforeOpening.current = document.activeElement;
    expanded.current?.showModal();
    setShowDialog(true);
  }

  function close() {
    expanded.current?.close();
  }

  function onClose() {
    setShowDialog(false);
    if (revealOnClose.current) showComponent(revealOnClose.current);
    // The close event is a queued task: the browser has already returned focus, and the
    // person may have moved it on before this runs. Bring it to Expand map only where
    // closing left it, never back from where they moved it.
    else if (focusLeftBehind(expanded.current, focusedBeforeOpening.current)) opener.current?.focus();
    focusedBeforeOpening.current = null;
    revealOnClose.current = undefined;
  }

  function renderMap(expandMap: boolean) {
    const onSelect = expandMap ? showComponent : (id: string) => { revealOnClose.current = id; close(); };
    const options = expandMap ? { onExpand: expand } : {};
    return <>
      <div className="architecture-map__tools" role="group" aria-label="Architecture view">
        {([2, 3] as const).map(value => <button key={value} className="button button--small" type="button" data-no-explain="view"
          aria-pressed={mode === value} onClick={() => moveDiagram({ mode: value, camera })}>{value}D view</button>)}
      </div>
      {mode === 3
        ? <ArchitectureSpatialMap model={model} selected={selected} camera={camera} onCamera={camera => moveDiagram({ mode, camera })} onSelect={onSelect} {...options} />
        : <ArchitectureMap model={model} selected={selected} onSelect={onSelect} {...options} />}
    </>;
  }

  return <>
    <dl className="architecture-metrics">
      <div><dt>Transformer layers</dt><dd>{shape.n_layer}</dd></div>
      <div><dt>Heads per layer</dt><dd>{shape.n_head}</dd></div>
      <div><dt>Values per token</dt><dd>{shape.n_embd}</dd></div>
      <div>
        <dt className="context-help-row">
          <span>Unique parameters</span>
          <ContextHelp term="unique parameters"><p>Parameters are the numbers training can adjust. A shared array counts once, even when different parts use it. Use this count to compare the number of adjustable values in different builds.</p></ContextHelp>
        </dt>
        <dd>{formatCount(total.parameters)}</dd>
      </div>
      <div>
        <dt className="context-help-row">
          <span>Weight data</span>
          <ContextHelp term="weight data"><p>The saved arrays use four bytes per parameter. This measures the space for the learned values alone. The full file also holds settings, and running the model needs additional memory.</p></ContextHelp>
        </dt>
        <dd>{formatCount(total.bytes)} bytes</dd>
      </div>
    </dl>
    {pair.comparison && <p>Saved steps {pair.primary.step} and {pair.comparison.step} use this build. Open a tensor to compare its values.</p>}
    {renderMap(true)}
    <dialog ref={expanded} className="architecture-dialog" aria-labelledby={`${base}-map-title`} onClose={onClose}>
      {showDialog && <>
        <div className="architecture-dialog__header">
          <h3 id={`${base}-map-title`}>Expanded architecture map</h3>
          <button className="button" type="button" data-no-explain="disclosure" onClick={close} autoFocus>Close map</button>
        </div>
        {renderMap(false)}
      </>}
    </dialog>
    <div className="architecture-components">
      <h3>Components</h3>
      <p>Open any component to see its connections, sizes and saved arrays.</p>
      <div className="architecture-components__list">
        <ComponentTrailContext.Provider value={{ ...trail, selected, select, opened, setOpened }}>
          {model.nodes.map(node => <Component key={node.id} base={base} node={node} pair={pair} build={shape} actions={actions} />)}
        </ComponentTrailContext.Provider>
      </div>
    </div>
    <details className="architecture-help">
      <summary>How to read this build</summary>
      <p>Each dimension describes a complete input without a cache. B is the number of sequences. T is the number of tokens in each sequence, up to {shape.block_size}. Each array shape gives the number of positions along each of its axes.</p>
      <p>The model uses the same structure before training, during training and at inference. Training can change the weights. Inference uses those saved weights to calculate temporary values for a new input.</p>
      <p>Weight data counts each stored array once. The saved file also holds settings and can contain training state. Temporary values use additional memory when the model runs.</p>
      <ul>
        <li><Link to="/guides/source/server/modellab/model/gpt.py">Read the GPT model code</Link></li>
        <li><Link to={guideHref("docs/concepts/parameters.md")}>Read the parameter lesson</Link></li>
        <li><Link to={guideHref("docs/inspect-model-numbers.md")}>Inspect the architecture and saved numbers from the terminal</Link></li>
      </ul>
    </details>
  </>;
}

function VerifiedArchitecture({ pair, onReopen, onPrivateRefusal }: Actions & { pair: MicroscopeSelectionPair }) {
  const [address] = useSearchParams();
  const [attempt, setAttempt] = useState(0);
  const { catalogue: cached } = useContext(ComponentTrailContext);
  const [result, setResult] = useState<{ model: ArchitectureModel } | { error: unknown }>();
  const { runId, step, revision, format, confirmPrivate } = pair.primary;
  const { authorise } = pair;
  usePlaybackReadiness(!result ? "pending" : "error" in result ? "failed" : "ready");

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    // Let development effect replay cancel the abandoned request before using the observation slot.
    void Promise.resolve().then(async () => {
      if (!canReadSavedEvidence(authorise, signal)) return;
      try {
        const observed = cached?.current ?? await readCatalogue({ runId, step, revision, format, confirmPrivate }, signal);
        if (canReadSavedEvidence(authorise, signal)) {
          const model = buildArchitecture(observed.catalogue);
          if (cached) cached.current = observed;
          setResult({ model });
        }
      } catch (error) {
        if (!canReadSavedEvidence(authorise, signal)) return;
        if (error instanceof ApiError && error.code === "private_training_data") onPrivateRefusal(true);
        setResult({ error });
      }
    });
    return () => controller.abort();
  }, [attempt, runId, step, revision, format, confirmPrivate, onPrivateRefusal, authorise, cached]);

  if (!result) return <Loading label="Checking the saved architecture" />;
  if ("error" in result) {
    const stale = result.error instanceof ApiError && reopening.has(result.error.code);
    return <>
      <ErrorState error={result.error} retry={stale ? undefined : () => {
        if (cached) cached.current = undefined;
        setResult(undefined);
        setAttempt(previous => previous + 1);
      }} />
      {stale && !address.has("reply") && <Explained action="microscope.saved.reopen">
        {control => <button {...control} className="button button--small" type="button" onClick={() => onReopen(step)}>{`Reopen step ${step}`}</button>}
      </Explained>}
    </>;
  }
  return <Architecture model={result.model} pair={pair} actions={{ onReopen, onPrivateRefusal }} />;
}

export function ArchitecturePanel({ onReopen, onPrivateRefusal, trail }: Actions) {
  const id = useId();
  const pair = useMicroscopeSelection();
  return <section className="architecture-panel" aria-labelledby={id}>
    <div className="architecture-panel__intro">
      <h2 id={id}>Model architecture</h2>
      <p>Follow the numbered tokens through the saved GPT build to one score per vocabulary entry.</p>
    </div>
    {pair ? <ComponentTrailContext.Provider value={trail ?? {}}><VerifiedArchitecture key={JSON.stringify([pair.primary, pair.comparison])} pair={pair}
      onReopen={onReopen} onPrivateRefusal={onPrivateRefusal} /></ComponentTrailContext.Provider>
      : <Empty title="Choose a verified saved model" hint="Select a saved step to see how its components connect." />}
  </section>;
}
