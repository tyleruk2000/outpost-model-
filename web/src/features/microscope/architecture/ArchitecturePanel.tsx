import { createContext, useContext, useEffect, useId, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router";
import { ApiError } from "../../../api/client";
import { ContextHelp } from "../../../components/ContextHelp";
import { Empty, ErrorState, Loading } from "../../../components/StateViews";
import { formatCount } from "../../../components/format";
import { readChatHandoffKey } from "../../chat/chatHandoff";
import { guideHref } from "../../guides/guideSlugs";
import { microscopeSearch, type StageId } from "../paths";
import { canReadSavedEvidence, useMicroscopeSelection, type MicroscopeSelectionPair } from "../selection";
import { usePlaybackReadiness } from "../timeline/readiness";
import { readCatalogue } from "../tensors/tensorApi";
import { ArchitectureMap } from "./ArchitectureMap";
import { buildArchitecture, type ArchitectureModel, type ArchitectureNode, type ArchitectureTensor } from "./architectureModel";
import "./architecture.css";

const reopening = new Set([
  "checkpoint_changed", "checkpoint_not_found", "checkpoint_revision_unavailable", "tensor_identity_mismatch",
]);

export type ComponentInspection = { kind: "prediction" | "attention" | "activations"; layer: number; head: number };
interface ComponentTrail {
  selected?: string;
  select?: (node: string) => void;
  inspect?: (choice: ComponentInspection) => void;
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
    runId: pair.primary.runId, step: pair.primary.step, compare: pair.comparison?.step, view: "tensors", tensor: tensor.name, reply,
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

function Component({ node, pair, id }: { node: ArchitectureNode; pair: MicroscopeSelectionPair; id: string }) {
  const trail = useContext(ComponentTrailContext);
  const containsSelection = (item: ArchitectureNode): boolean => item.id === trail.selected || item.children.some(containsSelection);
  const [open, setOpen] = useState(() => containsSelection(node));
  const { runId, step } = pair.primary;
  const [address] = useSearchParams();
  const example = address.has("reply") ? undefined : node.explore;
  const examplePath = example && `/explore?${new URLSearchParams({ run: runId, step: String(step), panel: example })}`;
  const block = /^block-(\d+)/.exec(node.id);
  const head = /-head-(\d+)$/.exec(node.id);
  const attention = !!head || /-(attention|qkv|mask|heads|attn-out)$/.test(node.id);
  const stage: StageId = block ? "layers" : node.id === "output" ? "predictions" : node.id === "input" ? "ids" : "embeddings";
  const promptPath = microscopeSearch({ runId, step, compare: pair.comparison?.step, panel: stage, view: "prompt" });
  const kind = attention ? "attention" : stage === "layers" || stage === "embeddings" ? "activations" : "prediction";
  return <details className="architecture-component" open={open} onToggle={event => {
    if (event.target === event.currentTarget) setOpen(event.currentTarget.open);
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
      {node.children.length > 0 && <div className="architecture-components architecture-components--nested">
        {node.children.map(child => <Component key={child.id} id={`${id}-${child.id}`} node={child} pair={pair} />)}
      </div>}
    </div>}
  </details>;
}

function Architecture({ model, pair }: { model: ArchitectureModel; pair: MicroscopeSelectionPair }) {
  const base = useId();
  const trail = useContext(ComponentTrailContext);
  const expanded = useRef<HTMLDialogElement>(null);
  const opener = useRef<HTMLButtonElement | null>(null);
  const revealOnClose = useRef<string | undefined>(undefined);
  const [showDialog, setShowDialog] = useState(false);
  const { shape, total } = model;

  function showComponent(id: string) {
    trail.select?.(id);
    const summary = document.getElementById(`${base}-${id}`);
    if (summary?.parentElement instanceof HTMLDetailsElement) {
      summary.parentElement.open = true;
      summary.focus();
    }
  }

  function expand(trigger: HTMLButtonElement) {
    opener.current = trigger;
    expanded.current?.showModal();
    setShowDialog(true);
  }

  function close() {
    expanded.current?.close();
  }

  function onClose() {
    setShowDialog(false);
    if (revealOnClose.current) showComponent(revealOnClose.current);
    else opener.current?.focus();
    revealOnClose.current = undefined;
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
    <ArchitectureMap model={model} onSelect={showComponent} onExpand={expand} />
    <dialog ref={expanded} className="architecture-dialog" aria-labelledby={`${base}-map-title`} onClose={onClose}>
      {showDialog && <>
        <div className="architecture-dialog__header">
          <h3 id={`${base}-map-title`}>Expanded architecture map</h3>
          <button className="button" type="button" onClick={close} autoFocus>Close map</button>
        </div>
        <ArchitectureMap model={model} onSelect={id => { revealOnClose.current = id; close(); }} />
      </>}
    </dialog>
    <div className="architecture-components">
      <h3>Components</h3>
      <p>Open any component to see its connections, sizes and saved arrays.</p>
      <div className="architecture-components__list">
        {model.nodes.map(node => <Component key={node.id} id={`${base}-${node.id}`} node={node} pair={pair} />)}
      </div>
    </div>
    <details className="architecture-help">
      <summary>How to read this build</summary>
      <p>Each dimension describes a complete input without a cache. B is the number of sequences. T is the number of pieces in each sequence, up to {shape.block_size}. Each array shape gives the number of positions along each of its axes.</p>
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
  const [result, setResult] = useState<{ model: ArchitectureModel } | { error: unknown }>();
  const { runId, step, revision, confirmPrivate } = pair.primary;
  const { authorise } = pair;
  usePlaybackReadiness(!result ? "pending" : "error" in result ? "failed" : "ready");

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    // Let development effect replay cancel the abandoned request before using the observation slot.
    void Promise.resolve().then(async () => {
      if (!canReadSavedEvidence(authorise, signal)) return;
      try {
        const { catalogue } = await readCatalogue({ runId, step, revision, confirmPrivate }, signal);
        if (canReadSavedEvidence(authorise, signal)) setResult({ model: buildArchitecture(catalogue) });
      } catch (error) {
        if (!canReadSavedEvidence(authorise, signal)) return;
        if (error instanceof ApiError && error.code === "private_training_data") onPrivateRefusal(true);
        setResult({ error });
      }
    });
    return () => controller.abort();
  }, [attempt, runId, step, revision, confirmPrivate, onPrivateRefusal, authorise]);

  if (!result) return <Loading label="Checking the saved architecture" />;
  if ("error" in result) {
    const stale = result.error instanceof ApiError && reopening.has(result.error.code);
    return <>
      <ErrorState error={result.error} retry={stale ? undefined : () => {
        setResult(undefined);
        setAttempt(previous => previous + 1);
      }} />
      {stale && !address.has("reply") && <button className="button button--small" type="button" onClick={() => onReopen(step)}>Reopen step {step}</button>}
    </>;
  }
  return <Architecture model={result.model} pair={pair} />;
}

export function ArchitecturePanel({ onReopen, onPrivateRefusal, trail }: Actions) {
  const id = useId();
  const pair = useMicroscopeSelection();
  return <section className="architecture-panel" aria-labelledby={id}>
    <div className="architecture-panel__intro">
      <h2 id={id}>Model architecture</h2>
      <p>Follow the numbered pieces through the saved GPT build to one score per vocabulary entry.</p>
    </div>
    {pair ? <ComponentTrailContext.Provider value={trail ?? {}}><VerifiedArchitecture key={JSON.stringify([pair.primary, pair.comparison])} pair={pair}
      onReopen={onReopen} onPrivateRefusal={onPrivateRefusal} /></ComponentTrailContext.Provider>
      : <Empty title="Choose a verified saved model" hint="Select a saved step to see how its components connect." />}
  </section>;
}
