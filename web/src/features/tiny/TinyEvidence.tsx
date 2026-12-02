import { useEffect, useRef, useState } from "react";
import { formatValue } from "../../components/chart";
import { count, type Depth, type Tensor, type Trace } from "./types";
import { network, TinyNetwork, tokenText, type NodeId } from "./TinyVisualsNetwork";
import { ActivationVisuals, arrayLabel, arrayMeaning, AttentionVisuals, ParameterVisuals } from "./TinyVisualsTensor";
import { LearningStory } from "./TinyTeaching";
import { PredictionVisuals } from "./TinyVisualsPrediction";

const views = {
  weights: "Weights",
  gradients: "Gradients",
  attention: "Attention",
  activations: "Activations",
  predictions: "Predictions",
} as const;
type View = keyof typeof views;
const viewIds = Object.keys(views) as View[];

const parameterTitles: Record<string, string> = {
  "tok_emb.weight": "Shared token table",
  "pos_emb.weight": "Position table",
  "blocks.0.ln_1.weight": "Attention layer norm scale",
  "blocks.0.ln_1.bias": "Attention layer norm bias",
  "blocks.0.attn.qkv.weight": "Query, key and value projection",
  "blocks.0.attn.qkv.bias": "Query, key and value bias",
  "blocks.0.attn.proj.weight": "Attention output projection",
  "blocks.0.attn.proj.bias": "Attention output bias",
  "blocks.0.ln_2.weight": "MLP layer norm scale",
  "blocks.0.ln_2.bias": "MLP layer norm bias",
  "blocks.0.mlp.fc.weight": "MLP expansion projection",
  "blocks.0.mlp.fc.bias": "MLP expansion bias",
  "blocks.0.mlp.proj.weight": "MLP output projection",
  "blocks.0.mlp.proj.bias": "MLP output bias",
  "ln_f.weight": "Final layer norm scale",
  "ln_f.bias": "Final layer norm bias",
};

function lookupCell(trace: Trace, name: string, position: number, current: number) {
  if (trace.inputs?.[position] === undefined) return undefined;
  const row = name === "tok_emb.weight" ? trace.inputs[position] : name === "pos_emb.weight" ? position : undefined;
  const [rows, columns] = trace.parameters[name]?.shape ?? [];
  if (row === undefined || rows === undefined || columns === undefined || row >= rows || !columns) return undefined;
  return row * columns + current % columns;
}

function TokenStrip({ trace, position, setPosition }: { trace: Trace; position: number; setPosition: (position: number) => void }) {
  const { inputs, targets, vocabulary } = trace;
  if (!inputs?.length || !targets || !vocabulary) return null;
  return <section className="tiny-example" aria-label="Captured training input">
    <div className="tiny-card-heading"><h4>Captured input</h4>
      <span>Training split offset {trace.start ?? "—"}</span>
    </div>
    <div className="tiny-token-strip" role="group" aria-label="Select an input position">
      {inputs.map((id, i) => <button type="button" className="tiny-token" key={i} aria-pressed={position === i}
        aria-label={`Position ${i + 1}, token ${id}`} onClick={() => setPosition(i)}>
        <small>{i + 1}</small><span>{tokenText(vocabulary, id)}</span>
      </button>)}
    </div>
    <p className="tiny-note" aria-live="polite">Position {position + 1} · Read <strong>{tokenText(vocabulary, inputs[position]!)}</strong> · True next token <strong>{tokenText(vocabulary, targets[position]!)}</strong></p>
  </section>;
}

export function TinyEvidence({ trace, depth, onPositionChange }: { trace: Trace; depth: Depth; onPositionChange?: (position: number) => void }) {
  const names = Object.keys(trace.parameters);
  const forward: Record<string, Tensor> = {
    ...trace.forward,
    ...(trace.after_logits ? { after_logits: trace.after_logits } : {}),
    ...(trace.after_probabilities ? { after_probabilities: trace.after_probabilities } : {}),
  };
  const initialParameter = trace.parameters["tok_emb.weight"] ? "tok_emb.weight" : names[0] ?? "";
  const [position, changePosition] = useState(0);
  useEffect(() => { onPositionChange?.(position); }, [position, onPositionChange]);
  const [expanded, setExpanded] = useState(false);
  const [view, setView] = useState<View>("weights");
  const [node, setNode] = useState<NodeId | null>(initialParameter === "tok_emb.weight" ? "token" : initialParameter === "pos_emb.weight" ? "position" : null);
  const [parameterName, setParameterName] = useState(initialParameter);
  const [activation, setActivation] = useState(Object.keys(forward)[0] ?? "");
  const [cell, setCell] = useState(() => lookupCell(trace, initialParameter, 0, 0) ?? 0);
  const inspector = useRef<HTMLElement>(null);
  const parameter = trace.parameters[parameterName];
  const initial = trace.step === 0;
  const checkpoint = trace.observation === "checkpoint";
  const heading = initial ? "Where the numbers start" : checkpoint ? "Inside the saved checkpoint" : "Follow the saved update";
  const noCapture = initial ? "No training capture at step 0. Run one update and capture to inspect these calculations." :
    "This checkpoint has no saved training capture. Replay a captured step to inspect its calculations.";
  const stageMeaning = node ? arrayMeaning(network[node].array) : undefined;

  const selectParameter = (name: string) => {
    setParameterName(name);
    setCell(lookupCell(trace, name, position, name === parameterName ? cell : 0) ?? 0);
  };
  const setPosition = (next: number) => {
    changePosition(next);
    setCell(current => lookupCell(trace, parameterName, next, current) ?? current);
  };
  const selectView = (value: View) => { setView(value); setNode(null); };
  const selectNode = (id: NodeId) => {
    const destination = network[id];
    if ("parameter" in destination && trace.parameters[destination.parameter]) selectParameter(destination.parameter);
    if ("array" in destination) setActivation(destination.array);
    if ("view" in destination) setView(destination.view);
    else if (("preferWeights" in destination || !forward[destination.array]) && "parameter" in destination && trace.parameters[destination.parameter]) setView("weights");
    else setView("activations");
    setNode(id);
    const panel = inspector.current;
    if (panel && panel.getBoundingClientRect().top >= window.innerHeight) panel.focus();
  };

  return <div className="tiny-evidence">
    <header className="tiny-card-heading">
      <h3>{heading}</h3><span className="tiny-step-chip">Step {trace.step} · {initial ? "Initial weights" : checkpoint ? "Full checkpoint" : "Captured update"}</span>
    </header>
    <TokenStrip trace={trace} position={position} setPosition={setPosition} />
    <LearningStory trace={trace} position={position} />
    <div className={`tiny-workspace${expanded ? " tiny-workspace--expanded" : ""}`}>
      <TinyNetwork trace={trace} selected={node} onSelect={selectNode} />
      <section className="tiny-inspector" aria-label="Inspect complete arrays" ref={inspector} tabIndex={-1}>
        <button type="button" className="button" aria-pressed={expanded} onClick={() => setExpanded(!expanded)}>{expanded ? "Show the model map alongside" : "Expand the visual workspace"}</button>
        <nav aria-label="Tiny evidence views" className="tiny-view-picker">
          {viewIds.map(id => <button type="button" key={id} className="tiny-view-button" aria-pressed={view === id}
            onClick={() => selectView(id)}>{views[id]}</button>)}
        </nav>
        {(view === "weights" || view === "gradients") && (parameter ? <>
          <div className="tiny-card-heading tiny-inspector__heading"><h4>{parameterTitles[parameterName] ?? parameterName}</h4>
            <span className="tiny-shape">{parameter.shape.join(" × ")}</span></div>
          <label className="tiny-parameter">Parameter <select value={parameterName} onChange={event => {selectParameter(event.target.value); setNode(null);}}>
            {names.map(name => <option key={name}>{name}</option>)}
          </select></label>
          {view === "gradients" && !trace.forward ? <p className="tiny-empty">{noCapture}</p> :
            <ParameterVisuals key={`${parameterName}-${view}`} parameter={parameter} depth={depth} index={cell} onSelect={setCell}
              lr={trace.lr} gradients={view === "gradients"} vocabulary={trace.vocabulary}
              rowKind={parameterName === "tok_emb.weight" ? "tokens" : parameterName === "pos_emb.weight" ? "positions" : undefined} />}
          {view === "weights" && <p className="tiny-note">{parameterName === "tok_emb.weight" ?
            "The same numbers read input tokens and score possible next tokens." :
            stageMeaning ?? (initial ? "The starting numbers saved before any training update." : "These numbers belong to the selected saved step.")}</p>}
        </> : <p className="tiny-empty">No parameters are available in this save.</p>)}
        {view === "attention" && (forward.attention?.values.length
          ? <AttentionVisuals trace={trace} tensor={forward.attention} position={position} setPosition={setPosition} depth={depth} />
          : <p className="tiny-empty">{noCapture}</p>)}
        {view === "activations" && (Object.keys(forward).length ? <>
          <label className="tiny-parameter">Forward array <select value={activation} onChange={event => {setActivation(event.target.value); setNode(null);}}>
            {Object.keys(forward).map(name => <option key={name} value={name}>{arrayLabel(name)}</option>)}
          </select></label>
          {forward[activation]?.values.length
            ? <ActivationVisuals trace={trace} key={activation} name={activation} tensor={forward[activation]} depth={depth} position={position}
                setPosition={setPosition} vocabulary={trace.vocabulary ?? []} />
            : <p className="tiny-empty">This stage’s array is unavailable in this capture.</p>}
        </> : <>{stageMeaning && <p className="tiny-note">{stageMeaning}</p>}<p className="tiny-empty">{noCapture}</p></>)}
        {view === "predictions" && (forward.probabilities && trace.after_probabilities && trace.vocabulary && trace.targets
          ? <PredictionVisuals trace={trace} position={position} />
          : <p className="tiny-empty">{noCapture}</p>)}
      </section>
    </div>
    <details className="tiny-detail">
      <summary>How to read this save</summary>
      {initial ? <p>Embedding and projection weights start as small random numbers. Biases start at zero and normalisation scales start at one. AdamW has yet to accumulate running averages.</p> :
        checkpoint ? <p>This save contains the weights and AdamW’s running averages for the next update.</p> :
        <p>The model predicts the next token at each position. Loss measures the penalty for those predictions. Gradients tell AdamW how to adjust the weights. Predictions compares the same training input again after the save.</p>}
      <p>Weight values {count(trace.weight_bytes)} bytes · Optimiser tensors {count(trace.optimiser_bytes)} bytes ·
        Recorded training-forward arrays {count(trace.activation_bytes)} bytes. This subtotal excludes the separate post-update prediction. Runtime overhead was not measured.</p>
      {trace.lr !== undefined && <p>Learning rate {trace.lr}
        {trace.grad_norm !== undefined && <> · Combined gradient size {formatValue(trace.grad_norm)}</>}
        {trace.clip !== undefined && <> · Clipping limit {trace.clip}</>}</p>}
    </details>
  </div>;
}
