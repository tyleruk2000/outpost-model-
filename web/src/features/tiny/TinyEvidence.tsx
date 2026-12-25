import { useEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router";
import { formatValue } from "../../components/chart";
import { formatLearningRate, windowStart } from "../../components/format";
import { Explained } from "../../components/ControlHelp";
import { count, type Depth, type Tensor, type Trace } from "./types";
import { network, TinyNetwork, tokenText, type NodeId } from "./TinyVisualsNetwork";
import { ActivationVisuals, arrayLabel, arrayMeaning, AttentionVisuals, ParameterVisuals } from "./TinyVisualsTensor";
import { ReadingModes, type ReadingMode } from "../learning/ReadingModes";
import { TrainingExample } from "../learning/TrainingExample";
import { TinyCourse, chapters } from "./TinyCourse";
import { FeedForwardRelationships, type FeedForwardArray } from "./TinyRelationships";
import { LearningStory } from "./TinyTeaching";
import { PredictionVisuals } from "./TinyVisualsPrediction";
import { partNumber } from "../../components/partNumbers";
import { shortId } from "../../components/recordNames";
import { rounded, roundedPair } from "./format";

const views = {
  weights: "Weights",
  gradients: "Gradients",
  attention: "Attention",
  activations: "Activations",
  predictions: "Predictions",
} as const;
type View = keyof typeof views;
const viewIds = Object.keys(views) as View[];
const feedForwardNodes = new Set<NodeId>(["mlpNorm", "expand", "gelu", "mlpProjection"]);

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

const READING_MODES: Record<string, ReadingMode> = { explore: "Explore", inspect: "Inspect" };
/** The mode named in the address, or Learn for none or one this screen does not have. */
function readingModeFrom(value: string | null): ReadingMode {
  return (value !== null && READING_MODES[value]) || "Learn";
}

export function TinyEvidence({ trace, depth, onPositionChange }: { trace: Trace; depth: Depth; onPositionChange?: (position: number) => void }) {
  const names = Object.keys(trace.parameters);
  const forward: Record<string, Tensor> = {
    ...trace.forward,
    ...(trace.after_logits ? { after_logits: trace.after_logits } : {}),
    ...(trace.after_probabilities ? { after_probabilities: trace.after_probabilities } : {}),
  };
  const initialParameter = trace.parameters["tok_emb.weight"] ? "tok_emb.weight" : names[0] ?? "";
  // The reading mode and the followed position start from the address (?mode=, ?position=) beside
  // the run and step, and are copied back to it, so a reload or a shared link reopens the same
  // reading. The screen reads its own state, which changes at once with the cell selection; the
  // address follows. Switching recalculates nothing: the trace is already loaded.
  const [params, setParams] = useSearchParams();
  const [mode, setMode] = useState<ReadingMode>(() => readingModeFrom(params.get("mode")));
  const [position, changePosition] = useState(() => {
    const text = params.get("position");
    const requested = text !== null && /^\d+$/.test(text) ? Number(text) : 0;
    return trace.inputs && requested < trace.inputs.length ? requested : 0;
  });
  useEffect(() => {
    // One write for both, so a change to one never overwrites the other.
    const shown = { mode: mode === "Learn" ? null : mode.toLowerCase(), position: position === 0 ? null : String(position) };
    setParams(previous => {
      if (previous.get("mode") === shown.mode && previous.get("position") === shown.position) return previous;
      const address = new URLSearchParams(previous);
      for (const [name, value] of Object.entries(shown)) {
        if (value === null) address.delete(name); else address.set(name, value);
      }
      return address;
    }, { replace: true });
  }, [mode, position, setParams]);
  const [lesson, setLesson] = useState<{ chapter: number; array?: string }>({ chapter: 0 });
  const { chapter } = lesson;
  const [feature, setFeature] = useState(0), [keyPosition, setKeyPosition] = useState(0);
  const [pin, setPin] = useState<{position:number; label:string; facts:string} | null>(null);
  const example = useRef<HTMLDivElement>(null);
  const focusPosition = useRef(false);
  useEffect(() => { onPositionChange?.(position); }, [position, onPositionChange]);
  useEffect(() => {
    if (!focusPosition.current) return;
    // The exercise starts fresh at each position. Restore its selected button after that remount.
    focusPosition.current = false;
    example.current?.querySelector<HTMLButtonElement>('button[aria-pressed="true"]')?.focus({preventScroll:true});
  }, [position]);
  const [expanded, setExpanded] = useState(false);
  const [view, setView] = useState<View>("weights");
  const [node, setNode] = useState<NodeId | null>(initialParameter === "tok_emb.weight" ? "token" : initialParameter === "pos_emb.weight" ? "position" : null);
  const [parameterName, setParameterName] = useState(initialParameter);
  const [activation, setActivation] = useState(Object.keys(forward)[0] ?? "");
  const [cell, setCell] = useState(() => lookupCell(trace, initialParameter, position, 0) ?? 0);
  const inspector = useRef<HTMLElement>(null);
  const focusInspector = useRef(false);
  const hasExample = !!(trace.inputs && trace.targets);
  const hasConnections = !!(trace.parameters["blocks.0.mlp.fc.weight"] && trace.parameters["blocks.0.mlp.proj.weight"]);
  useEffect(() => {
    if (mode === "Inspect" && focusInspector.current) {
      focusInspector.current = false;
      inspector.current?.focus();
      inspector.current?.scrollIntoView?.({block:"start"});
    }
  }, [mode]);
  const parameter = trace.parameters[parameterName];
  const initial = trace.step === 0;
  const checkpoint = trace.observation === "checkpoint";
  const heading = initial ? "Where the numbers start" : checkpoint ? "Inside the saved checkpoint" : "Follow the saved update";
  const noCapture = initial ? "No training capture at step 0. Run one update and capture to inspect these calculations." :
    "This checkpoint has no saved training capture. Replay a captured step to inspect its calculations.";
  const stageMeaning = node ? arrayMeaning(network[node].array) : undefined;
  const savedValue = parameter?.after[cell];
  const showSavedConnections = mode === "Explore" && view === "weights" && !hasExample &&
    node !== null && feedForwardNodes.has(node) && hasConnections;

  function inspect() {
    if (!hasExample) setView("weights");
    focusInspector.current = true;
    setMode("Inspect");
  }

  const selectParameter = (name: string) => {
    setParameterName(name);
    setCell(lookupCell(trace, name, position, name === parameterName ? cell : 0) ?? 0);
  };
  const setPosition = (next: number) => {
    changePosition(next);
    setCell(current => lookupCell(trace, parameterName, next, current) ?? current);
  };
  const selectExamplePosition = (next: number) => {
    if (next !== position) focusPosition.current = true;
    setPosition(next);
  };
  const selectView = (value: View) => { setView(value); setNode(null); };
  const selectNode = (id: NodeId) => {
    const destination = network[id];
    if ("parameter" in destination && trace.parameters[destination.parameter]) selectParameter(destination.parameter);
    if ("array" in destination) setActivation(destination.array);
    if (id === "gelu" && !forward.mlp_activation && hasConnections) {
      selectParameter("blocks.0.mlp.fc.weight");
      setView("weights");
    } else if ("view" in destination) setView(destination.view);
    else if (("preferWeights" in destination || !forward[destination.array]) && "parameter" in destination && trace.parameters[destination.parameter]) setView("weights");
    else setView("activations");
    setNode(id);
    const panel = inspector.current;
    if (panel && panel.getBoundingClientRect().top >= window.innerHeight) panel.focus();
  };

  const visit = (index:number) => {
    const entry = chapters[index]!;
    setLesson({ chapter: index, array: entry.array });
    if (entry.node) selectNode(entry.node);
    if (entry.array && forward[entry.array]) { setActivation(entry.array); setView("activations"); }
    if (index === 15 || index === 16) setView("gradients");
    if (index === 17) setView("weights");
  };
  const fromMap = (id:NodeId) => {
    const index = chapters.findIndex(entry => entry.node === id);
    const related: Partial<Record<NodeId,number>> = {position:4,mix:8,attentionProjection:6,mlpNorm:11,expand:9,mlpProjection:9,secondAdd:10,finalNorm:11};
    const chapter = index >= 0 ? index : related[id] ?? 5;
    setLesson({ chapter, array: id === "attention" || id === "predict" ? undefined : network[id].array });
    selectNode(id);
  };
  function selectNeuron(array: FeedForwardArray, column: number) {
    const nodes: Record<FeedForwardArray,NodeId> = {mlp_input:"mlpNorm", mlp_activation:"gelu", mlp_output:"mlpProjection"};
    selectNode(nodes[array]);
    setLesson({chapter:9,array});
    setFeature(column);
  }
  function pinReading() {
    const source = `Run ${shortId(trace.run_id, "run")}, saved step ${trace.step}`;
    const value = (number: number | undefined) => number === undefined ? "unavailable" : rounded(number);
    const array = mode === "Learn" ? lesson.array : view === "activations" ? activation : undefined;
    const tensor = array && forward[array];
    if (array && tensor) {
      const width = tensor.shape.at(-1)!;
      const column = Math.min(feature,width-1);
      setPin({position,label:`${arrayLabel(array)}, column ${column}`,facts:`${source}. Value ${value(tensor.values[position*width+column])}. ${array.startsWith("after_") ? "Evaluation after update" : "Training forward pass before update"}.`});
    } else if ((mode === "Learn" ? chapter===6 || chapter===8 : view==="attention") && forward.attention) {
      const width = forward.attention.shape.at(-1)!;
      setPin({position,label:`Attention to key position ${partNumber(keyPosition)}`,facts:`${source}. Recorded mixing weight ${value(forward.attention.values[position*width+keyPosition])} before the update.`});
    } else if ((mode === "Learn" && chapter < 3 || view === "predictions") && trace.inputs && trace.targets) {
      const target = trace.targets[position]!, probability = forward.probabilities;
      setPin({position,label:`Input ID ${trace.inputs[position]} (${tokenText(trace.vocabulary ?? [],trace.inputs[position]!)}) → target ID ${target} (${tokenText(trace.vocabulary ?? [],target)})`,facts:`${source}. Recorded target probability ${value(probability?.values[position*(probability.shape.at(-1) ?? 0)+target])} before the update.`});
    } else if (parameter) {
      const before = parameter.before?.[cell], after = parameter.after[cell]!;
      const [shownBefore, shownAfter] = before === undefined ? ["unavailable", value(after)] : roundedPair(before, after);
      setPin({position,label:`${parameterName}, flat cell ${cell}`,facts:`${source}. Before ${shownBefore} → saved value ${shownAfter}. Gradient before clipping ${value(parameter.gradient?.[cell])}.`});
    }
  }
  const pieces = trace.inputs && trace.targets?.length ? [...trace.inputs,trace.targets.at(-1)!].map(id => ({id,text:trace.vocabulary?.[id] ?? String(id),kind:trace.vocabulary?.[id]?.includes("�") ? "unresolved" : "piece"})) : [];
  return <div className="tiny-evidence">
    <header className="tiny-card-heading">
      <h3>{heading}</h3><span className="tiny-step-chip">Step {trace.step} · {initial ? "Initial weights" : checkpoint ? "Full checkpoint" : "Captured update"}</span>
    </header>
    <ReadingModes mode={mode} change={setMode} />
    {mode === "Learn" && !hasExample && <section className="tiny-example" aria-label="Saved weight evidence">
      <h4>{initial ? "A model exists before it has learned" : "Read the weights saved at this step"}</h4>
      <p>{initial ? "These are the starting weights. The model has made zero learning updates." :
        "This checkpoint contains saved weights without a recorded training example. Open a captured update to see its text, guesses and changes."}</p>
      {savedValue !== undefined && <p><code>{parameterName}</code> · Cell {cell} in stored order · <strong>{Object.is(savedValue, -0) ? "-0" : String(savedValue)}</strong></p>}
      {parameter && <button type="button" className="button" data-no-explain="view" onClick={inspect}>Read the saved weight table</button>}
    </section>}
    {trace.inputs && trace.targets && <div ref={example}>
      <TrainingExample key={position} inputs={trace.inputs} targets={trace.targets} pieces={pieces}
        position={position} select={selectExamplePosition} decoded={trace.decoded_input_and_final_target} exercise={mode === "Learn" && chapter===0}
        source={`Captured Tiny update ${trace.step} · ${windowStart(trace.start)}`}/>
    </div>}
    {mode === "Learn" && chapter === 0 && hasExample && <LearningStory trace={trace} position={position}/>}
    {parameter && hasExample && <div className="tiny-actions"><button type="button" className="button" data-no-explain="view" onClick={pinReading}>{pin ? "Replace pinned reading" : "Pin this reading"}</button></div>}
    {pin && <aside className="tiny-example" aria-label="Pinned Tiny reading"><strong>Saved step {trace.step}, position {partNumber(pin.position)} · {pin.label}</strong>
      <p>{pin.facts} Before revision <code>{trace.source_revision ? shortId(trace.source_revision, "revision") : "unavailable"}</code>. Saved revision <code>{shortId(trace.revision, "revision")}</code>. Numbers are rounded; the exact saved numbers are in Inspect.</p>
      <button className="button" type="button" data-no-explain="view" onClick={()=>setPin(null)}>Remove pin</button></aside>}
    {mode === "Learn" && <section className="tiny-opened-lesson" aria-label="Current Tiny lesson"><TinyCourse trace={trace} position={position} selectPosition={setPosition}
      chapter={chapter} name={lesson.array} visit={visit} inspect={inspect} explore={()=>setMode("Explore")} selectNode={fromMap} column={feature}
      setColumn={setFeature} selectNeuron={selectNeuron} keyPosition={keyPosition} setKeyPosition={setKeyPosition} parameterName={parameterName} cell={cell}/></section>}
    {mode !== "Learn" && <div className={`tiny-workspace${expanded ? " tiny-workspace--expanded" : ""}`}>
      <TinyNetwork trace={trace} selected={node} onSelect={fromMap} />
      <section className="tiny-inspector" aria-label={mode==="Explore" ? "Explore the selected operation" : "Inspect complete arrays"} ref={inspector} tabIndex={-1}>
        {mode==="Explore" && node && <section className="tiny-example"><h4>{network[node].label}</h4><p>{arrayMeaning(network[node].array)}</p>
          <p>{trace.inputs && <>Follow position {partNumber(position)} · {tokenText(trace.vocabulary ?? [],trace.inputs[position]!)}. </>}
            Read the arrows in order. Each skip path carries the earlier row into an addition.</p></section>}
        {showSavedConnections && <FeedForwardRelationships trace={trace} position={position}/>}
        <button type="button" className="button" data-no-explain="view" aria-pressed={expanded} onClick={() => setExpanded(!expanded)}>{expanded ? "Show the model map alongside" : "Expand the visual workspace"}</button>
        <nav aria-label="Tiny evidence views" className="tiny-view-picker">
          {viewIds.map(id => <button type="button" key={id} className="tiny-view-button" data-no-explain="view" aria-pressed={view === id}
            onClick={() => selectView(id)}>{views[id]}</button>)}
        </nav>
        {(view === "weights" || view === "gradients") && (parameter ? <>
          <div className="tiny-card-heading tiny-inspector__heading"><h4>{parameterTitles[parameterName] ?? parameterName}</h4>
            <span className="tiny-shape">{parameter.shape.join(" × ")}</span></div>
          <Explained id="tiny.evidence.parameter">{control => <label className="tiny-parameter">Parameter <select {...control} value={parameterName} onChange={event => {selectParameter(event.target.value); setNode(null);}}>
            {names.map(name => <option key={name}>{name}</option>)}
          </select></label>}</Explained>
          {view === "gradients" && !trace.forward ? <p className="tiny-empty">{noCapture}</p> :
            <ParameterVisuals key={`${parameterName}-${view}`} parameter={parameter} depth={depth} index={cell} onSelect={setCell}
              lr={trace.lr} gradients={view === "gradients"} vocabulary={trace.vocabulary}
              rowKind={parameterName === "tok_emb.weight" ? "tokens" : parameterName === "pos_emb.weight" ? "positions" : undefined} />}
          {view === "weights" && <p className="tiny-note">{parameterName === "tok_emb.weight" ?
            "The same numbers read input tokens and score possible next tokens." :
            stageMeaning ?? (initial ? "The starting numbers saved before any training update." : "These numbers belong to the selected saved step.")}</p>}
        </> : <p className="tiny-empty">No parameters are available in this save.</p>)}
        {view === "attention" && (forward.attention?.values.length
          ? <AttentionVisuals trace={trace} tensor={forward.attention} position={position} setPosition={setPosition} depth={depth} keyPosition={keyPosition} setKeyPosition={setKeyPosition} />
          : <p className="tiny-empty">{noCapture}</p>)}
        {view === "activations" && (Object.keys(forward).length ? <>
          <Explained id="tiny.evidence.forward_array">{control => <label className="tiny-parameter">Forward array <select {...control} value={activation} onChange={event => {setActivation(event.target.value); setNode(null);}}>
            {Object.keys(forward).map(name => <option key={name} value={name}>{arrayLabel(name)}</option>)}
          </select></label>}</Explained>
          {forward[activation]?.values.length
            ? <ActivationVisuals trace={trace} key={activation} name={activation} tensor={forward[activation]} depth={depth} position={position} selectedColumn={feature} changeColumn={setFeature} selectNeuron={selectNeuron}
                setPosition={setPosition} vocabulary={trace.vocabulary ?? []} />
            : <p className="tiny-empty">This stage’s array is unavailable in this capture.</p>}
        </> : <>{stageMeaning && <p className="tiny-note">{stageMeaning}</p>}<p className="tiny-empty">{noCapture}</p></>)}
        {view === "predictions" && (forward.probabilities && trace.after_probabilities && trace.vocabulary && trace.targets
          ? <PredictionVisuals trace={trace} position={position} />
          : <p className="tiny-empty">{noCapture}</p>)}
      </section>
    </div>}
    <details className="tiny-detail">
      <summary>How to read this save</summary>
      {initial ? <p>Embedding and projection weights start as small random numbers. Biases start at zero and normalisation scales start at one. AdamW has yet to accumulate running averages.</p> :
        checkpoint ? <p>This save contains the weights and AdamW’s running averages for the next update.</p> :
        <p>The model predicts the next token at each position. Loss measures the penalty for those predictions. Gradients tell AdamW how to adjust the weights. Predictions compares the same training input again after the save.</p>}
      <p>Weight values {count(trace.weight_bytes)} bytes · Optimiser tensors {count(trace.optimiser_bytes)} bytes ·
        Recorded training-forward arrays {count(trace.activation_bytes)} bytes. This subtotal excludes the separate post-update prediction. Runtime overhead was not measured.</p>
      {trace.lr !== undefined && <p>Learning rate {formatLearningRate(trace.lr)}
        {trace.grad_norm !== undefined && <> · Combined gradient size {formatValue(trace.grad_norm)}</>}
        {trace.clip !== undefined && <> · Clipping limit {trace.clip}</>}</p>}
    </details>
  </div>;
}
