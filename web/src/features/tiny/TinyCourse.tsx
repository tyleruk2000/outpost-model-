import { Link } from "react-router";
import { Explained } from "../../components/ControlHelp";
import { ReadingPlayback } from "../learning/index.readingPlayback";
import { ActivationLesson, LearningStory, percentage } from "./TinyTeaching";
import { AttentionRelationships, FeedForwardRelationships, type FeedForwardArray } from "./TinyRelationships";
import { TinyNetwork, tokenText, type NodeId } from "./TinyVisualsNetwork";
import { PredictionVisuals } from "./TinyVisualsPrediction";
import { FunctionPlot } from "./FunctionPlot";
import { DescentIllustration } from "./DescentIllustration";
import { rounded, roundedPair } from "./format";
import type { Trace } from "./types";
import { CheckpointLesson } from "./CheckpointLesson";
import { partNumber } from "../../components/partNumbers";

type Chapter = {title:string; node?:NodeId; array?:string};
export const chapters: readonly Chapter[] = [
  {title:"Training data"}, {title:"Tokenisation"}, {title:"Vocabulary"},
  {title:"Token embeddings",node:"token",array:"token_embedding"}, {title:"Position embeddings",node:"inputs",array:"block_input"},
  {title:"Transformer architecture"}, {title:"Self-attention",node:"attention"},
  {title:"Queries, keys and values",node:"queries",array:"queries_keys_values"}, {title:"Causal attention and weighted values",node:"attention"},
  {title:"Feed-forward networks",node:"gelu",array:"mlp_activation"}, {title:"Residual connections",node:"firstAdd",array:"stream_after_attention"},
  {title:"Normalisation",node:"attentionNorm",array:"attention_input"}, {title:"Output projection and logits",node:"output",array:"logits"},
  {title:"Softmax and prediction",node:"predict"}, {title:"Loss",node:"predict"}, {title:"Backpropagation"},
  {title:"Gradients"}, {title:"Optimisation"}, {title:"Repeated training"}, {title:"Inference and generation"},
];

export function TinyCourse({trace, position, selectPosition, chapter, name, visit, inspect, explore, selectNode, column, setColumn, selectNeuron, keyPosition, setKeyPosition,
  parameterName, cell}: {
  trace:Trace; position:number; selectPosition:(n:number)=>void; chapter:number; name?:string; visit:(n:number)=>void; inspect:()=>void; explore:()=>void;
  selectNeuron:(array:FeedForwardArray,column:number)=>void; selectNode:(n:NodeId)=>void; column:number; setColumn:(n:number)=>void; keyPosition:number; setKeyPosition:(n:number)=>void; parameterName:string; cell:number;
}) {
  const entry = chapters[chapter]!, vocabulary=trace.vocabulary ?? [], id=trace.inputs?.[position], target=trace.targets?.[position];
  const tensor=name ? trace.forward?.[name] : undefined;
  const width=tensor?.shape.at(-1) ?? 0, currentColumn=width ? Math.min(column,width-1) : 0;
  const p=trace.parameters[parameterName], before=p?.before?.[cell], after=p?.after[cell],
    grad=p?.gradient?.[cell], clipped=p?.gradient_clipped?.[cell];
  const targetChance = target !== undefined && trace.forward?.probabilities ? trace.forward.probabilities.values[position * trace.forward.probabilities.shape.at(-1)! + target] : undefined;
  const loss = trace.position_loss?.[position], token=id === undefined ? "unavailable" : tokenText(vocabulary,id);
  const attention=trace.forward?.attention;
  const shown = before !== undefined && after !== undefined ? roundedPair(before, after) : before !== undefined ? [rounded(before), undefined] : after !== undefined ? [undefined, rounded(after)] : undefined;
  const optional = (value: number | undefined) => value === undefined ? "unavailable" : rounded(value);
  const missing=<p>This recording lacks the operands for this operation. Inspect the saved arrays to see which measurements were retained.</p>;
  if (!trace.inputs || !trace.targets) return <section className="tiny-example" aria-label="Guided model lesson">
    <Explained id="tiny.course.lesson">{control => <label>Lesson <select {...control} value={chapter} onChange={event=>visit(Number(event.target.value))}>{chapters.map((c,i)=><option key={c.title} value={i}>{i+1}. {c.title}</option>)}</select></label>}</Explained>
    <h4>{entry.title}</h4><CheckpointLesson trace={trace} chapter={chapter}/>
    {chapter===5 && <TinyNetwork trace={trace} selected={null} onSelect={node=>{selectNode(node);explore();}}/>}
    {chapter===9 && <FeedForwardRelationships trace={trace} position={position}/>}
    <div className="tiny-actions">{chapter!==0 && <button type="button" className="button" data-no-explain="view" onClick={inspect}>Inspect these numbers</button>}
      <button type="button" className="button" data-no-explain="navigation" disabled={chapter===0} onClick={()=>visit(chapter-1)}>Previous lesson</button>
      <button type="button" className="button" data-no-explain="navigation" disabled={chapter===chapters.length-1} onClick={()=>visit(chapter+1)}>Next lesson</button></div>
  </section>;
  return <section className="tiny-example" aria-label="Guided model lesson">
    <Explained id="tiny.course.lesson">{control => <label>Lesson <select {...control} value={chapter} onChange={event=>visit(Number(event.target.value))}>{chapters.map((c,i)=><option key={c.title} value={i}>{i+1}. {c.title}</option>)}</select></label>}</Explained>
    {chapter!==0 && <h4>{entry.title}</h4>}
    {chapter===0 && <p>The highlighted occurrence supplies a question about the next token. Reveal its answer above, then follow the same occurrence through the model. <button className="button" type="button" data-no-explain="navigation" onClick={()=>visit(3)}>Follow this token into its embedding</button></p>}
    {chapter===1 && <p>The stored practice window contains {trace.inputs?.length} input IDs. At position {partNumber(position)} its tokeniser produced ID {id} for {token}.
      Read each numbered token in order, including spaces and line breaks. The fixed encoding supplies the row numbers for the model’s lookup.</p>}
    {chapter===2 && <p>The saved dictionary contains {vocabulary.length} entries. ID {id} names {token} and occurs {trace.inputs?.filter(x=>x===id).length} times in this input.
      That count covers this window. Its embedding comes from row {id} of the shared token table.</p>}
    {name && chapter!==9 && (tensor && width ? <><Explained id="tiny.course.output_column">{control => <label>Output column <select {...control} value={currentColumn} onChange={event=>setColumn(Number(event.target.value))}>
      {Array.from({length:width},(_,i)=><option key={i} value={i}>{i}</option>)}</select></label>}</Explained>
      <ActivationLesson trace={trace} name={name} position={position} column={currentColumn}/></> : missing)}
    {chapter===5 && <><p>Read the arrows from the token and position tables to the output distribution. The two skip paths carry a copy of the incoming vector for a later addition.</p>
      <TinyNetwork trace={trace} selected={null} onSelect={node=>{selectNode(node);explore();}} /></>}
    {(chapter===6 || chapter===8) && (attention ? <AttentionRelationships trace={trace} tensor={attention} query={position} selectedKey={keyPosition}
      select={(row,col)=>{selectPosition(row);setKeyPosition(col);}}/> : missing)}
    {chapter===9 && (trace.forward?.mlp_activation && trace.forward.mlp_input && trace.forward.mlp_output ? <FeedForwardRelationships trace={trace} position={position} array={name} column={column} onSelect={selectNeuron}/> : missing)}
    {chapter===13 && (trace.forward?.probabilities && trace.after_probabilities && target !== undefined && trace.vocabulary
      ? <PredictionVisuals trace={trace} position={position}/> : missing)}
    {chapter===14 && <><p>Position {partNumber(position)} expected {target === undefined ? "an unavailable token" : tokenText(vocabulary,target)}.
      Its pre-update chance was {targetChance === undefined ? "unavailable" : percentage(targetChance)}. Lower chances incur a larger penalty.</p>
      <p>{targetChance !== undefined && targetChance > 0 ? <>Taking −ln({rounded(targetChance)}) gives {rounded(-Math.log(targetChance))} nats. </> : "A finite log calculation needs a recorded chance above zero. "}
        Recorded position loss {loss === undefined ? "unavailable" : rounded(loss)} nats. Mean over the {trace.position_loss?.length ?? "recorded"} training positions: {trace.loss === undefined ? "unavailable" : rounded(trace.loss)} nats.</p>
      {targetChance !== undefined && loss !== undefined && <FunctionPlot kind="loss" input={targetChance} output={loss}/>}</>}
    {chapter>=15 && chapter<=17 && <><p>Follow <code>{parameterName}</code>, flat cell {cell}, in this capture.
      {chapter===15 ? " Backpropagation traces the batch loss backwards through the forward operations. Along each path it multiplies local derivatives. Paths reaching the same weight add their contributions." :
        chapter===16 ? " The gradient measures how the batch loss responds locally to increasing this one weight while holding the others fixed." :
        " AdamW uses the clipped gradient, running averages and scheduled learning rate to update this stored cell."}</p>
      <dl className="tiny-meaning-grid">
        <div><dt>Weight before</dt><dd>{shown?.[0] ?? "Unavailable"}</dd></div>
        <div><dt>Gradient before clipping</dt><dd>{grad === undefined ? "Unavailable" : rounded(grad)}</dd></div>
        <div><dt>Gradient used by AdamW</dt><dd>{clipped === undefined ? "Unavailable" : rounded(clipped)}</dd></div>
        <div><dt>Observed weight change</dt><dd>{before!==undefined && after!==undefined ? rounded(after-before) : "Unavailable"}</dd></div>
        <div><dt>Weight after</dt><dd>{shown?.[1] ?? "Unavailable"}</dd></div>
      </dl>
      <p className="tiny-note">Rounded to four significant figures, with more where a change would otherwise not show. How was this calculated? lists the exact saved values.</p>
      {chapter!==17 && <p>These gradients include all positions in this batch. The recording does not separate individual backward paths to this cell.</p>}
      {chapter===17 && <p>Learning rate {optional(trace.lr)}. First moment after {optional(p?.m_after?.[cell])}, second moment after {optional(p?.v_after?.[cell])}.
        Open Inspect to choose the weight and read the bias correction and decay arithmetic.</p>}</>}
    {(chapter===15 || chapter===17) && <DescentIllustration/>}
    {chapter===18 && <LearningStory trace={trace} position={position}/>}
    {chapter===19 && <><p>The captured chances describe continuations of the prefix ending in {token} at position {partNumber(position)}.
      The target came from the dataset. This capture has no sampled reply. Repeat the prediction below to evaluate the same stored IDs with a chosen save.</p>
      <Link to="/chat">Open Chat to generate a new reply deliberately</Link> · <Link to="/knowledge">Compare replies with different source passages</Link></>}
    {(name || chapter===9) && <p><Link to="/guides/source/server/modellab/model/gpt.py">Read this model’s Python implementation</Link> · <Link to="/coding-laboratory">Open the local coding exercise</Link></p>}
    <div className="tiny-actions"><button type="button" className="button" data-no-explain="view" onClick={inspect}>How was this calculated?</button>
      <button type="button" className="button" data-no-explain="navigation" disabled={chapter===0} onClick={()=>visit(chapter-1)}>Previous lesson</button>
      <button type="button" className="button" data-no-explain="navigation" disabled={chapter===chapters.length-1} onClick={()=>visit(chapter+1)}>Next lesson</button></div>
    <ReadingPlayback index={chapter} count={chapters.length} move={visit}/>
  </section>;
}
