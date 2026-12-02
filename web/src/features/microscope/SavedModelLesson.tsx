import { Link } from "react-router";
import { VisualReading } from "../../components/VisualReading";
import { ArchitectureEvidence } from "../follow/ArchitectureEvidence";
import type { ReadingMode } from "../learning/ReadingModes";
import { pieceName } from "../learning/TrainingExample";
import type { ModelManifest } from "./modelState";
import type { PromptObservation } from "./prompt/promptApi";
import { lessons } from "./lessons";
import type { StageId } from "./paths";
import "../follow/follow.css";

export function SavedModelLesson({manifest:m,comparison,mode,stage,prompt}: {manifest:ModelManifest;comparison?:ModelManifest;
  mode:ReadingMode;stage:StageId;prompt?:PromptObservation}) {
  const arch=m.architecture, input=prompt?.input, position=input?.position, piece=position===undefined?undefined:input?.pieces[position];
  const lesson=lessons[stage];
  return <section className="microscope-stage" aria-label="Reading the selected model">
    {mode==="Learn" && <>
      <h2>{piece ? "What did this save calculate for the selected piece?" : "What follows a piece in this model’s training text?"}</h2>
      {piece && input ? <><p>Position {input.position+1} of {input.ids.length}: <strong>{pieceName(piece)}</strong> (ID {piece.id}).
        This explicit prompt has no training target. These values came from an evaluation with fixed weights.</p>
        <p>Retained pieces: {input.pieces.map((p,i)=><span key={i}>{i===input.position ? <mark>{pieceName(p)}</mark> : pieceName(p)} </span>)}</p></>
       : <p>Step {m.step} supplies the model’s saved weights. Open a training example to read the actual passage, select an occurrence and reveal the following piece.</p>}
      <Link to={`/learn/follow?run=${m.run_id}&step=${m.step}`} state={{revision:m.revision}}>Open a verified training example</Link>
    </>}
    {mode==="Explore" && <><h2>{lesson.title} in this model</h2>
      <VisualReading what={lesson.what} how={<>Read from the input at the top through {arch.n_layer} blocks, each with {arch.n_head} attention heads. {lesson.input} enters the selected stage.</>}
        why={lesson.why} notice={<>This stage produces {lesson.output.toLowerCase()}. {arch.use_residual ? "The saved build adds a skip path around its transformations." : "The saved build replaces its incoming row at each transformation."}</>}
        source={`Saved step ${m.step}, revision ${m.revision}`} limits="The configuration gives shapes and connections. Reading a shape does not supply a measured value at a token position."/>
      <ArchitectureEvidence manifest={m} technical={false} inputIds={input?.ids}/></>}
    {mode==="Inspect" && <><h2>Evidence for {lesson.title.toLowerCase()}</h2>
      <p>Run <code>{m.run_id}</code>, saved step {m.step}, {m.format} revision <code>{m.revision}</code>.
        The frozen vocabulary has {arch.vocab_size} IDs and fingerprint <code>{m.tokeniser.sha256}</code>.</p>
      {comparison && <p>Comparison step {comparison.step}, revision <code>{comparison.revision}</code>.</p>}
      {piece && prompt && <p>Selected input position {position}, ID {piece.id}. The recorded token lookup row begins [{prompt.primary.embedding.token.join(", ")}].</p>}
      <details><summary>Exact saved build and settings</summary><pre className="follow-raw" tabIndex={0}>{JSON.stringify({architecture:m.architecture,settings:m.settings},null,2)}</pre></details></>}
  </section>;
}
