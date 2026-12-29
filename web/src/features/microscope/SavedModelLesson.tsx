import { Link } from "react-router";
import { VisualReading } from "../../components/VisualReading";
import { LearningFlow } from "../../components/LearningFlow";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { ArchitectureEvidence } from "../follow";
import type { ReadingMode } from "../learning";
import { pieceName } from "../learning/index.trainingExample";
import type { ModelManifest } from "./modelState";
import type { PromptObservation } from "./prompt/promptApi";
import { lessons } from "./lessons";
import { StageExample } from "./StageExample";
import { microscopeSearch, stageIds, type StageId } from "./paths";
import "../follow/follow.css";
import { partNumber, positionRange } from "../../components/partNumbers";
import { shortId } from "../../components/recordNames";
import { plural } from "../../components/passRateWords";

/**
 * Learn's way through the nine stages, one at a time in the order data moves through the model.
 * The stage is the reading's position and sits in the address (`panel`). Both buttons stay
 * in place at either end (marked unavailable, not removed), so focus never falls off the page.
 */
function StageOrder({ stage, onStage }: { stage: StageId; onStage: (stage: StageId) => void }) {
  const index = stageIds.indexOf(stage);
  const previous = stageIds[index - 1], next = stageIds[index + 1];
  const step = (target: StageId | undefined) => { if (target) onStage(target); };
  const backLabel = previous ? `Previous stage: ${lessons[previous].title}` : "Previous stage";
  const nextLabel = next ? `Next stage: ${lessons[next].title}` : "Next stage";
  return <nav className="microscope-stage-order" aria-label="Stages in order">
    <p>Stage {index + 1} of {stageIds.length}: {lessons[stage].title}</p>
    <div className="microscope-stage-order__moves">
      <button type="button" className="button button--small" data-no-explain="navigation" aria-disabled={!previous}
        onClick={() => step(previous)}>{backLabel}</button>
      <button type="button" className="button button--small" data-no-explain="navigation" aria-disabled={!next}
        onClick={() => step(next)}>{nextLabel}</button>
    </div>
  </nav>;
}

export function SavedModelLesson({manifest:m,comparison,mode,stage,prompt,onStage}: {manifest:ModelManifest;comparison?:ModelManifest;
  mode:ReadingMode;stage:StageId;prompt?:PromptObservation;onStage?:(stage:StageId)=>void}) {
  const arch=m.architecture, input=prompt?.input, position=input?.position, piece=position===undefined?undefined:input?.pieces[position];
  const lesson=lessons[stage];
  return <section className="microscope-stage" aria-label="Reading the selected model">
    {mode==="Learn" && <>
      <h2>{piece ? "What did this save calculate for the selected token?" : "What follows a token in this model’s training text?"}</h2>
      {piece && input ? <><p>Position {partNumber(input.position)} of positions {positionRange(input.ids.length)}: <strong>{pieceName(piece)}</strong> (ID {piece.id}).
        This explicit prompt has no training target. These values came from an evaluation with fixed weights.</p>
        <p>Retained <GlossaryTerm term="Token">tokens</GlossaryTerm>: {input.pieces.map((p,i)=><span key={i}>{i===input.position ? <mark>{pieceName(p)}</mark> : pieceName(p)} </span>)}</p></>
       : <p>Step {m.step} supplies the model’s saved weights. Open a training example to read the actual passage, select an occurrence and reveal the following <GlossaryTerm term="Token">token</GlossaryTerm>.</p>}
      <LearningFlow label="From a token to numbers the network can use" steps={[
        {label:`One of ${arch.vocab_size} saved tokens`,detail:"The tokeniser gives each token an ID: an address in a table, not a measure of meaning.",why:"The same token needs a consistent address whenever it appears.",visual:"pieces"},
        {label:`Look up ${arch.n_embd} numbers`,detail:"That ID selects a row of learned weights, called a token embedding.",why:"The network calculates with this list of numbers, rather than directly with letters.",visual:"lookup"},
        {label:`Process through ${arch.n_layer} ${arch.n_layer === 1 ? "block" : "blocks"}`,detail:"The model transforms each position’s representation and scores possible next tokens.",why:"The operations let predictions depend on the input. Inference reads weights; training adjusts them.",visual:"layers"},
      ]}/>
      <p><strong>These counts come from this saved model’s configuration.</strong> This diagram explains the route; it is not a recording of a new calculation.</p>
      <p><strong>{lesson.title}: why this stage exists.</strong> {lesson.what} {lesson.why}</p>
      <StageExample stage={stage} manifest={m} prompt={prompt} />
      {piece && prompt && <VisualReading
        what={<>For {pieceName(piece)} at position {input!.position}, ID {piece.id} selects row {piece.id} of the saved token table.</>}
        how="The row is a list of numerical features. The first coordinate below is one cell of that list, not the token’s meaning or a probability."
        why="This lookup supplies the position’s starting representation. Where enabled, position numbers are added before the first transformer block. Reading the row does not change its weights."
        notice={<>First token-row coordinate: {prompt.primary.embedding.token[0] ?? "unavailable"}.
          {prompt.primary.embedding.position && <> Position-row coordinate: {prompt.primary.embedding.position[0] ?? "unavailable"}.</>}
          {" "}First combined coordinate: {prompt.primary.embedding.combined[0] ?? "unavailable"}.</>}
        source={`The already-retained prompt observation for saved step ${m.step}, revision ${m.revision}. No new prediction is run when changing reading modes.`}
        limits="A single coordinate does not have a predefined topic label. The full representation and later operations affect the output; this lookup alone cannot explain a whole reply."
      />}
      <Link to={`/learn/follow?${microscopeSearch({runId: m.run_id, step: m.step, format: m.format})}`} state={{revision:m.revision}}>Open a verified training example</Link>
      {onStage && <StageOrder stage={stage} onStage={onStage} />}
    </>}
    {mode==="Explore" && <><h2>{lesson.title} in this model</h2>
      <VisualReading what={lesson.what} how={<>Read from the input at the top through {arch.n_layer} {plural("block", arch.n_layer)}, each with {arch.n_head} attention {plural("head", arch.n_head)}. What enters the selected stage: {lesson.input}</>}
        why={lesson.why} notice={<>What this stage produces: {lesson.output} {arch.use_residual ? "The saved build adds a skip path around its transformations." : "The saved build replaces its incoming row at each transformation."}</>}
        source={`Saved step ${m.step}, revision ${m.revision}`} limits="The configuration gives shapes and connections. Reading a shape does not supply a measured value at a token position."/>
      <ArchitectureEvidence manifest={m} technical={false} inputIds={input?.ids}/></>}
    {mode==="Inspect" && <><h2>Which save this is</h2>
      <p>Saved step {m.step} of run <code>{shortId(m.run_id, "run")}</code>, with a vocabulary of {arch.vocab_size} IDs.
        {comparison && ` Compared with saved step ${comparison.step}.`}</p>
      <details><summary>Exact saved identity</summary>
        <p>Run <code>{m.run_id}</code>, saved step {m.step}, {m.format} revision <code>{m.revision}</code>.
          The frozen vocabulary has {arch.vocab_size} IDs and fingerprint <code>{m.tokeniser.sha256}</code>.</p>
        {comparison && <p>Comparison step {comparison.step}, revision <code>{comparison.revision}</code>.</p>}
      </details>
      {piece && prompt && <p>Selected input position {position}, ID {piece.id}. The recorded token lookup row begins [{prompt.primary.embedding.token.join(", ")}].</p>}
      <details><summary>Exact saved build and settings</summary><pre className="follow-raw" tabIndex={0}>{JSON.stringify({architecture:m.architecture,settings:m.settings},null,2)}</pre></details></>}
  </section>;
}
