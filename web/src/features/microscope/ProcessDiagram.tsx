import { useId, useRef, type KeyboardEvent, type ReactNode } from "react";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { GlossedText } from "../../components/GlossedText";
import { Link } from "react-router";
import type { RunInfo, TrainedOn } from "../../api/types";
import { TableScroll } from "../../components/TableScroll";
import { formatCount } from "../../components/format";
import { typeLabel } from "../../api/tokeniserQueries";
import type { ModelManifest } from "./modelState";
import { lessons } from "./lessons";
import { stageIds, type StageId } from "./paths";
import { shortId } from "../../components/recordNames";

function SavedEvidence({ stage, manifest, run }: { stage: StageId; manifest: ModelManifest; run: RunInfo }) {
  const { architecture: arch, tokeniser, settings } = manifest;
  const type = typeLabel(tokeniser.type);
  let facts: ReactNode;
  switch (stage) {
    case "text": {
      const data = run.config.trained_on as Partial<TrainedOn> | undefined;
      const splits = Object.keys(data?.text_sha256 ?? {});
      const fingerprinted = splits.includes("train") && splits.includes("val") ? "training and validation text"
        : splits.includes("train") ? "training text" : undefined;
      const cleaning = data?.cleaning?.length;
      const record = typeof data?.dataset_name === "string" && data.dataset_name ? <>
        Trained on {data.dataset_name}{cleaning === undefined ? "" : cleaning === 0 ? ", with no cleaning steps"
          : `, made with ${formatCount(cleaning)} cleaning ${cleaning === 1 ? "step" : "steps"}`}.
        {fingerprinted ? ` The run recorded a fingerprint of its ${fingerprinted}` : ""}
        {data.sampling === "epochs" ? `${fingerprinted ? ", and" : " The run"} drew its windows in passes over sequences that do not overlap, in a shuffled order.`
          : data.sampling === "random" ? `${fingerprinted ? ", and" : " The run"} drew its windows from random starting points.` : fingerprinted ? "." : ""}{" "}
      </> : null;
      facts = typeof data?.dataset_id === "string" && data.dataset_id
        ? <>{record}<Link to={`/datasets/${encodeURIComponent(data.dataset_id)}`}>{record ? "Read the text in its dataset" : "Open dataset catalogue entry"}</Link>. This link uses the recorded ID. The entry may have changed or become unavailable.</>
        : "There is no recorded dataset link here.";
      break;
    }
    case "tokeniser":
      facts = <>{type} tokeniser. The model has {formatCount(arch.vocab_size)} vocabulary entries. <Link to={`/tokenisers/${encodeURIComponent(tokeniser.id)}`}>Open tokeniser catalogue entry</Link>. The entry may have changed. The frozen fingerprint is in the raw manifest below.</>;
      break;
    case "ids":
      facts = `There are ${formatCount(arch.vocab_size)} possible IDs, from 0 to ${formatCount(arch.vocab_size - 1)}. One input can use up to ${formatCount(arch.block_size)} positions.`;
      break;
    case "embeddings":
      facts = `The token table has ${formatCount(arch.vocab_size)} rows with ${formatCount(arch.n_embd)} values each. Position embeddings are ${arch.use_position ? "enabled" : "disabled"}.`;
      break;
    case "layers":
      facts = `${formatCount(arch.n_layer)} transformer ${arch.n_layer === 1 ? "layer" : "layers"} with ${formatCount(arch.n_head)} attention ${arch.n_head === 1 ? "head" : "heads"} per layer. The mask that blocks attention to future positions is ${arch.use_causal_mask ? "enabled" : "disabled"}.`;
      break;
    case "predictions":
      facts = `There are ${formatCount(arch.vocab_size)} output scores per position. The output weights ${arch.tie_weights ? "share the token embedding table" : "use a separate table"}.`;
      break;
    case "loss":
      facts = `The recorded training batch size is ${formatCount(settings.batch_size)}. See Runs for losses that were actually recorded.`;
      break;
    case "gradients":
      facts = settings.grad_clip === 0 ? "The recorded gradient clipping setting is off."
        : `The recorded limit for the combined gradient norm is ${settings.grad_clip}.`;
      break;
    case "update":
      facts = `The file was saved at step ${formatCount(manifest.step)}. The recorded base learning rate is ${settings.learning_rate}. The saved file uses ${formatCount(manifest.file_bytes)} bytes.`;
      break;
  }
  return <div className="microscope-stage__evidence">
    <h3>From this saved state</h3>
    <p>{facts}</p>
  </div>;
}

export function StageConnections({ stage, manifest, positions }: { stage: StageId; manifest: ModelManifest; positions?: number }) {
  const { n_embd: width, vocab_size: vocab, block_size: limit, parameter_count: parameters } = manifest.architecture;
  const length = positions === undefined ? `T positions (up to ${limit})` : `${positions} retained positions`;
  const stream = `${length} × ${width} features`;
  const scores = `${vocab} scores per position`;
  const connections: Record<StageId, [string, string, string]> = {
    text: ["Dataset sources", "Training and validation text", "The tokeniser reads each split"],
    tokeniser: ["Text and frozen vocabulary", "One vocabulary ID per token", "Token IDs select lookup rows"],
    ids: [length, `One lookup index per position, in 0–${vocab - 1}`, "Embedding table"],
    embeddings: [`${length}, ${width} numbers per lookup row`, stream, "First transformer layer"],
    layers: [stream, `${width} updated features per position`, "Vocabulary scores via the output projection"],
    predictions: [stream, scores, "Next-token choice in generation, or loss in training"],
    loss: [`${scores} and one target ID per training position`, "One average loss across the training batch", "Backward pass"],
    gradients: ["A training loss and the operations used to calculate it", "One derivative for each participating parameter", "Optimiser"],
    update: ["Parameter values and gradients from training", `Updated weights in a model with ${formatCount(parameters)} parameters`, "Next forward pass"],
  };
  const [input, output, next] = connections[stage];
  const title = stage === "layers" ? "Layer stack connections" : `${lessons[stage].title} connections`;
  return <div className="microscope-stage__connections">
    <TableScroll label={title}><table className="data-table">
      <caption>{title}</caption>
      <thead><tr><th scope="col">Input</th><th scope="col">Operation</th><th scope="col">Output</th><th scope="col">Next use</th></tr></thead>
      <tbody><tr><td>{input}</td><td>{lessons[stage].action}</td><td>{output}</td><td>{next}</td></tr></tbody>
    </table></TableScroll>
    <small>Configured shapes for save {manifest.step}, <GlossaryTerm term="Revision">revision</GlossaryTerm> <code title={manifest.revision}>{shortId(manifest.revision, "revision")}</code>.
      {positions !== undefined ? ` The last calculated input retained ${positions} positions.` : " T is the number of positions in one input."}</small>
  </div>;
}

export function ProcessDiagram({ stage, onChange, manifest, run, architecturePath, frequencyPath, promptLink, positions }: {
  stage: StageId;
  onChange: (stage: StageId) => void;
  manifest?: ModelManifest;
  run?: RunInfo;
  positions?: number;
  architecturePath?: string;
  frequencyPath?: string;
  promptLink?: { path: string; label: string };
}) {
  const base = useId();
  const tabs = useRef<Array<HTMLButtonElement | null>>([]);
  const lesson = lessons[stage];
  function onKeyDown(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    let next: number;
    switch (event.key) {
      case "ArrowLeft": next = (index + stageIds.length - 1) % stageIds.length; break;
      case "ArrowRight": next = (index + 1) % stageIds.length; break;
      case "Home": next = 0; break;
      case "End": next = stageIds.length - 1; break;
      default: return;
    }
    event.preventDefault();
    const target = stageIds[next];
    if (target !== undefined) onChange(target);
    tabs.current[next]?.focus();
  }

  return (
    <section className="microscope-flow" aria-labelledby={`${base}-title`}>
      <div className="microscope-flow__title">
        <h2 id={`${base}-title`}>From text to updated weights</h2>
        <p>Choose a stage to see what goes in, what comes out and what training changes.</p>
      </div>
      <div className="microscope-flow__stages" role="tablist" aria-label="Model stages">
        {stageIds.map((id, index) => (
          <button key={id} type="button" role="tab" className="selectable" id={`${base}-tab-${id}`} ref={button => { tabs.current[index] = button; }}
            aria-controls={`${base}-panel`} aria-selected={stage === id} aria-label={lessons[id].title}
            tabIndex={stage === id ? 0 : -1} onClick={() => onChange(id)} onKeyDown={event => onKeyDown(event, index)}>
            <span>{lessons[id].title}</span>
            <small>{lessons[id].action}</small>
            {index < stageIds.length - 1 && <span className="microscope-flow__arrow" aria-hidden="true">→</span>}
          </button>
        ))}
      </div>
      <section className="microscope-stage" role="tabpanel" id={`${base}-panel`} aria-labelledby={`${base}-tab-${stage}`} tabIndex={0}>
        <div className="microscope-stage__intro">
          <h3>{lesson.title}</h3>
          <p>{lesson.what}</p>
          {architecturePath && <Link to={architecturePath}>Inspect this architecture</Link>}
        </div>
        <dl className="microscope-stage__io">
          <div><dt>Why it matters</dt><dd>{lesson.why}</dd></div>
          <div><dt>Input</dt><dd><GlossedText text={lesson.input} terms={[["dataset", "Dataset"], ["tokens", "Token"], ["token", "Token"], ["vector", "Vector"], ["vectors", "Vector"]]} /></dd></div>
          <div><dt>Output</dt><dd>{lesson.output}</dd></div>
          <div><dt>What changes</dt><dd>{lesson.fixed}</dd></div>
        </dl>
        {manifest && <StageConnections stage={stage} manifest={manifest} positions={positions} />}
        {manifest && run && <SavedEvidence stage={stage} manifest={manifest} run={run} />}
        {stage === "tokeniser" && frequencyPath && <Link to={frequencyPath}>Explore saved token frequencies</Link>}
        {promptLink && <Link to={promptLink.path}>{promptLink.label}</Link>}
        <details className="microscope-details" key={stage}>
          <summary>Before training, during training and at inference</summary>
          <dl className="microscope-stage__phases">
            <div><dt>Before training</dt><dd>{lesson.before}</dd></div>
            <div><dt>During training</dt><dd>{lesson.training}</dd></div>
            <div><dt>At inference</dt><dd>{lesson.inference}</dd></div>
          </dl>
        </details>
        <Link to={lesson.guide}>Read the guide for {lesson.title.toLowerCase()}</Link>
      </section>
    </section>
  );
}
