import { Link } from "react-router";
import type { RunInfo, SavedModelFormat } from "../../api/types";
import { ContextHelp } from "../../components/ContextHelp";
import { Explained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { TableScroll } from "../../components/TableScroll";
import { guideHref } from "../../content/guideSlugs";
import type { ModelManifest, SavedObservation } from "./modelState";
import { stepTitle } from "./stepLabels";
import { microscopeSearch } from "./paths";

const count = formatCount;
const bytes = (size: number) => `${count(size)} bytes`;
const format = (manifest: ModelManifest) => manifest.format === "checkpoint" ? "Full checkpoint" : "Weights-only snapshot";
const switchLabel = (enabled: boolean) => enabled ? "On" : "Off";

/** A fact whose name has its explanation one action away (`ContextHelp`). */
function StateFact({ label, value, explanation }: { label: string; value: string; explanation: string }) {
  return <div className="context-help-fact">
    <dt className="context-help-row">
      <span>{label}</span>
      <ContextHelp term={label.toLowerCase()}><p>{explanation}</p></ContextHelp>
    </dt>
    <dd>{value}</dd>
  </div>;
}

/** `folded`: the save's name, what it is and the link comparing it with the starting weights; the facts and Verify wait behind the screen's button. */
export function SavedState({ run, manifest, onRefresh, folded = false }: { run: RunInfo; manifest: ModelManifest; onRefresh?: () => void; folded?: boolean }) {
  const arch = manifest.architecture;
  const steps = [...new Set([...run.checkpoints, ...(run.snapshots ?? [])])].sort((a, b) => a - b);
  const trained = manifest.step === 0 ? steps.at(-1) : manifest.step;
  const initialPair = steps[0] === 0 && trained !== undefined && trained > 0
    ? microscopeSearch({ runId: run.id, step: 0, compare: trained, view: "tensors" }) : undefined;
  return <section className="microscope-state" aria-label="Saved model state">
    <div className="microscope-state__head">
      <div>
        <h2>{stepTitle(run, manifest.step)}</h2>
        <p>{manifest.step === 0 ? "These are the weights the run saved before its first update."
          : "These are the weights saved after the selected number of training updates."}</p>
      </div>
      {onRefresh && !folded && <Explained action="microscope.saved.verify">
        {control => <button {...control} type="button" className="button button--small" onClick={onRefresh}>Verify saved state again</button>}
      </Explained>}
    </div>
    {!folded && <><dl className="microscope-state__facts">
      <StateFact label="Saved format" value={format(manifest)}
        explanation="A full checkpoint stores the weights and extra training state, such as optimiser statistics. A snapshot keeps the model for inspection and prediction." />
      <StateFact label="File size" value={bytes(manifest.file_bytes)}
        explanation="The exact number of bytes in this saved file, including its metadata and any saved training state." />
      <StateFact label="Unique parameters" value={count(arch.parameter_count)}
        explanation="Parameters are the adjustable numbers the model uses. Training changes their values. The model build fixes how many there are. A table shared by two parts counts once." />
      <StateFact label="Weight data" value={bytes(arch.parameter_bytes)}
        explanation="The bytes used by the saved parameter values alone, four per value. Running the model also takes memory for temporary calculations and other data." />
    </dl></>}
    {initialPair && <p><Link to={`/microscope?${initialPair}`}>Compare starting weights with step {trained}</Link></p>}
  </section>;
}

const comparisons: ReadonlyArray<[string, (m: ModelManifest) => string]> = [
  ["Saved format", format],
  ["File size", m => bytes(m.file_bytes)],
  ["Unique parameters", m => count(m.architecture.parameter_count)],
  ["Weight data", m => bytes(m.architecture.parameter_bytes)],
  ["Vocabulary entries", m => count(m.architecture.vocab_size)],
  ["Layers", m => count(m.architecture.n_layer)],
  ["Heads per layer", m => count(m.architecture.n_head)],
  ["Values per head", m => count(m.architecture.head_size)],
  ["Model width", m => count(m.architecture.n_embd)],
  ["Context length", m => count(m.architecture.block_size)],
  ["Dropout setting", m => String(m.architecture.dropout)],
  ["Position embeddings", m => switchLabel(m.architecture.use_position)],
  ["Causal mask", m => switchLabel(m.architecture.use_causal_mask)],
  ["Residual connections", m => switchLabel(m.architecture.use_residual)],
  ["Layer normalisation", m => switchLabel(m.architecture.use_layer_norm)],
  ["Feed-forward block", m => switchLabel(m.architecture.use_mlp)],
  ["Shared input and output weights", m => switchLabel(m.architecture.tie_weights)],
];

const architectureHelp = [
  ["Vocabulary entries", "The distinct tokens the tokeniser can use."],
  ["Layers", "The number of times the model transforms the token vectors."],
  ["Attention heads", "Parallel parts of each layer that gather information from input positions. Each works with a portion of the model width."],
  ["Model width", "How many numbers describe each position in the model."],
  ["Context length", "The maximum number of input positions the model sees at once."],
  ["Dropout", "The chance of temporarily dropping some values during training."],
  ["Position embeddings", "Learned rows of numbers that give the model information about token positions."],
  ["Causal mask", "The switch that blocks attention to later positions."],
  ["Residual connections", "Paths that add a layer's changes to its existing input."],
  ["Layer normalisation", "Rescales the values for a position as the model works through its layers."],
  ["Feed-forward block", "A part of each layer that reshapes the values at one position at a time."],
  ["Shared input and output weights", "The model uses one table to look up token rows and to score next-token choices."],
] as const;

export function SavedComparison({ run, primary, comparison, format }: {
  run: RunInfo; primary: ModelManifest; comparison: ModelManifest; format?: SavedModelFormat;
}) {
  return <details className="microscope-comparison" open>
    <summary>Compare the saved model states</summary>
    <p>See what training changed between these two saves of the same run. Their verified feature coordinates let you compare one weight at the same row and column.</p>
    <div className="compare-model-links">
      <Link to={`/microscope?${microscopeSearch({ runId: run.id, step: primary.step, format, compare: comparison.step, view: "architecture" })}`}>Compare the saved architecture</Link>
      <Link to={`/microscope?${microscopeSearch({ runId: run.id, step: primary.step, format, compare: comparison.step, view: "tensors" })}`}>Compare the same saved weight cells</Link>
      <Link to={`/microscope?${microscopeSearch({ runId: run.id, step: primary.step, format, compare: comparison.step, view: "prompt" })}`}>Compare predictions for one input</Link>
    </div>
    <p>A and B are exact saved revisions. A later step shows more training updates. Judge performance on a named task with common input.</p>
    <details className="microscope-details microscope-comparison__help">
      <summary>What the build settings mean</summary>
      <dl className="microscope-stage__phases">
        {architectureHelp.map(([label, explanation]) => <div key={label}><dt>{label}</dt><dd>{explanation}</dd></div>)}
      </dl>
      <p><Link to={guideHref("docs/concepts/parameters.md")}>Learn how the model uses its parameters</Link></p>
    </details>
    <TableScroll label="Saved state comparison">
      <table className="data-table">
        <caption className="visually-hidden">Saved state comparison</caption>
        <thead><tr>
          <th scope="col">Saved detail</th>
          <th scope="col">{stepTitle(run, primary.step)}</th>
          <th scope="col">{stepTitle(run, comparison.step)}</th>
        </tr></thead>
        <tbody>
          {comparisons.map(([label, value]) => <tr key={label}>
            <th scope="row">{label}</th><td>{value(primary)}</td><td>{value(comparison)}</td>
          </tr>)}
        </tbody>
      </table>
    </TableScroll>
  </details>;
}

export function SavedSources({ primary, comparison }: { primary: SavedObservation; comparison?: SavedObservation }) {
  const { runId, step } = primary.selection;
  const query = new URLSearchParams({ run: runId, step: String(step) });
  return <div className="microscope-sources">
    <p><Link to={`/explore?${query}`}>Open step {step} in Explore</Link> for prompt calculations. Explore is a separate view. It reads the currently available saved step. The verified revision below covers this workspace only.</p>
    {comparison && <p><Link to={`/explore?run=${encodeURIComponent(runId)}&step=${comparison.selection.step}`}>Open step {comparison.selection.step} in Explore</Link>.</p>}
    <details className="microscope-details">
      <summary>Source and terminal guide</summary>
      <ul>
        <li><Link to="/guides/source/server/modellab/model/gpt.py">Read the GPT model code</Link></li>
        <li><Link to="/guides/source/server/modellab/training/loop.py">Read the training loop</Link></li>
        <li><Link to={guideHref("docs/manual-training-requests.md")}>Run a training request from a terminal</Link></li>
      </ul>
    </details>
    {(comparison ? [primary, comparison] : [primary]).map(({ raw, manifest }) =>
      <details className="microscope-details" key={manifest.revision}>
        <summary>Raw manifest for step {count(manifest.step)}</summary>
        <p>The exact response from the server for this save, including its verified revision, settings and frozen tokeniser fingerprint.</p>
        <pre>{raw}</pre>
      </details>)}
  </div>;
}
