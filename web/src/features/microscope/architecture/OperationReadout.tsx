import { Link, useSearchParams } from "react-router";
import { Heatmap } from "../../../components/Heatmap";
import { TokenStrip } from "../../../components/TokenStrip";
import { readChatHandoffKey } from "../../chat/chatHandoff";
import { microscopeSearch } from "../paths";
import { ExactRows } from "../prompt/PromptReadout";
import { piecesForStrip } from "../prompt/promptPieces";
import type { OperationEvidence, PromptObservation, PromptSource, PromptBuild, SavedWeightCell } from "../prompt/promptApi";
import type { MicroscopeSelectionPair } from "../selection";
import { operationDescriptions } from "./operations";

const facts: Record<string, string> = {
  bias: "Saved bias", token: "Token feature", position: "Position feature", input: "Incoming value",
  mean: "Row mean", variance: "Population variance", epsilon: "Epsilon", denominator: "Square root of variance plus epsilon",
  scale: "Saved scale", shift: "Saved shift", width: "Features in the full row", permitted_keys: "Permitted keys",
  divisor: "Square root of the head width", score_before_mask: "Score before the mask",
  weight_after_softmax: "Weight after softmax", row_maximum: "Largest permitted score",
  shifted_denominator: "Full shifted sum of exponentials", selected_numerator: "Selected shifted exponential",
  erf: "Gaussian error function at input divided by √2", incoming: "Incoming value", branch: "Branch output",
  probability: "Native next-token probability", vocabulary_size: "IDs in the full vocabulary",
};

const display = (value: number | null) => value === null ? "Excluded" : Object.is(value, -0) ? "-0" : String(value);
const stateCopy = {
  "pass-through": "This operation passes its input through in this build.",
  "disabled": "This operation is switched off in the saved build. There is no output cell to measure.",
  "replace": "The branch output replaces the incoming value because the shortcut is off.",
  "masked": "The chosen key is later than the query. The mask excludes it from the softmax sum and its attention weight is exactly zero.",
};

function SavedWeight({ cell, pair, label, onOpen }: {
  cell: SavedWeightCell; pair: MicroscopeSelectionPair; label: string; onOpen?: (cell: SavedWeightCell) => void;
}) {
  const [address] = useSearchParams();
  const reply = readChatHandoffKey(address);
  const search = microscopeSearch({ runId: pair.primary.runId, step: pair.primary.step, format: pair.primary.format, compare: pair.comparison?.step,
    view: "tensors", tensor: cell.name, reply });
  return <Link to={`/microscope?${search}`} replace={reply !== null} onClick={event => {
    if (event.button === 0 && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey) onOpen?.(cell);
  }}>Open saved {label} at row {cell.row} · column {cell.column}</Link>;
}

function Arm({ row, source, build, label, pair, retained, onOpen, onChoose, activeKey }: {
  row: OperationEvidence; source: PromptSource; build: PromptBuild; label: string;
  pair: MicroscopeSelectionPair; retained: PromptObservation["input"];
  onOpen?: (cell: SavedWeightCell) => void; onChoose?: (key: number) => void; activeKey?: number;
}) {
  const description = operationDescriptions[row.view.operation];
  const { position, first } = retained;
  const totalTerms = row.terms.length + row.omitted_count;
  return <section className="architecture-operation__arm" aria-label={`${label} operation evidence`}>
    <p><strong>{label} · {source.format} at step {source.step}</strong> · CPU evaluation with saved weights</p>
    {row.state !== "active" && <p>{stateCopy[row.state]}</p>}
    <dl className="architecture-component__facts">
      <div><dt>Observed FP32 output</dt><dd>{row.observed === null ? "Unavailable" : display(row.observed)}</dd></div>
      <div><dt>Reconstructed output</dt><dd>{row.reconstructed === null ? "Unavailable" : display(row.reconstructed)}</dd></div>
    </dl>
    {row.observed !== null && row.reconstructed !== null && <p>Reconstruction uses the displayed inputs and includes any unshown terms. The model’s 32-bit calculation can round at different points.</p>}
    {row.attention_weights && <Heatmap label={`${label} attention weights at position ${first + position}`}
      values={[row.attention_weights]} colLabels={retained.ids.map((_, i) => String(i + first))}
      rowLabels={[String(first + position)]} selected={activeKey === undefined ? { row: 0 } : { row: 0, col: activeKey }}
      isNone={(_, col) => col >= (row.facts.permitted_keys ?? retained.ids.length)}
      noneLabel="Excluded by the causal mask" strongest={2} domain={[0, 1]}
      {...(onChoose ? { onSelect: cell => onChoose(cell.col) } : {})} />}
    {Object.keys(row.facts).length > 0 && <dl className="architecture-component__facts">
      {Object.entries(row.facts).map(([name, value]) => <div key={name}>
        <dt>{facts[name] ?? name}</dt><dd>{display(value)}</dd>
      </div>)}
    </dl>}
    {row.omitted_count > 0 && (row.view.operation.endsWith("_norm")
      ? <p>{row.omitted_count} unshown squared differences of {totalTerms}. They sum to {display(row.omitted_contribution)}.
        Add them to the shown sum and divide the full sum by the row width to get population variance.</p>
      : <p>{row.omitted_count} unshown terms of {totalTerms}. Their combined contribution before any final {row.view.operation === "attention_softmax" ? "division" : "scaling or bias"} is {display(row.omitted_contribution)}. Excluded terms have no contribution.</p>)}
    {row.terms.length > 0 && description.axes && <details className="architecture-help">
      <summary>Exact operands</summary>
      <ExactRows label={`${label} exact operands`} columns={["Index", ...description.axes]}
        rows={row.terms.map(term => [String(term.index), display(term.left), display(term.right), display(term.contribution)])} />
    </details>}
    {row.weight && label !== "B" && <p><code>{row.weight.name}</code> · <SavedWeight cell={row.weight} pair={pair} label="weight" onOpen={onOpen} /></p>}
    {row.bias && label !== "B" && <p><code>{row.bias.name}</code> · <SavedWeight cell={row.bias} pair={pair} label={row.view.operation.endsWith("_norm") ? "shift" : "bias"} onOpen={onOpen} /></p>}
    {row.view.operation === "vocabulary_logit" && build.tie_weights && <p>The vocabulary projection reads the same saved table as token lookup.</p>}
    <details className="architecture-help"><summary>Exact source and receipt</summary>
      <dl className="architecture-component__facts">
        <div><dt>Run</dt><dd><code>{source.run_id}</code></dd></div>
        <div><dt>Revision</dt><dd><code>{source.revision}</code></dd></div>
        <div><dt>Vocabulary fingerprint</dt><dd><code>{source.tokeniser.sha256}</code></dd></div>
      </dl>
      <pre>{JSON.stringify(row, null, 2)}</pre>
    </details>
  </section>;
}

export function OperationReadout({ receipt, pair, onOpen, activeKey, onChoose }: {
  receipt: PromptObservation; pair: MicroscopeSelectionPair;
  onOpen?: (cell: SavedWeightCell) => void; activeKey?: number; onChoose?: (key: number) => void;
}) {
  if (receipt.primary.evidence.kind !== "operation") return null;
  const { primary, comparison, input } = receipt;
  const row = receipt.primary.evidence;
  const { key, part, coordinate } = row.view;
  const keyRole = part === "value" ? "Value occurrence" : "Key occurrence";
  return <section className="architecture-operation__receipt" aria-label="Calculated operation">
    <p><strong>Selected occurrence</strong> · retained position {input.position} · original position {input.absolute_position} · token ID {input.ids[input.position]}</p>
    {key !== undefined && <p><strong>{keyRole}</strong> · retained position {key} · original position {input.first + key} · token ID {input.ids[key]}</p>}
    {coordinate !== undefined && <p>{row.view.operation === "vocabulary_logit" ? "Vocabulary ID" : "Output feature"} {coordinate}
      {part && ` in the ${part} projection`}</p>}
    <TokenStrip label="Retained token occurrences" tokens={input.pieces} {...piecesForStrip(input.pieces)} selected={input.position} />
    {input.first > 0 && <p>The first {input.first} original positions are outside this receipt. The model reads position rows starting at 0 in this retained window.</p>}
    <Arm row={row} source={primary.source} pair={pair} build={primary.source.architecture} label={comparison ? "A" : "Saved model"}
      retained={input} onOpen={onOpen} activeKey={activeKey} onChoose={onChoose} />
    {comparison?.evidence.kind === "operation" && <Arm row={comparison.evidence} source={comparison.source}
      pair={pair} build={comparison.source.architecture} label="B" retained={input} activeKey={activeKey} onChoose={onChoose} />}
  </section>;
}
