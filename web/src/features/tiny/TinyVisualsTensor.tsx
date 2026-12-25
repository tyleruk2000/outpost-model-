import { useCallback, useMemo, useState, type ReactNode } from "react";
import { Explained } from "../../components/ControlHelp";
import { formatPercent } from "../../components/format";
import { HeatLegend, Heatmap, type HeatCell } from "../../components/Heatmap";
import { Histogram } from "../../components/Histogram";
import { count, type Depth, type Parameter, type Tensor, type Trace } from "./types";
import { tensorMeaning, tokenText } from "./TinyVisualsNetwork";

import { ActivationLesson } from "./TinyTeaching";
import { AttentionRelationships, FeedForwardRelationships, type FeedForwardArray } from "./TinyRelationships";
import { partNumber } from "../../components/partNumbers";

const pageSize = 32;
const percent = (share: number) => formatPercent(share, { significant: 3 });
const exact = (value: number | boolean | undefined) => value === undefined ? "—" : Object.is(value, -0) ? "-0" : String(value);

function coordinate(index: number, shape: number[]) {
  const result: number[] = [];
  for (let d = shape.length - 1; d >= 0; d--) {
    const width = shape[d]!;
    result.unshift(index % width);
    index = Math.floor(index / width);
  }
  return `[${result.join(", ")}]`;
}

function dimensions(shape: number[]) {
  return shape.join(" × ");
}

function signedRange(...arrays: number[][]): [number, number] {
  let largest = 0;
  for (const array of arrays) for (const value of array) largest = Math.max(largest, Math.abs(value));
  return [-(largest || 1), largest || 1];
}

function distribution(values: number[]) {
  const min = Math.min(...values);
  const max = Math.max(...values);
  if (min === max) return { min, max, counts: [values.length] };
  const counts = Array<number>(24).fill(0);
  for (const value of values) {
    const bin = Math.min(counts.length - 1, Math.floor((value - min) / (max - min) * counts.length));
    counts[bin] = counts[bin]! + 1;
  }
  return { min, max, counts };
}

function ArrayTable({ depth, shape, columns, index, onSelect }: {
  depth: Depth; shape: number[]; columns: { label: string; values: number[] }[]; index: number; onSelect: (index: number) => void;
}) {
  const [open, setOpen] = useState(false);
  const total = columns[0]?.values.length ?? 0;
  const first = Math.floor(index / pageSize) * pageSize;
  const end = Math.min(first + pageSize, total);
  if (!total) return null;
  return <details className="tiny-detail" open={depth !== "Beginner" || undefined} onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>Exact values · {count(total)} cells</summary>
    {(open || depth !== "Beginner") && <>
      <div className="tiny-scroll" role="region" aria-label="Exact recorded values table" tabIndex={0}>
        <table>
          <caption>Cells {first + 1}–{end} of {count(total)} · Shape {dimensions(shape)}</caption>
          <thead><tr><th scope="col">Coordinate</th>{columns.map(column => <th scope="col" key={column.label}>{column.label}</th>)}</tr></thead>
          <tbody>{Array.from({ length: end - first }, (_, i) => {
            const cell = first + i;
            const at = coordinate(cell, shape);
            return <tr key={at} className={cell === index ? "tiny-table__selected" : undefined}>
              <th scope="row"><button type="button" className="button" data-no-explain="selection" aria-label={`Select ${at}`} aria-pressed={cell === index}
                onClick={() => onSelect(cell)}>{at}</button></th>
              {columns.map(column => <td key={column.label}>{exact(column.values[cell])}</td>)}
            </tr>;
          })}</tbody>
        </table>
      </div>
      {total > pageSize && <div className="tiny-actions">
        <button className="button" type="button" data-no-explain="paging" disabled={!first} onClick={() => onSelect(first - pageSize)}>Previous cells</button>
        <button className="button" type="button" data-no-explain="paging" disabled={end >= total} onClick={() => onSelect(end)}>Next cells</button>
      </div>}
    </>}
  </details>;
}

function CellFacts({ label, index, shape, facts, children }: {
  label: string; index: number; shape: number[]; facts: { label: string; value: ReactNode }[]; children?: ReactNode;
}) {
  return <section aria-label={label} className="tiny-cell-facts" aria-live="polite">
    <h5>Selected {coordinate(index, shape)}</h5>
    <dl>{facts.map(fact => <div key={fact.label}><dt>{fact.label}</dt><dd>{fact.value}</dd></div>)}</dl>
    {children}
  </section>;
}

function TensorMap({ label, tensor, index, onSelect, domain, compact, nonNegative = false, rowLabels, colLabels }: {
  label: string; tensor: Tensor; index: number; onSelect: (index: number) => void; domain?: [number, number];
  compact?: boolean; nonNegative?: boolean; rowLabels?: string[]; colLabels?: string[];
}) {
  const cols = tensor.shape.at(-1) ?? 1;
  const matrix = useMemo(() => Array.from({ length: tensor.values.length / cols },
    (_, row) => tensor.values.slice(row * cols, (row + 1) * cols).map(Number)), [tensor.values, cols]);
  const mapRows = useMemo(() => rowLabels ?? (tensor.shape.length === 1 ? ["Vector"] :
    Array.from({ length: matrix.length }, (_, index) => `Row ${index}`)), [rowLabels, matrix.length, tensor.shape.length]);
  const mapColumns = useMemo(() => colLabels ?? Array.from({ length: cols }, (_, index) =>
    `${tensor.shape.length === 1 ? "Index" : "Column"} ${index}`), [colLabels, cols, tensor.shape.length]);
  return <div className="tiny-tensor-map">
    <Heatmap label={label} values={matrix} domain={domain} scale={nonNegative ? "sequential" : "diverging"} onlyZeroNeutral={!nonNegative}
      maxCell={40} strongest={0} compact={compact} formatValue={exact} rowLabels={mapRows} colLabels={mapColumns} drawLabels={false}
      selected={{ row: Math.floor(index / cols), col: index % cols }}
      onSelect={({ row, col }) => onSelect(row * cols + col)} />
  </div>;
}

type Moment = "m_before" | "v_before" | "m_after" | "v_after";
const momentNames: Record<Moment, string> = {
  m_before: "First moment before", m_after: "First moment after",
  v_before: "Second moment before", v_after: "Second moment after",
};

function Optimiser({ parameter, index, onSelect, lr, depth }: {
  parameter: Parameter; index: number; onSelect: (index: number) => void; lr?: number; depth: Depth;
}) {
  const [field, setField] = useState<Moment>(parameter.m_after ? "m_after" : "v_after");
  const moment = parameter[field];
  if (!moment) return null;
  const { before, t, betas, decay, epsilon, m_after: first, v_after: second } = parameter;
  const correction = before && t && betas?.[0] !== undefined && betas?.[1] !== undefined &&
    first?.[index] !== undefined && second?.[index] !== undefined && lr !== undefined && decay !== undefined && epsilon !== undefined
    ? {
        first: first[index] / (1 - betas[0] ** t),
        second: second[index] / (1 - betas[1] ** t),
        decay: before[index]! * lr * decay,
      }
    : null;
  return <details className="tiny-detail">
    <summary>AdamW moments and arithmetic</summary>
    {parameter.m_before === null && <p>At the first update, AdamW’s running averages start from zero.</p>}
    <Explained id="tiny.tensor.moment">{control => <label>Moment <select {...control} value={field} onChange={event => setField(event.target.value as Moment)}>
      {(Object.keys(momentNames) as Moment[]).filter(key => Array.isArray(parameter[key])).map(key =>
        <option key={key} value={key}>{momentNames[key]}</option>)}
    </select></label>}</Explained>
    <ArrayTable depth={depth} shape={parameter.shape} columns={[{ label: momentNames[field], values: moment }]} index={index} onSelect={onSelect} />
    <p>Selected {coordinate(index, parameter.shape)} · {momentNames[field]} <code>{exact(moment[index])}</code></p>
    {correction && lr !== undefined && epsilon !== undefined && <p>
      AdamW divides the running averages by 1 − βᵗ. The corrected averages are <code>{correction.first.toPrecision(6)}</code> and <code>{correction.second.toPrecision(6)}</code>.
      Weight decay subtracts <code>{correction.decay.toPrecision(6)}</code>. The gradient term subtracts <code>{(lr * correction.first / (Math.sqrt(correction.second) + epsilon)).toPrecision(6)}</code>.
      The saved result uses float32 rounding.
    </p>}
  </details>;
}

export function ParameterVisuals({ parameter, depth, index, onSelect, lr, gradients = false, vocabulary, rowKind }: {
  parameter: Parameter; depth: Depth; index: number; onSelect: (index: number) => void; lr?: number; gradients?: boolean;
  vocabulary?: string[]; rowKind?: "tokens" | "positions";
}) {
  const { after, before, shape, gradient, gradient_clipped: clipped } = parameter;
  const delta = useMemo(() => before?.map((value, i) => after[i]! - value), [after, before]);
  const weightDomain = useMemo(() => signedRange(after, before ?? []), [after, before]);
  const gradientDomain = useMemo(() => signedRange(gradient ?? [], clipped ?? []), [gradient, clipped]);
  const deltaDomain = useMemo(() => signedRange(delta ?? []), [delta]);
  const values = gradients ? clipped ?? gradient : after;
  const [showDistribution, setShowDistribution] = useState(gradients);
  const histogram = useMemo(() => showDistribution && values?.length ? distribution(values) : undefined, [values, showDistribution]);
  const distributionLabel = gradients ? `Gradient distribution ${clipped ? "after" : "before"} clipping` : "Saved weight distribution";
  const rowLabels = useMemo(() => {
    if (!rowKind) return undefined;
    return Array.from({ length: shape[0] ?? 0 }, (_, row) => {
      if (rowKind === "positions") return `Position ${partNumber(row)}`;
      return vocabulary?.[row] !== undefined ? `Token ${row} ${tokenText(vocabulary, row)}` : `Token ${row}`;
    });
  }, [vocabulary, rowKind, shape]);
  const columns = gradients ? [
    ...(gradient ? [{ label: "Before clipping", values: gradient }] : []),
    ...(clipped ? [{ label: "After clipping", values: clipped }] : []),
  ] : [
    ...(before ? [{ label: "Before", values: before }] : []),
    { label: before ? "After" : "Saved weight", values: after },
    ...(delta ? [{ label: "Difference", values: delta }] : []),
  ];
  if (!columns.length || !values?.length) return <p>No gradients were saved for this parameter.</p>;
  const shared = gradients ? gradientDomain : weightDomain;
  const rowLabel = rowLabels?.[Math.floor(index / (shape.at(-1) ?? 1))];
  return <>
    <div className="tiny-tensor-grid">
      {columns.map(column => <section key={column.label} className="tiny-tensor-tile" aria-label={column.label}>
        <h5>{column.label}</h5>
        <TensorMap label={`${column.label} heatmap`} tensor={{ shape, values: column.values }} index={index}
          onSelect={onSelect} domain={column.label === "Difference" ? deltaDomain : shared} rowLabels={rowLabels} compact />
      </section>)}
    </div>
    <div className="tiny-scales">
      <HeatLegend domain={shared} scale="diverging" caption={gradients ? "Shared gradient scale" : before ? "Before and after share a scale" : "Saved weight scale"} />
      {delta && !gradients && <HeatLegend domain={deltaDomain} scale="diverging" caption="Difference scale" />}
    </div>
    <CellFacts label={gradients ? "Selected gradient" : "Selected weight"} index={index} shape={shape}
      facts={columns.map(column => ({ label: column.label, value: exact(column.values[index]) }))}>
      {rowLabel && <p className="tiny-note">{rowLabel}</p>}
    </CellFacts>
    <div className="tiny-actions">
      <button type="button" className="button" aria-expanded={showDistribution} onClick={() => setShowDistribution(!showDistribution)}>
        {showDistribution ? "Hide distribution" : "Show distribution"}
      </button>
    </div>
    {histogram && <section>
      <h5>{distributionLabel}</h5>
      <Histogram histogram={histogram} label={distributionLabel} colour={gradients ? 2 : 1} height={90} />
    </section>}
    <ArrayTable depth={depth} shape={shape} columns={columns} index={index} onSelect={onSelect} />
    {!gradients && <Optimiser depth={depth} parameter={parameter} index={index} onSelect={onSelect} lr={lr} />}
    {depth !== "Beginner" && <p className="tiny-note">Shape {dimensions(shape)} · {count(values.length)} values. Coordinates start at zero.</p>}
  </>;
}

type ForwardName = keyof typeof tensorMeaning;
export const arrayLabel = (name: string) => tensorMeaning[name as ForwardName]?.[0] ?? name.replaceAll("_", " ");
export const arrayMeaning = (name: string) => tensorMeaning[name as ForwardName]?.[1];

export function ActivationVisuals({ trace, depth, tensor, name, position, setPosition, vocabulary, selectedColumn=0, changeColumn, selectNeuron }: {
  trace: Trace; depth: Depth; tensor: Tensor; name: string; position: number; setPosition: (position: number) => void; vocabulary: string[]; selectedColumn?:number; changeColumn?:(c:number)=>void; selectNeuron?:(array:FeedForwardArray,column:number)=>void;
}) {
  const [localColumn, setLocalColumn] = useState(0);
  const setColumn = changeColumn ?? setLocalColumn;
  const cols = tensor.shape.at(-1) ?? 1;
  const rows = tensor.values.length / cols;
  const column = Math.min(changeColumn ? selectedColumn : localColumn,cols-1);
  const row = Math.min(position, rows - 1);
  const index = row * cols + column;
  const onSelect = (cell: number) => {
    setPosition(Math.floor(cell / cols));
    setColumn(cell % cols);
  };
  const label = arrayLabel(name);
  const useVocabulary = ["logits", "probabilities", "after_logits", "after_probabilities"].includes(name);
  const colLabels = useVocabulary && vocabulary.length ? vocabulary.map((_, id) => tokenText(vocabulary, id)) : undefined;
  const nonNegative = ["attention", "probabilities", "after_probabilities", "excluded"].includes(name);
  return <>
    <ActivationLesson trace={trace} name={name} position={row} column={column} />
    {name.startsWith("mlp_") && <FeedForwardRelationships trace={trace} position={row} array={name} column={column} onSelect={selectNeuron} />}
    <h5>{label} <span className="tiny-shape">{dimensions(tensor.shape)}</span></h5>
    {name === "queries_keys_values" && <div className="tiny-qkv-groups" role="group" aria-label="Query key value column groups">
      {["Query", "Key", "Value"].map((group, i) => <button className="button" type="button" data-no-explain="selection" key={group} aria-pressed={Math.floor(column / (cols / 3)) === i} onClick={() => setColumn(i * cols / 3)}>{group}<small>{["This position’s matching vector", "Vector other positions compare against", "Information blended into the result"][i]}</small><small>Columns {i * cols / 3}–{(i + 1) * cols / 3 - 1}</small></button>)}
    </div>}
    <TensorMap label={`${label} heatmap`} tensor={tensor} index={index} onSelect={onSelect}
      domain={nonNegative ? [0, 1] : undefined} nonNegative={nonNegative} colLabels={colLabels}
      rowLabels={Array.from({ length: rows }, (_, i) => `Position ${partNumber(i)}`)} />
    <CellFacts label="Selected activation" index={index} shape={tensor.shape}
      facts={[{ label: useVocabulary ? tokenText(vocabulary, column) : "Value", value: exact(tensor.values[index]) }]} />
    {arrayMeaning(name) && <p className="tiny-note">{arrayMeaning(name)}</p>}
    <ArrayTable depth={depth} shape={tensor.shape} columns={[{ label, values: tensor.values }]} index={index} onSelect={onSelect} />
  </>;
}

export function AttentionVisuals({ trace, tensor, position, setPosition, depth, keyPosition: sharedKey, setKeyPosition: changeKey }: {
  trace: Trace; tensor: Tensor; position: number; setPosition: (position: number) => void; depth: Depth; keyPosition?:number; setKeyPosition?:(k:number)=>void;
}) {
  const [localKey, setLocalKey] = useState(0);
  const keyPosition=sharedKey ?? localKey, setKeyPosition=changeKey ?? setLocalKey;
  const cols = tensor.shape.at(-1) ?? 1;
  const rows = tensor.values.length / cols;
  const mask = trace.forward?.excluded?.values;
  const scores = trace.forward?.scaled_scores?.values;
  const values = useMemo(() => Array.from({ length: rows },
    (_, row) => tensor.values.slice(row * cols, (row + 1) * cols)), [rows, cols, tensor.values]);
  const isBlocked = useCallback((row: number, col: number) => Boolean(mask?.[row * cols + col]), [cols, mask]);
  const query = Math.min(position, rows - 1);
  const index = query * cols + keyPosition;
  const at = (i: number) => trace.inputs?.[i] !== undefined && trace.vocabulary
    ? `${partNumber(i)} ${tokenText(trace.vocabulary, trace.inputs[i]!)}` : partNumber(i);
  const select = ({ row, col }: Pick<HeatCell, "row" | "col">) => {
    setPosition(row);
    setKeyPosition(col);
  };
  const blocked = isBlocked(query, keyPosition);
  return <>
    <AttentionRelationships trace={trace} tensor={tensor} query={query} selectedKey={keyPosition} select={(row, col) => select({row, col})} />
    <details className="tiny-detail"><summary>Compact attention heatmap</summary>
    <h5>Query positions ↓ <span className="tiny-shape">Key positions →</span></h5>
    <Heatmap label="Causal attention map" values={values} domain={[0, 1]} curve="sqrt"
      rowLabels={values.map((_, i) => partNumber(i))} colLabels={Array.from({ length: cols }, (_, i) => partNumber(i))}
      isNone={mask ? isBlocked : undefined} noneLabel="Blocked" formatValue={percent} formatLegendValue={percent}
      strongest={0} selected={{ row: query, col: keyPosition }} onSelect={select} maxCell={26} />
    </details>
    <section className="tiny-cell-facts" aria-label="Selected attention cell" aria-live="polite">
      <h5>Query {at(query)} → key {at(keyPosition)}</h5>
      <p>{blocked ? "Blocked by the causal mask" : <>Attention weight <code>{exact(tensor.values[index])}</code></>}
        {scores && <> · Score before masking <code>{exact(scores[index])}</code></>}</p>
    </section>
    <ArrayTable depth={depth} shape={tensor.shape}
      columns={[{ label: "Attention weight", values: tensor.values }, ...(mask ? [{ label: "Blocked", values: mask }] : []), ...(scores ? [{ label: "Score before masking", values: scores }] : [])]}
      index={index} onSelect={i => select({ row: Math.floor(i / cols), col: i % cols })} />
  </>;
}
