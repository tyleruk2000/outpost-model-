import { Fragment, useId, useState } from "react";
import { HeatLegend, Heatmap, type HeatCell } from "../../../components/Heatmap";
import { Histogram } from "../../../components/Histogram";
import { TableScroll } from "../../../components/TableScroll";
import { formatCount } from "../../../components/format";
import type { Piece } from "../prompt/promptApi";
import { shortPiece } from "../vocabulary";
import type { CellValue, Statistics, TensorWindow, WindowArm } from "./tensorApi";
import { shortId } from "../../../components/recordNames";

export function displayCell(value: CellValue | undefined): string {
  if (value === "nan") return "NaN";
  if (value === "+inf") return "+∞";
  if (value === "-inf") return "−∞";
  if (value == null) return "Unavailable";
  return Object.is(value, -0) ? "-0" : String(value);
}

function displayScale(value: number): string {
  if (value === 0) return "0";
  return String(Number(value.toPrecision(3)));
}

function symmetric(values: (CellValue | undefined)[]): [number, number] {
  const max = Math.max(0, ...values.map(value => typeof value === "number" ? Math.abs(value) : 0)) || 1;
  return [-max, max];
}

function coordinates(result: TensorWindow, cell: Pick<HeatCell, "row" | "col">, pieces?: Piece[]): string {
  if (result.axes.length === 0) return "Scalar";
  const column = result.window.column + cell.col;
  if (result.axes.length === 1) return `Index ${column}`;
  const row = result.window.row + cell.row;
  const piece = pieces?.[row];
  return `Row ${row}${piece ? ` (${shortPiece(piece)})` : ""}, column ${column}`;
}

/**
 * The shown rows' pieces, indexed by row number, for the matrices whose rows are token IDs
 * (server/modellab/model/gpt.py: tok_emb and the output head). The server sends them with the window.
 */
function rowPieces(result: TensorWindow): Piece[] | undefined {
  const shown = result.row_pieces;
  if (!shown?.length || result.axes.length !== 2) return undefined;
  const pieces: Piece[] = [];
  shown.forEach((piece, index) => { if (piece.id === result.window.row + index) pieces[piece.id] = piece; });
  return pieces;
}

/**
 * What one selected number does in the model, for the matrices whose layout is fixed by the GPT build
 * (server/modellab/model/gpt.py: nn.Embedding tables and nn.Linear weights, which are stored output × input).
 */
export function cellMeaning(result: TensorWindow, cell: Pick<HeatCell, "row" | "col">, pieces = rowPieces(result)): string | undefined {
  if (result.axes.length !== 2 || result.array !== "weight") return undefined;
  const row = result.window.row + cell.row, column = result.window.column + cell.col;
  const width = result.tensor.shape[1];
  const piece = pieces?.[row];
  const named = !piece ? "" : piece.kind === "unknown" ? ", the unknown token, used for anything outside the vocabulary"
    : `, the token “${shortPiece(piece, 16)}”`;
  if (result.name === "tok_emb.weight") return `Row ${row} is the learned vector for token ID ${row}${named}. Column ${column} is one of its ${width} features: the model reads this number whenever token ID ${row} is in the input.${result.tensor.aliases.includes("head.weight") ? ` The same table is saved as head.weight, so it also scores token ID ${row} as a possible next token.` : ""}`;
  if (result.name === "pos_emb.weight") return `Row ${row} is the learned vector added at input position ${row}, counted from 0. Column ${column} is one of its ${width} features.`;
  if (/\.(qkv|proj|fc)\.weight$/.test(result.name)) return `This layer multiplies an input vector by this matrix. Row ${row} makes output value ${row}; column ${column} is the input feature it multiplies. So output ${row} gets this number times input feature ${column}, added to the products from the other columns and then to the bias.`;
  return undefined;
}

export type TensorCell = Pick<HeatCell, "row" | "col">;
type CellSelection = { selected: TensorCell; choose: (cell: TensorCell) => void };

function WindowHeatmap({ title, result, values, domain, revision, selected, choose, pieces }: CellSelection & {
  title: string; result: TensorWindow; values: CellValue[]; domain: [number, number]; revision?: string; pieces?: Piece[];
}) {
  const id = useId();
  const [preview, setPreview] = useState<TensorCell | null>(null);
  const { row, column, rows, columns } = result.window;
  const cell = preview ?? selected;
  const matrix = Array.from({ length: rows }, (_, r) => Array.from({ length: columns }, (_, c) => {
    const value = values[r * columns + c];
    return typeof value === "number" ? value : 0;
  }));
  const rowLabels = result.axes.length === 2 ? Array.from({ length: rows }, (_, r) => {
    const piece = pieces?.[row + r];
    return piece ? `${row + r} · ${shortPiece(piece, 6)}` : String(row + r);
  }) : undefined;
  const colLabels = result.axes.length ? Array.from({ length: columns }, (_, c) => String(column + c)) : undefined;
  return <section className="tensor-card tensor-map" aria-labelledby={id}>
    <h3 id={id}>{title}</h3>
    {revision && <p className="tensor-map__revision">Revision <code title={revision}>{shortId(revision, "revision")}</code></p>}
    <Heatmap label={title} values={matrix} rowLabels={rowLabels} colLabels={colLabels} compact
      scale="diverging" onlyZeroNeutral domain={domain} strongest={0} maxCell={28} selected={selected} drawLabels={rows <= 16 && columns <= 16}
      onHover={setPreview} onSelect={cell => { setPreview(null); choose(cell); }} isNone={(r, c) => typeof values[r * columns + c] !== "number"}
      noneLabel="No finite value" formatValue={displayCell} />
    <output className="tensor-map__readout" aria-live="polite">
      {coordinates(result, cell, pieces)} = <code>{displayCell(values[cell.row * columns + cell.col])}</code>
    </output>
  </section>;
}

function BinTable({ label, statistics }: { label: string; statistics: Statistics }) {
  const { edges, counts } = statistics.histogram;
  const constant = statistics.minimum === statistics.maximum;
  return <details className="tensor-detail">
    <summary>Exact bin edges and counts</summary>
    <TableScroll label={label}>
      <table className="data-table">
        <caption className="visually-hidden">{label}</caption>
        <thead><tr><th scope="col">From</th><th scope="col">To</th><th scope="col">Count</th></tr></thead>
        <tbody>{counts.map((count, index) => <tr key={index}>
          <td>{displayCell(edges[index])}</td><td>{displayCell(edges[index + 1])}</td><td>{formatCount(count)}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
    <p>{constant ? "One bin contains all the finite values at the same number."
      : "Each bin includes its lower edge. Only the last bin also includes its upper edge."}</p>
  </details>;
}

function TensorDistribution({ arm, label }: { arm: WindowArm; label: string }) {
  const id = useId();
  const stats = arm.statistics;
  return <section className="tensor-card tensor-distribution" aria-labelledby={id}>
    <h3 id={id}>{label} · Full tensor distribution</h3>
    <p>{formatCount(stats.finite)} finite values. {formatCount(stats.nonfinite)} non-finite values.</p>
    {stats.minimum !== null && stats.maximum !== null ? <>
      <dl className="tensor-statistics">
        <div><dt>Minimum</dt><dd>{displayCell(stats.minimum)}</dd></div>
        <div><dt>Maximum</dt><dd>{displayCell(stats.maximum)}</dd></div>
        <div><dt>Mean</dt><dd>{displayCell(stats.mean)}</dd></div>
        <div><dt>Population standard deviation</dt><dd>{displayCell(stats.population_stddev)}</dd></div>
      </dl>
      <Histogram label={`${label} · finite values by range`}
        histogram={{ min: stats.minimum, max: stats.maximum, counts: stats.histogram.counts }} />
      <p>Value ranges run left to right. Bar height counts finite values in each range.</p>
      <BinTable label={`${label} · exact histogram bins`} statistics={stats} />
    </> : <p>No finite values are available for statistics or histogram bins.</p>}
  </section>;
}

function WindowTable({ result, selected, choose, pieces }: { result: TensorWindow; pieces?: Piece[] } & CellSelection) {
  const [open, setOpen] = useState(false);
  const { row, column, columns } = result.window;
  return <details className="tensor-detail" onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>Exact window values</summary>
    {open && <TableScroll label="Exact window values">
      <table className="data-table">
        <caption className="visually-hidden">Exact window values</caption>
        <thead><tr>
          {result.axes.length ? result.axes.map(axis => <Fragment key={axis}><th scope="col">{axis[0]?.toUpperCase()}{axis.slice(1)}</th>
            {axis === "row" && pieces && <th scope="col">Token</th>}</Fragment>)
            : <th scope="col">Coordinate</th>}
          <th scope="col">{result.comparison ? "A" : "Value"}</th>
          {result.comparison && <><th scope="col">B</th><th scope="col">B − A</th></>}
        </tr></thead>
        <tbody>{result.primary.values.map((value, index) => {
          const cell = { row: Math.floor(index / columns), col: index % columns };
          const chosen = selected.row === cell.row && selected.col === cell.col;
          return <tr key={index} className={chosen ? "tensor-selected-row" : undefined}>
          {result.axes.length === 2 && <td>{row + Math.floor(index / columns)}</td>}
          {result.axes.length === 2 && pieces && <td><code>{pieces[row + cell.row] ? shortPiece(pieces[row + cell.row]!, 16) : "Unavailable"}</code></td>}
          <td><button type="button" className="button button--small" data-no-explain="selection" aria-label={`Select ${coordinates(result, cell).toLowerCase()}`}
            aria-pressed={chosen} onClick={() => choose(cell)}>{result.axes.length ? column + cell.col : "Scalar"}</button></td>
          <td>{displayCell(value)}</td>
          {result.comparison && <><td>{displayCell(result.comparison.values[index])}</td>
            <td>{displayCell(result.difference?.values[index])}</td></>}
        </tr>; })}</tbody>
      </table>
    </TableScroll>}
  </details>;
}

export function TensorReadout({ result, initialCell, onCell }: { result: TensorWindow; initialCell?: TensorCell; onCell?: (cell: TensorCell) => void }) {
  const pieces = rowPieces(result);
  const [selected, setSelected] = useState(initialCell ?? { row: 0, col: 0 });
  function choose({ row, col }: TensorCell) {
    setSelected({ row, col });
    onCell?.({ row, col });
  }
  const a = result.primary;
  const b = result.comparison;
  const delta = result.difference;
  const common = symmetric([a.statistics.minimum, a.statistics.maximum, b?.statistics.minimum, b?.statistics.maximum]);
  const differenceDomain = delta ? symmetric(delta.values) : undefined;
  const { row, column, rows, columns } = result.window;
  const scope = result.axes.length === 2
    ? `Rows ${row}–${row + rows - 1}, columns ${column}–${column + columns - 1}`
    : result.axes.length === 1 ? `Indices ${column}–${column + columns - 1}` : "One scalar value";
  return <div className="tensor-readout">
    <p><strong>{scope}</strong></p>
    <div className="tensor-cluster">
      <HeatLegend domain={common} scale="diverging" format={displayScale}
        caption={b ? "Shared signed scale for A and B" : "Signed scale for the full tensor"} />
      {differenceDomain && <HeatLegend domain={differenceDomain} scale="diverging" format={displayScale}
        caption="Signed difference scale for this window" />}
    </div>
    <p className="tensor-muted">Blue marks negative values, neutral marks zero and red marks positive values. Stronger colours mark larger magnitudes.
      Blank cells have no finite number on the scale. Use the arrow keys to preview a number. Press Enter or choose a table row to select that coordinate in every view.</p>
    <div className={b ? "tensor-maps tensor-maps--comparison" : "tensor-maps"}>
      <WindowHeatmap selected={selected} choose={choose} title={`A · saved step ${a.source.step}`} result={result} values={a.values} domain={common} revision={a.source.revision} pieces={pieces} />
      {b && <WindowHeatmap selected={selected} choose={choose} title={`B · saved step ${b.source.step}`} result={result} values={b.values} domain={common} revision={b.source.revision} pieces={pieces} />}
      {delta && differenceDomain && <WindowHeatmap selected={selected} choose={choose} title="Difference · B − A" result={result} values={delta.values} domain={differenceDomain} pieces={pieces} />}
    </div>
    {cellMeaning(result, selected, pieces) && <p className="tensor-meaning" aria-live="polite"><strong>The selected number.</strong> {cellMeaning(result, selected, pieces)}</p>}
    {b && <p className="tensor-muted">B − A subtracts the value in A from B at the same coordinate. It shows the change between these
      saves and can cover several updates. A difference is unavailable when either value is non-finite.</p>}
    <WindowTable result={result} selected={selected} choose={choose} pieces={pieces} />
    <div className="tensor-distributions">
      <TensorDistribution arm={a} label={`A · step ${a.source.step}`} />
      {b && <TensorDistribution arm={b} label={`B · step ${b.source.step}`} />}
    </div>
  </div>;
}
