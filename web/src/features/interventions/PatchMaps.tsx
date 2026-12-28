/**
 * Section 5's four maps of "Swap one activation": the residual stream, the attention and MLP
 * outputs, the heads, and one head by position. Each cell is one patched run's restored share,
 * as the server measured it (`job.py` `_maps`), drawn on a diverging scale fixed at −1 to 1
 * with 0 neutral. A cell beyond that domain, which the colour clamps, carries a symbol, as
 * does a cell whose patched run's top token is the clean answer; every cell is in the table
 * twin with its raw margin. The sentences come from `sentences.ts`'s tested rules.
 */
import { Heatmap, type HeatMark } from "../../components/Heatmap";
import { TableScroll } from "../../components/TableScroll";
import type { MapResult, PatchTable } from "./interventionsApi";
import {
  ABOVE_ONE, asPrinted, BELOW_ZERO, belowZero, beyondDomain, DO_NOT_ADD, headByPositionTable, movedSentence, nothingLocalisedSentence,
  signed, three, type Cell,
} from "./sentences";
import type { MapKind, Site } from "./threeRunsFlow";

/** Whitespace drawn, so a column of spaces can be read. */
export function visiblePiece(piece: string): string {
  return piece.replaceAll(" ", "␣").replaceAll("\n", "↵").replaceAll("\t", "⇥");
}

export const positionLabels = (columns: string[]) => columns.map((piece, position) => `${position} ${visiblePiece(piece)}`);

export const MAP_TITLES: Record<MapKind, string> = {
  resid: "Residual stream",
  outputs: "Attention and MLP outputs",
  heads: "Heads",
  head_by_position: "One head by position",
};

/** What the scale's numbers mean, said under every map of shares. */
export const SHARE_SCALE = "share of the gap restored: 0 means the patch changed nothing, 1 that the clean margin came back in full, below 0 that it moved the other way";

/** The symbols every map uses, said in its legend and readout. */
export const SYMBOLS = { above: "▲", below: "▼", flip: "✓" } as const;

export function mapMarks(table: PatchTable): HeatMark[] {
  const { above, below } = beyondDomain(table.restored);
  const marks: HeatMark[] = [
    ...above.map(cell => ({ row: cell.row, col: cell.col, symbol: SYMBOLS.above, label: "above 1" })),
    ...below.map(cell => ({ row: cell.row, col: cell.col, symbol: SYMBOLS.below, label: "below −1" })),
  ];
  table.flips.forEach((row, r) => row.forEach((flip, c) => {
    if (flip) marks.push({ row: r, col: c, symbol: SYMBOLS.flip, label: "top token is the clean answer" });
  }));
  return marks;
}

const cellWords = (table: PatchTable, labels: string[], cell: Cell) => `${table.rows[cell.row]}, ${labels[cell.col]}: ${three(cell.value)}`;

function OutOfRange({ table, labels }: { table: PatchTable; labels: string[] }) {
  const { above, below } = beyondDomain(table.restored);
  const negative = belowZero(table.restored);
  return <>
    {above.length > 0 && <p>{SYMBOLS.above} {above.length === 1 ? "1 cell" : `${above.length} cells`} above 1: {above.map(cell => cellWords(table, labels, cell)).join("; ")}. Above 1, {ABOVE_ONE}</p>}
    {below.length > 0 && <p>{SYMBOLS.below} {below.length === 1 ? "1 cell" : `${below.length} cells`} below −1, drawn at the end of the scale: {below.map(cell => cellWords(table, labels, cell)).join("; ")}.</p>}
    {negative.length > 0 && <p>{negative.length === 1 ? "1 cell is" : `${negative.length} cells are`} below 0. Below 0, {BELOW_ZERO}</p>}
  </>;
}

function MapTable({ table, labels, caption }: { table: PatchTable; labels: string[]; caption: string }) {
  const marks = mapMarks(table);
  const symbols = (r: number, c: number) => marks.filter(mark => mark.row === r && mark.col === c).map(mark => ` ${mark.symbol}`).join("");
  return <details className="intervene-twin">
    <summary>The map as a table</summary>
    <TableScroll label={caption}>
      <table className="data-table teaching-table">
        <caption>{caption}: each cell is the restored share, then the patched run’s margin. {SYMBOLS.above} marks a share above 1, {SYMBOLS.below} one below −1, {SYMBOLS.flip} a run whose top token is the clean answer.</caption>
        <thead><tr><th scope="col">Row</th>{labels.map(label => <th scope="col" key={label}>{label}</th>)}</tr></thead>
        <tbody>{table.rows.map((row, r) => <tr key={row}>
          <th scope="row">{row}</th>
          {table.restored[r]!.map((value, c) => <td key={c} className="intervene-num">
            {three(value)}{symbols(r, c)}<br /><span className="intervene-caption">{signed(table.margins[r]![c]!)}</span>
          </td>)}
        </tr>)}</tbody>
      </table>
    </TableScroll>
  </details>;
}

interface OneMapProps {
  kind: MapKind;
  table: PatchTable;
  labels: string[];
  what: string;
  extra: string | null;
  site: Site | null;
  onSelect: (site: Site) => void;
}

function OneMap({ kind, table, labels, what, extra, site, onSelect }: OneMapProps) {
  const id = `intervene-map-${kind}`;
  const chosen = site?.map === kind ? site : null;
  return <section className="intervene-map" aria-labelledby={id}>
    <h3 id={id}>{MAP_TITLES[kind]}</h3>
    <p>{what}</p>
    <div className="intervene-frame">
      <Heatmap values={asPrinted(table.restored)} rowLabels={table.rows} colLabels={labels} scale="diverging" onlyZeroNeutral domain={[-1, 1]}
        label={`${MAP_TITLES[kind]}: the share of the clean answer restored`} formatValue={three} marks={mapMarks(table)}
        legendCaption={`${SHARE_SCALE}; ${SYMBOLS.above} above 1 (past the clean margin), ${SYMBOLS.below} below −1, ${SYMBOLS.flip} top token is the clean answer`}
        selected={chosen ? { row: chosen.row, col: chosen.col } : undefined}
        onSelect={cell => onSelect({ map: kind, row: cell.row, col: cell.col })} />
    </div>
    <OutOfRange table={table} labels={labels} />
    {extra && <p>{extra}</p>}
    <p>{DO_NOT_ADD}</p>
    <MapTable table={table} labels={labels} caption={`${MAP_TITLES[kind]}, every patched run`} />
  </section>;
}

/** The four maps. Choosing a cell (a click, or the arrow keys and Enter) makes the diagram follow it. */
export function PatchMaps({ result, site, onSelect }: { result: MapResult; site: Site | null; onSelect: (site: Site) => void }) {
  const { maps, architecture } = result;
  const positions = positionLabels(maps.resid.columns);
  const heads = headByPositionTable(maps.head_by_position, maps.resid.columns);
  const headName = ({ row, col }: Cell) => `${maps.heads.rows[row]}, ${maps.heads.columns[col]}`;
  return <div className="intervene-maps">
    <p>Choose a cell with a click, or move through a map with the arrow keys and press Enter: the three runs above follow it. Every value is printed with three decimals in the readout and in each map’s table. Every map is for this one pair of prompts on this one saved step: another pair can give another map.</p>
    <OneMap kind="resid" table={maps.resid} labels={positions} site={site} onSelect={onSelect} extra={movedSentence(maps.resid)}
      what="A cell is the corrupted run with the residual stream at that layer and position replaced by the clean run’s." />
    <OneMap kind="outputs" table={maps.outputs} labels={positions} site={site} onSelect={onSelect} extra={null}
      what={architecture.use_mlp
        ? "Two rows per block: what attention added and what the MLP added, each replaced by the clean run’s at one position."
        : "This model was trained without MLPs, so each block has one row: what attention added, replaced by the clean run’s at one position."} />
    <OneMap kind="heads" table={maps.heads} labels={maps.heads.columns} site={site} onSelect={onSelect}
      extra={nothingLocalisedSentence(maps.heads.restored, headName, "head")}
      what="Rows are the blocks, columns the heads. A cell is the corrupted run with that head’s output replaced by the clean run’s at every position." />
    <OneMap kind="head_by_position" table={heads} labels={positions} site={site} onSelect={onSelect} extra={null}
      what="Each head on its own row, patched at one position at a time: where a head’s effect enters." />
  </div>;
}
