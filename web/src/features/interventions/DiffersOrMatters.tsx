/**
 * Section 6 of "Swap one activation": it differs here, but does it matter here? Two maps of
 * the residual stream side by side: how different the two runs' vectors are at each site (the
 * server's `readings.resid_difference`, ‖clean − corrupted‖ ÷ ‖clean‖) and how much copying
 * restores there (section 5's residual map). Outlined on both: the cells the server chose for
 * the reverse patch (`job.outlined_cells`: a difference of at least 0.05 and a share under 0.05
 * in size), and up to two cells that matter (a share of at least 0.5). The sentences come from
 * `sentences.ts`; none says what a vector contains.
 */
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Heatmap, type HeatMark } from "../../components/Heatmap";
import { TableScroll } from "../../components/TableScroll";
import type { MapResult } from "./interventionsApi";
import { positionLabels, SHARE_SCALE } from "./PatchMaps";
import { asPrinted, differsSentence, DIFFERS, DOES_NOT_MATTER, MATTERS, mattersCells, noDiffersSentence, positionName, three } from "./sentences";

export const OUTLINE = { differs: "◇", matters: "◆" } as const;

export function DiffersOrMatters({ result }: { result: MapResult }) {
  const resid = result.maps.resid;
  const differences = result.readings.resid_difference;
  const labels = positionLabels(resid.columns);
  const changed = result.prompts.changed ?? [];
  const matters = mattersCells(resid, changed);
  const marks: HeatMark[] = [
    ...result.reverse.map(cell => ({ row: cell.layer, col: cell.position, symbol: OUTLINE.differs, label: "differs but copying it restores under 0.05" })),
    ...matters.map(cell => ({ row: cell.row, col: cell.col, symbol: OUTLINE.matters, label: "copying it restores 0.5 or more" })),
  ];
  const largest = Math.max(0, ...differences.flat().map(value => value ?? 0));
  const shown = differences.map(row => row.map(value => value ?? 0));
  return <div className="intervene-part">
    <p>A difference between the two runs is a reading, like the microscope’s: it lines up with the change, and it is not a cause on its own (<GlossaryTerm term="Correlation and cause (in a model)">correlation and cause</GlossaryTerm>). Copying a vector is an intervention. Outlined on both maps: {OUTLINE.differs} where the runs differ by at least {DIFFERS} but copying restores under {DOES_NOT_MATTER} in size, and {OUTLINE.matters} where copying restores at least {MATTERS}. These limits are the lesson’s choice.</p>
    <div className="intervene-pair">
      <section className="intervene-map" aria-labelledby="intervene-differs-heading">
        <h3 id="intervene-differs-heading">How different the two runs are</h3>
        <div className="intervene-frame">
          <Heatmap values={shown} rowLabels={resid.rows} colLabels={labels} scale="sequential" domain={[0, largest > 0 ? largest : 1]}
            label="How different the two runs’ residual streams are" formatValue={three} marks={marks}
            isNone={(row, col) => differences[row]?.[col] === null} noneLabel="undefined: the clean vector has size 0"
            legendCaption={`relative difference, ‖clean − corrupted‖ ÷ ‖clean‖; ${OUTLINE.differs} and ${OUTLINE.matters} as above`} />
        </div>
      </section>
      <section className="intervene-map" aria-labelledby="intervene-matters-heading">
        <h3 id="intervene-matters-heading">How much patching restores</h3>
        <div className="intervene-frame">
          <Heatmap values={asPrinted(resid.restored)} rowLabels={resid.rows} colLabels={labels} scale="diverging" onlyZeroNeutral domain={[-1, 1]}
            label="How much copying the clean residual stream restores" formatValue={three} marks={marks}
            legendCaption={`${SHARE_SCALE}; ${OUTLINE.differs} and ${OUTLINE.matters} as above`} />
        </div>
      </section>
    </div>
    {result.reverse.length
      ? <ul>{result.reverse.map(cell => <li key={`${cell.layer}-${cell.position}`}>{OUTLINE.differs} {differsSentence(cell, differences[cell.layer]?.[cell.position] ?? null, resid.rows, resid.columns, changed, result.architecture.use_residual)}</li>)}</ul>
      : <p>{noDiffersSentence()}</p>}
    {matters.length > 0 && <ul>{matters.map(cell => <li key={`${cell.row}-${cell.col}`}>{OUTLINE.matters} {capital(resid.rows[cell.row]!)}, at {positionName(cell.col, resid.columns)}, the two runs differ by {differences[cell.row]?.[cell.col] == null ? "an undefined amount" : three(differences[cell.row]![cell.col]!)} and copying restores {three(cell.value)}.</li>)}</ul>}
    <details className="intervene-twin">
      <summary>Both maps as a table</summary>
      <TableScroll label="How different the runs are and how much copying restores, at every site">
        <table className="data-table teaching-table">
          <caption>At every site of the residual stream: the relative difference between the runs, then the share restored by copying</caption>
          <thead><tr><th scope="col">Row</th>{labels.map(label => <th scope="col" key={label}>{label}</th>)}</tr></thead>
          <tbody>{resid.rows.map((row, r) => <tr key={row}>
            <th scope="row">{row}</th>
            {labels.map((_, c) => <td key={c} className="intervene-num">
              {differences[r]?.[c] == null ? "undefined" : three(differences[r]![c]!)}<br />{three(resid.restored[r]![c]!)}
              {marks.filter(mark => mark.row === r && mark.col === c).map(mark => ` ${mark.symbol}`).join("")}
            </td>)}
          </tr>)}</tbody>
        </table>
      </TableScroll>
    </details>
  </div>;
}

const capital = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);
