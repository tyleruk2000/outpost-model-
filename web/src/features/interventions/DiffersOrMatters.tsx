/**
 * Section 6 of "Swap one activation": it differs here, but does it matter here? Two maps of
 * the residual stream side by side: how different the two runs' vectors are at each site (the
 * server's `readings.resid_difference`, ‖clean − corrupted‖ ÷ ‖clean‖) and how much copying
 * restores there (section 5's residual map). Outlined on both: the cells the server chose for
 * the reverse patch (`job.outlined_cells`: a difference of at least 0.05 and a share under 0.05
 * in size), and up to two cells that matter (a share of at least 0.5). On a copying-task run, for
 * a pair of the written pairs' shape, a third map: how well a linear probe, trained on other
 * written pairs, reads the changed letter at each site (`readings.probe`), with up to two cells
 * where it reads the letter but copying restores under 0.05 for this pair. The sentences come from
 * `sentences.ts` and `copyingWords.ts`; none says what a vector contains, and none says a probe
 * shows the model uses what it reads.
 */
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Heatmap, type HeatMark } from "../../components/Heatmap";
import { TableScroll } from "../../components/TableScroll";
import type { MapResult } from "./interventionsApi";
import { positionLabels, SHARE_SCALE } from "./PatchMaps";
import { asPrinted, differsSentence, DIFFERS, DOES_NOT_MATTER, MATTERS, mattersCells, noDiffersSentence, positionName, three } from "./sentences";
import { controlSentence, placeName, probeAbsentSentence, READS, readsButNotNeeded, readsSentence, readsWhereSentence } from "./copyingWords";

export const OUTLINE = { differs: "◇", matters: "◆", reads: "○" } as const;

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
  const probe = result.readings.probe ?? null;
  const reads = probe ? readsButNotNeeded(probe, resid.restored) : [];
  const probeMarks: HeatMark[] = [...marks, ...reads.map(cell => ({ row: cell.row, col: cell.col, symbol: OUTLINE.reads, label: `the probe reads the letter but copying restores under ${DOES_NOT_MATTER}` }))];
  const largest = Math.max(0, ...differences.flat().map(value => value ?? 0));
  const shown = differences.map(row => row.map(value => value ?? 0));
  return <div className="intervene-part">
    <p>A difference between the two runs is a reading, like the microscope’s: it lines up with the change, and it is not a cause on its own (<GlossaryTerm term="Correlation and cause (in a model)">correlation and cause</GlossaryTerm>). Copying a vector is an intervention. Outlined on {probe ? "all three maps" : "both maps"}: up to two cells of each kind, {OUTLINE.differs} where the runs differ by at least {DIFFERS} but copying restores under {DOES_NOT_MATTER} in size, {probe ? <>{OUTLINE.matters} where copying restores at least {MATTERS}, and {OUTLINE.reads} where the probe names the changed letter in at least {READS} of its test pairs but copying restores under {DOES_NOT_MATTER}</> : <>and {OUTLINE.matters} where copying restores at least {MATTERS}</>}. These limits are the lesson’s choice.</p>
    <div className="intervene-pair">
      <section className="intervene-map" aria-labelledby="intervene-differs-heading">
        <h3 id="intervene-differs-heading">How different the two runs are</h3>
        <div className="intervene-frame">
          <Heatmap values={shown} rowLabels={resid.rows} colLabels={labels} scale="sequential" domain={[0, largest > 0 ? largest : 1]}
            label="How different the two runs’ residual streams are" formatValue={three} marks={probe ? probeMarks : marks}
            isNone={(row, col) => differences[row]?.[col] === null} noneLabel="undefined: the clean vector has size 0"
            legendCaption={`relative difference, ‖clean − corrupted‖ ÷ ‖clean‖; ${OUTLINE.differs}, ${OUTLINE.matters}${probe ? ` and ${OUTLINE.reads}` : ""} as above`} />
        </div>
      </section>
      <section className="intervene-map" aria-labelledby="intervene-matters-heading">
        <h3 id="intervene-matters-heading">How much patching restores</h3>
        <div className="intervene-frame">
          <Heatmap values={asPrinted(resid.restored)} rowLabels={resid.rows} colLabels={labels} scale="diverging" onlyZeroNeutral domain={[-1, 1]}
            label="How much copying the clean residual stream restores" formatValue={three} marks={probe ? probeMarks : marks}
            legendCaption={`${SHARE_SCALE}; ${OUTLINE.differs}, ${OUTLINE.matters}${probe ? ` and ${OUTLINE.reads}` : ""} as above`} />
        </div>
      </section>
      {probe && <section className="intervene-map" aria-labelledby="intervene-reads-heading">
        <h3 id="intervene-reads-heading">How well a probe reads the changed letter</h3>
        <div className="intervene-frame">
          <Heatmap values={probe.accuracy} rowLabels={probe.rows} colLabels={labels} scale="sequential" domain={[0, 1]}
            label="Held-out accuracy of a linear probe for the changed letter" formatValue={three} marks={probeMarks}
            legendCaption={`share of the ${probe.test.pairs} test pairs whose changed letter the probe names; chance is ${three(probe.chance)}; ${OUTLINE.reads} where it reads at least ${READS} but copying restores under ${DOES_NOT_MATTER}`} />
        </div>
      </section>}
    </div>
    {result.reverse.length
      ? <ul>{result.reverse.map(cell => <li key={`${cell.layer}-${cell.position}`}>{OUTLINE.differs} {differsSentence(cell, differences[cell.layer]?.[cell.position] ?? null, resid.rows, resid.columns, changed, result.architecture.use_residual)}</li>)}</ul>
      : <p>{noDiffersSentence()}</p>}
    {probe ? <>
      <p>The third map is a <GlossaryTerm term="Linear probe">linear probe</GlossaryTerm> at every site, trained to name the clean prompt’s changed letter, {placeName(probe.label_position, probe.position_labels)}, on the clean prompts of {probe.train.pairs.toLocaleString("en-GB")} other written pairs (seed {probe.train.seed}) and scored on {probe.test.pairs} more (seed {probe.test.seed}). It is trained on those pairs, not on this one, so it is the same beside every pair of this shape on this saved step. {controlSentence(probe)} A probe that names the letter at a site shows the letter is linearly readable there; it does not show that the model uses it there. Copying the vector, as the middle map does, is what tests that.</p>
      {reads.length ? <ul>{reads.map(cell => <li key={`${cell.row}-${cell.col}`}>{OUTLINE.reads} {readsSentence(cell, probe, result.architecture.use_residual, false)}</li>)}</ul>
        : <p>{readsWhereSentence(probe)} At none of those sites does copying restore under {DOES_NOT_MATTER} for this pair, so no cell is outlined with {OUTLINE.reads}.</p>}
    </> : <p>{probeAbsentSentence(result.readings.probe_reason)}</p>}
    {matters.length > 0 && <ul>{matters.map(cell => <li key={`${cell.row}-${cell.col}`}>{OUTLINE.matters} {capital(resid.rows[cell.row]!)}, at {positionName(cell.col, resid.columns)}, the two runs differ by {differences[cell.row]?.[cell.col] == null ? "an undefined amount" : three(differences[cell.row]![cell.col]!)} and copying restores {three(cell.value)}.</li>)}</ul>}
    <details className="intervene-twin">
      <summary>{probe ? "The three maps as a table" : "Both maps as a table"}</summary>
      <TableScroll label={probe ? "How different the runs are, how much copying restores and how well the probe reads, at every site" : "How different the runs are and how much copying restores, at every site"}>
        <table className="data-table teaching-table">
          <caption>At every site of the residual stream: the relative difference between the runs, then the share restored by copying{probe ? ", then the probe’s held-out accuracy" : ""}</caption>
          <thead><tr><th scope="col">Row</th>{labels.map(label => <th scope="col" key={label}>{label}</th>)}</tr></thead>
          <tbody>{resid.rows.map((row, r) => <tr key={row}>
            <th scope="row">{row}</th>
            {labels.map((_, c) => <td key={c} className="intervene-num">
              {differences[r]?.[c] == null ? "undefined" : three(differences[r]![c]!)}<br />{three(resid.restored[r]![c]!)}
              {(probe ? probeMarks : marks).filter(mark => mark.row === r && mark.col === c).map(mark => ` ${mark.symbol}`).join("")}
              {probe && <><br />{three(probe.accuracy[r]![c]!)}</>}
            </td>)}
          </tr>)}</tbody>
        </table>
      </TableScroll>
    </details>
  </div>;
}

const capital = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);
