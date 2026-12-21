/**
 * Each phrase's numbers, always beside the picture: the check on what is drawn and its
 * text alternative. The columns are the Reproduce script's (`clipseg_segment.table`),
 * written to the same places, so the two can be compared line by line. Scrolls sideways
 * inside its own box on a phone.
 */
import { TableScroll } from "../../components/TableScroll";
import type { PhraseStats } from "./maskMaths";

const count = (value: number) => value.toLocaleString("en-GB");

export function MaskTable({ phrases, stats, threshold, logitsMin, logitsMax, tokenCounts }: {
  phrases: string[];
  stats: PhraseStats[];
  threshold: number;
  logitsMin: number[];
  logitsMax: number[];
  tokenCounts: number[];
}) {
  const at = threshold.toFixed(2);
  return <>
    <p className="hub-mask-table__note">Each phrase’s numbers come from its 352 × 352 scores. Positions in the picture are its pixels, from its top left.</p>
    <TableScroll label="Each phrase’s numbers">
    <table className="data-table hub-mask-table">
      <caption className="hub-mask-table__caption">Each phrase’s numbers at the threshold {at}</caption>
      <thead>
        <tr>
          <th scope="col">Phrase</th>
          <th scope="col" className="data-table__num">Highest score</th>
          <th scope="col">Its square (row, column)</th>
          <th scope="col">In the picture (x, y)</th>
          <th scope="col" className="data-table__num">Mean score</th>
          <th scope="col" className="data-table__num">Squares at or above {at}</th>
          <th scope="col" className="data-table__num">Share of 123,904</th>
          <th scope="col">Box (x0, y0, x1, y1)</th>
          <th scope="col" className="data-table__num">Lowest logit</th>
          <th scope="col" className="data-table__num">Highest logit</th>
          <th scope="col" className="data-table__num">Tokens</th>
        </tr>
      </thead>
      <tbody>
        {stats.map((row, index) => <tr key={index}>
          <th scope="row">{phrases[index]}</th>
          <td className="data-table__num">{row.highest.toFixed(4)}</td>
          <td>({row.highestRow}, {row.highestCol})</td>
          <td>({row.highestX}, {row.highestY})</td>
          <td className="data-table__num">{row.mean.toFixed(4)}</td>
          <td className="data-table__num">{count(row.cellsAtOrAbove)}</td>
          <td className="data-table__num">{(row.share * 100).toFixed(2)}%</td>
          <td>{row.box ? `(${row.box.join(", ")})` : "none"}</td>
          <td className="data-table__num">{logitsMin[index]?.toFixed(3)}</td>
          <td className="data-table__num">{logitsMax[index]?.toFixed(3)}</td>
          <td className="data-table__num">{tokenCounts[index]}</td>
        </tr>)}
      </tbody>
    </table>
  </TableScroll>
  </>;
}
