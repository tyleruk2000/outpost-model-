/**
 * Section 7 of "Swap one activation": switching off is a different question. For each head,
 * the share restored when it is patched (section 5's heads map) beside the clean run's margin
 * with that head switched off by the lab's own ablation (`Edits`, zero and mean, as Explore's
 * Switch parts off does; the server's `job.ablations`), and the head's output difference
 * between the two runs (`readings.head_difference`). The sentence comes from `sentences.ts`.
 */
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { SignedBars } from "../../components/SignedBars";
import { TableScroll } from "../../components/TableScroll";
import type { MapResult } from "./interventionsApi";
import { headRows, neededSentence, NEEDED, signed, three } from "./sentences";

export function AblationCompare({ result }: { result: MapResult }) {
  const rows = headRows(result);
  const clean = result.margins?.clean ?? 0;
  const sentences = rows.map(row => neededSentence(row, clean)).filter((text): text is string => text !== null);
  if (!rows.length) return <p>This map holds no head ablations.</p>;
  return <div className="intervene-part">
    <p><GlossaryTerm term="Ablation">Switching a head off</GlossaryTerm> on the clean prompt asks whether the answer needs it at all. Patching it from the clean run into the corrupted run asks whether it carries what differs between the two prompts. Zero replaces the head’s output with zeros; mean replaces it with its average over this prompt’s own positions, so a mean ablation can use later positions’ outputs. The clean margin is {signed(clean)}.</p>
    <p className="intervene-caption">Each bar is the clean margin with that head mean-ablated, minus the clean margin: a bar to the left means the ablation lowers the margin, to the right that it raises it. The zero ablation’s margins are in the table.</p>
    <TableScroll label="How much each head’s mean ablation changes the clean margin, as bars"><SignedBars items={rows.map(row => ({ key: `${row.layer}-${row.head}`, label: `block ${row.layer}, head ${row.head}`, value: row.change }))}
      label="How much each head’s mean ablation changes the clean margin" format={three}
      negativeName="lowers the clean margin" positiveName="raises the clean margin" /></TableScroll>
    <TableScroll label="Each head switched off and patched">
      <table className="data-table teaching-table">
        <caption>Each head: patched from the clean run, and switched off on the clean prompt</caption>
        <thead><tr><th scope="col">Head</th><th scope="col">Restored share, patched</th><th scope="col">Margin, zero ablation</th><th scope="col">Margin, mean ablation</th><th scope="col">Change from the clean margin, mean</th><th scope="col">Output difference between the runs</th></tr></thead>
        <tbody>{rows.map(row => <tr key={`${row.layer}-${row.head}`}>
          <th scope="row">block {row.layer}, head {row.head}</th>
          <td className="intervene-num">{three(row.restored)}</td><td className="intervene-num">{signed(row.zero)}</td><td className="intervene-num">{signed(row.mean)}</td>
          <td className="intervene-num">{signed(row.change)}</td><td className="intervene-num">{row.difference === null ? "undefined" : three(row.difference)}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
    {sentences.length
      ? <ul>{sentences.map(text => <li key={text}>{text}</li>)}</ul>
      : <p>No head here is both needed (its mean ablation takes away at least {NEEDED * 100}% of the clean margin, this lesson’s choice) and without effect when patched (a share under 0.05 in size), so no sentence compares the two for this pair.</p>}
  </div>;
}
