/**
 * Step 5, other kinds of model: the tour table from the manifest (`tour`), one row per
 * kind with what goes in and what comes out, a small open model, its weights file's
 * size and licence, and whether the lab runs that kind; rows the lab runs link to their
 * screens. Nothing here downloads anything.
 */
import { Link } from "react-router";
import { TableScroll } from "../../components/TableScroll";
import { modelSize, recordedDate } from "./format";
import { stepPath } from "./HubSteps";
import type { HubLessonStatus, TourModel } from "../../api/types/hubLesson";

/** What goes in and what comes out, per kind, and the screen of each kind the lab runs. */
const KINDS: Record<string, { io: string; screen?: { label: string; href: string }; why?: string }> = {
  "Text generation": { io: "Text in; a score for every possible next token out.", screen: { label: "Fine-tune a saved model", href: "/train/fine-tune" } },
  "Sentence embeddings": { io: "A sentence in; one vector, a list of numbers, out.", screen: { label: "Knowledge-base lab", href: "/knowledge" } },
  "Image segmentation from a phrase": { io: "A picture and a phrase in; a grid of scores over the picture, one per phrase, out.", screen: { label: "Run it here", href: stepPath("run") } },
  "Image classification": { io: "A picture in; a score for each label in the model’s fixed list out." },
  "Speech to text": { io: "A recording in; the words spoken, as text, out." },
  "Segmentation from a click": { io: "A picture and a point on it in; masks, each with a score, out." },
  "Gated example": { io: "A picture and a phrase in; a mask, a box and a score for each object found out.", why: "gated, and needs transformers 5.0.0 or later" },
};

function InLab({ row }: { row: TourModel }) {
  const screen = KINDS[row.kind]?.screen;
  const why = KINDS[row.kind]?.why;
  if (!row.in_lab) return <>Not in the lab yet{why ? `: ${why}` : null}</>;
  return <>In the lab{screen ? <>: <Link to={screen.href}>{screen.label}</Link></> : null}</>;
}

export function KindsStep({ status }: { status: HubLessonStatus }) {
  const caption = `Kinds of model, with a small open model for each. Recorded from the Hub on ${recordedDate(status.recorded_on)}.`;
  return <div className="hub-kinds">
    <p className="hub-prose">The Hub holds models for many jobs besides this lesson’s. Each kind takes something different in and gives something different out, but using one takes the three things this lesson shows: read its card, load it with the library the card names, and turn its output into something a person can use.</p>
    <TableScroll label="Kinds of model">
      <table className="data-table hub-kinds__table">
        <caption>{caption}</caption>
        <thead>
          <tr><th scope="col">Kind</th><th scope="col">In and out</th><th scope="col">Model</th><th scope="col" className="data-table__num">Weights file</th><th scope="col">Licence</th><th scope="col">In this lab</th></tr>
        </thead>
        <tbody>
          {status.tour.map((row) => <tr key={row.repository}>
            <th scope="row">{row.kind}</th>
            <td>{KINDS[row.kind]?.io ?? "Not recorded."}</td>
            <td><code>{row.repository}</code> <span className="hub-quiet">at <code>{row.revision_prefix}</code></span></td>
            <td className="data-table__num">{modelSize(row.weights_bytes)}</td>
            <td>{row.licence}</td>
            <td><InLab row={row} /></td>
          </tr>)}
        </tbody>
      </table>
    </TableScroll>
    <p className="hub-quiet">Nothing on this step downloads anything. The sizes are each model’s safetensors weights file, read from the Hub, not everything in its repository.</p>
  </div>;
}
