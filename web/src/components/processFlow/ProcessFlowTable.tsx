/**
 * The process flow's table twin: every step in the drawing's reading order, with
 * everything the drawing says and more (every figure, where each arrow came from and went,
 * taken or not, with its label and figure), one row per loop, and the totals. It is built
 * from the same record and layout as the drawing, so both list the same steps in the same
 * order with the same words.
 */
import { Fragment } from "react";
import { TableScroll } from "../TableScroll";
import type { PreparedLane } from "./prepare";
import type { FlowAcross, FlowLane } from "./types";
import { acrossWords, cameFromWords, edgeNote, figureWords, KIND_WORDS, MODE_WORDS, roundsWords, STATE_WORDS, wentOnWords } from "./words";

export interface ProcessFlowTableProps {
  label: string;
  lanes: readonly PreparedLane[];
  across?: readonly FlowAcross[];
}

const COLUMNS = ["Step", "Kind", "Name", "State", "Figures", "Comes from", "Goes to", "Tags", "Marks", "Highlight"];

export function ProcessFlowTable({ label, lanes, across = [] }: ProcessFlowTableProps) {
  const asLanes: FlowLane[] = lanes.map(l => ({ title: l.title ?? "", record: l.record }));
  const caption = `${label}, as a table: ${lanes.map(l => `${l.title ? `${l.title}: ` : ""}${MODE_WORDS[l.record.mode].toLowerCase()}. ${l.record.source}`).join(" ")}`;
  return <TableScroll label={`${label}, as a table`}>
    <table className="data-table teaching-table pf-table">
      <caption>{caption}</caption>
      <thead><tr>{COLUMNS.map(c => <th key={c} scope="col">{c}</th>)}</tr></thead>
      <tbody>
        {lanes.map((lane, l) => {
          const byId = new Map(lane.record.nodes.map(n => [n.id, n]));
          const labelOf = (id: string) => byId.get(id)?.label ?? id;
          const loops = lane.record.edges.filter(e => e.back);
          return <Fragment key={l}>
            {lanes.length > 1 && <tr className="pf-table__lane"><th scope="rowgroup" colSpan={COLUMNS.length}>{lane.title}</th></tr>}
            {lane.order.map((id, n) => {
              const node = byId.get(id)!;
              const into = acrossWords(l, id, asLanes, across, "in");
              const outOf = acrossWords(l, id, asLanes, across, "out");
              const state = STATE_WORDS[node.state].word;
              return <tr key={id} data-step={id}>
                <td className="data-table__num">{n + 1}</td>
                <td>{KIND_WORDS[node.kind]}</td>
                <th scope="row">{node.label}</th>
                <td>{node.stateNote ? `${state}: ${node.stateNote}` : state}</td>
                <td>{[...(node.rounds != null ? [roundsWords(node.rounds)] : []), ...(node.figures ?? []).map(figureWords)].join("; ") || "—"}</td>
                <td>{[cameFromWords(node, lane.record, labelOf), ...into].join("; ")}</td>
                <td>{[wentOnWords(node, lane.record, labelOf), ...outOf.map(w => `${w}.`)].join(" ")}</td>
                <td>{node.tags?.join(", ") || "—"}</td>
                <td>{node.marks?.join(", ") || "—"}</td>
                <td>{node.highlight ?? "—"}</td>
              </tr>;
            })}
            {loops.map((edge, k) => <tr key={`loop-${k}`} className="pf-table__loop">
              <td />
              <td>Loop</td>
              <th scope="row">From {labelOf(edge.from)} back to {labelOf(edge.to)}</th>
              <td>{edge.taken === null ? (lane.record.mode === "live" ? "Not yet" : "Before a run") : edge.taken ? "Taken" : "Not taken"}</td>
              <td>{edge.times != null ? `Went back ${edge.times} ${edge.times === 1 ? "time" : "times"}` : "—"}</td>
              <td colSpan={5}>{edgeNote(edge).replace(/^ \((.*)\)$/, "$1") || "—"}</td>
            </tr>)}
            {(lane.record.total?.length || lane.record.note) && <tr className="pf-table__total">
              <td />
              <td>Total</td>
              <th scope="row">The whole run{lane.title ? `: ${lane.title}` : ""}</th>
              <td colSpan={7}>{[(lane.record.total ?? []).map(figureWords).join("; "), lane.record.note].filter(Boolean).join(". ")}</td>
            </tr>}
          </Fragment>;
        })}
      </tbody>
    </table>
  </TableScroll>;
}
