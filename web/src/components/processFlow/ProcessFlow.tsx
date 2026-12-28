/**
 * A flow diagram of a real run: boxes and arrows in the order the code ran its steps, each
 * box with its state in a word and a mark, its figures and where the run went next, and a
 * table twin under it (docs/superpowers/specs/2026-12-28-flow-diagrams-design.md).
 *
 * Every box is one of: a step the server's code ran (`live`, `recorded`), a step the code
 * will run (`plan`), or a step of a fixed worked example the lab's code computed
 * (`example`); the record's `source` says which, and is always shown. The component
 * fetches nothing and computes no figure: a screen's adapter makes the record.
 *
 * The boxes are HTML buttons in a CSS grid (row = layer, column from `layout.ts`), so text
 * wraps and grows with the reader's text size; the arrows are SVG in column units between
 * the rows, hidden from screen readers (each box's description says where the run went).
 * Below 48rem of its own width (a container query) every layer with more than one box is
 * one group headed in words, and the detail moves under the drawing. One tab stop: arrow
 * keys move in reading order, Home and End, Enter or Space selects.
 */
import { Fragment, type CSSProperties, type KeyboardEvent, type ReactNode, useEffect, useId, useMemo, useRef, useState } from "react";
import { Empty, ErrorState, Loading } from "../StateViews";
import { prepare, type PreparedLane } from "./prepare";
import { ProcessFlowTable } from "./ProcessFlowTable";
import { LIMITS, type FlowAcross, type FlowLane, type FlowNode, type FlowRecord } from "./types";
import { acrossWords, cameFromWords, fanOutWords, figureValue, figureWords, KIND_WORDS, MODE_WORDS, nodeName, roundsWords, STATE_WORDS, wentOnWords } from "./words";
import "./ProcessFlow.css";

export interface ProcessFlowProps {
  /** The caption, in plain words: "The steps this request went through". */
  label: string;
  /** One flow, or undefined while it loads. */
  record?: FlowRecord;
  /** Instead of `record`: two or three flows of the same task, side by side (stacked when narrow). */
  lanes?: FlowLane[];
  /**
   * Arrows between lanes, said in words on both boxes, in their descriptions and in the table;
   * drawn as a line too when the two boxes share a row (lanes line up boxes that share an id).
   */
  across?: FlowAcross[];
  /** The screen's query failed: shown with `retry`. */
  error?: unknown;
  retry?: () => void;
  /** The loading line: "Loading the steps of this request". */
  loading?: string;
  /** What a record with no steps says, and what to do. */
  empty?: { title: string; hint?: ReactNode };
  /** The screen's own detail for a selected box: inputs, outputs, bytes, links. */
  detail?: (node: FlowNode, lane: number) => ReactNode;
  /** The selected box's key (`flowKey`): controlled when given with `onSelect`. */
  selected?: string | null;
  onSelect?: (key: string) => void;
}

/** A box's key: its id for one flow; `<lane>:<id>` with lanes. */
export const flowKey = (lane: number, id: string, lanes = false) => lanes ? `${lane}:${id}` : id;

interface Box { key: string; lane: number; node: FlowNode }

function announcementFor(previous: Map<string, string>, boxes: Box[]): string {
  const changed: string[] = [];
  for (const { key, node } of boxes) {
    const before = previous.get(key);
    if (before === node.state || (before === undefined && node.state === "not_started")) continue;
    const figure = node.figures?.find(f => f.value != null || f.text != null);
    // A time, size or share says what it is by its unit ("812 ms"); a count alone ("26") does not, so it keeps its label.
    const said = figure && (figure.text != null || !["ms", "s", "bytes", "share"].includes(figure.unit)) ? figureWords(figure) : figure ? figureValue(figure) : null;
    changed.push(`${node.label} ${STATE_WORDS[node.state].word.toLowerCase()}${said ? `, ${said}` : ""}.`);
  }
  return changed.join(" ");
}

const NO_ACROSS: FlowAcross[] = [];

export function ProcessFlow({ label, record, lanes, across = NO_ACROSS, error, retry, loading, empty, detail, selected, onSelect }: ProcessFlowProps) {
  const base = useId();
  const given = useMemo(() => lanes ?? (record ? [{ title: "", record }] : null), [lanes, record]);
  const prepared = useMemo(() => given ? prepare(given, across) : null, [given, across]);
  const many = !!lanes;
  const boxes: Box[] = useMemo(() => prepared?.ok ? prepared.lanes.flatMap((lane, l) => lane.layout
    ? lane.layout.order.map(id => ({ key: flowKey(l, id, many), lane: l, node: lane.record.nodes.find(n => n.id === id)! })) : []) : [], [prepared, many]);
  const [own, setOwn] = useState<string | null>(null);
  const chosen = onSelect ? (selected ?? null) : own;
  const choose = (key: string) => { if (onSelect) onSelect(key); else setOwn(key); };
  const [stop, setStop] = useState<string | null>(null);
  const keys = boxes.map(b => b.key);
  const tabStop = stop && keys.includes(stop) ? stop : chosen && keys.includes(chosen) ? chosen : keys[0] ?? null;
  const refs = useRef(new Map<string, HTMLButtonElement>());

  // Live: say only what changed since the last poll, once.
  const previous = useRef<Map<string, string> | null>(null);
  const [announce, setAnnounce] = useState("");
  const live = prepared?.ok && prepared.lanes.some(l => l.record.mode === "live");
  useEffect(() => {
    const now = new Map(boxes.map(b => [b.key, b.node.state]));
    if (previous.current && live) {
      const said = announcementFor(previous.current, boxes);
      if (said) setAnnounce(said);
    }
    previous.current = now;
  }, [boxes, live]);

  const caption = <figcaption className="pf__caption"><strong>{label}</strong></figcaption>;
  if (error) return <figure className="pf">{caption}<ErrorState error={error} retry={retry} /></figure>;
  if (!prepared) return <figure className="pf">{caption}<Loading label={loading ?? "Loading the steps"} /></figure>;
  if (!prepared.ok) return <figure className="pf">{caption}<ErrorState error={new Error(`This flow is not drawn: ${prepared.reason}`)} retry={retry} /></figure>;
  if (prepared.lanes.every(l => !l.record.nodes.length)) {
    return <figure className="pf">{caption}<Empty title={empty?.title ?? "No steps yet"} hint={empty?.hint} /></figure>;
  }

  const drawn = prepared.lanes.some(l => l.layout);
  const detailId = `${base}-detail`;
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const at = keys.indexOf((event.target as HTMLElement).dataset.flowKey ?? "");
    if (at < 0) return;
    let next: number;
    switch (event.key) {
      case "ArrowRight": case "ArrowDown": next = Math.min(keys.length - 1, at + 1); break;
      case "ArrowLeft": case "ArrowUp": next = Math.max(0, at - 1); break;
      case "Home": next = 0; break;
      case "End": next = keys.length - 1; break;
      default: return;
    }
    event.preventDefault();
    setStop(keys[next]!);
    refs.current.get(keys[next]!)?.focus();
  };
  const picked = boxes.find(b => b.key === chosen) ?? null;
  const tooLarge = prepared.lanes.filter(l => !l.layout);

  return <figure className="pf">
    {caption}
    {prepared.lanes.map((lane, l) => <p key={l} className="pf__source">
      {lane.title && <strong>{lane.title}: </strong>}{lane.record.source}
      {(lane.record.mode === "plan" || lane.record.mode === "example") && <> <em>{MODE_WORDS[lane.record.mode]}.</em></>}
    </p>)}
    {tooLarge.length > 0 && <p className="note">Too many steps to draw{prepared.lanes.length > 1 ? ` in ${tooLarge.map(l => l.title).join(", ")}` : ""} (more than {LIMITS.nodes} or {LIMITS.edges} arrows); here they are as a table.</p>}
    {drawn && <div className="pf__body">
      <div className="pf__drawing" role="group" aria-label={`${label}: one tab stop; the arrow keys move from step to step in reading order`} onKeyDown={onKeyDown}>
        <Lanes lanes={prepared.lanes} across={across} many={many} base={base} chosen={chosen} tabStop={tabStop} detailId={detailId}
          onChoose={key => { setStop(key); choose(key); }} refs={refs.current} />
      </div>
      <section className="pf__detail" id={detailId} aria-label={picked ? `Details of ${picked.node.label}` : "Details of the selected step"}>
        {picked ? <Detail box={picked} lane={prepared.lanes[picked.lane]!} lanes={prepared.lanes} across={across} detail={detail} />
          : <p className="pf__hint">Select a step to see its details.</p>}
      </section>
    </div>}
    {prepared.lanes.map((lane, l) => (lane.record.total?.length || lane.record.note) ? <p key={l} className="pf__total">
      {lane.record.total?.length ? <strong>{lane.title ? `${lane.title}, the whole run: ` : "The whole run: "}</strong>
        : lane.title ? <strong>{lane.title}: </strong> : null}
      {(lane.record.total ?? []).map(figureWords).join("; ")}{lane.record.note ? `${lane.record.total?.length ? ". " : ""}${lane.record.note}` : ""}
    </p> : null)}
    <p className="visually-hidden" role="status" aria-live="polite">{announce}</p>
    {drawn && !tooLarge.length ? <details className="pf__twin"><summary>The steps as a table</summary>
      <ProcessFlowTable label={label} lanes={prepared.lanes} across={across} /></details>
      : <ProcessFlowTable label={label} lanes={prepared.lanes} across={across} />}
  </figure>;
}

function Detail({ box, lane, lanes, across, detail }: { box: Box; lane: PreparedLane; lanes: PreparedLane[]; across: FlowAcross[];
  detail?: ProcessFlowProps["detail"] }) {
  const { node } = box;
  const labelOf = (id: string) => lane.record.nodes.find(n => n.id === id)?.label ?? id;
  const elsewhere = acrossWords(box.lane, node.id, lanes.map(l => ({ title: l.title ?? "", record: l.record })), across);
  const state = STATE_WORDS[node.state].word;
  return <div className="pf-detail">
    <p className="pf-detail__title"><span className="pf-node__kind">{KIND_WORDS[node.kind]}</span> <strong>{node.label}</strong></p>
    <dl className="pf-detail__facts">
      <div><dt>State</dt><dd>{node.stateNote ? `${state}: ${node.stateNote}` : state}</dd></div>
      {node.rounds != null && <div><dt>Rounds</dt><dd>{roundsWords(node.rounds)}</dd></div>}
      {(node.figures ?? []).map((f, i) => <div key={i}><dt>{f.label}</dt><dd>{figureWords(f).slice(f.label.length + 2)}</dd></div>)}
      {node.tags?.length ? <div><dt>Tags</dt><dd>{node.tags.join(", ")}</dd></div> : null}
      {node.marks?.length ? <div><dt>Marks</dt><dd>{node.marks.join(", ")}</dd></div> : null}
      {node.highlight && <div><dt>Highlighted</dt><dd>{node.highlight}</dd></div>}
      <div><dt>Comes from</dt><dd>{cameFromWords(node, lane.record, labelOf)}</dd></div>
      <div><dt>Goes to</dt><dd>{wentOnWords(node, lane.record, labelOf)}</dd></div>
      {elsewhere.length > 0 && <div><dt>Between lanes</dt><dd>{elsewhere.join("; ")}</dd></div>}
    </dl>
    {detail?.(node, box.lane)}
  </div>;
}

interface LanesProps {
  lanes: PreparedLane[]; across: FlowAcross[]; many: boolean; base: string; chosen: string | null; tabStop: string | null; detailId: string;
  onChoose: (key: string) => void; refs: Map<string, HTMLButtonElement>;
}

/** Every lane in one grid, so boxes in the same layer of each lane share a row. */
function Lanes({ lanes, across, many, base, chosen, tabStop, detailId, onChoose, refs }: LanesProps) {
  const head = many ? 1 : 0;
  let offset = 0;
  const placed = lanes.map(lane => {
    const at = offset;
    if (lane.layout) offset += lane.layout.cols + lane.layout.loops.length + (many ? 1 : 0);
    return at;
  });
  const asLanes = lanes.map(l => ({ title: l.title ?? "", record: l.record }));
  const total = Math.max(1, offset - (many ? 1 : 0));
  const rowOf = (l: number, id: string) => head + 2 * (lanes[l]!.layout!.place[id]!.layer + lanes[l]!.shift) + 1;
  const colOf = (l: number, id: string) => placed[l]! + lanes[l]!.layout!.place[id]!.col;
  return <div className="pf-grid" style={{ "--pf-cols": total } as CSSProperties}>
    {lanes.map((lane, l) => {
      const layout = lane.layout;
      if (!layout) return null;
      const col0 = placed[l]!;
      const byId = new Map(lane.record.nodes.map(n => [n.id, n]));
      const labelOf = (id: string) => byId.get(id)?.label ?? id;
      const row = (layer: number) => head + 2 * (layer + lane.shift) + 1;
      return <div key={l} className="pf-lane" role={many ? "group" : undefined} aria-label={many ? lane.title ?? undefined : undefined}>
        {many && <p className="pf-lane__title" style={{ gridRow: 1, gridColumn: `${col0 + 1} / span ${layout.cols + layout.loops.length}` }}>{lane.title}</p>}
        {layout.layers.map((ids, layer) => {
          const parents = new Set(lane.record.edges.filter(e => !e.back && ids.includes(e.to)).map(e => e.from));
          const parent = parents.size === 1 ? byId.get([...parents][0]!) : undefined;
          const heading = ids.length > 1 ? (parent && fanOutWords(parent, lane.record, labelOf)) || "Side by side in the wider drawing" : null;
          const segments = layout.segments.filter(s => s.gap === layer);
          const labelledHere = ids.filter(id => layout.labelled[id] != null);
          return <Fragment key={layer}>
            {layer > 0 && <div className="pf-channel" aria-hidden="true" style={{ gridRow: row(layer) - 1, gridColumn: `${col0 + 1} / span ${layout.cols}` }}>
              <svg className="pf-channel__lines" viewBox={`0 0 ${layout.cols} 1`} preserveAspectRatio="none" focusable="false">
                {segments.map((s, i) => {
                  const edge = lane.record.edges[s.edge]!;
                  return <line key={i} className={`pf-edge pf-edge--${edge.taken === null ? "plan" : edge.taken ? "taken" : "untaken"}`}
                    x1={s.fromCol + 0.5} y1={0} x2={s.toCol + 0.5} y2={1} vectorEffect="non-scaling-stroke" />;
                })}
              </svg>
              <span className="pf-channel__arrow">↓</span>
              {labelledHere.map(id => {
                const { edge: at, col } = layout.labelled[id]!;
                const edge = lane.record.edges[at]!;
                // An arrow not taken says so in words, not by its dashes alone.
                const words = [edge.label, edge.figure ? figureWords(edge.figure) : null].filter(Boolean).join(", ");
                return <span key={id} className={`pf-channel__label${edge.taken === false ? " pf-channel__label--untaken" : ""}`}
                  style={{ gridColumn: col + 1 }}>{edge.taken === false ? `Not taken: ${words}` : words}</span>;
              })}
            </div>}
            <div className="pf-layer" data-grouped={ids.length > 1 ? "" : undefined}>
              {heading && <p className="pf-layer__head">{heading}</p>}
              {ids.map(id => {
                const node = byId.get(id)!;
                const key = flowKey(l, id, many);
                const shown = (node.figures ?? []).slice(0, LIMITS.figuresOnBox);
                const words = [...(node.tags ?? []).slice(0, LIMITS.tagsOnBox), ...(node.marks ?? [])];
                const elsewhere = acrossWords(l, id, asLanes, across);
                const fan = node.fanOut ? fanOutWords(node, lane.record, labelOf) : null;
                const description = [wentOnWords(node, lane.record, labelOf), ...elsewhere.map(w => `${w}.`)].join(" ");
                const incoming = lane.record.edges.some(e => e.to === id && !e.back);
                return <Fragment key={id}>
                  <button type="button" ref={el => { if (el) refs.set(key, el); else refs.delete(key); }}
                    className={`pf-node selectable-card pf-node--${node.state}`} data-flow-key={key} data-kind={node.kind}
                    data-in={incoming ? "" : undefined} data-highlight={node.highlight ? "" : undefined}
                    style={{ gridRow: row(layer), gridColumn: col0 + layout.place[id]!.col + 1 }}
                    tabIndex={key === tabStop ? 0 : -1} aria-pressed={key === chosen} aria-controls={detailId}
                    aria-label={`${nodeName({ ...node, tags: node.tags?.slice(0, LIMITS.tagsOnBox) }, shown)} Show details.`}
                    aria-describedby={`${base}-${l}-${id}-went`} data-no-explain="view" onClick={() => onChoose(key)}>
                    <span className="pf-node__kind">{KIND_WORDS[node.kind]}</span>
                    <span className="pf-node__label">{node.label}</span>
                    <span className="pf-node__state"><span className="pf-node__mark" aria-hidden="true">{STATE_WORDS[node.state].mark}</span> {STATE_WORDS[node.state].word}</span>
                    {node.stateNote && <span className="pf-node__note">{node.stateNote}</span>}
                    {node.rounds != null && <span className="pf-node__figure">{roundsWords(node.rounds)}</span>}
                    {shown.map((f, i) => <span key={i} className="pf-node__figure">{figureWords(f)}</span>)}
                    {words.length > 0 && <span className="pf-node__words">{words.map(w => <span key={w} className="pf-node__word">{w}</span>)}</span>}
                    {node.highlight && <span className="pf-node__highlight">{node.highlight}</span>}
                    {fan && <span className="pf-node__fan">{fan}</span>}
                    {elsewhere.map(w => <span key={w} className="pf-node__note">{w}</span>)}
                  </button>
                  <span id={`${base}-${l}-${id}-went`} hidden>{description}</span>
                </Fragment>;
              })}
              {layout.passes.filter(p => p.layer === layer).map(p => {
                const edge = lane.record.edges[p.edge]!;
                return <span key={`pass-${p.edge}`} aria-hidden="true" className={`pf-pass pf-pass--${edge.taken === null ? "plan" : edge.taken ? "taken" : "untaken"}`}
                  style={{ gridRow: row(layer), gridColumn: col0 + p.col + 1 }} />;
              })}
            </div>
            {layout.loops.filter(loop => loop.toLayer === layer).map(loop => {
              const edge = lane.record.edges[loop.edge]!;
              const times = edge.times != null ? ` ${edge.times} ${edge.times === 1 ? "time" : "times"}` : "";
              const words = `${edge.taken === false ? "Did not go back" : edge.taken === null ? "Goes back" : `Went back${times}`} to ${labelOf(edge.to)}${edge.label ? `: ${edge.label}` : ""}`;
              return <p key={`loop-${loop.edge}`} className={`pf-loop pf-loop--${edge.taken === null ? "plan" : edge.taken ? "taken" : "untaken"}`} aria-hidden="true"
                style={{ gridRow: `${row(loop.fromLayer)} / ${row(loop.toLayer) + 1}`, gridColumn: col0 + (loop.beside ?? layout.cols + loop.lane) + 1 }}>
                <span className="pf-loop__words">{words}</span>
              </p>;
            })}
          </Fragment>;
        })}
      </div>;
    })}
    {across.map((a, i) => {
      // Drawn as a line only between boxes in the same row (lanes line up boxes that share an
      // id), so its ends are known grid columns and nothing is measured; otherwise words only.
      if (a.fromLane === a.toLane || !lanes[a.fromLane]?.layout || !lanes[a.toLane]?.layout) return null;
      const row = rowOf(a.fromLane, a.from);
      if (row !== rowOf(a.toLane, a.to)) return null;
      const from = colOf(a.fromLane, a.from), to = colOf(a.toLane, a.to);
      const way = to > from ? 1 : -1;
      // The ends sit a quarter of a column off the boxes' centres, clear of their own arrows down.
      const x1 = from + 0.5 + 0.25 * way, x2 = to + 0.5 - 0.25 * way;
      const pct = (x: number) => `${(x / total) * 100}%`;
      const target = lanes[a.toLane]!.layout!;
      // Its words go in the empty column between lanes beside the box it points to.
      const wordsAt = way > 0 ? placed[a.toLane]! - 1 : placed[a.toLane]! + target.cols + target.loops.length;
      return <div key={`across-${i}`} className="pf-across" aria-hidden="true" data-across={`${a.fromLane}:${a.from}>${a.toLane}:${a.to}`}
        style={{ gridRow: row + 1, gridColumn: `1 / span ${total}` }}>
        <span className="pf-across__stub" style={{ insetInlineStart: pct(x1) }} />
        <span className="pf-across__bar" style={{ insetInlineStart: pct(Math.min(x1, x2)), inlineSize: pct(Math.abs(x2 - x1)) }} />
        <span className="pf-across__stub pf-across__stub--head" style={{ insetInlineStart: pct(x2) }} />
        {wordsAt >= 0 && wordsAt < total && <span className="pf-across__label" style={{ gridColumn: wordsAt + 1 }}>{a.label}</span>}
      </div>;
    })}
  </div>;
}
