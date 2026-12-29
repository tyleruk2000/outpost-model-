/**
 * The context of one reply, drawn: a bar the length of the model's window, with each
 * part of what its latest step read (a line of the conversation, then the cue
 * "Model:" and the reply as it is read) to scale and labelled by turn and who; to its
 * left, struck through, whatever no longer fits; to its right, the token that step
 * wrote (`contextOf`); and a note saying what that
 * means.
 *
 * Every part is reachable by keyboard: the bar is one Tab stop and the arrow keys,
 * Home and End move between its parts (a roving tabindex, as `TokenStrip` does). Each
 * is an image named by its full description, which a readout line under the bar also
 * shows on hover and focus, keeping its height. The table under it lists each part
 * with its tokens, as text.
 */

import { type KeyboardEvent, useId, useRef, useState } from "react";
import type { ContextSegment } from "../../api/types";
import { formatCount } from "../../components/format";
import { TableScroll } from "../../components/TableScroll";
import { contextSentence, type PartName, type ReplyContext } from "./context";

export interface ContextBarProps {
  context: ReplyContext;
  /** A name for each of `context.segments`. */
  names: PartName[];
  /** Which reply this is the context of (1 for the first). */
  replyNumber: number;
  /** The reply is being written, so the bar grows. */
  streaming: boolean;
}

function tokens(count: number): string {
  return `${formatCount(count)} ${count === 1 ? "token" : "tokens"}`;
}

interface Piece {
  part: ContextSegment;
  /** The whole segment it is (or is part of), and its index. */
  index: number;
  dropped: boolean;
  /** The token the latest step wrote after reading its input. */
  unread?: boolean;
}

/** Which piece a key moves focus to from `index`, or null for a key the bar does not handle. */
function moveTo(key: string, index: number, count: number): number | null {
  if (key === "ArrowRight" || key === "ArrowDown") return Math.min(count - 1, index + 1);
  if (key === "ArrowLeft" || key === "ArrowUp") return Math.max(0, index - 1);
  if (key === "Home") return 0;
  if (key === "End") return count - 1;
  return null;
}

export function ContextBar({ context, names, replyNumber, streaming }: ContextBarProps) {
  const { segments, window, total, layout, seen, dropped, unread, readWritten } = context;
  const titleId = useId();
  const [active, setActive] = useState<number | null>(null);
  const [focus, setFocus] = useState(0);
  const boxes = useRef<(HTMLElement | null)[]>([]);

  const cut = dropped;
  const percent = Math.round(layout.fill * 100);
  const cueIndex = segments.length - 1;
  const pieces: Piece[] = [
    ...layout.dropped.map((part, index) => ({ part, index, dropped: true })),
    ...layout.visible.map((part) => ({ part, index: segments.findIndex((whole) => whole.start <= part.start && part.start < whole.start + whole.tokens), dropped: false })),
    ...(unread > 0 ? [{ part: { kind: "cue" as const, turn: segments[cueIndex]?.turn ?? 0, tokens: unread, start: total }, index: cueIndex, dropped: false, unread: true }] : []),
  ];
  const stop = Math.min(focus, pieces.length - 1);
  // The dropped part is drawn at most half the window's length, so the window stays
  // the main thing however much has gone; past that it is drawn shorter than to scale.
  const droppedDrawn = Math.min(dropped, window / 2);
  const shortened = dropped > droppedDrawn;
  const cueTokens = (segments[cueIndex]?.tokens ?? 0) - readWritten;
  const unreadWhy = streaming ? "available to the next prediction" : "written after the last prediction read its input";

  const describe = (piece: Piece): string => {
    const whole = segments[piece.index];
    const name = names[piece.index];
    if (!whole || !name) return "";
    const head = name.label === name.name ? name.label : `${name.label}, ${name.name}`;
    if (piece.unread) return `${head}: the latest token written, ${unreadWhy}.`;
    const writing = piece.index === cueIndex && readWritten > 0 ? ` The full segment contains "Model:" (${tokens(cueTokens)}) and ${tokens(readWritten)} written earlier in this reply.` : "";
    if (piece.dropped) {
      const what = piece.part.tokens === whole.tokens ? `all ${tokens(whole.tokens)}` : `the first ${formatCount(piece.part.tokens)} of its ${tokens(whole.tokens)}`;
      return `${head}: ${what}, dropped from the front. The model cannot see them.${writing}`;
    }
    const from = piece.part.start - cut + 1;
    const to = piece.part.start + piece.part.tokens - cut;
    const what = piece.part.tokens === whole.tokens ? tokens(whole.tokens) : `the last ${formatCount(piece.part.tokens)} of its ${tokens(whole.tokens)} (the first ${formatCount(whole.tokens - piece.part.tokens)} are dropped)`;
    return `${head}: ${what}, at ${formatCount(from)} to ${formatCount(to)} of the ${formatCount(window)} the model reads.${writing}`;
  };

  const summary = `${tokens(seen)} of ${formatCount(window)} in the window, ${percent}% full${dropped > 0 ? `, ${formatCount(dropped)} dropped` : ""}. ${unread > 0 ? "The +1 box shows the token this step wrote. " : ""}Point at a part, or focus the bar and use the arrow keys, to read it.`;
  const readout = active !== null && pieces[active] ? describe(pieces[active]) : summary;

  const onKeyDown = (event: KeyboardEvent<HTMLElement>, index: number) => {
    const next = moveTo(event.key, index, pieces.length);
    if (next === null) return;
    event.preventDefault();
    setFocus(next);
    boxes.current[next]?.focus();
  };

  const box = (piece: Piece, at: number) => {
    const name = names[piece.index];
    const kind = segments[piece.index]?.kind ?? "you";
    const state = piece.dropped ? " context-bar__part--dropped" : piece.unread ? " context-bar__part--unread" : "";
    return (
      <li key={`${piece.dropped ? "d" : piece.unread ? "u" : "v"}${piece.index}`} className={`context-bar__part context-bar__part--${kind}${state}`} style={piece.unread ? undefined : { flexGrow: piece.part.tokens }}>
        <span
          className="context-bar__box"
          role="img"
          aria-label={describe(piece)}
          ref={(element) => {
            boxes.current[at] = element;
          }}
          tabIndex={at === stop ? 0 : -1}
          onFocus={() => {
            setFocus(at);
            setActive(at);
          }}
          onBlur={() => setActive(null)}
          onPointerEnter={() => setActive(at)}
          onPointerLeave={() => setActive(null)}
          onKeyDown={(event) => onKeyDown(event, at)}
        >
          <span className="context-bar__label" aria-hidden="true">
            {piece.unread ? `+${formatCount(piece.part.tokens)}` : name?.label}
          </span>
        </span>
      </li>
    );
  };

  return (
    <figure className="context-bar" aria-labelledby={titleId}>
      <figcaption className="context-bar__caption" id={titleId}>
        What the model reads for reply {formatCount(replyNumber)}: <span className="context-bar__figure">{tokens(seen)}</span> of its{" "}
        <span className="context-bar__figure">{formatCount(window)}</span>, <span className="context-bar__figure">{percent}%</span> full
        {dropped > 0 ? (
          <>
            , <span className="context-bar__figure">{formatCount(dropped)}</span> dropped{shortened ? " (drawn shorter)" : ""}
          </>
        ) : null}
        {unread > 0 ? (
          <>
            . <span className="context-bar__figure">+{formatCount(unread)}</span> written by this step
          </>
        ) : null}
        {streaming ? ". It grows as the reply is written" : ""}.
      </figcaption>
      <div className="context-bar__track" aria-hidden="true">
        {dropped > 0 ? <div className="context-bar__gone" style={{ flexGrow: droppedDrawn }} /> : null}
        <div className="context-bar__window-label" style={{ flexGrow: window }}>
          <span>
            {dropped > 0 ? "← " : ""}
            <span className="context-bar__wide-only">the window's </span>start
          </span>
          <span>limit: {formatCount(window)}</span>
        </div>
        {unread > 0 ? <div className="context-bar__unread-label">new</div> : null}
      </div>
      <div className="context-bar__row">
        {dropped > 0 ? (
          <ol className="context-bar__parts context-bar__dropped" style={{ flexGrow: droppedDrawn }} aria-label={`Dropped from the front: ${tokens(dropped)} the model cannot see`}>
            {pieces.map((piece, at) => (piece.dropped ? box(piece, at) : null))}
          </ol>
        ) : null}
        <ol className="context-bar__parts context-bar__window" style={{ flexGrow: window }} aria-label={`In the window: ${tokens(seen)} of ${formatCount(window)}`}>
          {pieces.map((piece, at) => (piece.dropped || piece.unread ? null : box(piece, at)))}
          {window > seen ? (
            <li className="context-bar__room" style={{ flexGrow: window - seen }}>
              <span className="visually-hidden">Room for {tokens(window - seen)} more</span>
            </li>
          ) : null}
        </ol>
        {unread > 0 ? (
          <ol className="context-bar__parts context-bar__unread" aria-label={`Written by this step: ${tokens(unread)}`}>
            {pieces.map((piece, at) => (piece.unread ? box(piece, at) : null))}
          </ol>
        ) : null}
      </div>
      <p className="context-bar__readout" aria-hidden="true">
        {readout}
      </p>
      <p className="context-bar__sentence">{contextSentence(layout, segments, names, window, total, { count: unread, streaming })}</p>
      <details className="context-bar__table-wrap">
        <summary>Every part, with its tokens</summary>
        <TableScroll label={`The parts of the context of reply ${formatCount(replyNumber)}, in order`}>
          <table className="data-table context-bar__table">
            <caption className="visually-hidden">The parts of the context of reply {formatCount(replyNumber)}, in order</caption>
            <thead>
              <tr>
                <th scope="col">Part</th>
                <th scope="col">Tokens</th>
                <th scope="col">The model sees</th>
              </tr>
            </thead>
            <tbody>
              {segments.map((segment, index) => {
                const name = names[index];
                const gone = layout.dropped[index]?.tokens ?? 0;
                const sees = gone === 0 ? "all" : gone === segment.tokens ? "none" : `the last ${formatCount(segment.tokens - gone)}`;
                return (
                  <tr key={index}>
                    <th scope="row">{name ? (name.label === name.name ? name.label : `${name.label}: ${name.name}`) : ""}</th>
                    <td>{formatCount(segment.tokens)}</td>
                    <td>{sees}</td>
                  </tr>
                );
              })}
            </tbody>
            <tfoot>
              <tr>
                <th scope="row">In all</th>
                <td>{formatCount(total)}</td>
                <td>
                  {formatCount(seen)} of a window of {formatCount(window)}
                </td>
              </tr>
              {unread > 0 ? (
                <tr>
                  <th scope="row">Token written by this step</th>
                  <td>{formatCount(unread)}</td>
                  <td>outside this step’s input</td>
                </tr>
              ) : null}
            </tfoot>
          </table>
        </TableScroll>
      </details>
    </figure>
  );
}
