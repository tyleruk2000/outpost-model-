import { useId, useState, type KeyboardEvent } from "react";
import type { Merge } from "../../api/types";
import { exactText, TokenStrip, visibleText, VisibleWhitespace, type TokenStripProps } from "../../components/TokenStrip";
import { Explained } from "../../components/ControlHelp";
import { BYTE_COUNT, bytesText } from "../tokenisers/index.bpe";
import type { SourceOccurrence } from "./tokeniserLessonApi";
import { byteSpan, completeUtf8, intersects, interval, pieceAncestry,
  type AncestryNode, type ByteSpan, type PositionedId, type SourceCharacter } from "./tokeniserLessonOrigin";

export function LessonTokenStrip({ byteVocabulary, ...props }: TokenStripProps & { byteVocabulary?: Uint8Array[] }) {
  return <TokenStrip {...props} isPartial={({ id }) => byteVocabulary ? !completeUtf8(byteVocabulary[id]!) : false} />;
}

function markedRuns(characters: SourceCharacter[], highlights: ByteSpan[]) {
  const runs: { start: number; text: string; marked: boolean }[] = [];
  for (const character of characters) {
    const marked = highlights.some(span => intersects(span, character));
    const previous = runs.at(-1);
    if (previous?.marked === marked) previous.text += character.text;
    else runs.push({ start: character.start, text: character.text, marked });
  }
  return runs.map(({ marked, start, text }) => marked
    ? <mark key={start}><VisibleWhitespace text={text} /></mark>
    : <span key={start}><VisibleWhitespace text={text} /></span>);
}

export function SourceTrace({ characters, label, highlights, occurrences, selected }: {
  characters: SourceCharacter[]; label: string; highlights: ByteSpan[]; occurrences?: SourceOccurrence[]; selected?: number;
}) {
  const title = useId();
  const partial = highlights.some(span => characters.some(character =>
    intersects(span, character) && (span.start > character.start || span.end < character.end)));
  return <figure className="lesson-origin-source" aria-labelledby={title}>
    <figcaption id={title}>{label}</figcaption>
    <pre className="lesson-origin-source__text">{occurrences
      ? occurrences.map((source, index) => <span key={source.char_start} className="lesson-origin-source__occurrence"
          data-active={selected === index ? "" : undefined}>{markedRuns(characters.slice(source.char_start, source.char_end), highlights)}</span>)
      : markedRuns(characters, highlights)}</pre>
    <p className="tokeniser-lesson__hint">␣ space · ↵ line break · ⇥ tab{occurrences ? " · underline shows the selected group" : ""}</p>
    {partial ? <p className="tokeniser-lesson__hint">A highlight can cover part of a character’s bytes. The full character is marked and the byte ranges show the exact positions.</p> : null}
  </figure>;
}

export function OccurrenceSelect({ characters, occurrences, index, onChange }: {
  characters: SourceCharacter[]; occurrences: SourceOccurrence[]; index: number; onChange: (index: number) => void;
}) {
  return <Explained id="learn.tokeniser.occurrence">{control => <label className="field lesson-origin-select">
    <span className="field__label">Inspect a source group</span>
    <select {...control} className="field__input" value={index} onChange={event => onChange(Number(event.target.value))}>
      {occurrences.map((one, i) => {
        const start = characters.slice(one.char_start, Math.min(one.char_start + 14, one.char_end)).map(char => char.text).join("");
        return <option key={one.char_start} value={i}>Group {one.group_index + 1} · {exactText(start)}{one.char_end - one.char_start > 14 ? "…" : ""} · bytes {interval(byteSpan(one))}</option>;
      })}
    </select>
  </label>}</Explained>;
}

export function CharacterNumbers({ character, characterId }: { character: SourceCharacter; characterId: number }) {
  const codePoint = character.text.codePointAt(0)!;
  return <details className="lesson-origin-numbers">
    <summary>See the character as numbers</summary>
    <p>Unicode gives each character a number called a code point. UTF-8 is the agreed way to write that number in bytes. Fitting uses those bytes as they are.</p>
    <ol className="lesson-origin-numbers__chain" aria-label="From character to starting byte-pair IDs">
      <li><span>Character</span><code>{exactText(character.text)}</code></li>
      <li><span>Unicode code point</span><code>U+{codePoint.toString(16).toUpperCase().padStart(4, "0")}</code></li>
      <li><span>UTF-8 byte values</span><code>{Array.from(character.bytes).join(" ")}</code></li>
      <li><span>Starting byte-pair IDs</span><code>{Array.from(character.bytes).join(" ")}</code></li>
    </ol>
    <table className="data-table teaching-table lesson-origin-table">
      <caption>One row per byte in this character</caption>
      <thead><tr><th scope="col">Position</th><th scope="col">Decimal</th><th scope="col">Binary (eight bits)</th></tr></thead>
      <tbody>{Array.from(character.bytes, (value, index) => <tr key={index}><td>{character.start + index}</td><td>{value}</td><td><code>{value.toString(2).padStart(8, "0")}</code></td></tr>)}</tbody>
    </table>
    <p>Byte-pair uses the byte values as its starting IDs. The separate Character tokeniser uses ID <code>{characterId}</code>{characterId === 0 ? " for an unknown character." : " for this character’s place in the sorted vocabulary."}</p>
    <p>The same visible mark can be written in different ways. An <code>é</code> stored as one code point and an <code>e</code> followed by a separate accent use different rows and bytes.</p>
  </details>;
}

function graphNodes(root: AncestryNode) {
  const nodes: { token: AncestryNode; depth: number; parent?: number }[] = [];
  const visit = (token: AncestryNode, depth: number, parent?: number) => {
    const index = nodes.push({ token, depth, parent }) - 1;
    if (token.join) {
      visit(token.join.left, depth + 1, index);
      visit(token.join.right, depth + 1, index);
    }
  };
  visit(root, 0);
  return nodes;
}

function TraceGraph({ nodes, selected, select, byteVocabulary }: {
  nodes: ReturnType<typeof graphNodes>; selected: number; select: (index: number) => void; byteVocabulary: Uint8Array[];
}) {
  const root = nodes[0]!.token;
  const cellWidth = 84;
  const cellHeight = 74;
  const width = Math.max(220, (root.end - root.start) * cellWidth);
  const height = (Math.max(...nodes.map(node => node.depth)) + 1) * cellHeight;
  const x = (token: AncestryNode) => width / 2 + (token.start + token.end - root.start - root.end) / 2 * cellWidth;
  const y = (depth: number) => (depth + 0.5) * cellHeight;
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const { key } = event;
    const move = key === "ArrowRight" || key === "ArrowDown" ? selected + 1 : key === "ArrowLeft" || key === "ArrowUp" ? selected - 1
      : key === "Home" ? 0 : key === "End" ? nodes.length - 1 : undefined;
    if (move === undefined) return;
    event.preventDefault();
    const index = Math.min(Math.max(move, 0), nodes.length - 1);
    select(index);
    event.currentTarget.querySelector<HTMLButtonElement>(`[data-node="${index}"]`)?.focus();
  };
  return <div className="lesson-origin-scroll">
    <div className="lesson-origin-tree" style={{ width, height }} role="group" aria-label="Trace through the join branches" onKeyDown={onKeyDown}>
      <svg width={width} height={height} aria-hidden="true">
        {nodes.map(({ token, depth, parent }, i) => {
          if (parent === undefined) return null;
          const from = nodes[parent]!;
          return <path key={i} d={`M ${x(from.token)} ${y(from.depth)} L ${x(token)} ${y(depth)}`} data-active={i === selected || parent === selected ? "" : undefined} />;
        })}
      </svg>
      {nodes.map(({ token, depth }, i) => <button type="button" data-no-explain="selection" key={i}
        className="lesson-origin-node" data-node={i} data-join={token.join ? "" : undefined}
        aria-label={`${token.join ? `Rule ${token.join.rule.index + 1} ·` : "Starting byte"} ID ${token.id} · bytes ${interval(token)}`}
        aria-pressed={selected === i} tabIndex={selected === i ? 0 : -1}
        style={{ left: x(token), top: y(depth) }} onClick={() => select(i)}>
        <strong>{visibleText(bytesText(byteVocabulary[token.id]!))}</strong>
        <span>{token.join ? `Rule ${token.join.rule.index + 1}` : "Byte"}</span>
        <code>ID {token.id}</code>
      </button>)}
    </div>
  </div>;
}

export function PieceAncestry({ piece, rules, byteVocabulary, characters, sourceLabel, occurrences, occurrenceIndex }: {
  piece: PositionedId; rules: Merge[]; byteVocabulary: Uint8Array[]; characters: SourceCharacter[]; sourceLabel: string;
  occurrences?: SourceOccurrence[]; occurrenceIndex?: number;
}) {
  const [selected, setSelected] = useState(0);
  const root = pieceAncestry(piece, rules, byteVocabulary);
  const nodes = graphNodes(root);
  const node = nodes[selected]!.token;
  const bytes = byteVocabulary[node.id]!;
  const applications = nodes.flatMap(({ token }) => token.join ? [{ token, ...token.join }] : [])
    .sort((a, b) => a.rule.index - b.rule.index || a.token.start - b.token.start);
  return <section className="lesson-origin-panel" aria-label="Selected token ancestry">
    <h5>How this token was put together</h5>
    <p><code>{exactText(bytesText(byteVocabulary[piece.id]!))}</code> · ID <strong>{piece.id}</strong> · Bytes <code>{interval(piece)}</code></p>
    <div className="lesson-origin-columns">
      <div className="lesson-origin-piece-graph">
        <TraceGraph nodes={nodes} selected={selected} select={setSelected} byteVocabulary={byteVocabulary} />
        <p className="tokeniser-lesson__hint">Choose a box to highlight its bytes. Use the arrow keys to move between boxes.</p>
      </div>
      <div className="lesson-origin-piece-evidence">
        <SourceTrace characters={characters} highlights={[node]} label={sourceLabel} occurrences={occurrences} selected={occurrenceIndex} />
        <div className="lesson-origin-node-readout" aria-live="polite">
          <p>Selected ID <strong>{node.id}</strong> · Bytes <code>{interval(node)}</code></p>
          <p>Stored bytes (decimal) <code>{Array.from(bytes).join(" ")}</code>. {completeUtf8(bytes) ? null : "This token contains incomplete UTF-8."}</p>
          {node.join
            ? <p>Rule {node.join.rule.index + 1} joined IDs <code>{node.join.left.id}</code> and <code>{node.join.right.id}</code>, then took the next free ID <code>{BYTE_COUNT} + {node.join.rule.index} = {node.id}</code>.</p>
            : <p>This starts as one byte. Its starting ID is the decimal value of that byte.</p>}
        </div>
      </div>
    </div>
    {applications.length ? <details>
      <summary>Read the rules and exact byte ranges</summary>
      <ol className="lesson-origin-list" aria-label="Rules used for this token">
        {applications.map(({ token, rule, left, right }) => <li key={`${rule.index}-${token.start}`}>
          Rule {rule.index + 1} · ID <code>{left.id}</code> at <code>{interval(left)}</code> and ID <code>{right.id}</code> at <code>{interval(right)}</code> make ID <code>{token.id}</code> at <code>{interval(token)}</code>.
        </li>)}
      </ol>
    </details> : null}
  </section>;
}
