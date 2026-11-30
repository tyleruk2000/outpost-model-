import { useState } from "react";
import type { Merge, Token } from "../../api/types";
import { exactText, TokenStrip, type TokenMark, type TokenShade, type TokenStripProps } from "../../components/TokenStrip";
import { BYTE_COUNT } from "../tokenisers/bpe";
import type { Comparison, PairCount, TokeniserLessonResult, TrainingRound } from "./tokeniserLessonApi";

const strictUtf8 = new TextDecoder("utf-8", { fatal: true });

function LessonTokenStrip({ byteVocabulary, ...props }: TokenStripProps & { byteVocabulary?: Uint8Array[] }) {
  return <TokenStrip {...props} isPartial={({ id, text }) => {
    // Character entries always cover whole characters. A byte-pair entry displaying �
    // can also contain that literal character, so test whether its exact bytes decode.
    if (!byteVocabulary || !text.includes("�")) return false;
    try {
      strictUtf8.decode(byteVocabulary[id]);
      return false;
    } catch {
      return true;
    }
  }} />;
}

function PairTable({ pairs, vocabulary, title }: { pairs: PairCount[]; vocabulary: Map<number, Token>; title: string }) {
  const highest = pairs[0]?.count ?? 1;
  return <table className="tokeniser-lesson__pair-table">
    <caption>{title}</caption>
    <thead><tr><th scope="col">Left piece</th><th scope="col">Right piece</th><th scope="col">Count</th></tr></thead>
    <tbody>{pairs.map(({ left, right, count }) => <tr key={`${left}-${right}`}>
      <td><code>{exactText(vocabulary.get(left)!.text)}</code> <small>id {left}</small></td>
      <td><code>{exactText(vocabulary.get(right)!.text)}</code> <small>id {right}</small></td>
      <td className="num">{count}<span className="tokeniser-lesson__count-bar" aria-hidden="true"><i style={{ width: `${100 * count / highest}%` }} /></span></td>
    </tr>)}</tbody>
  </table>;
}

const groupPreviewSize = 12;

function MarkedGroups({ groups, vocabulary, byteVocabulary, preview = false }: {
  groups: { position: number; ids: number[]; occurrences: number; matches: number; shades: (TokenShade | null)[] }[];
  vocabulary: Map<number, Token>;
  byteVocabulary: Uint8Array[];
  preview?: boolean;
}) {
  return <ul className="tokeniser-lesson__groups" aria-label="Practice groups">
    {groups.map(({ position, ids, occurrences, matches, shades }) => {
      const cropped = preview && ids.length > groupPreviewSize;
      const start = cropped ? Math.max(0, Math.min(shades.findIndex(Boolean) - 2, ids.length - groupPreviewSize)) : 0;
      const end = cropped ? start + groupPreviewSize : ids.length;
      return <li key={position}>
        <LessonTokenStrip tokens={ids.slice(start, end).map(id => vocabulary.get(id)!)} shades={shades.slice(start, end)}
          byteVocabulary={byteVocabulary} label={`Pieces of group ${position + 1}`} />
        <span className="num">{occurrences} {occurrences === 1 ? "copy" : "copies"}
          {matches > 0 ? ` · ${matches} ${matches === 1 ? "match" : "matches"} × ${occurrences} = ${matches * occurrences} towards the count` : ""}
          {cropped ? ` · showing pieces ${start + 1}–${end} of ${ids.length}` : ""}</span>
      </li>;
    })}
  </ul>;
}

export function CountPairs({ round, index, vocabulary, byteVocabulary, canMerge }: {
  round: TrainingRound; index: number; vocabulary: Map<number, Token>; byteVocabulary: Uint8Array[]; canMerge: boolean;
}) {
  const first = round.pairs[0];
  const groups = round.chunks.map(({ ids, occurrences }, position) => {
    let matches = 0;
    const shades: (TokenShade | null)[] = ids.map(() => null);
    const mark = { step: 3, note: "in a highest-count pair" };
    for (let offset = 0; first && offset < ids.length - 1; offset++) {
      if (ids[offset] === first.left && ids[offset + 1] === first.right) {
        shades[offset] = mark;
        shades[offset + 1] = mark;
        matches++;
      }
    }
    return { position, ids, occurrences, matches, shades };
  }).sort((a, b) => b.matches * b.occurrences - a.matches * a.occurrences);
  const visibleGroups = groups.slice(0, 3);
  const moreGroups = [...visibleGroups.filter(group => group.ids.length > groupPreviewSize), ...groups.slice(3)];
  return <>
    <p>{index === 0
      ? "Byte-pair starts with bytes, the small units the computer uses to store text. It counts two pieces only when they are next to each other in the same group."
      : "Count again with the new pieces in place. The neighbours and their counts can change after each join."}</p>
    <p>Identical groups share one row. {first ? "The highlighted pieces form the first pair in the count table." : "These groups have no neighbouring pieces to count."}</p>
    <MarkedGroups groups={visibleGroups} vocabulary={vocabulary} byteVocabulary={byteVocabulary} preview />
    {round.pairs.length ? <PairTable title="Most frequent neighbouring pairs" pairs={round.pairs.slice(0, 4)} vocabulary={vocabulary} /> : null}
    {canMerge ? <p>The trainer chose the first row on this round. If two pairs share the highest count, the smaller left ID wins, then the smaller right ID.</p>
      : <p>No pair occurs twice. This tokeniser only learns rules for pairs it finds at least twice.</p>}
    <details>
      <summary>See how the counts were made</summary>
      <p>A group can begin with a space, and pairs never cross from one group to the next. A pair inside a group counts once per copy. An overlapping pair can add to the count even if the two pairs cannot both be joined.</p>
      {moreGroups.length ? <MarkedGroups groups={moreGroups} vocabulary={vocabulary} byteVocabulary={byteVocabulary} /> : null}
      {round.pairs.length > 4 ? <PairTable title="All neighbouring pairs" pairs={round.pairs} vocabulary={vocabulary} /> : null}
    </details>
  </>;
}

export function JoinPair({ merge, round, byteVocabulary, hitLimit }: {
  merge: Merge; round: TrainingRound; byteVocabulary: Uint8Array[]; hitLimit: boolean;
}) {
  return <>
    <p>Rule {merge.index + 1} gives the joined piece a new ID. The tokeniser adds it to the list of pieces it can use.</p>
    <div className="tokeniser-lesson__join">
      <LessonTokenStrip tokens={[merge.left, merge.right]} byteVocabulary={byteVocabulary} label="Neighbouring pieces" />
      <span aria-hidden="true">→</span>
      <LessonTokenStrip tokens={[merge.new]} byteVocabulary={byteVocabulary} label="Piece after the merge" />
    </div>
    <p>Counted <strong>{merge.count}</strong> neighbouring pairs. Made <strong>{round.replacements}</strong> {round.replacements === 1 ? "join" : "joins"} in the practice text.</p>
    {round.replacements < merge.count ? <p>Some pairs overlap. The tokeniser joins from left to right, so it can use each old piece once.</p> : null}
    {hitLimit ? <p>This lesson stops after six merges so you can follow each one.</p> : null}
  </>;
}

export function ReadVocabularies({ result, byteVocabulary }: { result: TokeniserLessonResult; byteVocabulary: Uint8Array[] }) {
  const base = result.vocabulary.bpe.filter(token => token.id < BYTE_COUNT);
  return <>
    <p>A vocabulary is the list of pieces and their IDs. The same ID means the same piece each time you use this tokeniser.</p>
    <div className="tokeniser-lesson__compare">
      <section>
        <h5>Character · {result.vocabulary.char.length} entries</h5>
        <p>One piece for each different character in the practice text, plus an unknown piece at ID 0.</p>
        <LessonTokenStrip tokens={result.vocabulary.char} marks={{ 0: "unknown" }} label="Character vocabulary" />
      </section>
      <section>
        <h5>Byte-pair · {BYTE_COUNT + result.merges.length} entries</h5>
        <p>It starts with all 256 possible bytes and adds a piece for each learned rule.</p>
        {result.merges.length ? <LessonTokenStrip tokens={result.merges.map(rule => rule.new)} byteVocabulary={byteVocabulary} label="New byte-pair pieces" /> : <p>This example added no new pieces.</p>}
        <details>
          <summary>See the starting bytes used here</summary>
          <LessonTokenStrip tokens={base} byteVocabulary={byteVocabulary} label="Starting bytes in the practice text" />
        </details>
      </section>
    </div>
  </>;
}

function TokenExplanation({ token, bytes, unknown, rules, merges }: {
  token: Token; bytes?: Uint8Array; unknown?: boolean; rules?: number[]; merges: Merge[];
}) {
  const counts = new Map<number, number>();
  for (const rule of rules ?? []) counts.set(rule, (counts.get(rule) ?? 0) + 1);
  return <div className="tokeniser-lesson__evidence" aria-live="polite">
    <p><code>{exactText(token.text)}</code> · ID <strong>{token.id}</strong></p>
    {bytes ? <p>Stored bytes (decimal) <code>{Array.from(bytes).join(" ")}</code>.</p> : null}
    {rules ? rules.length ? <>
      <p>These rules built this piece, in learned order.</p>
      <ol aria-label="Rules used for this piece">
        {[...counts].map(([index, count]) => {
          const rule = merges[index]!;
          return <li key={index}>Rule {rule.index + 1} joins <code>{exactText(rule.left.text)}</code> and <code>{exactText(rule.right.text)}</code> to make <code>{exactText(rule.new.text)}</code>{count > 1 ? `, used ${count} times in this piece` : ""}.</li>;
        })}
      </ol>
    </> : <p>This piece starts as one byte and stays separate in this position. No rule joined it to a neighbour.</p>
      : <p>{unknown ? "ID 0 stands in for a character missing from the practice text." : "The character tokeniser looks up this character’s ID in its vocabulary."}</p>}
  </div>;
}

export function ComparedTokens({ encoding, merges, byteVocabulary }: {
  encoding: Comparison; merges: Merge[]; byteVocabulary: Uint8Array[];
}) {
  const [selection, setSelection] = useState<{ type: "char" | "bpe"; index: number } | null>(null);
  const chosen = selection ? encoding[selection.type].tokens[selection.index] : undefined;
  const unknownMarks: Record<number, TokenMark> = {};
  for (const index of encoding.char.unknown) unknownMarks[index] = "unknown";
  return <>
    <div className="tokeniser-lesson__compare">
      <section>
        <h5>Character · {encoding.char.tokens.length} pieces</h5>
        <LessonTokenStrip tokens={encoding.char.tokens} selected={selection?.type === "char" ? selection.index : undefined}
          onSelect={index => setSelection({ type: "char", index })} marks={unknownMarks} label="Character tokens" />
      </section>
      <section>
        <h5>Byte-pair · {encoding.bpe.tokens.length} pieces</h5>
        <LessonTokenStrip tokens={encoding.bpe.tokens} selected={selection?.type === "bpe" ? selection.index : undefined} byteVocabulary={byteVocabulary}
          onSelect={index => setSelection({ type: "bpe", index })} label="Byte-pair tokens" />
      </section>
    </div>
    {selection && chosen ? <TokenExplanation merges={merges} token={chosen} bytes={selection.type === "bpe" ? byteVocabulary[chosen.id] : undefined}
      rules={selection.type === "bpe" ? encoding.bpe.rules[selection.index] : undefined}
      unknown={selection.type === "char" && encoding.char.unknown.includes(selection.index)} />
      : <p>Choose any piece to see how it got its ID. Use the arrow keys to move between pieces and Enter to choose.</p>}
    <p>A spelling change can change the joins that apply. The tokeniser preserves the text it can represent, including spelling and spaces.</p>
  </>;
}

export function DecodedText({ encoding }: { encoding: Comparison }) {
  return <>
    <p>Read the IDs in order. The character tokeniser looks up each character. Byte-pair puts the bytes together before reading the text, because a character can use several bytes.</p>
    <div className="tokeniser-lesson__compare">
      {(["char", "bpe"] as const).map(kind => {
        const { tokens, decoded } = encoding[kind];
        const name = kind === "char" ? "Character" : "Byte-pair";
        return <section key={kind} aria-label={`${name} decoding`}>
          <h5>{name}</h5>
          <p className="tokeniser-lesson__ids"><code>{tokens.map(token => token.id).join(", ")}</code></p>
          <p className="tokeniser-lesson__decoded"><code>{exactText(decoded)}</code></p>
        </section>;
      })}
    </div>
    {encoding.char.unknown.length ? <p>Byte-pair recovered the original. The character tokeniser used � where an ID stood in for a character it never saw.</p>
      : <p>Both recovered the original text here, with the same spelling and spaces.</p>}
  </>;
}
