import { useState } from "react";
import type { Merge, Token } from "../../api/types";
import { exactText, type TokenMark } from "../../components/TokenStrip";
import { BYTE_COUNT, chunks } from "../tokenisers/index.bpe";
import type { Comparison, TokeniserLessonResult } from "./tokeniserLessonApi";
import { beforeRule, intersects, interval, pairPlaces, pieceAncestry, placeIds, sourceCharacters,
  type PositionedId, type SourceCharacter } from "./tokeniserLessonOrigin";
import { CharacterNumbers, LessonTokenStrip, OccurrenceSelect, PieceAncestry, SourceTrace } from "./TokeniserLessonTrace";

function CharacterVocabulary({ tokens, characters }: { tokens: Token[]; characters: SourceCharacter[] }) {
  const [selected, select] = useState(() => tokens.findIndex(token => token.id > 0 && token.text === characters[0]!.text));
  const current = tokens[selected]!;
  const matches = current.id ? characters.filter(character => character.text === current.text) : [];
  return <section className="lesson-origin-panel" aria-label="Character vocabulary and source">
    <h5>Character · {tokens.length} entries</h5>
    <p>Collect each distinct character and sort by its Unicode number. Number the rows from 1 and reserve ID 0 for unseen characters.</p>
    <div className="lesson-origin-token-list">
      <LessonTokenStrip tokens={tokens} marks={{ 0: "unknown" }} selected={selected} onSelect={select} explain="learn.tokeniser.character_row" label="Character vocabulary" />
    </div>
    {matches.length ? <>
      <p aria-live="polite"><code>{exactText(current.text)}</code> → <code>ID {current.id}</code> → <strong>{matches.length}</strong> {matches.length === 1 ? "occurrence" : "occurrences"} use the same ID.</p>
      <CharacterNumbers character={matches[0]!} characterId={current.id} />
    </> : <p aria-live="polite">ID 0 stands for any unseen character. There are no training occurrences for this row.</p>}
    <SourceTrace characters={characters} highlights={matches} label="Occurrences of the selected character in practice text" />
  </section>;
}

export function ReadVocabularies({ result, characters, byteVocabulary }: {
  result: TokeniserLessonResult; characters: SourceCharacter[]; byteVocabulary: Uint8Array[];
}) {
  const [selection, select] = useState({ occurrence: 0, piece: 0 });
  const occurrence = result.source_occurrences[selection.occurrence]!;
  const vocabulary = new Map(result.vocabulary.bpe.map(token => [token.id, token]));
  const ids = result.final_chunks[occurrence.group_index]!.ids;
  const pieces = placeIds(ids, byteVocabulary, occurrence.byte_start);
  const piece = pieces[selection.piece]!;
  return <>
    <p>A vocabulary is a list of tokens and their IDs. An ID labels a vocabulary entry. The same label can occur in many places and in different documents.</p>
    <div className="lesson-origin-columns">
      <CharacterVocabulary tokens={result.vocabulary.char} characters={characters} />
      <section className="lesson-origin-panel" aria-label="Byte-pair vocabulary and source">
        <h5>Byte-pair · {BYTE_COUNT + result.merges.length} entries</h5>
        <p>{BYTE_COUNT} starting byte IDs plus {result.merges.length} {result.merges.length === 1 ? "learned join" : "learned joins"}. Choose a final token to follow it back to the practice text.</p>
        <OccurrenceSelect characters={characters} occurrences={result.source_occurrences} index={selection.occurrence}
          onChange={occurrence => select({ occurrence, piece: 0 })} />
        <div className="lesson-origin-token-list">
          <LessonTokenStrip tokens={ids.map(id => vocabulary.get(id)!)} byteVocabulary={byteVocabulary} selected={selection.piece}
            onSelect={piece => select({ ...selection, piece })} explain="learn.tokeniser.final_piece" label="Final tokens in the selected practice group" />
        </div>
        {result.merges.length ? <details>
          <summary>See the new byte-pair vocabulary entries</summary>
          <LessonTokenStrip tokens={result.merges.map(rule => rule.new)} byteVocabulary={byteVocabulary} label="New byte-pair tokens" />
        </details> : <p>This example added no new tokens.</p>}
        <details>
          <summary>See the starting bytes used here</summary>
          <LessonTokenStrip tokens={result.vocabulary.bpe.filter(token => token.id < BYTE_COUNT)} byteVocabulary={byteVocabulary} label="Starting bytes in the practice text" />
        </details>
      </section>
    </div>
    <PieceAncestry key={piece.start} piece={piece} rules={result.merges} byteVocabulary={byteVocabulary}
      characters={characters} occurrences={result.source_occurrences} occurrenceIndex={selection.occurrence} sourceLabel="Selected bytes in the practice text" />
    <details>
      <summary>Why the same text gets different IDs</summary>
      <p>Character uses a row in its sorted list. Byte-pair starts with the 256 byte values and gives each learned join the next free ID. The number itself holds no position in the source. To find the position of this occurrence, follow its bytes in the diagram.</p>
    </details>
  </>;
}

export function FrozenRules({ result }: { result: TokeniserLessonResult }) {
  return <section className="lesson-origin-panel lesson-origin-frozen" aria-label="Rules from practice text">
    <h5>Rules from practice text</h5>
    <p>The same fitted vocabulary and ordered rules apply each time you change the new text.</p>
    <p className="tokeniser-lesson__hint">Character looks up its {result.vocabulary.char.length - 1} known characters. Byte-pair starts with {BYTE_COUNT} bytes.</p>
    {result.merges.length ? <ol className="lesson-origin-list lesson-origin-frozen__rules" aria-label="Ordered byte-pair rules">
      {result.merges.map(rule => <li key={rule.index}>
        <span><code>{exactText(rule.left.text)}</code> + <code>{exactText(rule.right.text)}</code> → <code>{exactText(rule.new.text)}</code></span>
        <small>ID <code>{BYTE_COUNT} + {rule.index} = {rule.new.id}</code> · counted {rule.count} times in practice</small>
      </li>)}
    </ol> : <p>Byte-pair learnt no join rules in this practice text.</p>}
  </section>;
}

function RuleAudit({ rules, piece, pieces, text, byteVocabulary }: {
  rules: Merge[]; piece: PositionedId; pieces: PositionedId[]; text: string; byteVocabulary: Uint8Array[];
}) {
  // Group boundaries are the same as the existing byte-pair encoder. Every actual
  // intermediate piece is in the ancestry of the server's final pieces for that group.
  const utf8 = new TextEncoder();
  let start = 0;
  const group = chunks(text).map(text => {
    const end = start + utf8.encode(text).length;
    const group = { start, end, text };
    start = end;
    return group;
  }).find(group => intersects(group, piece));
  if (!group || !rules.length) return null;
  const trees = pieces.filter(token => intersects(token, group)).map(token => pieceAncestry(token, rules, byteVocabulary));
  return <details className="lesson-origin-rule-audit">
    <summary>See which rules applied in this new-text group</summary>
    <p>Group <code>{exactText(group.text)}</code> · bytes <code>{interval(group)}</code>. Each rule looks for its two exact IDs side by side at that point.</p>
    <ol className="lesson-origin-list" aria-label="Rule checks in the selected new-text group">
      {rules.map(rule => {
        const before = trees.flatMap(tree => beforeRule(tree, rule.index));
        const after = trees.flatMap(tree => beforeRule(tree, rule.index + 1));
        const found = pairPlaces(before, { left: rule.left.id, right: rule.right.id, count: 0 }).length;
        return <li key={rule.index}>
          <p><strong>Rule {rule.index + 1} · {before.length > after.length ? "Joined tokens" : "Pair absent"}</strong></p>
          <p>Look for <code>{rule.left.id} + {rule.right.id}</code> in <code>{before.map(token => token.id).join(" · ")}</code>.</p>
          {found ? <p>Afterwards <code>{after.map(token => token.id).join(" · ")}</code></p>
            : <p>Those two IDs are not neighbours at this step.</p>}
        </li>;
      })}
    </ol>
  </details>;
}

export function ComparedTokens({ encoding, merges, byteVocabulary, text }: {
  encoding: Comparison; merges: Merge[]; byteVocabulary: Uint8Array[]; text: string;
}) {
  const [selection, setSelection] = useState<{ type: "char" | "bpe"; index: number } | null>(null);
  const characters = sourceCharacters(text);
  const pieces = placeIds(encoding.bpe.tokens.map(token => token.id), byteVocabulary);
  const unknownMarks: Record<number, TokenMark> = {};
  for (const index of encoding.char.unknown) unknownMarks[index] = "unknown";
  const bytePiece = selection?.type === "bpe" ? pieces[selection.index] : undefined;
  const char = selection?.type === "char" ? characters[selection.index] : undefined;
  const charToken = selection?.type === "char" ? encoding.char.tokens[selection.index] : undefined;
  return <>
    <p>Choose a token below. The highlight comes from the new text you supplied. Its ID points to a vocabulary entry.</p>
    <div className="lesson-origin-columns">
      <section className="lesson-origin-panel">
        <h5>Character · {encoding.char.tokens.length} tokens</h5>
        <LessonTokenStrip tokens={encoding.char.tokens} selected={selection?.type === "char" ? selection.index : undefined}
          onSelect={index => setSelection({ type: "char", index })} marks={unknownMarks} explain="learn.tokeniser.new_character_piece" label="Character tokens" />
      </section>
      <section className="lesson-origin-panel">
        <h5>Byte-pair · {encoding.bpe.tokens.length} tokens</h5>
        <LessonTokenStrip tokens={encoding.bpe.tokens} selected={selection?.type === "bpe" ? selection.index : undefined} byteVocabulary={byteVocabulary}
          onSelect={index => setSelection({ type: "bpe", index })} explain="learn.tokeniser.new_byte_pair_piece" label="Byte-pair tokens" />
      </section>
    </div>
    {bytePiece ? <>
      <PieceAncestry key={bytePiece.start} piece={bytePiece} rules={merges} byteVocabulary={byteVocabulary} characters={characters} sourceLabel="Selected bytes in your new text" />
      <RuleAudit rules={merges} pieces={pieces} piece={bytePiece} text={text} byteVocabulary={byteVocabulary} />
    </> : char && charToken ? <section className="lesson-origin-panel" aria-label="Selected new-text character">
      <p aria-live="polite"><code>{exactText(char.text)}</code> · ID <strong>{charToken.id}</strong> · Bytes <code>{interval(char)}</code></p>
      {charToken.id ? <p>Character looked up the same entry it learned from the practice text.</p>
        : <p>This character was unseen. ID 0 stands for anything missing from the vocabulary, so decoding cannot recover which character it was.</p>}
      <SourceTrace characters={characters} highlights={[char]} label="Selected character in your new text" />
      <CharacterNumbers character={char} characterId={charToken.id} />
    </section> : <SourceTrace characters={characters} highlights={[]} label="Your new text before cutting" />}
    <details>
      <summary>What happens when you change only the new text?</summary>
      <p>The lesson rebuilds its small tokenisers from the same practice text on each request. The new text is then cut using those rules. A spelling change can remove a pair that a rule needs. The highlighted bytes show where this occurrence was cut in the new input.</p>
    </details>
  </>;
}

export function DecodedText({ encoding }: { encoding: Comparison }) {
  return <>
    <p>Read the IDs in order. The character tokeniser looks up each character. Byte-pair puts the bytes together before reading the text, because a character can use several bytes.</p>
    <div className="lesson-origin-columns">
      {(["char", "bpe"] as const).map(kind => {
        const { tokens, decoded } = encoding[kind];
        const name = kind === "char" ? "Character" : "Byte-pair";
        return <section className="lesson-origin-panel" key={kind} aria-label={`${name} decoding`}>
          <h5>{name}</h5>
          <p className="tokeniser-lesson__ids"><code>{tokens.map(token => token.id).join(", ")}</code></p>
          <p className="tokeniser-lesson__decoded"><code>{exactText(decoded)}</code></p>
        </section>;
      })}
    </div>
    {encoding.char.unknown.length ? <p>Byte-pair recovered the original. Character used � for each missing character.</p>
      : <p>Both recovered the original text here, with the same spelling and spaces.</p>}
    <details>
      <summary>Why some tokens show a replacement symbol</summary>
      <p>A byte-pair token can hold only some of the bytes of one character. The complete sequence can still recover it. Character ID 0 is different. Every unseen character was mapped to that one ID, so its original value is gone.</p>
    </details>
  </>;
}
