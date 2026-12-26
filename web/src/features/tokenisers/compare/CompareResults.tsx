import { useId, useState } from "react";
import { Link } from "react-router";
import { ControlHelp, useExplained } from "../../../components/ControlHelp";
import { formatCount, formatRatio } from "../../../components/format";
import { TableScroll } from "../../../components/TableScroll";
import { exactText, TokenStrip, VisibleWhitespace, type TokenMark } from "../../../components/TokenStrip";
import { shortId, useRecordNames } from "../../../components/recordNames";
import { typeLabel } from "../../../api/tokeniserQueries";
import { byteHex } from "../tokeniserOriginModel";
import type { ComparedArm, ComparedPiece, Comparison, InputEvidence } from "./compareApi";

type Side = "A" | "B";

function PieceEvidence({ piece, input, type }: { piece: ComparedPiece; input: Uint8Array; type: ComparedArm["type"] }) {
  const bytes = input.subarray(piece.byte_start, piece.byte_end);
  const partial = piece.kind === "partial_utf8";
  return <div className="tokeniser-compare__piece" aria-live="polite">
    <h3>Selected token</h3>
    <dl className="tokeniser-compare__facts">
      <div><dt>ID</dt><dd>{piece.id}</dd></div>
      <div><dt>Input byte span</dt><dd>{piece.byte_start} to {piece.byte_end} (end excluded)</dd></div>
      <div><dt>Input bytes in hex</dt><dd><code>{piece.bytes_hex ?? byteHex(bytes)}</code></dd></div>
      <div><dt>{partial ? "Text preview" : "Token text"}</dt><dd><code>{exactText(piece.text)}</code></dd></div>
    </dl>
    {piece.kind === "unknown" && <p>The submitted text <code>{
      exactText(new TextDecoder("utf-8", { ignoreBOM: true }).decode(bytes))
    }</code> {type === "word"
      ? "is outside the saved whole-word vocabulary. Whole-word uses the unknown ID and decodes it as �."
      : "contains an unseen code point. Character uses the unknown ID and decodes it as �."}</p>}
    {partial && <p>This token starts or ends inside a Unicode code point. It can also contain complete code points. The preview uses � for incomplete bytes. Byte-pair joins the tokens before decoding the whole text.</p>}
  </div>;
}

function ComparedTokeniser({ side, arm, evidence, input, selected, onSelect, sourceMatches, help }: {
  side: Side; arm: ComparedArm; evidence: InputEvidence; input: Uint8Array;
  selected?: number; onSelect: (index: number) => void; sourceMatches?: ReadonlySet<number>;
  /** The id of the one explanation drawn for both sides' strips. */
  help: string;
}) {
  const heading = useId();
  const names = useRecordNames();
  const saved = names.tokeniser(arm.id);
  const marks: Record<number, TokenMark> = {};
  for (const index of arm.unknown_positions) marks[index] = "unknown";
  const partial = new Set(arm.pieces.filter(piece => piece.kind === "partial_utf8").map(piece => piece.id));
  const piece = selected === undefined ? undefined : arm.pieces[selected];
  const count = arm.pieces.length;
  return <section className="tokeniser-compare__arm" aria-labelledby={heading}>
    <header>
      <h2 id={heading}>{side} · {typeLabel(arm.type)}</h2>
      <p>{saved ? <>Fitted on {names.dataset(saved.dataset_id) ?? <>dataset <code>{shortId(saved.dataset_id, "dataset")}</code></>} · </> : "Saved tokeniser "}
        {formatCount(arm.vocab_size)} entries · <code>{shortId(arm.id, "tokeniser")}</code></p>
    </header>
    <dl className="tokeniser-compare__facts">
      <div><dt>Tokens</dt><dd>{formatCount(count)}</dd></div>
      <div><dt>Unknown tokens</dt><dd>{formatCount(arm.unknown_positions.length)}</dd></div>
      {count > 0 && <>
        <div><dt>Bytes per token</dt><dd>{formatRatio(evidence.utf8_bytes / count)}</dd></div>
        <div><dt>Code points per token</dt><dd>{formatRatio(evidence.code_points / count)}</dd></div>
      </>}
    </dl>
    {count > 0 ? <>
      <TokenStrip tokens={arm.pieces} label="Tokens from tokeniser" qualifier={side} selected={selected} marks={marks}
        onSelect={onSelect} explain="tokenisers.compare.piece" sharedHelp={help} sourceMatches={sourceMatches} isPartial={token => partial.has(token.id)} />
      {piece ? <PieceEvidence piece={piece} input={input} type={arm.type} />
        : <p className="section__note">{sourceMatches?.size ? "Underlined tokens cover some or all of the selected bytes."
          : "Choose a token to read its ID and find the same bytes in the other tokeniser."}</p>}
    </> : <p>No tokens for empty input.</p>}
    <div className="tokeniser-compare__decoded">
      <h3>Decoded text</h3>
      {arm.decoded === "" ? <p>Empty text.</p> : <>
        <pre aria-label={`Text decoded by tokeniser ${side}`}><VisibleWhitespace text={arm.decoded} /></pre>
        <details className="tokeniser-compare__revision">
          <summary>Exact decoded text</summary>
          <p><code>{exactText(arm.decoded)}</code></p>
        </details>
      </>}
    </div>
    <details className="tokeniser-compare__revision">
      <summary>Saved revision</summary>
      <p><code>{arm.revision}</code></p>
    </details>
    <p><Link to={`/tokenisers/${encodeURIComponent(arm.id)}`}>Open current catalogue entry</Link>.
      The entry reads the currently available file independently.</p>
  </section>;
}

function sourceText(bytes: Uint8Array): string | undefined {
  try {
    return new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes);
  } catch {
    return undefined;
  }
}

function SharedBytes({ focus, input, arms }: {
  focus: ComparedPiece; input: Uint8Array; arms: { side: Side; arm: ComparedArm; pieces: ComparedPiece[] }[];
}) {
  const label = "Tokens at the selected source bytes";
  const names = useRecordNames();
  const dataset = (id: string) => {
    const saved = names.tokeniser(id);
    return saved ? names.dataset(saved.dataset_id) : null;
  };
  const bytes = input.subarray(focus.byte_start, focus.byte_end);
  const text = sourceText(bytes);
  return <section className="section" aria-label="Shared source selection">
    <h3>Same bytes, different cuts</h3>
    <p>Input bytes {focus.byte_start} to {focus.byte_end} (end excluded) · {text === undefined
      ? "Includes part of a character" : <code>{exactText(text)}</code>} · <code>{byteHex(bytes)}</code></p>
    <TableScroll label={label}><table className="data-table">
      <caption>{label}</caption>
      <thead><tr><th scope="col">Saved tokeniser</th><th scope="col">Token ID</th><th scope="col">Input byte span</th>
        <th scope="col">Token reading</th></tr></thead>
      <tbody>{arms.flatMap(({ side, arm, pieces }) => pieces.map(piece => <tr key={`${side}-${piece.byte_start}`}>
        <th scope="row">{side} · {typeLabel(arm.type)}{dataset(arm.id) ? ` · ${dataset(arm.id)}` : ""} · <code>{shortId(arm.id, "tokeniser")}</code></th><td>{piece.id}</td>
        <td>{piece.byte_start} to {piece.byte_end}</td><td>{piece.kind === "unknown" ? "Unknown token"
          : piece.kind === "partial_utf8" ? <>Partial UTF-8 · <code>{piece.bytes_hex ?? byteHex(input.subarray(piece.byte_start, piece.byte_end))}</code></>
            : <code>{exactText(piece.text)}</code>}</td>
      </tr>))}</tbody>
    </table></TableScroll>
    <p>IDs belong to their saved vocabulary. The byte range shows where to compare the tokens.</p>
  </section>;
}

export function CompareResults({ result, text }: { result: Comparison; text: string }) {
  const [selection, select] = useState<{ side: Side; index: number }>();
  // One explanation for both sides' strips, drawn once after the pair.
  const pieceHelp = useExplained("tokenisers.compare.piece");
  const showsPieces = result.a.pieces.length > 0 || result.b.pieces.length > 0;
  const input = new TextEncoder().encode(text);
  const { code_points: codePoints, utf8_bytes: bytes } = result.input;
  const focus = selection && (selection.side === "A" ? result.a : result.b).pieces[selection.index];
  const arms = ([["A", result.a], ["B", result.b]] as const).map(([side, arm]) => {
    const matches = new Set<number>();
    if (focus) arm.pieces.forEach((piece, index) => {
      if (piece.byte_start < focus.byte_end && focus.byte_start < piece.byte_end) matches.add(index);
    });
    return { side, arm, matches, pieces: [...matches].map(index => arm.pieces[index]!) };
  });
  return <div className="tokeniser-compare__results">
    <section className="section" aria-label="Input shared by both tokenisers">
      <h2 className="section__title">Same input for both tokenisers</h2>
      <p>{formatCount(codePoints)} {codePoints === 1 ? "code point" : "code points"} · {formatCount(bytes)} UTF-8 {bytes === 1 ? "byte" : "bytes"}</p>
      {codePoints === 0 && <p>Empty input has no per-token ratio.</p>}
      {codePoints > 0 && <>
        <pre className="tokeniser-compare__source"><VisibleWhitespace text={text} /></pre>
        <p className="tokeniser-compare__summary"><strong>A needed {formatCount(result.a.pieces.length)} {result.a.pieces.length === 1 ? "token" : "tokens"} and B needed {formatCount(result.b.pieces.length)}</strong> for the same {formatCount(bytes)} {bytes === 1 ? "byte" : "bytes"} of text (a byte is one unit of the stored form of text, UTF-8; a plain English letter is one byte).
          {" "}A model reads one position per token, and its context length on Train is counted in tokens, so fewer tokens lets the same context hold more text. Fewer tokens does not by itself make a model predict better.</p>
        <p>Choose a token. The other tokeniser underlines the tokens that touch the same input bytes.</p>
      </>}
      <details className="tokeniser-compare__revision">
        <summary>Submitted text and bytes</summary>
        <p><code>{exactText(text)}</code></p>
        <p><code>{bytes === 0 ? "No bytes" : byteHex(input)}</code></p>
        <p>Input fingerprint <code>{result.input.sha256}</code></p>
      </details>
    </section>
    <div className="tokeniser-compare__pair">
      {arms.map(({ side, arm, matches }) => <ComparedTokeniser key={side} side={side} arm={arm} evidence={result.input} input={input}
        selected={selection?.side === side ? selection.index : undefined} onSelect={index => select({ side, index })}
        sourceMatches={selection?.side === side ? undefined : matches} help={pieceHelp.help.describedId} />)}
    </div>
    {showsPieces && <ControlHelp {...pieceHelp.help} />}
    {focus && <SharedBytes focus={focus} input={input} arms={arms} />}
    {codePoints > 0 && <p><strong>Try next.</strong> Add a space to the input and compare again. Check which cuts moved.</p>}
    <details className="section tokeniser-compare__help">
      <summary>How to read the comparison</summary>
      <p>Bytes per token divides the input’s UTF-8 byte count by the number of tokens. Code points per token uses its Unicode code-point count. A code point can take several bytes.</p>
      <p>Fewer tokens means more input bytes per token on average. Use a model evaluation to measure accuracy. IDs label tokens within their own vocabulary. Try a new spelling to see how the same saved rules change the cuts.</p>
    </details>
  </div>;
}
