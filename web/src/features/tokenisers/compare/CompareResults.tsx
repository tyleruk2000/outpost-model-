import { useId, useState } from "react";
import { Link } from "react-router";
import { formatCount, formatRatio } from "../../../components/format";
import { exactText, TokenStrip, VisibleWhitespace, type TokenMark } from "../../../components/TokenStrip";
import { typeLabel } from "../queries";
import { byteHex } from "../tokeniserOriginModel";
import type { ComparedArm, ComparedPiece, Comparison, InputEvidence } from "./compareApi";

function PieceEvidence({ piece, input, type }: { piece: ComparedPiece; input: Uint8Array; type: ComparedArm["type"] }) {
  const bytes = input.subarray(piece.byte_start, piece.byte_end);
  const partial = piece.kind === "partial_utf8";
  return <div className="tokeniser-compare__piece" aria-live="polite">
    <h3>Selected piece</h3>
    <dl className="tokeniser-compare__facts">
      <div><dt>ID</dt><dd>{piece.id}</dd></div>
      <div><dt>Input byte span</dt><dd>{piece.byte_start} to {piece.byte_end} (end excluded)</dd></div>
      <div><dt>Input bytes in hex</dt><dd><code>{piece.bytes_hex ?? byteHex(bytes)}</code></dd></div>
      <div><dt>{partial ? "Text preview" : "Piece text"}</dt><dd><code>{exactText(piece.text)}</code></dd></div>
    </dl>
    {piece.kind === "unknown" && <p>The submitted text <code>{
      exactText(new TextDecoder("utf-8", { ignoreBOM: true }).decode(bytes))
    }</code> {type === "word"
      ? "is outside the saved whole-word vocabulary. Whole-word uses the unknown ID and decodes it as �."
      : "contains an unseen code point. Character uses the unknown ID and decodes it as �."}</p>}
    {partial && <p>This piece starts or ends inside a Unicode code point. It can also contain complete code points. The preview uses � for incomplete bytes. Byte-pair joins the pieces before decoding the whole text.</p>}
  </div>;
}

function ComparedTokeniser({ side, arm, evidence, input }: {
  side: "A" | "B"; arm: ComparedArm; evidence: InputEvidence; input: Uint8Array;
}) {
  const heading = useId();
  const [selected, setSelected] = useState<number>();
  const marks: Record<number, TokenMark> = {};
  for (const index of arm.unknown_positions) marks[index] = "unknown";
  const partial = new Set(arm.pieces.filter(piece => piece.kind === "partial_utf8").map(piece => piece.id));
  const piece = selected === undefined ? undefined : arm.pieces[selected];
  const count = arm.pieces.length;
  return <section className="tokeniser-compare__arm" aria-labelledby={heading}>
    <header>
      <h2 id={heading}>{side} · {typeLabel(arm.type)}</h2>
      <p>Saved catalogue tokeniser <code>{arm.id}</code></p>
    </header>
    <dl className="tokeniser-compare__facts">
      <div><dt>Tokens</dt><dd>{formatCount(count)}</dd></div>
      <div><dt>Unknown pieces</dt><dd>{formatCount(arm.unknown_positions.length)}</dd></div>
      {count > 0 && <>
        <div><dt>Bytes per token</dt><dd>{formatRatio(evidence.utf8_bytes / count)}</dd></div>
        <div><dt>Code points per token</dt><dd>{formatRatio(evidence.code_points / count)}</dd></div>
      </>}
    </dl>
    {count > 0 ? <>
      <TokenStrip tokens={arm.pieces} label={`Pieces from tokeniser ${side}`} selected={selected} marks={marks}
        onSelect={setSelected} isPartial={token => partial.has(token.id)} />
      {piece ? <PieceEvidence piece={piece} input={input} type={arm.type} />
        : <p className="section__note">Choose a piece to read its exact ID and bytes.</p>}
    </> : <p>No pieces for empty input.</p>}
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

export function CompareResults({ result, text }: { result: Comparison; text: string }) {
  const input = new TextEncoder().encode(text);
  const { code_points: codePoints, utf8_bytes: bytes } = result.input;
  return <div className="tokeniser-compare__results">
    <section className="section" aria-label="Input shared by both tokenisers">
      <h2 className="section__title">Same input for both tokenisers</h2>
      <p>{formatCount(codePoints)} {codePoints === 1 ? "code point" : "code points"} · {formatCount(bytes)} UTF-8 {bytes === 1 ? "byte" : "bytes"}</p>
      {codePoints === 0 && <p>Empty input has no per-token ratio.</p>}
      <details className="tokeniser-compare__revision">
        <summary>Submitted text and bytes</summary>
        <p><code>{exactText(text)}</code></p>
        <p><code>{bytes === 0 ? "No bytes" : byteHex(input)}</code></p>
        <p>Input fingerprint <code>{result.input.sha256}</code></p>
      </details>
    </section>
    <div className="tokeniser-compare__pair">
      <ComparedTokeniser side="A" arm={result.a} evidence={result.input} input={input} />
      <ComparedTokeniser side="B" arm={result.b} evidence={result.input} input={input} />
    </div>
    <details className="section tokeniser-compare__help">
      <summary>How to read the comparison</summary>
      <p>Bytes per token divides the input’s UTF-8 byte count by the number of tokens. Code points per token uses its Unicode code-point count. A code point can take several bytes.</p>
      <p>Fewer tokens means more input bytes per token on average. Use a model evaluation to measure accuracy. IDs label pieces within their own vocabulary. Try a new spelling to see how the same saved rules change the cuts.</p>
    </details>
  </div>;
}
