/**
 * Text as the model reads it: one box per token, side by side, with its id.
 *
 * Neighbouring boxes alternate between two tints so the cut between tokens is always
 * visible. Whitespace is drawn (`␣` for a space, `↵` for a newline, `⇥` for a tab),
 * since a token's spaces matter as much as its letters; a newline also starts a new
 * line of boxes. A token whose bytes are not text on their own (half of a character
 * cut by byte-pair encoding) is drawn apart from the rest. Hovering a box, or focusing
 * it, gives its id and its exact text.
 *
 * Used by the Tokenisers screen, Explore and Chat.
 */

import type { Token } from "../api/types";
import "./TokenStrip.css";

export type TokenMark = "unknown" | "generated" | "forced";

export interface TokenStripProps {
  tokens: Token[];
  /** The index of the chosen token. */
  selected?: number;
  /** Makes each token a button; called with its index when it is chosen. */
  onSelect?: (index: number) => void;
  /** Positions to mark, by index into `tokens`. */
  marks?: Record<number, TokenMark>;
  /** Show each token's id under its text (on by default). */
  showIds?: boolean;
  /** What the strip is, for screen readers. */
  label?: string;
}

const MARK_LABELS: Record<TokenMark, string> = {
  unknown: "unknown token",
  generated: "generated",
  forced: "chosen by you",
};

/** The text the server gives a token whose bytes are not valid UTF-8 on their own. */
const REPLACEMENT = "�";

// Whitespace other than the space, tab and newline: no-break spaces, wide spaces and
// the like, which would otherwise look like nothing or like an ordinary space.
const OTHER_SPACE = /[\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff]/;

/** The visible stand-in for one invisible character, or null if it shows as itself. */
function glyph(char: string): string | null {
  if (char === " ") return "␣";
  if (char === "\n") return "↵";
  if (char === "\t") return "⇥";
  const code = char.codePointAt(0) ?? 0;
  // Other control characters have Unicode's own pictures: U+2400 + code ("\r" is ␍).
  if (code < 0x20) return String.fromCodePoint(0x2400 + code);
  if (code === 0x7f) return "␡";
  if (OTHER_SPACE.test(char)) return "⍽";
  return null;
}

interface Segment {
  text: string;
  /** True for a stand-in drawn for an invisible character. */
  drawn: boolean;
}

/** `text` split into runs of ordinary characters and drawn stand-ins for invisible ones. */
function segments(text: string): Segment[] {
  const found: Segment[] = [];
  for (const char of text) {
    const stand = glyph(char);
    const last = found.at(-1);
    if (stand !== null) found.push({ text: stand, drawn: true });
    else if (last && !last.drawn) last.text += char;
    else found.push({ text: char, drawn: false });
  }
  return found;
}

/** `text` with its whitespace made visible, as a token box shows it. */
export function visibleText(text: string): string {
  return segments(text)
    .map((segment) => segment.text)
    .join("");
}

function TokenText({ text }: { text: string }) {
  if (text === "") return <span className="token__drawn">∅</span>;
  return (
    <>
      {segments(text).map((segment, index) =>
        segment.drawn ? (
          <span key={index} className="token__drawn">
            {segment.text}
          </span>
        ) : (
          segment.text
        ),
      )}
    </>
  );
}

export function TokenStrip({ tokens, selected, onSelect, marks, showIds = true, label = "Tokens" }: TokenStripProps) {
  return (
    <ol className="token-strip" aria-label={label}>
      {tokens.map((token, index) => {
        const mark = marks?.[index];
        // A char tokeniser's unknown token is also "�"; the mark says which it is.
        const partial = mark !== "unknown" && token.text.includes(REPLACEMENT);
        const notes = [mark ? MARK_LABELS[mark] : null, partial ? "part of a character: not text on its own" : null].filter(Boolean);
        const title = [`id ${token.id}: ${JSON.stringify(token.text)}`, ...notes].join(" · ");
        const className = [
          "token",
          index % 2 === 0 ? "token--a" : "token--b",
          mark ? `token--${mark}` : "",
          partial ? "token--partial" : "",
          selected === index ? "token--selected" : "",
        ]
          .filter(Boolean)
          .join(" ");
        const content = (
          <>
            <span className="token__text">
              <TokenText text={token.text} />
            </span>
            {showIds ? <span className="token__id">{token.id}</span> : null}
            {notes.length > 0 ? <span className="visually-hidden"> ({notes.join(", ")})</span> : null}
          </>
        );
        // After a newline, the boxes carry on on a new line, as the text does.
        const breaks = token.text.endsWith("\n") && index < tokens.length - 1;
        return [
          <li key={index} className="token-strip__item">
            {onSelect ? (
              <button type="button" className={className} title={title} aria-pressed={selected === index} onClick={() => onSelect(index)}>
                {content}
              </button>
            ) : (
              <span className={className} title={title}>
                {content}
              </span>
            )}
          </li>,
          breaks ? <li key={`${index}-break`} className="token-strip__break" role="presentation" aria-hidden="true" /> : null,
        ];
      })}
    </ol>
  );
}
