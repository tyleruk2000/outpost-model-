/**
 * Text as the model reads it: one box per token, side by side, with its id.
 *
 * Neighbouring boxes alternate between two tints so the cut between tokens is always
 * visible. Whitespace is drawn (`␣` for a space, `↵` for a newline, `⇥` for a tab),
 * since a token's spaces matter as much as its letters; a newline also starts a new
 * line of boxes. A token whose bytes are not text on their own (half of a character
 * cut by byte-pair encoding) is drawn apart from the rest.
 *
 * Each box is described by its id and its exact text (escaped, so invisible characters
 * can be read): a screen reader announces it, and a tooltip shows it on hover and on
 * keyboard focus. The strip is one Tab stop; the arrow keys, Home and End move between
 * tokens (a roving tabindex), so a long text does not fill the page with Tab stops.
 * With `onSelect`, the strip is a listbox and each token an option that Enter, Space
 * or a click chooses; without it, a plain list. What choosing a token does depends on
 * the screen, so a listbox takes `explain`, the registry id of its explanation, from
 * the caller and draws that help after it (the inventory script checks every call
 * site). Its name is `label`; with `qualifier`, the name is the label followed by the
 * qualifier (`aria-labelledby`), so two strips on one screen are told apart while the
 * label stays the registry entry's. Several strips with one explanation share one help
 * the caller draws (`sharedHelp`).
 *
 * Used by the Tokenisers screen, Explore and Chat; `VisibleWhitespace` draws a whole
 * text the same way.
 */

import { type FocusEvent, Fragment, type KeyboardEvent, type PointerEvent, useId, useLayoutEffect, useRef, useState } from "react";
import type { Token } from "../api/types";
import { ControlHelp, useExplained } from "./ControlHelp";
import "./TokenStrip.css";

export type TokenMark = "unknown" | "generated" | "forced" | "changed";

/** A strip whose tokens can be chosen names the explanation of what choosing does. */
type Choosing =
  | { onSelect?: undefined; explain?: undefined; sharedHelp?: undefined }
  /** `onSelect` makes each token an option; called with its index when it is chosen. */
  | {
      onSelect: ((index: number) => void) | undefined;
      explain: string;
      /**
       * For several strips with one explanation (a strip per reply): the `describedId` of
       * the `ControlHelp` for `explain` that the caller draws once; the strip then draws none.
       */
      sharedHelp?: string;
    };

export type TokenStripProps = TokenStripOwnProps & Choosing;

interface TokenStripOwnProps {
  tokens: Token[];
  /** The index of the chosen token. */
  selected?: number;
  /** Positions to mark, by index into `tokens`. */
  marks?: Record<number, TokenMark>;
  /** Options that overlap the source bytes selected in a related strip. */
  sourceMatches?: ReadonlySet<number>;
  /** Use exact byte evidence when available to identify tokens starting or ending inside a code point. */
  isPartial?: (token: Token) => boolean;
  /** Show each token's id under its text (on by default). */
  showIds?: boolean;
  /** What the strip is, for screen readers. */
  label?: string;
  /** Said after `label` in a choosable strip's name: which of several strips it is. */
  qualifier?: string;
  /**
   * A value per token to shade it by: `step` is its colour step on the heat scale
   * (0 to 8, from `components/Heatmap.tsx` `stepOf`), or on the diverging scale with
   * `scale: "diverging"` (0 to 8, 4 being zero); `note` the value in words, added
   * to the token's description and tooltip so it can be read on focus as well as seen.
   * A `step` of null draws a token that has no value (Surprise's first token, which
   * nothing came before to predict), with its note saying why.
   */
  shades?: (TokenShade | null)[];
}

export interface TokenShade {
  step: number | null;
  note: string;
  scale?: "sequential" | "diverging";
}

const MARK_LABELS: Record<TokenMark, string> = {
  unknown: "unknown token",
  generated: "generated",
  forced: "chosen by you",
  // Where two prompts of a pair differ (Swap one activation): an outline and the word, not colour alone.
  changed: "changed",
};

/** The text the server gives a token whose bytes are not valid UTF-8 on their own. */
const REPLACEMENT = "\ufffd";

/** The character tokeniser's unknown token: id 0, shown as U+FFFD. */
const UNKNOWN_ID = 0;
const UNKNOWN_WRITTEN =
  "the unknown token, written by the model: id 0 gets a score like every other id, and training only makes it unlikely, so an early checkpoint or a high temperature can still draw it";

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

// Characters JSON leaves as they are but a person cannot see: escaped in the description.
const UNSEEN = /[\x7f\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff]/g;

/** `text` as a quoted string with every invisible character escaped: `" the\n"`. */
export function exactText(text: string): string {
  return JSON.stringify(text).replace(UNSEEN, (char) => `\\u${(char.codePointAt(0) ?? 0).toString(16).padStart(4, "0")}`);
}

const SPOKEN: Record<string, string> = { " ": "a space", "\n": "a new line", "\t": "a tab", "�": "text it cannot show: the unknown token or part of a character" };

/**
 * `exactText`, followed by a name in words when the token is one a newcomer cannot
 * read from the quotes alone: `" " (a space)`, `"\n" (a new line)`. For sentences.
 */
export function spokenText(text: string): string {
  const name = SPOKEN[text];
  return name ? `${exactText(text)} (${name})` : exactText(text);
}

/** `text` with its whitespace made visible, as a token box shows it. */
export function visibleText(text: string): string {
  return segments(text)
    .map((segment) => segment.text)
    .join("");
}

/**
 * A whole text drawn as the model reads it: its whitespace made visible as a token
 * box draws it, with each newline still starting a new line. For a block of text
 * (Chat's "exact text sent to the model"), inside a `pre`.
 */
export function VisibleWhitespace({ text }: { text: string }) {
  return (
    <>
      {segments(text).map((segment, index) =>
        segment.drawn ? (
          <Fragment key={index}>
            <span className="token__drawn">{segment.text}</span>
            {segment.text === "↵" ? "\n" : null}
          </Fragment>
        ) : (
          segment.text
        ),
      )}
    </>
  );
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

/** Which token a key moves focus to from `index`, or null for a key the strip does not handle. */
function moveTo(key: string, index: number, count: number): number | null {
  if (key === "ArrowRight" || key === "ArrowDown") return Math.min(count - 1, index + 1);
  if (key === "ArrowLeft" || key === "ArrowUp") return Math.max(0, index - 1);
  if (key === "Home") return 0;
  if (key === "End") return count - 1;
  return null;
}

/** The classes that colour a shaded token. */
function shadeClass(shade: TokenShade): string {
  if (shade.step === null) return "token--heat token--unscored";
  if (shade.scale === "diverging") return `token--heat token--div-${shade.step}`;
  return `token--heat token--heat-${shade.step}`;
}

/** Opens a token's tooltip towards the side with more room, so it never runs off the window. */
function placeTip(element: HTMLElement): void {
  const box = element.getBoundingClientRect();
  element.dataset.tip = box.left > window.innerWidth / 2 ? "end" : "start";
}

export function TokenStrip({ tokens, selected, onSelect, explain, sharedHelp, marks, sourceMatches, isPartial, showIds = true, label = "Tokens", qualifier, shades }: TokenStripProps) {
  const stripId = useId();
  const explained = useExplained(explain ?? "");
  const stripRef = useRef<HTMLElement | null>(null);
  const boxes = useRef<(HTMLElement | null)[]>([]);
  // The token that holds the strip's one Tab stop: the last one focused, else the chosen one.
  const [focused, setFocused] = useState<number | null>(null);
  const stop = Math.min(focused ?? selected ?? 0, Math.max(0, tokens.length - 1));
  const signature = tokens.map((token) => `${token.id}:${token.text}`).join("\u0000");
  const lastSignature = useRef(signature);
  // The token element holding focus, kept while it is removed from under the focus
  // (no blur says it was given up), and cleared when the person moves focus away.
  const holding = useRef<HTMLElement | null>(null);

  // When the tokens change under the strip, the remembered position may no longer make sense.
  useLayoutEffect(() => {
    if (signature === lastSignature.current) return;
    lastSignature.current = signature;
    const active = document.activeElement;
    const focusInside = active instanceof Node && stripRef.current?.contains(active) === true;
    const held = holding.current;
    if (focusInside) {
      // Still in the strip: keep the Tab stop where it is, within the new tokens.
      if (focused !== null && focused >= tokens.length) setFocused(Math.max(0, tokens.length - 1));
    } else if (held && !held.isConnected && tokens.length > 0 && (active === document.body || active === null)) {
      // The token that had focus was removed, which dropped focus on the page: carry
      // it on to the token that is now last, rather than losing it. Only then: focus
      // the person moved elsewhere is never taken back.
      holding.current = null;
      const last = tokens.length - 1;
      setFocused(last);
      boxes.current[last]?.focus();
    } else {
      // New tokens, and the person is elsewhere: the Tab stop goes back to the chosen one.
      setFocused(null);
    }
  }, [signature, focused, tokens.length]);

  const onKeyDown = (event: KeyboardEvent) => {
    const next = moveTo(event.key, stop, tokens.length);
    if (next !== null) {
      event.preventDefault();
      setFocused(next);
      boxes.current[next]?.focus();
      return;
    }
    if (onSelect && (event.key === "Enter" || event.key === " ")) {
      event.preventDefault();
      onSelect(stop);
    }
  };

  const items = tokens.map((token, index) => {
    const mark = marks?.[index];
    const sourceMatch = sourceMatches?.has(index);
    // A char tokeniser's unknown token is also "\ufffd", with id 0 (`tokenisers/char.py`);
    // byte-pair id 0 is the NUL byte, never "\ufffd". A model can write the unknown token:
    // it scores id 0 like every other id, and early on, or sampled hot, it can be drawn.
    const written = mark === "generated" || mark === "forced";
    const unknownWritten = written && token.id === UNKNOWN_ID && token.text === REPLACEMENT;
    const partial = mark !== "unknown" && !unknownWritten && (isPartial?.(token) ?? token.text.includes(REPLACEMENT));
    const notes = [
      mark ? MARK_LABELS[mark] : null,
      unknownWritten ? UNKNOWN_WRITTEN : null,
      partial ? "starts or ends inside a Unicode code point and cannot decode completely on its own" : null,
      sourceMatch ? "overlaps the selected source bytes" : null,
    ].filter(Boolean);
    // The note is part of the token's name; the description adds only what the box hides.
    const shade = shades?.[index] ?? null;
    const description = `id ${token.id}: ${exactText(token.text)}${shade ? `, ${shade.note}` : ""}`;
    const tipId = `${stripId}-${index}`;
    const className = [
      "token",
      index % 2 === 0 ? "token--a" : "token--b",
      mark ? `token--${mark}` : "",
      partial ? "token--partial" : "",
      selected === index ? "token--selected" : "",
      sourceMatch ? "token--source-match" : "",
      shade ? shadeClass(shade) : "",
    ]
      .filter(Boolean)
      .join(" ");
    const shared = {
      className,
      tabIndex: index === stop ? 0 : -1,
      "aria-describedby": tipId,
      onFocus: (event: FocusEvent<HTMLElement>) => {
        setFocused(index);
        holding.current = event.currentTarget;
        placeTip(event.currentTarget);
      },
      onBlur: (event: FocusEvent<HTMLElement>) => {
        // Focus going to another token is handled by its own onFocus. Going anywhere
        // else (another control, or nowhere: a click on the page, another window)
        // gives it up; a blur with no new target from an element already removed
        // does not, since the person did not move it.
        const next = event.relatedTarget;
        if (next instanceof Node && stripRef.current?.contains(next)) return;
        if (next !== null || event.currentTarget.isConnected) holding.current = null;
      },
      onPointerEnter: (event: PointerEvent<HTMLElement>) => placeTip(event.currentTarget),
      ref: (element: HTMLElement | null) => {
        boxes.current[index] = element;
      },
    };
    const content = (
      <>
        <span className="token__text">
          <TokenText text={token.text} />
        </span>
        {showIds ? <span className="token__id">{token.id}</span> : null}
        {notes.length > 0 ? <span className="visually-hidden"> ({notes.join(", ")})</span> : null}
        {/* Drawn as a tooltip on hover and keyboard focus; its first part is read as the description. */}
        <span className="token__tip" aria-hidden="true">
          <span id={tipId}>{description}</span>
          {notes.length > 0 ? ` · ${notes.join(" · ")}` : null}
        </span>
      </>
    );
    // After a newline, the boxes carry on on a new line, as the text does.
    const breaks = token.text.endsWith("\n") && index < tokens.length - 1;
    if (onSelect) {
      return [
        <span key={index} role="option" aria-selected={selected === index} {...shared} onClick={() => onSelect(index)}>
          {content}
        </span>,
        breaks ? <span key={`${index}-break`} className="token-strip__break" aria-hidden="true" /> : null,
      ];
    }
    return [
      <li key={index} className="token-strip__item">
        <span {...shared}>{content}</span>
      </li>,
      breaks ? <li key={`${index}-break`} className="token-strip__break" role="presentation" aria-hidden="true" /> : null,
    ];
  });

  // A listbox when tokens can be chosen, so a screen reader announces the choice and
  // the arrow keys; a plain list when they are only there to be read.
  if (onSelect) {
    const named = qualifier ? { "aria-labelledby": `${stripId}-label ${stripId}-qualifier` } : { "aria-label": label };
    return (
      <>
        {qualifier ? (
          <>
            <span hidden id={`${stripId}-label`}>{label}</span>
            <span hidden id={`${stripId}-qualifier`}>{qualifier}</span>
          </>
        ) : null}
        <div
          className="token-strip"
          role="listbox"
          {...named}
          data-explain={explain}
          aria-describedby={sharedHelp ?? (explain ? explained.help.describedId : undefined)}
          aria-orientation="horizontal"
          onKeyDown={onKeyDown}
          ref={(element) => {
            stripRef.current = element;
          }}
        >
          {items}
        </div>
        {explain && !sharedHelp ? <ControlHelp {...explained.help} /> : null}
      </>
    );
  }
  return (
    <ol
      className="token-strip"
      aria-label={label}
      onKeyDown={onKeyDown}
      ref={(element) => {
        stripRef.current = element;
      }}
    >
      {items}
    </ol>
  );
}
