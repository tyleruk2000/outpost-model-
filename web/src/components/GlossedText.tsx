import { Fragment } from "react";
import { GlossaryTerm } from "./GlossaryTerm";

/**
 * A plain string with the first use of each named word linked to its glossary entry, for
 * teaching text kept as strings (step lists, help lines). `terms` pairs the word as it
 * appears (matched whole, ignoring case) with the glossary entry's name.
 */
/** Screen names, which are not the word itself: "Datasets" is the screen. */
const SCREEN_NAMES = new Set(["Datasets", "Tokenisers", "Runs", "Explore", "Chat", "Train"]);

export function GlossedText({ text, terms }: { text: string; terms: readonly (readonly [word: string, term: string])[] }) {
  const marks: { start: number; end: number; term: string }[] = [];
  for (const [word, term] of terms) {
    const pattern = new RegExp(`(?<![\\p{L}\\p{N}_-])${word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?![\\p{L}\\p{N}_-])`, "giu");
    const match = [...text.matchAll(pattern)].find(found => !SCREEN_NAMES.has(found[0]));
    if (match && !marks.some(mark => match.index < mark.end && match.index + match[0].length > mark.start))
      marks.push({ start: match.index, end: match.index + match[0].length, term });
  }
  marks.sort((a, b) => a.start - b.start);
  const parts = [];
  let at = 0;
  for (const mark of marks) {
    parts.push(text.slice(at, mark.start));
    parts.push(<GlossaryTerm key={mark.start} term={mark.term}>{text.slice(mark.start, mark.end)}</GlossaryTerm>);
    at = mark.end;
  }
  parts.push(text.slice(at));
  return <>{parts.map((part, index) => <Fragment key={index}>{part}</Fragment>)}</>;
}
