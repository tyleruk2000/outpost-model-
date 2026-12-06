/**
 * Tokens as boxes with their IDs under them, for a result inside feedback: not focusable,
 * so the next Tab after the feedback reaches the way on. A space at the start of a
 * piece is shown as ␣, as the tokeniser screens show it.
 */
import type { Token } from "../../../api/types";

export function Pieces({ tokens, label }: { tokens: readonly Token[]; label: string }) {
  return <ol className="course-characters" aria-label={label}>
    {tokens.map((token, index) => <li key={index} className="course-characters__piece">
      <span className="course-characters__text">{token.text.replace(/ /g, "␣").replace(/\n/g, "↵")}</span>
      <span className="course-characters__name">{token.id}</span>
    </li>)}
  </ol>;
}
