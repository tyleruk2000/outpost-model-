import { useId } from "react";
import { Link } from "react-router";
import type { Merge, Token } from "../../api/types";
import { VisualReading } from "../../components/VisualReading";
import { formatCount } from "../../components/format";
import { visibleText } from "../../components/TokenStrip";
import { guideHref } from "../../content/guideSlugs";
import { BYTE_COUNT } from "./bpe";
import { pieceCaption, pieceLength, type RuleIndex } from "./tokeniserOriginModel";
import "./VocabularyOverview.css";

// Give small pieces their own bars and keep the number of controls bounded.
const LONG_PIECE = 9;

export function vocabularyLengthGroup(token: Token, bpe: boolean, graph?: RuleIndex): number {
  let length = 0;
  if (bpe) {
    if (graph) length = pieceLength(graph, token.id);
  } else if (token.id !== 0) {
    for (const _codePoint of token.text) {
      length++;
      if (length === LONG_PIECE) break;
    }
  }
  return Math.min(length, LONG_PIECE);
}

export function summariseVocabulary(tokens: Token[], bpe: boolean, graph?: RuleIndex) {
  const counts = new Map<number, number>();
  let starting = 0;
  let extra = 0;
  let unavailable = 0;
  let peak = 0;

  for (const token of tokens) {
    const initial = bpe ? token.id >= 0 && token.id < BYTE_COUNT : token.id !== 0;
    if (initial) starting++;
    else if (!bpe || !graph || graph.rules.has(token.id)) extra++;

    const length = vocabularyLengthGroup(token, bpe, graph);
    if (length) {
      const count = (counts.get(length) ?? 0) + 1;
      counts.set(length, count);
      peak = Math.max(peak, count);
    } else if (bpe || initial) {
      unavailable++;
    }
  }

  return { starting, extra, total: tokens.length, unavailable, counts, peak };
}

function lengthLabel(length: number, bpe: boolean): string {
  const unit = bpe ? "byte" : "code point";
  if (length === LONG_PIECE) return `${length} or more ${unit}s`;
  return `${length} ${unit}${length === 1 ? "" : "s"}`;
}

function pieceCount(count: number): string {
  return `${formatCount(count)} ${count === 1 ? "token" : "tokens"}`;
}

interface VocabularyOverviewProps {
  bpe: boolean;
  word: boolean;
  hasRules: boolean;
  summary: ReturnType<typeof summariseVocabulary>;
  filter: number | null;
  onFilter: (length: number | null) => void;
  controls: string;
}

export function VocabularyOverview({ bpe, word, hasRules, summary, filter, onFilter, controls }: VocabularyOverviewProps) {
  const headingId = useId();
  const sizeAvailable = !bpe || hasRules;
  const lengths = [...summary.counts.keys()].sort((a, b) => a - b);
  const extraLabel = bpe ? (hasRules ? "Learned rules" : "Entries after starting bytes") : "Unknown entry";

  return (
    <div className="vocabulary-overview">
      <div className="vocabulary-overview__panel">
        <h3>How the vocabulary was made</h3>
        <ol className="vocabulary-overview__steps" aria-label="How the saved vocabulary was made">
          <li>
            <span className="vocabulary-overview__step-label">{bpe ? "Starting bytes" : word ? "Tokens found" : "Characters found"}</span>
            <strong>{formatCount(summary.starting)}</strong>
            <span>{bpe ? "Small units that store text in UTF-8." : word
              ? "Words and other tokens kept from the fitting text." : "Different code points in the fitting text."}</span>
          </li>
          <li>
            <span className="vocabulary-overview__step-label">{extraLabel}</span>
            <strong>{formatCount(summary.extra)}</strong>
            <span>{bpe
              ? (hasRules ? "Each rule joins two tokens into one new entry." : "The matching rules are unavailable.")
              : `ID 0 stands for a ${word ? "token" : "character"} missing from this vocabulary.`}</span>
          </li>
          <li>
            <span className="vocabulary-overview__step-label">Saved entries</span>
            <strong>{formatCount(summary.total)}</strong>
            <span>An ID is a number that names one entry.</span>
          </li>
        </ol>
        <details className="vocabulary-overview__help">
          <summary>How to read the vocabulary</summary>
          <p>{bpe
            ? "UTF-8 writes each Unicode code point as one to four bytes. A saved token can contain just part of that sequence, shown as � on its own."
            : "A Unicode code point is a number assigned to a letter, symbol or other text unit. For example, 🌙 is one code point. Some visible characters combine several code points."}</p>
          <p>Whitespace includes spaces, tabs and line breaks. The table shows them with marks such as ␣, ⇥ and ↵.</p>
          <p>The model uses the token ID to pick an input row and label a possible output. The token inspector searches the current training split, which may have changed since fitting.</p>
          <Link to={guideHref("docs/concepts/tokens.md", "how-your-source-documents-affect-the-tokens")}>Read how source text becomes token IDs</Link>
        </details>
      </div>
      <section className="vocabulary-overview__panel" aria-labelledby={headingId}>
        <h3 id={headingId}>Saved token lengths</h3>
        <VisualReading
          what="The sizes of the text tokens this saved tokeniser can name. This counts dictionary entries, not how often they occur in your documents."
          how={`Each bar groups entries by length in ${bpe ? "UTF-8 bytes" : "Unicode code points"}. A longer bar means more entries of that size. Full width is the largest group, not 100% of your text.`}
          why="Longer reusable tokens can encode some text with fewer IDs. The actual saving depends on which tokens your input uses; the vocabulary alone does not measure it."
          notice={filter !== null ? `The selected length group contains ${formatCount(summary.counts.get(filter) ?? 0)} saved entries. The table below is filtered to that length.`
            : `${formatCount(summary.total)} entries are saved. Select a length bar to locate its actual tokens in the table.`}
          source={bpe ? "The saved vocabulary and its matching pair-merge rules determine byte lengths. Missing rules remain unavailable."
            : `The saved ${word ? "whole-word" : "character"} vocabulary supplies these lengths. ID 0 is the separate unknown entry.`}
          limits="An ID is an arbitrary lookup label, not a meaning or learned model weight. Training a language model changes its embedding numbers; it does not change this saved dictionary."
        />
        {sizeAvailable ? (
          <>
            {lengths.length > 0 ? (
              <>
                <p className="section__note">Choose a length to filter the table.{!bpe && " The unknown entry is counted separately."}</p>
                <ul className="vocabulary-overview__chart" aria-label="Saved tokens by length">
                  {lengths.map(length => {
                    const count = summary.counts.get(length)!;
                    const label = lengthLabel(length, bpe);
                    const countLabel = pieceCount(count);
                    return (
                      <li key={length}>
                        <button type="button" className="vocabulary-overview__bar" data-no-explain="view" aria-pressed={filter === length}
                          aria-label={`${label}, ${countLabel}`} aria-controls={controls} onClick={() => onFilter(length)}>
                          <span>{label}</span>
                          <span className="vocabulary-overview__track" aria-hidden="true">
                            <span style={{ inlineSize: `${100 * count / summary.peak}%` }} />
                          </span>
                          <strong>{countLabel}</strong>
                        </button>
                      </li>
                    );
                  })}
                </ul>
                <div className="vocabulary-overview__reset">
                  <button type="button" className="button button--small" data-no-explain="view" aria-controls={controls}
                    onClick={() => onFilter(null)}>Clear length filter</button>
                </div>
              </>
            ) : <p className="section__note">No saved token lengths are available.</p>}
            {summary.unavailable > 0 && <p className="section__note">Length unavailable for {pieceCount(summary.unavailable)}.</p>}
          </>
        ) : <p className="section__note">Byte sizes are unavailable without matching saved rules. You can still search the saved entries by text or ID.</p>}
      </section>
    </div>
  );
}

export function VocabularyConstruction({ rule, canInspect, onInspect }: {
  rule: Merge;
  canInspect: (id: number) => boolean;
  onInspect: (id: number) => void;
}) {
  const headingId = useId();
  const stages = [
    { label: "Left token", token: rule.left, symbol: "", operand: "left token" },
    { label: "Right token", token: rule.right, symbol: "+", operand: "right token" },
    { label: "Result", token: rule.new, symbol: "→" },
  ];

  return (
    <div className="vocabulary-overview__panel vocabulary-overview__construction" role="group" aria-labelledby={headingId}>
      <h3 id={headingId}>How ID {rule.new.id} was made</h3>
      <ol className="vocabulary-overview__expression" aria-label="Left token plus right token gives the result">
        {stages.map(({ label, token, symbol, operand }) => (
          <li key={label} data-symbol={symbol}>
            <span>{label}</span>
            <code>{visibleText(pieceCaption(token.text))}</code>
            {operand && canInspect(token.id)
              ? <button type="button" className="button button--small" data-no-explain="selection"
                  aria-label={`Inspect ${operand}, ID ${token.id}`} onClick={() => onInspect(token.id)}>ID {token.id}</button>
              : <span className="num">ID {token.id}</span>}
          </li>
        ))}
      </ol>
      <p className="section__note"><strong>{formatCount(rule.count)}</strong> neighbouring pairs counted when this rule was learned.</p>
    </div>
  );
}
