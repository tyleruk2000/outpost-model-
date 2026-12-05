/**
 * Every token in id order. For a character tokeniser, each character's code point;
 * for byte-pair, each token's bytes and, for a learned token, the two it was made from
 * and how often that pair occurred.
 */

import { type UseQueryResult } from "@tanstack/react-query";
import { useId, useMemo, useState } from "react";
import type { Token } from "../../api/types";
import { Explained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import { visibleText } from "../../components/TokenStrip";
import { byteHex, bytesOf, pieceCaption, pieceLength, type RuleIndex } from "./tokeniserOriginModel";
import { summariseVocabulary, VocabularyConstruction, vocabularyLengthGroup, VocabularyOverview } from "./VocabularyOverview";

/** How many rows to draw at once; a filter finds the rest. */
const ROW_LIMIT = 300;

function codePoint(text: string): string {
  const code = text.codePointAt(0);
  return code === undefined ? "" : `U+${code.toString(16).toUpperCase().padStart(4, "0")}`;
}

export interface VocabTableProps {
  type: string;
  vocab: UseQueryResult<{ revision: string; tokens: Token[] }, Error>;
  graph?: RuleIndex;
  selectedId?: number;
  onSelect: (token: Token, revision: string) => void;
  onInspect: () => void;
}

export function VocabTable({ type, vocab, graph, selectedId, onSelect, onInspect }: VocabTableProps) {
  const [filter, setFilter] = useState("");
  const [lengthFilter, setLengthFilter] = useState<{ revision: string; length: number } | null>(null);
  const titleId = useId();
  const resultsId = useId();
  const bpe = type === "bpe";
  const word = type === "word";
  const saved = vocab.data;
  const summary = useMemo(() => saved ? summariseVocabulary(saved.tokens, bpe, graph) : undefined, [saved, bpe, graph]);
  const length = lengthFilter?.revision === saved?.revision && lengthFilter && summary?.counts.has(lengthFilter.length)
    ? lengthFilter.length
    : null;
  const selectedRule = selectedId === undefined ? undefined : graph?.rules.get(selectedId);
  const operands = useMemo(() => selectedRule && saved
    ? saved.tokens.filter(({ id }) => id === selectedRule.left.id || id === selectedRule.right.id)
    : [], [saved, selectedRule]);

  const matching = useMemo(() => {
    const all = saved?.tokens ?? [];
    const wanted = filter.trim();
    if (wanted === "" && length === null) return all;
    // A number finds that id; anything else finds tokens containing the text.
    const id = /^\d+$/.test(wanted) ? Number(wanted) : null;
    return all.filter((token) => {
      if (length !== null && vocabularyLengthGroup(token, bpe, graph) !== length) return false;
      return wanted === "" || token.id === id || token.text.includes(filter) || visibleText(token.text).includes(filter);
    });
  }, [saved, filter, length, bpe, graph]);

  const inspect = (token: Token) => {
    if (!saved) return;
    onSelect(token, saved.revision);
    onInspect();
  };

  let body;
  if (vocab.isPending) body = <Loading label="Loading the vocabulary" />;
  else if (vocab.isError) body = <ErrorState error={vocab.error} retry={() => void vocab.refetch()} />;
  else if (!saved?.tokens.length) body = <p className="section__note">No tokens were saved in this vocabulary.</p>;
  else if (matching.length === 0) body = <p className="section__note">No tokens match the current filters.</p>;
  else
    body = (
      <>
        <div className="table-scroll" role="region" aria-label="Saved vocabulary entries" tabIndex={0}>
          <table className="data-table" aria-labelledby={titleId}>
            <thead>
              <tr>
                <th scope="col" className="data-table__num">
                  ID
                </th>
                <th scope="col">Token</th>
                {bpe ? (
                  <>
                    <th scope="col">Bytes</th>
                    <th scope="col">Made from</th>
                    <th scope="col" className="data-table__num">
                      Pairs when learned
                    </th>
                  </>
                ) : (
                  <th scope="col">{word ? "Code points" : "Code point"}</th>
                )}
              </tr>
            </thead>
            <tbody>
              {matching.slice(0, ROW_LIMIT).map((token) => {
                const merge = graph?.rules.get(token.id);
                const byteCount = graph ? pieceLength(graph, token.id) : 0;
                const caption = pieceCaption(token.text);
                return (
                  <tr key={token.id}>
                    <td className="data-table__num">
                      <button type="button" className="button button--small" data-no-explain="selection" aria-label={`Inspect vocabulary ID ${token.id}`}
                        aria-pressed={selectedId === token.id}
                        onClick={() => inspect(token)}>{token.id}</button>
                    </td>
                    <td>
                      <code className="vocab__token" title={JSON.stringify(caption)}>
                        {visibleText(caption)}
                      </code>
                    </td>
                    {bpe ? (
                      <>
                        <td className="data-table__mono">{graph && byteCount > 0
                          ? <>{byteHex(bytesOf(graph, token.id, 16))}{byteCount > 16 && " …"}</> : "—"}</td>
                        <td className="data-table__mono">
                          {merge ? (
                            <>
                              <code className="vocab__token">{visibleText(pieceCaption(merge.left.text))}</code> +{" "}
                              <code className="vocab__token">{visibleText(pieceCaption(merge.right.text))}</code>
                            </>
                          ) : (
                            <span className="data-table__meta">{byteCount === 1 ? "a single byte" : "—"}</span>
                          )}
                        </td>
                        <td className="data-table__num">{merge ? formatCount(merge.count) : ""}</td>
                      </>
                    ) : (
                      <td className="data-table__mono">{token.id === 0
                        ? <span className="data-table__meta">the unknown token</span>
                        : word ? formatCount(Array.from(token.text).length) : codePoint(token.text)}</td>
                    )}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        {matching.length > ROW_LIMIT ? (
          <p className="section__note">
            Showing the first {formatCount(ROW_LIMIT)} of {formatCount(matching.length)}. Search by text or ID to find others.
          </p>
        ) : null}
      </>
    );

  return (
    <section className="section vocabulary-overview__table" aria-labelledby={titleId}>
      <h2 className="section__title" id={titleId}>Vocabulary</h2>
      {vocab.isSuccess && saved && summary && summary.total > 0 && (
        <>
          <VocabularyOverview bpe={bpe} word={word} hasRules={graph !== undefined} summary={summary} filter={length} controls={resultsId}
            onFilter={length => setLengthFilter(length === null ? null : { revision: saved.revision, length })} />
          {selectedRule && <VocabularyConstruction rule={selectedRule}
            canInspect={id => operands.some(token => token.id === id)}
            onInspect={id => {
              const token = operands.find(token => token.id === id);
              if (token) inspect(token);
            }} />}
        </>
      )}
      <div className="section__header">
        <Explained id="tokenisers.detail.find_token">
        {control => <label className="vocab__filter">
          <span className="field__label">Find a token</span>
          <input
            {...control}
            className="field__input field__input--mono"
            type="search"
            value={filter}
            placeholder="text or id"
            spellCheck={false}
            onChange={(event) => setFilter(event.target.value)}
          />
        </label>}
        </Explained>
      </div>
      <p className="section__note">Find a piece by text or ID. Choose its ID to open it in the same inspector.</p>
      <div id={resultsId} className="vocabulary-overview__results section">
        {vocab.isSuccess && saved && saved.tokens.length > 0 && <p className="section__note" role="status">
          {formatCount(matching.length)} {matching.length === 1 ? "matching entry" : "matching entries"}
        </p>}
        {body}
      </div>
    </section>
  );
}
