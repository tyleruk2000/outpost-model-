/**
 * Every token in id order. For a character tokeniser, each character's code point;
 * for byte-pair, each token's bytes and, for a learned token, the two it was made from
 * and how often that pair occurred.
 */

import { type UseQueryResult } from "@tanstack/react-query";
import { useId, useMemo, useState } from "react";
import type { Token } from "../../api/types";
import { formatCount } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import { visibleText } from "../../components/TokenStrip";
import { byteHex, bytesOf, pieceCaption, pieceLength, type RuleIndex } from "./tokeniserOriginModel";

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
  const titleId = useId();
  const bpe = type === "bpe";

  const matching = useMemo(() => {
    const all = vocab.data?.tokens ?? [];
    const wanted = filter.trim();
    if (wanted === "") return all;
    // A number finds that id; anything else finds tokens containing the text.
    const id = /^\d+$/.test(wanted) ? Number(wanted) : null;
    return all.filter((token) => token.id === id || token.text.includes(filter) || visibleText(token.text).includes(filter));
  }, [vocab.data, filter]);

  let body;
  if (vocab.isPending) body = <Loading label="Loading the vocabulary" />;
  else if (vocab.isError) body = <ErrorState error={vocab.error} retry={() => void vocab.refetch()} />;
  else if (matching.length === 0) body = <p className="section__note">No token matches “{filter}”.</p>;
  else
    body = (
      <>
        <div className="table-scroll">
          <table className="data-table" aria-labelledby={titleId}>
            <thead>
              <tr>
                <th scope="col" className="data-table__num">
                  Id
                </th>
                <th scope="col">Token</th>
                {bpe ? (
                  <>
                    <th scope="col">Bytes</th>
                    <th scope="col">Made from</th>
                    <th scope="col" className="data-table__num">
                      Pair seen
                    </th>
                  </>
                ) : (
                  <th scope="col">Code point</th>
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
                      <button type="button" className="button button--small" aria-label={`Inspect vocabulary ID ${token.id}`}
                        aria-pressed={selectedId === token.id}
                        onClick={() => {
                          if (vocab.data) {
                            onSelect(token, vocab.data.revision);
                            onInspect();
                          }
                        }}>{token.id}</button>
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
                      <td className="data-table__mono">{token.id === 0 ? <span className="data-table__meta">the unknown token</span> : codePoint(token.text)}</td>
                    )}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        {matching.length > ROW_LIMIT ? (
          <p className="section__note">
            Showing the first {formatCount(ROW_LIMIT)} of {formatCount(matching.length)}; type in the filter to find others.
          </p>
        ) : null}
      </>
    );

  return (
    <section className="section" aria-labelledby={titleId}>
      <div className="section__header">
        <h2 className="section__title" id={titleId}>
          Vocabulary
        </h2>
        <label className="vocab__filter">
          <span className="field__label">Find a token</span>
          <input
            className="field__input field__input--mono"
            type="search"
            value={filter}
            placeholder="text or id"
            spellCheck={false}
            onChange={(event) => setFilter(event.target.value)}
          />
        </label>
      </div>
      <p className="section__note">Find a piece by text or ID. Choose its ID to open it in the same inspector.</p>
      {body}
    </section>
  );
}
