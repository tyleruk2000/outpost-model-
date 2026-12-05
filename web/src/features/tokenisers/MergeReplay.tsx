/**
 * How byte-pair encoding built its vocabulary, one merge at a time: a slider over the
 * learned merges, the pair the chosen merge joined and how often it occurred, and the
 * text re-tokenised with only the first N merges.
 *
 * The re-tokenising happens here in the browser (`bpe.ts`), from the merge list, so
 * moving the slider asks the server nothing.
 */

import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { useId, useMemo, useState } from "react";
import type { Merge } from "../../api/types";
import { formatCount } from "../../components/format";
import { TokenStrip } from "../../components/TokenStrip";
import { bytesText, encode } from "./bpe";
import { displayPiece, pieceIsPartial, type RuleIndex } from "./tokeniserOriginModel";

export interface MergeReplayProps {
  merges: Merge[];
  text: string;
  graph: RuleIndex;
}

export function MergeReplay({ merges, text, graph }: MergeReplayProps) {
  const [used, setUsed] = useState(0);
  const tokens = useMemo(() => encode(text, merges, used).map(id =>
    displayPiece(graph.rules.get(id)?.new ?? { id, text: bytesText(Uint8Array.of(id)) })), [text, merges, used, graph]);
  const bytes = useMemo(() => new TextEncoder().encode(text).length, [text]);
  const titleId = useId();
  const sliderId = useId();
  const last = used > 0 ? merges[used - 1] : undefined;
  const total = merges.length;

  const mergesHelp = useExplained("tokenisers.detail.merges_used");
  const step = (by: number) => setUsed((value) => Math.min(total, Math.max(0, value + by)));

  return (
    <section className="section replay" aria-labelledby={titleId}>
      <div className="section__header">
        <h2 className="section__title" id={titleId}>
          Merge replay
        </h2>
        <p className="section__note">
          {formatCount(total)} merges were learned, in the order shown here. Move through them to watch the vocabulary being built.
        </p>
      </div>
      <p className="section__note">A merge joins two neighbouring pieces into one. Start at zero, then press Next merge: the upper row shows the saved pair being joined and the lower row applies the rules used so far to your text. A rule may not change your text if that pair is absent. This replays rules already learned; it does not train again.</p>
      {total === 0 ? (
        <p className="section__note">This tokeniser learned no merges: no pair of bytes occurred twice in its training text.</p>
      ) : (
        <>
          <div className="replay__controls">
            <label className="field__label" htmlFor={sliderId}>
              Merges used
            </label>
            <button type="button" className="button button--small" data-no-explain="view" onClick={() => step(-1)} disabled={used === 0}>
              Previous merge
            </button>
            <input
              data-explain="tokenisers.detail.merges_used"
              aria-describedby={mergesHelp.control["aria-describedby"]}
              id={sliderId}
              className="replay__slider"
              type="range"
              min={0}
              max={total}
              step={1}
              value={used}
              aria-valuetext={`${used} of ${total} merges`}
              onChange={(event) => setUsed(Number(event.target.value))}
            />
            <button type="button" className="button button--small" data-no-explain="view" onClick={() => step(1)} disabled={used === total}>
              Next merge
            </button>
            <output className="replay__count" htmlFor={sliderId}>
              <span className="num">{formatCount(used)}</span> of <span className="num">{formatCount(total)}</span>
            </output>
          </div>
          <ControlHelp {...mergesHelp.help} />

          <div className="replay__merge" aria-live="polite">
            {last ? (
              <>
                <span className="replay__label">
                  Merge <span className="num">{formatCount(last.index + 1)}</span>
                </span>
                <TokenStrip tokens={[last.left, last.right].map(displayPiece)} isPartial={token => pieceIsPartial(graph, token)} label="The pair" />
                <span className="replay__arrow" aria-hidden="true">
                  →
                </span>
                <TokenStrip tokens={[displayPiece(last.new)]} isPartial={token => pieceIsPartial(graph, token)} label="The new token" />
                <span className="replay__label">
                  seen <span className="num">{formatCount(last.count)}</span> times when it was chosen
                </span>
              </>
            ) : (
              <span className="replay__label">No merges yet: every byte is a token of its own, ids 0 to 255.</span>
            )}
          </div>
          {last ? (
            <p className="section__note">
              The count is of pairs side by side, overlapping ones included: &ldquo;aaa&rdquo; counts (a, a) twice, though it can be merged only once. So a count can be
              more than the number of times the merge was made.
            </p>
          ) : null}

          {text === "" ? (
            <p className="section__note">Type some text above to see it re-tokenised.</p>
          ) : (
            <>
              <p className="counts">
                <span className="num">{formatCount(bytes)}</span> bytes became <span className="num">{formatCount(tokens.length)}</span> tokens
              </p>
              <TokenStrip tokens={tokens} isPartial={token => pieceIsPartial(graph, token)} label="The text with the first merges" />
            </>
          )}
        </>
      )}
    </section>
  );
}
