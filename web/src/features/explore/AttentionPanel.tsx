/**
 * Attention: for the chosen token, what every head in every layer looked at.
 *
 * - The grid has a cell per head (layers down, heads across), each a strip over the
 *   tokens up to the chosen one, darker where the head puts more of its weight.
 * - Hovering or focusing a head lays its pattern over the prompt's own tokens, so the
 *   words it looks at stand out.
 * - Clicking a head opens its whole token-by-token pattern, with the chosen token's
 *   row marked; hovering a row there shows that token's attention over the prompt.
 */

import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import type { Token } from "../../api/types";
import { Heatmap } from "../../components/Heatmap";
import { ErrorState, Loading } from "../../components/StateViews";
import { exactText, visibleText } from "../../components/TokenStrip";
import { formatPercent } from "./odds";
import { Panel, type StageProps } from "./Panel";
import { attentionLayerQuery, attentionRowQuery } from "./queries";

interface Head {
  layer: number;
  head: number;
}

const HEAT_STEPS = 9;

/** The heat step of an attention weight, on the fixed scale 0 to 1 (weights are shares of 1). */
function heatStep(weight: number): number {
  return Math.max(0, Math.min(HEAT_STEPS - 1, Math.floor(weight * HEAT_STEPS)));
}

function headName({ layer, head }: Head): string {
  return `Layer ${layer + 1}, head ${head + 1}`;
}

/** The indexes of the largest weights, largest first. */
function strongest(weights: number[], count: number): number[] {
  return weights
    .map((weight, index) => ({ weight, index }))
    .filter((entry) => entry.weight > 0)
    .sort((a, b) => b.weight - a.weight)
    .slice(0, count)
    .map((entry) => entry.index);
}

function describeLooks(weights: number[], tokens: Token[], from: number): string {
  const top = strongest(weights, 3);
  if (top.length === 0) return "";
  return top
    .map((index) => `${index === from ? "itself" : exactText(tokens[index]?.text ?? "")} (token ${index + 1}) ${formatPercent(weights[index] ?? 0)}`)
    .join(", ");
}

/** One head's attention from the chosen token, as a strip of cells over the tokens up to it. */
function HeadStrip({ weights, upTo }: { weights: number[]; upTo: number }) {
  const count = upTo + 1;
  return (
    <svg className="attn-strip" viewBox={`0 0 ${count} 1`} preserveAspectRatio="none" aria-hidden="true">
      {weights.slice(0, count).map((weight, index) => (
        <rect key={index} x={index} y={0} width={1.02} height={1} className={`attn-strip__cell attn-strip__cell--${heatStep(weight)}`} />
      ))}
    </svg>
  );
}

/** The prompt's tokens shaded by one head's attention from token `from`. */
function PatternOverTokens({ tokens, weights, from, onHoverToken }: { tokens: Token[]; weights: number[]; from: number; onHoverToken: (index: number | null) => void }) {
  return (
    <ol className="attn-tokens" aria-hidden="true" onPointerLeave={() => onHoverToken(null)}>
      {tokens.map((token, index) => {
        const weight = weights[index] ?? 0;
        const after = index > from;
        const className = ["attn-tokens__token", `attn-tokens__token--${heatStep(weight)}`, after ? "attn-tokens__token--after" : "", index === from ? "attn-tokens__token--from" : ""]
          .filter(Boolean)
          .join(" ");
        return (
          <li key={index} className={className} onPointerEnter={() => onHoverToken(index)} title={after ? "after this token: it cannot look here" : formatPercent(weight)}>
            <span className="attn-tokens__text">{visibleText(token.text) || "∅"}</span>
            <span className="attn-tokens__weight">{after ? "–" : formatPercent(weight)}</span>
          </li>
        );
      })}
    </ol>
  );
}

export function AttentionPanel({ inputs, position, result, onSelectPosition }: StageProps) {
  const rows = useQuery(attentionRowQuery(inputs, position));
  const [active, setActive] = useState<Head | null>(null);
  const [opened, setOpened] = useState<Head | null>(null);
  const [hoverToken, setHoverToken] = useState<number | null>(null);
  const full = useQuery({ ...attentionLayerQuery(inputs, opened?.layer ?? 0, opened?.head ?? 0), enabled: opened !== null });
  const { tokens, arch } = result;
  const chosen = tokens[position];

  let content;
  if (rows.isPending) content = <Loading label="Reading the attention patterns" />;
  else if (rows.isError) content = <ErrorState error={rows.error} retry={() => void rows.refetch()} />;
  else if (!rows.data.attention_row) content = <ErrorState error={new Error("The server did not send the attention patterns.")} />;
  else {
    const pattern = rows.data.attention_row; // (L, H, T)
    const shown: Head = active ?? opened ?? { layer: 0, head: 0 };
    const fullMap = opened && full.data?.attention_layer && opened.layer === shown.layer && opened.head === shown.head ? full.data.attention_layer : null;
    // Another token's attention is known only from the head's whole pattern.
    const from = hoverToken !== null && fullMap ? hoverToken : position;
    const weights = from === position ? (pattern[shown.layer]?.[shown.head] ?? []) : (fullMap?.[from] ?? []);
    const labels = tokens.map((token) => visibleText(token.text) || "∅");

    content = (
      <>
        <div className="attn-over">
          <p className="explore-panel__text" aria-live="polite">
            <strong>{headName(shown)}</strong>: {from === position ? "the chosen token" : `token ${from + 1}`} <code>{exactText(tokens[from]?.text ?? "")}</code> looks most at{" "}
            {describeLooks(weights, tokens, from)}.
          </p>
          <PatternOverTokens tokens={tokens} weights={weights} from={from} onHoverToken={setHoverToken} />
          <p className="explore-panel__note">
            {fullMap
              ? "Hover over a token to see what it looks at in this head."
              : "Hover over or focus a head below to lay its pattern over the prompt; open a head to see what every other token looks at too."}
          </p>
        </div>
        <div className="attn-grid" style={{ gridTemplateColumns: `max-content repeat(${arch.n_head}, minmax(0, 1fr))` }}>
          <span />
          {Array.from({ length: arch.n_head }, (_, head) => (
            <span key={head} className="attn-grid__heading">
              head {head + 1}
            </span>
          ))}
          {pattern.map((heads, layer) => [
            <span key={`l${layer}`} className="attn-grid__heading attn-grid__heading--layer">
              layer {layer + 1}
            </span>,
            ...heads.map((headWeights, head) => {
              const which = { layer, head };
              const isOpen = opened?.layer === layer && opened.head === head;
              const looks = describeLooks(headWeights, tokens, position);
              return (
                <button
                  key={`${layer}-${head}`}
                  type="button"
                  className={isOpen ? "attn-grid__cell attn-grid__cell--open" : "attn-grid__cell"}
                  aria-pressed={isOpen}
                  aria-label={`${headName(which)}: looks most at ${looks}`}
                  onPointerEnter={() => setActive(which)}
                  onPointerLeave={() => setActive(null)}
                  onFocus={() => setActive(which)}
                  onBlur={() => setActive(null)}
                  onClick={() => {
                    setHoverToken(null);
                    setOpened(isOpen ? null : which);
                  }}
                >
                  <HeadStrip weights={headWeights} upTo={position} />
                </button>
              );
            }),
          ])}
        </div>
        <p className="explore-panel__note">
          Each strip runs from the first token to the chosen one: darker is more of its attention. Every strip adds up to 100%. Click a head to open its whole pattern.
        </p>
        {opened ? (
          <div className="attn-full">
            <div className="section__header">
              <h3 className="explore-panel__subtitle">{headName(opened)}: every token's attention</h3>
              <button type="button" className="button button--small" onClick={() => setOpened(null)}>
                Close
              </button>
            </div>
            {full.isPending ? (
              <Loading label="Reading the head's whole pattern" />
            ) : full.isError ? (
              <ErrorState error={full.error} retry={() => void full.refetch()} />
            ) : full.data.attention_layer ? (
              <>
                <p className="explore-panel__note">
                  Row: the token looking. Column: the token it looks at. Everything above the diagonal is empty, since no token can look ahead. The chosen token's row is
                  outlined; click a row to choose that token.
                </p>
                <Heatmap
                  values={full.data.attention_layer}
                  rowLabels={labels}
                  colLabels={labels}
                  domain={[0, 1]}
                  selected={{ row: position }}
                  label={`${headName(opened)}: every token's attention`}
                  onHover={(cell) => setHoverToken(cell ? cell.row : null)}
                  onSelect={(cell) => onSelectPosition(cell.row)}
                  formatValue={formatPercent}
                  maxCell={24}
                />
              </>
            ) : null}
          </div>
        ) : null}
      </>
    );
  }

  return (
    <Panel
      section="attention"
      title="Attention"
      lede={
        <>
          Inside each of the {arch.n_layer} blocks, {arch.n_head} heads each decide how much the chosen token{chosen ? <> <code>{exactText(chosen.text)}</code></> : null} gathers from
          every token up to it.
        </>
      }
      topics={["attention"]}
    >
      {content}
    </Panel>
  );
}
