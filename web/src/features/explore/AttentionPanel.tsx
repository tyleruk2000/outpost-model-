/**
 * Attention: for the chosen token, what every head in every layer looked at.
 *
 * - The grid has a cell per head (layers down, heads across), each a strip over the
 *   tokens it can attend to, in a stronger colour where the head puts more of its
 *   weight (the legend beside it gives the values).
 * - Hovering or focusing a head lays its pattern over the prompt's own tokens, so the
 *   words it looks at stand out.
 * - Clicking a head opens its whole token-by-token pattern, with the chosen token's
 *   row marked; hovering a row there shows that token's attention over the prompt.
 *
 * Weights are shares of 1, and most are small, so the colours follow a scale
 * stretched to show small weights (`HeatCurve` "sqrt"); a switch scales each head's
 * strip, and each row of an opened head's whole pattern, to its own largest weight instead. Hovering changes only the overlay and the map's
 * outline: the grid is memoised, so a 6 × 6 grid of 256-token strips is not redrawn.
 */

import { Explained } from "../../components/ControlHelp";
import { useQuery } from "@tanstack/react-query";
import { memo, useCallback, useId, useMemo, useRef, useState } from "react";
import type { RunInfo, Token } from "../../api/types";
import { HeatLegend, Heatmap, stepOf } from "../../components/Heatmap";
import { ReproduceThis, snippetPrompt } from "../../components/ReproduceThis";
import { SeeElsewhere } from "../../components/SeeElsewhere";
import { ErrorState, Loading } from "../../components/StateViews";
import { exactText, visibleText } from "../../components/TokenStrip";
import { formatPercent } from "./odds";
import { Panel, type StageProps } from "./Panel";
import { attentionLayerQuery, attentionRowQuery } from "./queries";

interface Head {
  layer: number;
  head: number;
}

/** "fixed": one scale, 0 to 100%, for every head; "own": each head to its own largest weight. */
type ScaleMode = "fixed" | "own";

/** Weights are shares of 1: the fixed scale's domain. A constant, so the map is not repainted on every render. */
export const SHARE: [number, number] = [0, 1];

/** The built-in GPT's mask setting. GPT checkpoints written before the switch kept the mask. */
export function causalMaskOf(run: RunInfo): boolean | undefined {
  return run.kind === "gpt" ? run.config.use_causal_mask !== false : undefined;
}

function headName({ layer, head }: Head): string {
  return `Layer ${layer + 1}, head ${head + 1}`;
}

function largest(weights: number[], upTo: number): number {
  let most = 0;
  for (let index = 0; index <= upTo && index < weights.length; index++) most = Math.max(most, weights[index] ?? 0);
  return most;
}

/** The domain one head's strip is drawn on. */
function domainFor(mode: ScaleMode, weights: number[], upTo: number): [number, number] {
  if (mode === "fixed") return SHARE;
  const most = largest(weights, upTo);
  return [0, most > 0 ? most : 1];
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

/** One head's attention from the chosen token, as a strip of cells over its available tokens. */
function HeadStrip({ weights, upTo, domain }: { weights: number[]; upTo: number; domain: [number, number] }) {
  const count = upTo + 1;
  return (
    <svg className="attn-strip" viewBox={`0 0 ${count} 1`} preserveAspectRatio="none" aria-hidden="true">
      {weights.slice(0, count).map((weight, index) => (
        <rect key={index} x={index} y={0} width={1.02} height={1} className={`attn-strip__cell attn-strip__cell--${stepOf(weight, domain, "sqrt")}`} />
      ))}
    </svg>
  );
}

interface HeadGridProps {
  /** (L, H, T): the chosen token's attention in every head. */
  pattern: number[][][];
  tokens: Token[];
  position: number;
  causalMask?: boolean;
  opened: Head | null;
  mode: ScaleMode;
  onActivate?: (head: Head | null) => void;
  /** Makes each head a button that opens it; without it, the grid is only to be read. */
  onOpen?: (head: Head) => void;
}

/** Every head's strip. Memoised: only a new pattern, token, open head or scale redraws it. */
export const HeadGrid = memo(function HeadGrid({ pattern, tokens, position, causalMask, opened, mode, onActivate, onOpen }: HeadGridProps) {
  const heads = pattern[0]?.length ?? 0;
  const upTo = causalMask ? position : tokens.length - 1;
  return (
    <div className="attn-grid" style={{ gridTemplateColumns: `max-content repeat(${heads}, minmax(0, 1fr))` }}>
      <span />
      {Array.from({ length: heads }, (_, head) => (
        <span key={head} className="attn-grid__heading">
          head {head + 1}
        </span>
      ))}
      {pattern.map((row, layer) => [
        <span key={`l${layer}`} className="attn-grid__heading attn-grid__heading--layer">
          layer {layer + 1}
        </span>,
        ...row.map((weights, head) => {
          const which = { layer, head };
          const isOpen = opened?.layer === layer && opened.head === head;
          const most = largest(weights, upTo);
          const label = `${headName(which)}: looks most at ${describeLooks(weights, tokens, position)}`;
          const strip = (
            <>
              <HeadStrip weights={weights} upTo={upTo} domain={domainFor(mode, weights, upTo)} />
              {mode === "own" ? <span className="attn-grid__max">largest {formatPercent(most)}</span> : null}
            </>
          );
          if (!onOpen) {
            return (
              <div key={`${layer}-${head}`} className="attn-grid__cell attn-grid__cell--static" role="img" aria-label={label}>
                {strip}
              </div>
            );
          }
          return (
            <button
              key={`${layer}-${head}`}
              type="button"
              className={isOpen ? "attn-grid__cell attn-grid__cell--open" : "attn-grid__cell"}
              aria-pressed={isOpen}
              aria-label={label}
              data-no-explain="disclosure"
              onPointerEnter={() => onActivate?.(which)}
              onPointerLeave={() => onActivate?.(null)}
              onFocus={() => onActivate?.(which)}
              onBlur={() => onActivate?.(null)}
              onClick={() => onOpen(which)}
            >
              {strip}
            </button>
          );
        }),
      ])}
    </div>
  );
});

/** The prompt's tokens shaded by one head's attention from token `from`. */
const PatternOverTokens = memo(function PatternOverTokens({
  tokens,
  weights,
  from,
  causalMask,
  domain,
  onHoverToken,
}: {
  tokens: Token[];
  weights: number[];
  from: number;
  causalMask?: boolean;
  domain: [number, number];
  onHoverToken: (index: number | null) => void;
}) {
  return (
    <ol className="attn-tokens" aria-hidden="true" onPointerLeave={() => onHoverToken(null)}>
      {tokens.map((token, index) => {
        const weight = weights[index] ?? 0;
        const masked = causalMask && isLater(from, index);
        const className = [
          "attn-tokens__token",
          masked ? "attn-tokens__token--after" : `attn-tokens__token--${stepOf(weight, domain, "sqrt")}`,
          index === from ? "attn-tokens__token--from" : "",
        ]
          .filter(Boolean)
          .join(" ");
        return (
          <li key={index} className={className} onPointerEnter={() => onHoverToken(index)} title={masked ? "The causal mask blocks attention to this later token." : formatPercent(weight)}>
            <span className="attn-tokens__text">{visibleText(token.text) || "∅"}</span>
            <span className="attn-tokens__weight">{masked ? "masked" : formatPercent(weight)}</span>
          </li>
        );
      })}
    </ol>
  );
});

/** In a causal pattern, row i cannot look at a column after it. */
const isLater = (row: number, col: number) => col > row;

export function AttentionPanel({ inputs, position, result, onSelectPosition, run }: StageProps & { run: RunInfo }) {
  const rows = useQuery(attentionRowQuery(inputs, position));
  const [active, setActive] = useState<Head | null>(null);
  const [opened, setOpened] = useState<Head | null>(null);
  const [hoverToken, setHoverToken] = useState<number | null>(null);
  const [mode, setMode] = useState<ScaleMode>("fixed");
  const full = useQuery({ ...attentionLayerQuery(inputs, opened?.layer ?? 0, opened?.head ?? 0), enabled: opened !== null });
  const { tokens, arch } = result;
  const causalMask = causalMaskOf(run);
  const chosen = tokens[position];
  const toggleId = useId();
  const labels = useMemo(() => tokens.map((token) => visibleText(token.text) || "∅"), [tokens]);

  const onOpen = useCallback((which: Head) => {
    setHoverToken(null);
    setOpened((current) => (current?.layer === which.layer && current.head === which.head ? null : which));
  }, []);
  const onMapHover = useCallback((cell: { row: number } | null) => setHoverToken(cell ? cell.row : null), []);
  // Through a ref, so the map's props stay the same from render to render and hovering never redraws it.
  const select = useRef(onSelectPosition);
  select.current = onSelectPosition;
  const onMapSelect = useCallback((cell: { row: number }) => select.current(cell.row), []);
  const selectedRow = useMemo(() => ({ row: position }), [position]);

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
    const overlayDomain = domainFor(mode, weights, causalMask ? from : tokens.length - 1);
    const looker = `${from === position ? "the chosen token" : `token ${from + 1}`} ${exactText(tokens[from]?.text ?? "")}`;
    const looks = `looks most at ${describeLooks(weights, tokens, from)}`;

    content = (
      <>
        {/* Nothing in here may change height when a head is hovered: the grid below
            would move under the pointer, the pointer would leave the head, and the
            hover would come and go without end. */}
        <div className="attn-over">
          {/* Always two lines high, whatever the head and its tokens: a longer sentence
              is cut short on screen, and kept whole for screen readers and in the tooltip. */}
          <p className="explore-panel__text attn-over__looks" aria-live="polite" title={`${headName(shown)}: ${looker} ${looks}.`}>
            <strong>{headName(shown)}</strong>: {from === position ? "the chosen token" : `token ${from + 1}`} <code>{exactText(tokens[from]?.text ?? "")}</code> looks most at{" "}
            {describeLooks(weights, tokens, from)}.
          </p>
          <PatternOverTokens tokens={tokens} weights={weights} from={from} causalMask={causalMask} domain={overlayDomain} onHoverToken={setHoverToken} />
          <p className="explore-panel__note">
            {/* Keyed on the open head, which hovering does not change. */}
            {opened
              ? "Hover over a token to see what it looks at in this head."
              : "Hover over or focus a head below to lay its pattern over the prompt; open a head to see what every other token looks at too."}
          </p>
        </div>
        <div className="attn-scale">
          <HeatLegend
            domain={mode === "fixed" ? SHARE : [0, 1]}
            curve="sqrt"
            format={mode === "fixed" ? formatPercent : (value) => `${Math.round(value * 100)}%`}
            caption={mode === "fixed" ? "of the token's attention" : "of each head's own largest weight"}
          />
          <Explained id="explore.attention.own_scale">
            {control => <label className="attn-scale__toggle" htmlFor={toggleId}>
              <input {...control} id={toggleId} type="checkbox" checked={mode === "own"} onChange={(event) => setMode(event.target.checked ? "own" : "fixed")} />
              Scale each strip and row to its own largest
            </label>}
          </Explained>
        </div>
        <HeadGrid pattern={pattern} tokens={tokens} position={position} causalMask={causalMask} opened={opened} mode={mode} onActivate={setActive} onOpen={onOpen} />
        <p className="explore-panel__note">
          {causalMask ? "Each strip runs from the first token to the chosen one." : "Each strip shows the weights across the prompt."}{" "}
          A stronger colour means a larger weight (see the scale). Every strip adds up to 100%.
          {mode === "own"
            ? " Each head's strip is scaled to its own largest weight, given under it, and in an opened head's whole pattern each row is scaled to that row's own largest: compare shapes, not colours."
            : ""}{" "}
          Click a head to open its whole pattern.
        </p>
        {opened ? (
          <div className="attn-full">
            <div className="section__header">
              <h3 className="explore-panel__subtitle">{headName(opened)}: every token's attention</h3>
              <button type="button" className="button button--small" data-no-explain="disclosure" onClick={() => setOpened(null)}>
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
                  Each row shows one token looking, with the tokens it looks at along the columns.
                  {causalMask === true ? " The causal mask blocks attention above the diagonal." : null}
                  {causalMask === false ? " This GPT was built without the causal mask, so a token can look ahead." : null}{" "}
                  The chosen token's row is outlined. Click a row to choose that token.
                </p>
                <Heatmap
                  values={full.data.attention_layer}
                  rowLabels={labels}
                  colLabels={labels}
                  domain={SHARE}
                  curve="sqrt"
                  rowScale={mode === "own"}
                  isNone={causalMask ? isLater : undefined}
                  noneLabel="masked"
                  legendCaption={mode === "fixed" ? "of each token's attention" : "of each row's own largest weight"}
                  selected={selectedRow}
                  strongestRow={position}
                  label={`${headName(opened)}: every token's attention`}
                  onHover={onMapHover}
                  onSelect={onMapSelect}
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
          Inside each of the {arch.n_layer} blocks, {arch.n_head} heads each decide how much the chosen token{chosen ? <> <code>{exactText(chosen.text)}</code></> : null} gathers from{" "}
          {causalMask ? "every token up to it" : "the tokens in the prompt"}.
        </>
      }
      topics={["attention"]}
    >
      <p className="explore-panel__note">These are temporary mixing amounts calculated for this input using the selected saved model. Each head compares a query from the selected position with keys from the permitted positions, then uses these shares to mix their value vectors. This gives the selected position information from its context. A large share means more of that value vector enters this head’s mixture; it does not prove why the complete model chose its answer. Inspecting this pattern does not train the model.</p>
      {content}
      <SeeElsewhere topic="forward-pass" />
      <ReproduceThis name="attention_row" request={snippetPrompt(inputs, result.tokens, { position, layer: opened?.layer ?? 0, head: opened?.head ?? 0 })} />
    </Panel>
  );
}
