/**
 * Next-token odds: the likeliest tokens after the chosen one, the model's own
 * probabilities beside those after temperature and top-k, with controls that ask
 * for the odds again (and only the odds) and a sentence saying what changed.
 */

import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useId, useState } from "react";
import { BarList } from "../../components/BarList";
import { MAX_TEMPERATURE } from "../../components/GenerationSettings";
import { ErrorState, Loading } from "../../components/StateViews";
import { exactText, visibleText } from "../../components/TokenStrip";
import { useDebounced } from "../tokenisers/useDebounced";
import { describeOdds, mergeOdds } from "./odds";
import { Panel, type StageProps } from "./Panel";
import { oddsQuery } from "./queries";

// The slider stops at 2, where most of the change has happened; the box goes up to the routes' limit.
const SLIDER_MAX = 2;
const STEP = 0.05;
/** How long the controls must be still before the odds are asked for again. */
const SETTLE_MS = 150;

function precise(prob: number): string {
  if (prob > 0 && prob < 0.0005) return "<0.1%";
  return `${(prob * 100).toFixed(1)}%`;
}

export function OddsPanel({ inputs, position, result }: StageProps) {
  const [temperature, setTemperature] = useState(1);
  const [temperatureText, setTemperatureText] = useState("1");
  const [topK, setTopK] = useState(0);
  // Each on its own: a value made afresh on every render would never settle.
  const settled = { temperature: useDebounced(temperature, SETTLE_MS), topK: useDebounced(topK, SETTLE_MS) };
  const query = useQuery({ ...oddsQuery(inputs, position, settled.temperature, settled.topK === 0 ? null : settled.topK), placeholderData: keepPreviousData });
  const controlsId = useId();
  const chosen = result.tokens[position];
  const V = result.arch.vocab_size;

  const setFromNumber = (text: string) => {
    setTemperatureText(text);
    const value = Number(text);
    if (text.trim() !== "" && Number.isFinite(value) && value >= 0 && value <= MAX_TEMPERATURE) setTemperature(value);
  };

  let content;
  if (query.isPending) content = <Loading label="Working out the odds" />;
  else if (query.isError) content = <ErrorState error={query.error} retry={() => void query.refetch()} />;
  else if (!query.data.result.odds) content = <ErrorState error={new Error("The server did not send the odds.")} />;
  else {
    const { raw, adjusted } = query.data.result.odds;
    const rows = mergeOdds(raw, adjusted);
    const stale = query.isPlaceholderData || settled.temperature !== temperature || settled.topK !== topK;
    content = (
      <div className={stale ? "odds odds--stale" : "odds"} aria-busy={stale}>
        <p className="odds__said" aria-live="polite">
          {describeOdds(raw, adjusted, query.data.temperature, query.data.topK, V)}
        </p>
        <BarList
          items={rows.map((row) => ({ key: row.id, label: visibleText(row.text) || "∅", value: row.adjusted, compare: row.raw }))}
          label={`The likeliest next tokens after ${chosen ? exactText(chosen.text) : "the chosen token"}`}
          max={Math.max(raw[0]?.prob ?? 0, adjusted[0]?.prob ?? 0)}
          format={precise}
          valueName="After temperature and top-k"
          compareName="The model's own"
        />
      </div>
    );
  }

  return (
    <Panel
      section="odds"
      title="Next-token odds"
      lede={
        <>
          What the model thinks comes after {chosen ? <code>{exactText(chosen.text)}</code> : "the chosen token"}: the 20 likeliest of its {V} tokens, and how temperature
          and top-k reshape them before one is picked.
        </>
      }
      topics={["next_token_odds", "temperature", "top_k"]}
    >
      <div className="odds-controls" id={controlsId}>
        <div className="field">
          <span className="field__label" aria-hidden="true">
            Temperature
          </span>
          <div className="odds-controls__row">
            <input
              type="range"
              aria-label="Temperature"
              min={0}
              max={SLIDER_MAX}
              step={STEP}
              value={Math.min(temperature, SLIDER_MAX)}
              onChange={(event) => setFromNumber(event.target.value)}
            />
            <input
              type="number"
              className="field__input field__input--mono field__input--short"
              aria-label="Temperature value"
              min={0}
              max={MAX_TEMPERATURE}
              step={STEP}
              value={temperatureText}
              onChange={(event) => setFromNumber(event.target.value)}
            />
          </div>
          <span className="field__help">0 is greedy; 1 is the model's own odds; up to {MAX_TEMPERATURE} in the box.</span>
        </div>
        <label className="field">
          <span className="field__label">Top-k</span>
          <input
            type="number"
            className="field__input field__input--mono field__input--short"
            min={0}
            max={V}
            step={1}
            value={topK}
            onChange={(event) => {
              const value = Math.floor(Number(event.target.value));
              setTopK(Number.isFinite(value) && value > 0 ? Math.min(value, V) : 0);
            }}
          />
          <span className="field__help">0 keeps every token.</span>
        </label>
        <button
          type="button"
          className="button button--small odds-controls__reset"
          onClick={() => {
            setTemperature(1);
            setTemperatureText("1");
            setTopK(0);
          }}
          disabled={temperature === 1 && topK === 0}
        >
          Back to the model's own
        </button>
      </div>
      {content}
    </Panel>
  );
}
