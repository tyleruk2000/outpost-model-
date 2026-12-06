/**
 * Next-token odds: the likeliest tokens after the chosen one, the model's own
 * probabilities beside those after temperature and top-k, with controls that ask
 * for the odds again (and only the odds) and a sentence saying what changed.
 *
 * With parts switched off, the panel also compares the edited model's raw odds with the whole model's.
 */

import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { hashKey, useQuery } from "@tanstack/react-query";
import { useId, useState } from "react";
import { BarList } from "../../components/BarList";
import { ReproduceThis, snippetPrompt } from "../../components/ReproduceThis";
import { formatProbability } from "../../components/format";
import { MAX_TEMPERATURE } from "../../components/GenerationSettings";
import { ErrorState, Loading } from "../../components/StateViews";
import { exactText, visibleText } from "../../components/TokenStrip";
import type { AblationRequest } from "../../api/types";
import { useDebounced } from "../tokenisers/useDebounced";
import { compareOdds, describeDamage, describeOdds, formatBound, mergeOdds } from "./odds";
import { Panel, type StageProps } from "./Panel";
import { oddsQuery } from "./queries";
import { SoftmaxByHand } from "./SoftmaxByHand";

// The slider stops at 2, where most of the change has happened; the box goes up to the routes' limit.
const SLIDER_MAX = 2;
const STEP = 0.05;
/** How long the controls must be still before the odds are asked for again. */
const SETTLE_MS = 150;

export interface OddsPanelProps extends StageProps {
  /** Parts switched off; null for the whole model. */
  ablation?: AblationRequest | null;
}

export function OddsPanel({ inputs, position, result, ablation = null }: OddsPanelProps) {
  const [temperature, setTemperature] = useState(1);
  const [temperatureText, setTemperatureText] = useState("1");
  const [topK, setTopK] = useState(0);
  // Each on its own: a value made afresh on every render would never settle.
  const settled = { temperature: useDebounced(temperature, SETTLE_MS), topK: useDebounced(topK, SETTLE_MS) };
  const options = oddsQuery(inputs, position, settled.temperature, settled.topK || null, ablation);
  const subject = hashKey(options.queryKey.slice(0, -1));
  const query = useQuery({
    ...options,
    // Only the final key entry holds the sampling settings. The saved step,
    // prompt, position and edits must all match to keep the previous answer.
    placeholderData: (previous, previousQuery) => previousQuery && hashKey(previousQuery.queryKey.slice(0, -1)) === subject ? previous : undefined,
  });
  const controlsId = useId();
  const sliderHelp = useExplained("explore.odds.temperature_slider");
  const valueHelp = useExplained("explore.odds.temperature_value");
  const chosen = result.tokens[position];
  const V = result.arch.vocab_size;

  const setFromNumber = (text: string) => {
    setTemperatureText(text);
    const value = Number(text);
    if (text.trim() !== "" && Number.isFinite(value) && value >= 0 && value <= MAX_TEMPERATURE) setTemperature(value);
  };

  let content;
  let damage;
  if (query.isPending) content = <Loading label="Working out the odds" />;
  else if (query.isError) content = <ErrorState error={query.error} retry={() => void query.refetch()} />;
  else if (!query.data.result.odds) content = <ErrorState error={new Error("The server did not send the odds.")} />;
  else {
    if (ablation && query.data.result.odds.baseline) {
      const { raw, baseline } = query.data.result.odds;
      const rows = compareOdds(baseline, raw);
      // A token outside a list has at most the probability of the list's last token.
      // Rounded up, so it never understates; "≤", never "<", so it is not taken for a measured value.
      const below = (list: typeof raw) => (
        <>
          {formatBound(list[list.length - 1]?.prob ?? 0)}
          <span className="visually-hidden"> (not listed)</span>
        </>
      );
      damage = (
        <div className={query.isPlaceholderData ? "odds odds--stale" : "odds"} aria-busy={query.isPlaceholderData}>
          <p className="odds__said" aria-live="polite">
            {describeDamage(baseline, raw)}
          </p>
          <p className="explore-panel__note">
            This comparison uses each model's raw probabilities. A token missing from one of the two lists of the{" "}
            <span className="num">{raw.length}</span> likeliest has at most the probability of that list's last token: it is not listed, and the bound is written with ≤, rounded up.
          </p>
          <BarList
            items={rows.map((row) => ({
              key: row.id,
              label: visibleText(row.text) || "∅",
              value: row.after,
              missing: below(raw),
              compare: row.before,
              compareMissing: below(baseline),
            }))}
            label={`Switched off against the whole model, after ${chosen ? exactText(chosen.text) : "the chosen token"}`}
            max={Math.max(raw[0]?.prob ?? 0, baseline[0]?.prob ?? 0)}
            format={formatProbability}
            valueName="Switched off"
            compareName="Whole model"
          />
        </div>
      );
    }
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
          format={formatProbability}
          valueName="After temperature and top-k"
          compareName="The model's own"
        />
        <SoftmaxByHand raw={raw} adjusted={adjusted} temperature={query.data.temperature} topK={query.data.topK} vocabSize={V} />
      </div>
    );
  }

  return (
    <Panel
      section="odds"
      title="Next-token odds"
      lede={
        <>
          What the model thinks comes after {chosen ? <code>{exactText(chosen.text)}</code> : "the chosen token"}: the 20 likeliest of its {V} tokens,{" "}
          {ablation ? "with parts switched off beside the whole model." : "and how temperature and top-k reshape them before one is picked."}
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
              data-explain="explore.odds.temperature_slider"
              aria-describedby={sliderHelp.help.describedId}
              aria-label="Temperature"
              min={0}
              max={SLIDER_MAX}
              step={STEP}
              value={Math.min(temperature, SLIDER_MAX)}
              onChange={(event) => setFromNumber(event.target.value)}
            />
            <input
              type="number"
              data-explain="explore.odds.temperature_value"
              aria-describedby={valueHelp.help.describedId}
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
          <ControlHelp {...sliderHelp.help} />
          <ControlHelp {...valueHelp.help} />
        </div>
        <Explained id="explore.odds.top_k">
          {control => <label className="field">
          <span className="field__label">Top-k</span>
          <input
            {...control}
            type="number"
            className="field__input field__input--mono field__input--short"
            min={0}
            aria-label="Top-k"
            aria-describedby={`${control["aria-describedby"]} ${controlsId}-top-k-help`}
            max={V}
            step={1}
            value={topK}
            onChange={(event) => {
              const value = Math.floor(Number(event.target.value));
              setTopK(Number.isFinite(value) && value > 0 ? Math.min(value, V) : 0);
            }}
          />
          <span className="field__help" id={`${controlsId}-top-k-help`}>0 keeps every token.</span>
        </label>}
        </Explained>
        <Explained action="explore.odds.reset">
        {control => <button
          {...control}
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
        </button>}
        </Explained>
      </div>
      {damage}
      {content}
      <ReproduceThis
        name={ablation ? "ablation" : "odds"}
        request={query.data?.result.odds && !query.isPlaceholderData && !query.isError ? snippetPrompt(inputs, query.data.result.tokens, {
          position: query.data.result.position, temperature: query.data.temperature, top_k: query.data.topK, ...(ablation ? { ablation } : {}),
        }) : null}
        emptyReason="The selected odds need to finish loading first."
      />
    </Panel>
  );
}
