/**
 * Which parts made the answer: one candidate's score at the chosen token split into
 * what each part of the model pushed into it directly (`POST /api/inspect/attribution`),
 * and the switches that take parts away (`SwitchOff`).
 *
 * - A candidate picker: the whole model's likeliest next tokens (the odds panel's
 *   list at the model's own settings), the top one by default.
 * - A signed bar per part: the embeddings, then each layer's heads, attention bias and
 *   MLP, in model order or largest first; the push on the score itself, or that push
 *   less the part's average push over the vocabulary. Under it, the sum against the
 *   real score, and the server's own caution, word for word.
 * - Clicking a head's or an MLP's bar switches it off (or back on), as the grid does;
 *   with anything off, this candidate's probability before and after.
 *
 * The bars are always the whole model's: the server splits the whole model's score,
 * not a damaged one's.
 */

import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useId, useState } from "react";
import { Link } from "react-router";
import type { AblationMode, AblationRequest, ArchInfo, AttributedComponent, Contribution, SwitchedOff } from "../../api/types";
import { formatValue } from "../../components/chart";
import { ReproduceThis, snippetPrompt } from "../../components/ReproduceThis";
import { SignedBars, type SignedItem, formatSigned } from "../../components/SignedBars";
import { ErrorState, Loading } from "../../components/StateViews";
import { exactText, visibleText } from "../../components/TokenStrip";
import { isOff, partName, toggle } from "./ablation";
import { describeChange, formatPercent } from "./odds";
import { Panel, type StageProps } from "./Panel";
import { attributionQuery, oddsQuery } from "./queries";
import { SwitchOffControls, switchName } from "./SwitchOff";
import "./attribution.css";

type Order = "model" | "size";
type Measure = "logit" | "logit_minus_mean";

/** The part a contribution belongs to, as a switch names it; null for the embeddings and an attention bias, which are not switched off on their own. */
function switchable(component: AttributedComponent): SwitchedOff | null {
  if (component.kind === "head" && component.layer !== null && component.head !== null) return { kind: "head", layer: component.layer, head: component.head };
  if (component.kind === "mlp" && component.layer !== null) return { kind: "mlp", layer: component.layer };
  return null;
}

/**
 * A contribution's name within its layer ("Head 1"), or in full ("Layer 0, head 1"), counting from 0.
 * The embeddings are the token's vector, plus its position's in a model that has them.
 */
function contributionName(component: AttributedComponent, full: boolean, positions = true): string {
  if (component.kind === "embed") return full ? "Embeddings" : positions ? "Token and position" : "Token (no position embeddings)";
  const layer = component.layer ?? 0;
  if (component.kind === "head") return full ? partName({ kind: "head", layer, head: component.head ?? 0 }) : `Head ${component.head ?? 0}`;
  if (component.kind === "mlp") return full ? partName({ kind: "mlp", layer }) : "MLP";
  return full ? partName({ kind: "attn_bias", layer, head: null }) : "Attention bias";
}

function groupOf(component: AttributedComponent): string {
  return component.kind === "embed" ? "Embeddings" : `Layer ${component.layer ?? 0}`;
}

/** The largest push each way, in words: the chart's text alternative. */
export function describePushes(contributions: Contribution[], measure: Measure): string {
  if (contributions.length === 0) return "";
  const sorted = [...contributions].sort((a, b) => b[measure] - a[measure]);
  const up = sorted[0];
  const down = sorted[sorted.length - 1];
  const said: string[] = [];
  if (up && up[measure] > 0) said.push(`The largest push up is ${contributionName(up.component, true)}, ${formatSigned(up[measure])}.`);
  if (down && down[measure] < 0) said.push(`The largest push down is ${contributionName(down.component, true)}, ${formatSigned(down[measure])}.`);
  return said.join(" ") || "No part pushes this score either way.";
}

export interface AttributionProps extends StageProps {
  arch: ArchInfo;
  /** Whether the model has position embeddings, which the embeddings' part then includes. */
  positions?: boolean;
  off: SwitchedOff[];
  mode: AblationMode;
  /** What the damaged requests send; null when nothing is off. */
  ablation: AblationRequest | null;
  onChangeOff: (off: SwitchedOff[]) => void;
  onMode: (mode: AblationMode) => void;
}

export function Attribution({ inputs, position, result, arch, positions = true, off, mode, ablation, onChangeOff, onMode }: AttributionProps) {
  const pickerId = useId();
  const [chosen, setChosen] = useState<number | null>(null);
  const [order, setOrder] = useState<Order>("model");
  const [measure, setMeasure] = useState<Measure>("logit");
  const orderName = useId();
  const measureName = useId();
  const orderHelp = useExplained("explore.attribution.order");
  const measureHelp = useExplained("explore.attribution.measure");

  // The whole model's own odds: the candidates to choose from, the odds panel's request at its own settings.
  const whole = useQuery({ ...oddsQuery(inputs, position, 1, null), placeholderData: keepPreviousData });
  const list = whole.data?.result.odds?.raw ?? [];
  // A candidate chosen at another token may not be listed here: the top one then.
  const listed = chosen !== null && list.some((one) => one.id === chosen) && list[0]?.id !== chosen ? chosen : null;
  const query = useQuery({ ...attributionQuery(inputs, position, listed), placeholderData: keepPreviousData });
  const damaged = useQuery({ ...oddsQuery(inputs, position, 1, null, ablation), enabled: ablation !== null, placeholderData: keepPreviousData });
  const applied = ablation !== null && !damaged.isPlaceholderData && !damaged.isError && !!damaged.data?.result.ablation;
  const token = result.tokens[position];

  let chart;
  if (query.isPending) chart = <Loading label="Splitting the score into parts" />;
  else if (query.isError) chart = <ErrorState error={query.error} retry={() => void query.refetch()} />;
  else {
    const data = query.data;
    const contributions = order === "size" ? [...data.contributions].sort((a, b) => Math.abs(b[measure]) - Math.abs(a[measure])) : data.contributions;
    const items: SignedItem[] = contributions.map((one) => {
      const part = switchable(one.component);
      const selected = part ? isOff(off, part) : false;
      return {
        key: `${one.component.kind}-${one.component.layer}-${one.component.head}`,
        label: contributionName(one.component, order === "size", positions),
        value: one[measure],
        group: order === "model" ? groupOf(one.component) : undefined,
        // A part off with its whole block goes back on with the block.
        selectable: part !== null && !off.some((entry) => entry.kind === "block" && entry.layer === part.layer),
        pressed: selected,
        tag: selected ? (applied ? "off" : "selected") : undefined,
        action: part ? switchName(part) : undefined,
      };
    });
    const name = exactText(data.candidate.text);
    const before = damaged.data?.result.odds?.baseline ?? list;
    const after = applied ? damaged.data?.result.odds?.raw : undefined;
    chart = (
      <div className={query.isPlaceholderData ? "attribution attribution--stale" : "attribution"} aria-busy={query.isPlaceholderData}>
        <p className="attribution__said" aria-live="polite">
          {describePushes(data.contributions, measure)}
        </p>
        <SignedBars
          items={items}
          label={`Direct pushes on the score of ${name}${measure === "logit" ? "" : ", less each part's average push"}`}
          negativeName="Pushes it down"
          positiveName="Pushes it up"
          action="explore.attribution.switch_off"
          onSelect={(index) => {
            const part = switchable(contributions[index]?.component ?? { kind: "embed", layer: null, head: null });
            if (part) onChangeOff(toggle(off, part));
          }}
        />
        {measure === "logit" ? (
          <p className="attribution__sum">
            The parts and the final norm's bias (<span className="num">{formatSigned(data.bias)}</span>) add up to <span className="num">{formatValue(data.sum)}</span>; the
            candidate's real score is <span className="num">{formatValue(data.logit)}</span>, a probability of <span className="num">{formatPercent(data.prob)}</span>.
          </p>
        ) : (
          <p className="attribution__sum">
            These do not add up to the score: each is a part's push on {name} less its average push over all {arch.vocab_size} tokens, the share of its push that changes
            probabilities. A part that raises every token alike scores near zero here.
          </p>
        )}
        <p className="attribution__caution">{data.approximation}</p>
        {ablation ? (
          damaged.isError ? (
            <ErrorState error={damaged.error} retry={() => void damaged.refetch()} />
          ) : after ? (
            <p className="attribution__change" aria-live="polite">
              With the parts switched off, {describeChange(before, after, data.candidate.id)} The bars above are still the whole model's.
            </p>
          ) : damaged.isPending || damaged.isPlaceholderData ? (
            <Loading label="Asking the damaged model" />
          ) : (
            <ErrorState error={new Error("The server did not send the edited odds.")} />
          )
        ) : null}
      </div>
    );
  }

  return (
    <Panel
      section="attribution"
      title="Which parts made the answer"
      lede={
        <>
          How far each part of the model pushed one candidate's score after {token ? <code>{exactText(token.text)}</code> : "the chosen token"} up or down on its own, and what
          happens when parts are switched off.
        </>
      }
      topics={["attribution", "ablation"]}
    >
      <div className="attribution-controls">
        <Explained id="explore.attribution.candidate">
          {control => <div className="field">
          <label className="field__label" htmlFor={pickerId}>
            Candidate
          </label>
          <select
            {...control}
            id={pickerId}
            className="field__input field__input--mono"
            value={listed ?? list[0]?.id ?? ""}
            disabled={list.length === 0}
            onChange={(event) => setChosen(Number(event.target.value))}
          >
            {list.map((candidate) => (
              <option key={candidate.id} value={candidate.id}>
                {visibleText(candidate.text) || "∅"} ({formatPercent(candidate.prob)})
              </option>
            ))}
          </select>
          <span className="field__help">The whole model's {list.length} likeliest next tokens.</span>
        </div>}
        </Explained>
        <fieldset className="attribution-controls__choice">
          <legend className="field__label">Order</legend>
          {(
            [
              ["model", "Model order"],
              ["size", "Largest first"],
            ] as const
          ).map(([value, label]) => (
            <label key={value}>
              <input type="radio" data-explain="explore.attribution.order" aria-describedby={orderHelp.help.describedId} name={orderName} checked={order === value} onChange={() => setOrder(value)} /> {label}
            </label>
          ))}
          <ControlHelp {...orderHelp.help} />
        </fieldset>
        <fieldset className="attribution-controls__choice">
          <legend className="field__label">Measure</legend>
          {(
            [
              ["logit", "Push on its score"],
              ["logit_minus_mean", "Push less the average token's"],
            ] as const
          ).map(([value, label]) => (
            <label key={value}>
              <input type="radio" data-explain="explore.attribution.measure" aria-describedby={measureHelp.help.describedId} name={measureName} checked={measure === value} onChange={() => setMeasure(value)} /> {label}
            </label>
          ))}
          <ControlHelp {...measureHelp.help} />
        </fieldset>
      </div>
      {whole.isError ? <ErrorState error={whole.error} retry={() => void whole.refetch()} /> : null}
      {chart}
      <ReproduceThis name="attribution" request={snippetPrompt(inputs, result.tokens, { position, candidate: listed, measure })} />
      <h3 className="explore-panel__subtitle">Switch parts off</h3>
      <p className="explore-panel__note">
        Choose heads, MLPs or whole blocks to take out of the model, here or by clicking a head's or an MLP's bar above. The odds and Step through then use the damaged model.
      </p>
      <SwitchOffControls arch={arch} off={off} applied={applied} mode={mode} onChange={onChangeOff} onMode={onMode} />
      {ablation ? <ReproduceThis name="ablation" request={snippetPrompt(inputs, result.tokens, { position, ablation })} /> : null}
      <p className="explore-panel__note">
        Switching a part off asks whether the model needs it at all. To ask whether it carries what differs between two prompts, copy one activation from one into the other on{" "}
        <Link to={`/intervene?${new URLSearchParams({ run: inputs.runId, step: String(inputs.step), ...(inputs.ids ? {} : { clean: inputs.text }) })}`}>Swap one activation</Link>.
      </p>
    </Panel>
  );
}
