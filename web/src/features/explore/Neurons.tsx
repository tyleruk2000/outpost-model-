/**
 * Neurons: what makes one MLP neuron fire, from an index of the run's own training
 * text (`/api/runs/{id}/neurons/...`).
 *
 * - The index is built on request, in the background, one at a time across the lab.
 *   While it builds the panel follows it: first the training text is cut into the
 *   run's tokens (`encoding.progress` events, which name the dataset and tokeniser,
 *   not the run), then the passages are read (`neurons.progress`); `neurons.ready` or
 *   `neurons.failed` or `neurons.stopped` ends it. The status is asked again every few seconds too, so a
 *   change of phase or a failure is never missed.
 * - Once built: a layer picker; the neurons of that layer most active at the chosen
 *   token of the prompt; every neuron in the layer by measured firing rate; a number box.
 * - For a neuron: its firing rate, its top passages with its activation shading each
 *   token (the value on hover and focus), and the tokens it raises and lowers
 *   directly, with the honest note that most neurons here have no tidy meaning.
 */

import { Explained } from "../../components/ControlHelp";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { type FormEvent, useId, useMemo, useState } from "react";
import { Link } from "react-router";
import { ApiError } from "../../api/client";
import { useLiveEvents } from "../../api/events";
import type { ArchInfo, NeuronEffect, NeuronExample, NeuronResult, NeuronsStatus, RunInfo } from "../../api/types";
import { formatValue } from "../../components/chart";
import { ContextHelp } from "../../components/ContextHelp";
import { formatCount } from "../../components/format";
import { ReproduceThis, snippetPrompt } from "../../components/ReproduceThis";
import { HeatLegend, stepOf } from "../../components/Heatmap";
import { ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { exactText, type TokenShade, TokenStrip } from "../../components/TokenStrip";
import { guideHref } from "../guides/guideSlugs";
import { Panel, type StageProps } from "./Panel";
import type { ExploreParams } from "./state";
import { activeNeuronsQuery, buildNeurons, neuronLayerQuery, neuronQuery, neuronsStatusQuery, stopNeurons } from "./queries";
import "./neurons.css";
import { partNumber, positionRange } from "../../components/partNumbers";

/** How often the status is asked again while an index builds, besides its events. */
export const STATUS_POLL_MS = 3000;
/** Tokens shown around a passage's peak until the whole passage is asked for. */
const BEFORE_PEAK = 24;
const AFTER_PEAK = 8;

const decimals = new Intl.NumberFormat("en-GB", { minimumFractionDigits: 3, maximumFractionDigits: 3 });
const percents = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 2 });

export function formatActivation(value: number): string {
  return value < 0 ? `−${decimals.format(-value)}` : decimals.format(value);
}

/** A firing rate as a percentage: "12.5%", "0.03%", or "under 0.01%" for a neuron that fired, but hardly. */
export function formatRate(rate: number): string {
  if (rate > 0 && rate < 0.0001) return "under 0.01%";
  return `${percents.format(rate * 100)}%`;
}

export const TIDY_MEANING =
  "Most neurons in a model this small have no tidy meaning: a neuron often fires for several unrelated things, and the passages show only what excites it most, from a sample of the training text. Look at them yourself rather than taking a neuron to stand for one thing.";

/** The shades of one passage: its activation at each token, on one scale for all the neuron's passages. */
export function activationShades(example: NeuronExample, top: number): TokenShade[] {
  return example.activations.map((value, index) => ({
    step: value <= 0 ? 0 : stepOf(value, [0, top]),
    note: `activation ${formatActivation(value)}${index === example.position ? " (the peak)" : ""}`,
  }));
}

export interface NeuronsProps extends StageProps {
  run: RunInfo;
  arch: ArchInfo;
  /** Opens the walkthrough at the MLP of a block (0-based), when the model has one. */
  onOpenWalkthrough?: (layer: number) => void;
  /** The address's state (`nlayer`, `neuron`) and how to change it. */
  params: ExploreParams;
  update: (changes: Partial<ExploreParams>, replace?: boolean) => void;
}

/** The common measured width where the adapter reports it. */
export function neuronsPerLayer(arch: ArchInfo): number | null {
  return arch.has_mlp ? arch.mlp_width ?? null : null;
}

const LEDE = "What makes one MLP neuron fire: the passages of the training text that excite it most, and what it adds to the scores.";

export function Neurons(props: NeuronsProps) {
  const { run, inputs } = props;
  const step = inputs.step;
  const client = useQueryClient();
  const statusOptions = neuronsStatusQuery(run.id, step);
  const status = useQuery({
    ...statusOptions,
    refetchInterval: (query) => (query.state.data?.state === "building" || query.state.data?.state === "stopping" ? STATUS_POLL_MS : false),
  });
  const writeStatus = (answer: NeuronsStatus, target: { runId: string; step: number }) =>
    client.setQueryData(neuronsStatusQuery(target.runId, target.step).queryKey, answer);
  const target = { runId: run.id, step };
  const build = useMutation({
    mutationFn: (at: typeof target) => buildNeurons(at.runId, at.step),
    onSuccess: writeStatus,
  });
  const stop = useMutation({
    mutationFn: (at: typeof target) => stopNeurons(at.runId, at.step),
    onSuccess: writeStatus,
  });

  const datasetId = run.config.dataset_id;
  const tokeniserId = run.config.tokeniser_id;
  const patch = (change: (old: NeuronsStatus) => NeuronsStatus | undefined) =>
    client.setQueryData<NeuronsStatus>(statusOptions.queryKey, (old) => (old ? (change(old) ?? old) : old));
  useLiveEvents(
    (event) => {
      if (event.type === "encoding.progress") {
        // Not named by run: the build of this run waits on its dataset and tokeniser's training split.
        if (event.dataset_id !== datasetId || event.tokeniser_id !== tokeniserId || event.split !== "train") return;
        patch((old) => (old.state === "building" && old.phase === "preparing" ? { ...old, done: event.done, total: event.total } : undefined));
        return;
      }
      if (event.type !== "neurons.progress" && event.type !== "neurons.ready" && event.type !== "neurons.failed" && event.type !== "neurons.stopped") return;
      if (event.run_id !== run.id || event.step !== step) return;
      if (event.type === "neurons.progress") {
        patch((old) => old.state === "stopping" ? old : { ...old, state: "building", phase: "scanning", done: event.done, total: event.total, windows: event.total });
      } else {
        void client.invalidateQueries({ queryKey: statusOptions.queryKey, exact: true });
      }
    },
    { onResync: () => void client.invalidateQueries({ queryKey: statusOptions.queryKey, exact: true }) },
  );

  let content;
  if (status.isPending) content = <Loading label="Asking whether this checkpoint's neurons have been indexed" />;
  else if (status.isError) content = <ErrorState error={status.error} retry={() => void status.refetch()} />;
  else if (status.data.state === "ready") content = <NeuronPicker {...props} status={status.data} />;
  else if (status.data.state === "stopping") content = <Loading label="Stopping the index build after the current operation" />;
  else if (status.data.state === "building") content = (
    <>
      <Building status={status.data} />
      <Explained action="explore.neurons.stop">
        {control => <button {...control} className="button" type="button" disabled={stop.isPending} onClick={() => stop.mutate(target)}>Stop building</button>}
      </Explained>
      {stop.isError ? <ErrorState error={stop.error} /> : null}
    </>
  );
  else
    content = (
      <div className="neurons__start">
        <p className="explore-panel__text">
          This saved step has no neuron index yet (an index written by an earlier version of the lab is not used, so it needs building again). Building one reads up to 2,000 passages of the run's training text through the model and keeps, for every neuron,
          the passages that make it fire most. The scan runs in the background, and the lab keeps the result for this saved step.
        </p>
        {status.data.error ? (
          <div className="neurons__failed">
            <p className="explore-panel__subtitle">The last build of this index did not finish</p>
            <ErrorState error={new ApiError({ status: 0, ...status.data.error })} />
          </div>
        ) : null}
        <Explained action="explore.neurons.build">
          {control => <button {...control} type="button" className="button button--primary" onClick={() => build.mutate(target)} disabled={build.isPending}>
            {build.isPending ? "Starting…" : status.data.error ? "Build the index again" : "Build the index"}
          </button>}
        </Explained>
        {build.isError ? <ErrorState error={build.error} /> : null}
      </div>
    );

  return (
    <Panel section="neurons" title="Neurons" lede={LEDE} topics={["neurons"]}>
      <ContextHelp term="the neuron index">
        <p>Use the index to see how often a neuron fired across sampled training passages and which passages activated it most. The lab keeps a separate index for each indexed saved step.</p>
        <p>The Python example follows the chosen prompt token through one layer. If you choose a neuron, it also prints that neuron's estimated effect on token scores.</p>
        <Link to={guideHref("docs/concepts/neurons.md", "read-the-neuron-index")}>Read the neuron index guide</Link>
      </ContextHelp>
      {content}
      <p className="note neurons__honest">{TIDY_MEANING}</p>
    </Panel>
  );
}

function Building({ status }: { status: NeuronsStatus }) {
  const preparing = status.phase === "preparing";
  const { done, total } = status;
  const known = total > 0;
  const what = preparing ? "Cutting the training text into the run's tokens" : "Reading passages of the training text";
  const unit = preparing ? "characters" : "passages";
  return (
    <div className="neurons__building">
      {/* Only the phase is announced: the counts change many times a second, and the bar carries them. */}
      <p className="explore-panel__subtitle" role="status" aria-live="polite">
        Building the index: step {preparing ? 1 : 2} of 2, {what.charAt(0).toLowerCase() + what.slice(1)}
      </p>
      <span className="progress">
        <span className="progress__bar" role="progressbar" aria-label={what} aria-valuemin={0} aria-valuemax={known ? total : undefined} aria-valuenow={known ? done : undefined}>
          <span className="progress__fill" style={{ inlineSize: `${known ? Math.min(100, (done / total) * 100) : 0}%` }} />
        </span>
        <span className="progress__text" aria-hidden="true">{known ? `${formatCount(done)} of ${formatCount(total)} ${unit}` : "starting…"}</span>
      </span>
      <p className="explore-panel__note">
        {preparing
          ? "The tokens are kept, so this happens once per dataset and tokeniser; a run trained on text that is already cut skips it."
          : "Each passage goes through the whole model once, and every neuron's strongest passages so far are kept."}{" "}
        It carries on if you leave this page. You can stop this checkpoint’s build after its current operation.
      </p>
    </div>
  );
}

function IndexedLayer({ runId, step, layer, selected, choose }: {
  runId: string; step: number; layer: number; selected?: number; choose: (unit: number) => void;
}) {
  const listing = useQuery(neuronLayerQuery(runId, step, layer));
  const [order, setOrder] = useState("descending");
  const rows = useMemo(() => [...(listing.data?.neurons ?? [])].sort((a, b) =>
    (order === "ascending" ? a.fires - b.fires : b.fires - a.fires) || a.neuron - b.neuron
  ), [listing.data, order]);
  if (listing.isPending) return <Loading label="Reading the indexed firing rates" />;
  if (listing.isError) return <ErrorState error={listing.error} retry={() => void listing.refetch()} />;
  if (rows.length === 0) return <p className="note">The index contains no neurons in this layer.</p>;
  return (
    <div className="neurons__rates">
      <Explained id="explore.neurons.order">
        {control => <label className="field">
          <span className="field__label">Order by firing rate</span>
          <select {...control} className="field__input" value={order} onChange={event => setOrder(event.target.value)}>
            <option value="descending">Highest first</option><option value="ascending">Lowest first</option>
          </select>
        </label>}
      </Explained>
      <Explained id="explore.neurons.list">
        {control => <label className="field">
        <span className="field__label">All neurons in the chosen layer</span>
        <span className="field__help" aria-hidden="true" id={`${control["aria-describedby"]}-layer`}>Layer {layer}</span>
        <select {...control} aria-describedby={`${control["aria-describedby"]} ${control["aria-describedby"]}-layer`} className="field__input" size={6} value={selected ?? ""} onChange={event => choose(Number(event.target.value))}>
          {rows.map(row => <option key={row.neuron} value={row.neuron}>
            Neuron {row.neuron} · {formatRate(row.firing_rate)} ({formatCount(row.fires)} of {formatCount(listing.data.tokens)})
          </option>)}
        </select>
      </label>}
      </Explained>
      <p className="explore-panel__note">The firing rate counts positions with a positive activation among the sampled training passages.
        Choose a neuron to open its passages and effects.</p>
    </div>
  );
}

interface Chosen {
  layer: number;
  neuron: number;
}

function NeuronPicker({ inputs, position, result, arch, onOpenWalkthrough, status, params, update }: NeuronsProps & { status: NeuronsStatus }) {
  const layerId = useId();
  const numberId = useId();
  const numberHelpId = useId();
  const width = neuronsPerLayer(arch);
  const [typed, setTyped] = useState("");
  const shownLayer = Math.min(params.nlayer ?? 0, Math.max(0, arch.n_layer - 1));
  // The neuron in the address, if this layer has it.
  const chosen = params.neuron !== null && (width === null || params.neuron < width) ? { layer: shownLayer, neuron: params.neuron } : null;
  const choose = (neuron: number) => update({ nlayer: shownLayer, neuron }, true);
  const active = useQuery(activeNeuronsQuery(inputs, position, shownLayer, true));
  // With none chosen, the one most active here.
  const top = active.data?.neurons[0]?.neuron;
  const open: Chosen | null = chosen ?? (top !== undefined ? { layer: shownLayer, neuron: top } : null);
  const token = result.tokens[position];
  const typedValue = Number(typed);
  const typedValid = typed.trim() !== "" && Number.isInteger(typedValue) && typedValue >= 0 && (width === null || typedValue < width);

  const jump = (event: FormEvent) => {
    event.preventDefault();
    if (typedValid) choose(typedValue);
  };

  return (
    <div className="neurons">
      <p className="explore-panel__note">
        The index read {formatCount(status.windows)} passages of {formatCount(status.window_tokens ?? 0)} tokens of the training text.
        {status.window_note ? ` ${status.window_note}` : ""}
      </p>
      <div className="neurons__controls">
        <Explained id="explore.neurons.layer">
          {control => <label className="field" htmlFor={layerId}>
          <span className="field__label">Layer</span>
          <select
            {...control}
            id={layerId}
            className="field__input"
            value={shownLayer}
            onChange={(event) => update({ nlayer: Number(event.target.value), neuron: null }, true)}
          >
            {Array.from({ length: arch.n_layer }, (_, index) => (
              <option key={index} value={index}>
                Layer {index}
              </option>
            ))}
          </select>
        </label>}
        </Explained>
        <form className="neurons__jump" onSubmit={jump}>
          <Explained id="explore.neurons.number">
            {control => <label className="field" htmlFor={numberId}>
            <span className="field__label">Neuron number</span>
            <input
              {...control}
              id={numberId}
              className="field__input field__input--mono field__input--short"
              inputMode="numeric"
              value={typed}
              aria-describedby={`${control["aria-describedby"]} ${numberHelpId}`}
              aria-invalid={typed.trim() !== "" && !typedValid}
              onChange={(event) => setTyped(event.target.value)}
              placeholder={open ? String(open.neuron) : "0"}
            />
          </label>}
          </Explained>
          <Explained action="explore.neurons.open">
            {control => <button {...control} type="submit" className="button" disabled={!typedValid}>
              Open
            </button>}
          </Explained>
          {open ? (
            <>
              <button type="button" className="button button--small" data-no-explain="navigation" disabled={open.neuron === 0} onClick={() => choose(open.neuron - 1)}>
                Previous neuron
              </button>
              <button type="button" className="button button--small" data-no-explain="navigation" disabled={width !== null && open.neuron >= width - 1} onClick={() => choose(open.neuron + 1)}>
                Next neuron
              </button>
            </>
          ) : null}
          <span className="field__help neurons__help" id={numberHelpId}>
            {width === null
              ? "Neurons and layers are numbered from 0, as the server counts them."
              : `Each layer's ${formatCount(width)} neurons are numbered 0 to ${formatCount(width - 1)}, and layers from 0, as the server counts them.`}
          </span>
        </form>
      </div>

      <IndexedLayer runId={inputs.runId} step={inputs.step} layer={shownLayer} selected={open?.neuron} choose={choose} />
      <div className="neurons__layout">
        <section className="neurons__active">
          <h3 className="explore-panel__subtitle">
            Most active at token {position}
            {token ? (
              <>
                , <code>{exactText(token.text)}</code>
              </>
            ) : null}
          </h3>
          {active.isPending ? (
            <Loading label="Finding the neurons most active at this token" />
          ) : active.isError ? (
            <ErrorState error={active.error} retry={() => void active.refetch()} />
          ) : (
            <TableScroll label={`Neurons of layer ${shownLayer} most active at the chosen token`}>
              <table className="data-table neurons__table">
                <caption className="visually-hidden">Neurons of layer {shownLayer} most active at the chosen token, most active first</caption>
                <thead>
                  <tr>
                    <th scope="col">Neuron</th>
                    <th scope="col" className="data-table__num">
                      Activation here
                    </th>
                    <th scope="col" className="data-table__num">
                      Fires at
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {active.data.neurons.map((one) => {
                    const here = open?.neuron === one.neuron;
                    return (
                      <tr key={one.neuron} className={here ? "neurons__row--open" : undefined}>
                        <td>
                          <button
                            type="button"
                            className="button button--small neurons__pick"
                            data-no-explain="selection"
                            aria-pressed={here}
                            onClick={() => choose(one.neuron)}
                          >
                            Neuron {one.neuron}
                          </button>
                        </td>
                        <td className="data-table__num">{formatActivation(one.activation)}</td>
                        <td className="data-table__num">{one.firing_rate === null ? "–" : formatRate(one.firing_rate)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </TableScroll>
          )}
          <p className="explore-panel__note">
            "Fires at" is the share of every position read where the neuron was above 0: one active here but rare overall tells you more about this token. Choose
            another token in the prompt to see others.
          </p>
        </section>
        <div className="neurons__detail">
          {open ? (
            <NeuronDetail runId={inputs.runId} step={inputs.step} layer={open.layer} neuron={open.neuron} onOpenWalkthrough={onOpenWalkthrough} />
          ) : (
            <p className="explore-panel__note">Choose a neuron to see what makes it fire.</p>
          )}
        </div>
      </div>
      <ReproduceThis label="Reproduce prompt activations in Python" name="neuron" request={snippetPrompt(inputs, result.tokens, { position, layer: shownLayer, neuron: open?.neuron ?? null })} />
    </div>
  );
}

interface DetailProps {
  runId: string;
  step: number;
  layer: number;
  neuron: number;
  onOpenWalkthrough?: (layer: number) => void;
}

function NeuronDetail({ runId, step, layer, neuron, onOpenWalkthrough }: DetailProps) {
  const query = useQuery(neuronQuery(runId, step, layer, neuron));
  const heading = (
    <h3 className="explore-panel__subtitle">
      Layer {layer}, neuron {neuron}
    </h3>
  );
  if (query.isPending)
    return (
      <section className="neuron" aria-label={`Layer ${layer}, neuron ${neuron}`}>
        {heading}
        <Loading label="Reading the neuron's passages" />
      </section>
    );
  if (query.isError)
    return (
      <section className="neuron" aria-label={`Layer ${layer}, neuron ${neuron}`}>
        {heading}
        <ErrorState error={query.error} retry={() => void query.refetch()} />
      </section>
    );
  const data = query.data;
  const read = data.windows * (data.window_tokens ?? 0);
  return (
    <section className="neuron" aria-label={`Layer ${layer}, neuron ${neuron}`}>
      {heading}
      <dl className="facts">
        <div>
          <dt>Fires at</dt>
          <dd className="num">
            {formatRate(data.firing_rate)} of {formatCount(read)} positions
          </dd>
        </div>
        {data.examples[0] ? (
          <div>
            <dt>Highest activation</dt>
            <dd className="num">{formatActivation(data.examples[0].activation)}</dd>
          </div>
        ) : null}
      </dl>
      {data.never_fired ? (
        <p className="note">
          This neuron never fired in the {formatCount(data.windows)} passages read: its activation was never above 0. The index counts only positive activations as firing. Negative activations still contribute to the MLP output.
        </p>
      ) : (
        <Passages data={data} />
      )}
      <Effects raises={data.raises} lowers={data.lowers} note={data.effect_note} />
      {onOpenWalkthrough ? (
        <p>
          <button type="button" className="button button--small" data-no-explain="navigation" onClick={() => onOpenWalkthrough(layer)}>
            See block {layer}'s MLP in the walkthrough
          </button>
        </p>
      ) : null}
    </section>
  );
}

function Passages({ data }: { data: NeuronResult }) {
  const [whole, setWhole] = useState<Set<number>>(new Set());
  const top = Math.max(...data.examples.map((example) => example.activation), 0) || 1;
  return (
    <section className="neuron__passages">
      <h4 className="neuron__subheading">The {data.examples.length} passages that make it fire most</h4>
      <HeatLegend domain={[0, top]} format={formatActivation} caption="activation, stronger colour for more; at or below 0 takes the lowest step" />
      <p className="explore-panel__note">
        {data.precision === "half"
          ? "Passage activations are stored at half precision."
          : "The index switched to 32-bit storage to keep large activations finite. Earlier rows may have half-precision rounding."} Peaks are stored separately at 32-bit precision. Hover or
        focus a token for its value.
      </p>
      <ol className="neuron__list">
        {data.examples.map((example, index) => {
          const all = whole.has(index);
          const start = all ? 0 : Math.max(0, example.position - BEFORE_PEAK);
          const end = all ? example.tokens.length : Math.min(example.tokens.length, example.position + AFTER_PEAK + 1);
          const peak = example.tokens[example.position];
          const shades = activationShades(example, top);
          return (
            <li key={index} className="neuron__passage">
              <p className="neuron__caption">
                Peak <span className="num">{formatActivation(example.activation)}</span> at <code>{exactText(peak?.text ?? "")}</code>, token {partNumber(example.position)} of {positionRange(example.tokens.length)}
                <button
                  type="button"
                  className="button button--small"
                  aria-expanded={all}
                  onClick={() =>
                    setWhole((set) => {
                      const next = new Set(set);
                      if (all) next.delete(index);
                      else next.add(index);
                      return next;
                    })
                  }
                >
                  {all ? "Around the peak only" : "The whole passage"}
                </button>
              </p>
              <TokenStrip
                tokens={example.tokens.slice(start, end)}
                shades={shades.slice(start, end)}
                selected={example.position - start}
                showIds={false}
                label={`Passage ${index + 1}, shaded by the neuron's activation`}
              />
            </li>
          );
        })}
      </ol>
    </section>
  );
}

function EffectTable({ caption, items }: { caption: string; items: NeuronEffect[] }) {
  return (
    <TableScroll label={caption}>
      <table className="data-table">
        <caption className="neuron__subheading">{caption}</caption>
        <thead>
          <tr>
            <th scope="col">Token</th>
            <th scope="col" className="data-table__num">
              Projected score per unit
            </th>
          </tr>
        </thead>
        <tbody>
          {items.length === 0 ? <tr><td colSpan={2}>No tokens with this sign.</td></tr> : null}
          {items.map((item) => (
            <tr key={item.id}>
              <td className="data-table__mono">{exactText(item.text)}</td>
              <td className="data-table__num">{item.logit > 0 ? "+" : "−"}{Math.abs(item.logit) < 0.001 ? formatValue(Math.abs(item.logit)) : decimals.format(Math.abs(item.logit))}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </TableScroll>
  );
}

function Effects({ raises, lowers, note }: { raises: NeuronEffect[]; lowers: NeuronEffect[]; note: string }) {
  return (
    <section className="neuron__effects">
      <h4 className="neuron__subheading">Projecting one unit of activation onto token scores</h4>
      <div className="neuron__effect-tables">
        <EffectTable caption="Largest positive projections" items={raises} />
        <EffectTable caption="Most negative projections" items={lowers} />
      </div>
      <p className="explore-panel__note">{note}</p>
    </section>
  );
}
