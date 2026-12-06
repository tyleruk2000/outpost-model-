/**
 * The inference view: generation drawn as the loop it is, for the step chosen in
 * Step through.
 *
 * - A diagram of one turn (tokens in, forward pass, probabilities, pick, append),
 *   with that step's real numbers on it, lit up stage by stage when a step arrives.
 * - A row of cells, one per position the model read, coloured by whether it was
 *   computed this step or its keys and values were reused from the cache
 *   (`computed_positions` and `reused_positions`), and what happens past the context.
 * - The cache switch, which the step-through's requests follow.
 * - A race: the same prompt, seed and length with the cache and without, timed step
 *   by step, with whether the two texts came out the same.
 */

import { Explained } from "../../components/ControlHelp";
import { useEffect, useLayoutEffect, useId, useRef, useState } from "react";
import type { GenStep } from "../../api/types";
import { formatCount } from "../../components/format";
import { describedBy, FieldProblem, useLimitedNumber } from "../../components/GenerationSettings";
import type { GenerationLimits } from "../../api/limits";
import { WithLimits } from "../../components/WithLimits";
import { LineChart } from "../../components/LineChart";
import { ErrorState } from "../../components/StateViews";
import { exactText, visibleText } from "../../components/TokenStrip";
import { formatPercent } from "./odds";
import { generate } from "./queries";


/** What a request for steps is asked with, apart from the text, the length and the cache. */
export interface SamplingSettings {
  consent: { blocked: boolean; confirmed: boolean };
  runId: string;
  step: number;
  temperature: number;
  topK: number | null;
  seed: number;
}

/** The first step index whose input is longer than the context, for a prompt of `promptLength` tokens. */
export function firstPastContext(promptLength: number, blockSize: number): number {
  return Math.max(0, blockSize - promptLength + 1);
}

const short = (text: string, length = 10) => {
  const shown = visibleText(text) || "∅";
  return shown.length > length ? `${shown.slice(0, length - 1)}…` : shown;
};

interface LoopDiagramProps {
  step: GenStep | null;
  /** Tokens in the text before this step. */
  before: number;
  blockSize: number;
  pastContext: boolean;
}

/** One turn of the loop, as boxes and arrows, with the step's numbers in them. */
function LoopDiagram({ step, before, blockSize, pastContext }: LoopDiagramProps) {
  const read = step ? step.computed_positions + step.reused_positions : Math.min(before, blockSize);
  const top = step?.candidates.slice(0, 3) ?? [];
  const picked = step ? step.candidates.find((candidate) => candidate.id === step.token.id) : undefined;
  const nodes: { title: string; lines: string[] }[] = [
    { title: "Tokens in", lines: step ? [`${formatCount(read)} tokens`, pastContext ? `last ${formatCount(blockSize)} only` : "the text so far"] : ["the text so far"] },
    {
      title: "Forward pass",
      lines: step ? [`${formatCount(step.computed_positions)} computed`, `${formatCount(step.reused_positions)} reused`] : ["every block"],
    },
    { title: "Probabilities", lines: step ? top.map((candidate) => `${short(candidate.text, 6)} ${formatPercent(candidate.prob)}`) : ["one per token"] },
    { title: "Pick", lines: step ? [short(step.token.text), picked ? formatPercent(picked.prob) : "forced"] : ["one at random"] },
    { title: "Append", lines: step ? [`${formatCount(before + 1)} tokens`, "then again"] : ["and repeat"] },
  ];
  const W = 132;
  const GAP = 26;
  const H = 84;
  const width = nodes.length * W + (nodes.length - 1) * GAP;
  const height = H + 40;
  const live = step ? `${step.index}:${step.token.id}:${step.ms}` : "idle";
  const description = step
    ? `Step ${step.index + 1}: ${formatCount(read)} tokens in; ${formatCount(step.computed_positions)} positions computed and ${formatCount(step.reused_positions)} reused; the likeliest were ${top
        .map((candidate) => `${exactText(candidate.text)} ${formatPercent(candidate.prob)}`)
        .join(", ")}; ${exactText(step.token.text)} was picked and appended, making ${formatCount(before + 1)} tokens.`
    : "The loop: the tokens so far go in, the forward pass makes one probability per token, one token is picked and appended, and it repeats.";

  return (
    <figure className="loop">
      <svg className="loop__svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={description}>
        <defs>
          <marker id="loop-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
            <path d="M0,0 L8,4 L0,8 z" className="loop__arrowhead" />
          </marker>
        </defs>
        <g key={live} className={step ? "loop__nodes loop__nodes--live" : "loop__nodes"}>
          {nodes.map((node, index) => {
            const x = index * (W + GAP);
            return (
              <g key={node.title} className={index === 3 ? "loop__node loop__node--pick" : "loop__node"}>
                <rect x={x} y={0} width={W} height={H} rx={4} className="loop__box" style={{ animationDelay: `${index * 140}ms` }} />
                <text x={x + W / 2} y={22} className="loop__title">
                  {node.title}
                </text>
                {node.lines.map((line, at) => (
                  <text key={at} x={x + W / 2} y={42 + at * 16} className="loop__line">
                    {line}
                  </text>
                ))}
                {index > 0 ? <line x1={x - GAP + 2} y1={H / 2} x2={x - 3} y2={H / 2} className="loop__arrow" markerEnd="url(#loop-arrow)" /> : null}
              </g>
            );
          })}
        </g>
        <path d={`M ${width - W / 2} ${H + 2} V ${H + 24} H ${W / 2} V ${H + 5}`} className="loop__arrow loop__arrow--back" markerEnd="url(#loop-arrow)" />
        <text x={width / 2} y={H + 20} className="loop__line loop__line--back">
          repeat with one more token
        </text>
      </svg>
    </figure>
  );
}

interface PositionCellsProps {
  step: GenStep;
  /** Tokens in the text before this step: the ids the request read. */
  before: number;
  blockSize: number;
  pastContext: boolean;
  /** Whether the step was asked for with the cache. */
  cacheAsked: boolean;
  previousUsed: boolean;
  causal?: boolean;
  positions?: boolean;
  /** Whether it was the first step of its request, so no cache had been built up yet. */
  firstOfRequest: boolean;
}

/** One cell per position read this step: computed, or reused from the cache. */
function PositionCells({ step, before, blockSize, pastContext, cacheAsked, previousUsed, causal, positions, firstOfRequest }: PositionCellsProps) {
  const computed = step.computed_positions;
  const reused = step.reused_positions;
  const count = computed + reused;
  const dropped = Math.max(0, before - count);
  const label = `Step ${step.index + 1}: ${formatCount(computed)} ${computed === 1 ? "position" : "positions"} computed, ${
    reused > 0 ? `${formatCount(reused)} reused from the cache` : "none reused"
  }`;
  let said: string;
  if (step.cache_used && reused > 0) {
    said = `Only the newest token ran through the model; the keys and values of the ${formatCount(reused)} before it, in every layer, came from the cache.`;
  } else if (step.cache_used) {
    said =
      "The cache is empty at the start of a request, so the whole text was computed, and its keys and values went into the cache. Each Next token is a request of its own; Run 20 and the race keep the cache from one step to the next.";
  } else if (causal === false) {
    said = "This checkpoint has no causal mask. Adding a token can change earlier attention outputs, so the sampler recomputes the whole window.";
  } else if (pastContext) {
    const shift = positions === false
      ? "This checkpoint has no position embeddings. Dropping the earliest token can still change what later layers receive."
      : positions === true
        ? "Retained tokens now use earlier position embeddings, and the oldest token has left the window."
        : "The oldest token has left the window.";
    const start = cacheAsked ? "This step is past the context" : "The cache is off, and this step is past the context";
    said = `${start}. The model computed the last ${formatCount(blockSize)} of ${formatCount(before)} tokens. ${shift}`;
    if (firstOfRequest) said += " It was the first step of its request, so there was no cache yet.";
    else if (previousUsed) said += " So the cache was dropped and the whole window was computed again.";
  } else {
    said = "This step ran without the cache. The model computed every position in its input.";
  }
  return (
    <div className="cells">
      <div className="cells__row">
        {dropped > 0 ? <span className="cells__dropped">{formatCount(dropped)} earlier dropped</span> : null}
        <svg className="cells__svg" viewBox={`0 0 ${Math.max(1, count)} 1`} preserveAspectRatio="none" role="img" aria-label={label}>
          {Array.from({ length: count }, (_, index) => (
            <rect
              key={index}
              x={index + 0.06}
              y={0}
              width={count > 64 ? 1 : 0.88}
              height={1}
              className={index < reused ? "cells__cell cells__cell--reused" : "cells__cell cells__cell--computed"}
            />
          ))}
        </svg>
      </div>
      <p className="cells__legend">
        <span className="cells__key">
          <span className="cells__swatch cells__swatch--computed" aria-hidden="true" />
          computed this step <span className="num">{formatCount(computed)}</span>
        </span>
        <span className="cells__key">
          <span className="cells__swatch cells__swatch--reused" aria-hidden="true" />
          reused from the cache <span className="num">{formatCount(reused)}</span>
        </span>
      </p>
      <p className="explore-panel__note">{said}</p>
    </div>
  );
}

interface Lap {
  ms: number[];
  ids: number[];
  text: string | null;
  computed: number;
  reused: number;
  used: boolean;
}

const speeds = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 1 });
const millis = (value: number) => `${speeds.format(value)} ms`;

/** What the race found, in words: the times, the speed-up, and whether the texts agree. */
export function describeRace(on: Lap, off: Lap): { times: string; verdict: "Identical" | "Different"; detail: string } {
  const sum = (lap: Lap) => lap.ms.reduce((total, ms) => total + ms, 0);
  const onTotal = sum(on);
  const offTotal = sum(off);
  const measured = (lap: Lap) => `${formatCount(lap.computed)} positions computed, ${formatCount(lap.reused)} reused`;
  let times = `First lap: ${millis(onTotal)}, ${measured(on)}. Second lap: ${millis(offTotal)}, ${measured(off)}.`;
  if (!on.used && !off.used) times += " Neither lap used the cache.";
  else if (on.reused === 0 && off.reused === 0) times += " Neither lap reused any positions.";
  else if (on.reused > 0 && !off.used && onTotal > 0 && offTotal > 0) {
    if (offTotal >= onTotal) times += ` The lap with reuse was ${speeds.format(offTotal / onTotal)} times as fast.`;
    else times += ` The lap without reuse was ${speeds.format(onTotal / offTotal)} times as fast.`;
  }
  // The same tokens, one for one (and, as a check, the same text decoded from them).
  const sameIds = on.ids.length === off.ids.length && on.ids.every((id, index) => id === off.ids[index]);
  if (sameIds && on.text === off.text) return { times, verdict: "Identical", detail: "both ways wrote the same tokens." };
  const part = on.ids.findIndex((id, index) => id !== off.ids[index]);
  const where = part >= 0 ? ` from step ${part + 1}` : "";
  return {
    times,
    verdict: "Different",
    detail: `the two texts part${where}.`,
  };
}

interface RaceProps {
  causal?: boolean;
  settings: SamplingSettings;
  /** The prompt's token ids, every one of them. */
  promptIds: number[];
  blockSize: number;
  /** Step through is waiting for a step: the race waits too. */
  stepping: boolean;
  /** Step through's sampling settings hold a value the server refuses: the race waits too. */
  held: boolean;
  onRacing: (racing: boolean) => void;
  /** The server's limits for the lab's GPT. */
  gpt: GenerationLimits;
}

/** What a race's result depends on, so a result for other settings can be marked. */
function raceKey(settings: SamplingSettings, promptIds: number[], length: number): string {
  return JSON.stringify([settings.runId, settings.step, settings.temperature, settings.topK, settings.seed, promptIds, length]);
}

/** The same prompt, seed and length run twice, cache on then cache off, with each step's time. */
function Race({ causal, settings, promptIds, blockSize, stepping, held, onRacing, gpt }: RaceProps) {
  const [length, setLength] = useState(20);
  const maxNewTokens = Number(gpt.max_new_tokens.maximum);
  const lengthField = useLimitedNumber(length, setLength, gpt.max_new_tokens, { name: "number of tokens to write" });
  const waiting = held || lengthField.problem !== null;
  const [laps, setLaps] = useState<{ on: Lap; off: Lap; key: string } | null>(null);
  const [running, setRunning] = useState<"on" | "off" | null>(null);
  const [error, setError] = useState<unknown>(null);
  const controller = useRef<AbortController | null>(null);
  useLayoutEffect(() => {
    if (settings.consent.blocked) controller.current?.abort();
  }, [settings.consent.blocked]);
  const lengthId = useId();
  useEffect(() => () => controller.current?.abort(), []);
  const racing = running !== null;
  useEffect(() => onRacing(racing), [racing, onRacing]);

  const promptLength = promptIds.length;
  const past = firstPastContext(promptLength, blockSize);
  const pastLength = Math.min(maxNewTokens, past + 20);

  const race = async () => {
    if (settings.consent.blocked || controller.current || stepping || waiting) return;
    const control = new AbortController();
    controller.current = control;
    setError(null);
    const newLap = (): Lap => ({ ms: [], ids: [], text: null, computed: 0, reused: 0, used: false });
    const fresh = { on: newLap(), off: newLap(), key: raceKey(settings, promptIds, length) };
    setLaps(fresh);
    try {
      for (const mode of ["on", "off"] as const) {
        if (control.signal.aborted) break;
        setRunning(mode);
        const lap = fresh[mode];
        const done = await generate(
          {
            run_id: settings.runId,
            ...(settings.consent.confirmed ? { confirm_private: true } : {}),
            step: settings.step,
            ids: promptIds,
            max_new_tokens: length,
            temperature: settings.temperature,
            top_k: settings.topK,
            seed: settings.seed,
            use_cache: mode === "on" && causal !== false,
          },
          (step) => {
            lap.computed += step.computed_positions;
            lap.reused += step.reused_positions;
            lap.used ||= step.cache_used;
            lap.ms.push(step.ms);
            lap.ids.push(step.token.id);
            setLaps({ ...fresh, on: { ...fresh.on }, off: { ...fresh.off } });
          },
          control.signal,
        );
        lap.text = done?.text ?? null;
        setLaps({ ...fresh, on: { ...fresh.on }, off: { ...fresh.off } });
      }
    } catch (caught) {
      if (!control.signal.aborted) setError(caught);
    } finally {
      if (controller.current === control) {
        controller.current = null;
        setRunning(null);
      }
    }
  };

  const finished = laps && running === null && laps.on.text !== null && laps.off.text !== null;
  const said = finished ? describeRace(laps.on, laps.off) : null;
  const stale = laps !== null && running === null && laps.key !== raceKey(settings, promptIds, length);
  const points = (lap: Lap) => lap.ms.map((ms, index) => ({ x: index + 1, y: ms }));
  const markers = past < length ? [{ x: past + 1, label: "past the context" }] : [];

  return (
    <div className="race">
      <h3 className="explore-panel__subtitle">{causal === false ? "Time two uncached runs" : "Race: the cache against recomputing"}</h3>
      <p className="explore-panel__note">
        {causal === false
          ? "This checkpoint was trained without a causal mask, so both laps recompute the window."
          : "The first lap requests a cache and the second turns it off. Both use the same prompt and sampling settings."} The model's context is{" "}
        {formatCount(blockSize)} tokens and the prompt has {formatCount(promptLength)}, so {past === 0 ? "every step" : `from step ${formatCount(past + 1)} on, each step`} is past the
        context.
      </p>
      <div className="race__controls">
        <Explained id="explore.race.length">
          {control => <div className="field">
          <label className="field__label" htmlFor={lengthId}>Tokens to write</label>
          <input
            {...control}
            id={lengthId}
            type="number"
            className="field__input field__input--mono field__input--short"
            min={Number(gpt.max_new_tokens.minimum)}
            max={maxNewTokens}
            value={lengthField.text}
            disabled={running !== null}
            aria-invalid={lengthField.problem !== null || undefined}
            aria-describedby={describedBy(control, lengthField.problem && `${lengthId}-problem`)}
            onChange={(event) => lengthField.change(event.target.value)}
          />
          <FieldProblem id={`${lengthId}-problem`} problem={lengthField.problem} />
        </div>}
        </Explained>
        <Explained action="explore.race.past_context">
          {control => <button {...control} type="button" className="button button--small" disabled={running !== null || length === pastLength} onClick={() => setLength(pastLength)}>
            {`Run past the context (${formatCount(pastLength)})`}
          </button>}
        </Explained>
        <Explained action="explore.race.start">
          {control => <button {...control} type="button" className="button button--primary" disabled={settings.consent.blocked || running !== null || stepping || waiting} onClick={() => void race()}>
            {causal === false ? "Time both runs" : "Race: cache on against cache off"}
          </button>}
        </Explained>
        {running !== null ? (
          <Explained action="explore.race.stop">
            {control => <button {...control} type="button" className="button" onClick={() => controller.current?.abort()}>
              Stop the race
            </button>}
          </Explained>
        ) : null}
        <span className="field__help" aria-live="polite">
          {running === "on"
            ? `First lap: step ${formatCount(laps?.on.ms.length ?? 0)} of ${formatCount(length)}…`
            : running === "off"
              ? `Second lap: step ${formatCount(laps?.off.ms.length ?? 0)} of ${formatCount(length)}…`
              : stepping
                ? "The race waits while Step through is asking for a token."
                : held
                  ? "The race waits until the sampling settings above are ones the server takes."
                  : null}
        </span>
      </div>
      {error ? <ErrorState error={error} retry={settings.consent.blocked ? undefined : () => void race()} /> : null}
      {laps && (laps.on.ms.length > 0 || laps.off.ms.length > 0) ? (
        <div className={stale ? "race__result race__result--stale" : "race__result"}>
          {stale ? <p className="note">This race was run with other settings (seed, temperature, top-k or length). Race again to compare these.</p> : null}
          <LineChart
            series={[
              { name: causal === false ? "First lap" : "Cache requested", points: points(laps.on), colour: 1 },
              { name: causal === false ? "Second lap" : "Cache off", points: points(laps.off), colour: 2 },
            ]}
            xLabel="Step"
            yLabel="Milliseconds"
            markers={markers}
            height={200}
            formatY={(value) => `${speeds.format(value)} ms`}
          />
          {said ? (
            <div className="race__said" aria-live="polite">
              <p className="explore-panel__text">{said.times}</p>
              <p className="explore-panel__text">
                <strong>{said.verdict}</strong>: {said.detail}
              </p>
            </div>
          ) : !running ? (
            <p className="explore-panel__note">The race was stopped before both ways had finished.</p>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

export interface InferenceViewProps {
  /** The step to show; null before the first. */
  step: GenStep | null;
  /** Whether that step was asked for with the cache. */
  cacheAsked: boolean;
  previousUsed: boolean;
  causal?: boolean;
  positions?: boolean;
  /** Whether that step was the first of its request (a Next token, or the start of Run 20). */
  firstOfRequest: boolean;
  /** Every token of the prompt: with the steps before it, what each request sends. */
  promptLength: number;
  blockSize: number;
  useCache: boolean;
  onUseCache: (on: boolean) => void;
  settings: SamplingSettings;
  promptIds: number[];
  /** Step through is waiting for a step. */
  stepping: boolean;
  /** Step through's sampling settings hold a value the server refuses: the race waits. */
  held?: boolean;
  onRacing: (racing: boolean) => void;
}

export function InferenceView({ step, cacheAsked, previousUsed, causal, positions, firstOfRequest, promptLength, blockSize, useCache, onUseCache, settings, promptIds, stepping, held = false, onRacing }: InferenceViewProps) {
  const switchId = useId();
  // The ids the step's request read: the prompt's and every step's before it, the
  // same count the server's computed and reused positions add up to when it fits.
  const before = promptLength + (step?.index ?? 0);
  const pastContext = before > blockSize;
  return (
    <div className="inference">
      <div className="section__header">
        <h3 className="explore-panel__subtitle">{step ? `Inside step ${formatCount(step.index + 1)}` : "The loop"}</h3>
        <Explained id="explore.inference.use_cache">
          {control => <label className="cache-switch" htmlFor={switchId}>
            <input {...control} id={switchId} type="checkbox" checked={useCache} disabled={causal === false} onChange={(event) => onUseCache(event.target.checked)} />
            Use the key-value cache
          </label>}
        </Explained>
      </div>
      <LoopDiagram step={step} before={before} blockSize={blockSize} pastContext={pastContext} />
      {step ? (
        <PositionCells step={step} before={before} blockSize={blockSize} pastContext={pastContext} cacheAsked={cacheAsked} firstOfRequest={firstOfRequest} previousUsed={previousUsed} causal={causal} positions={positions} />
      ) : (
        <p className="explore-panel__note">Press Next token to run the loop once and see its numbers here.</p>
      )}
      <WithLimits>{({ generation }) => <Race causal={causal} settings={settings} promptIds={promptIds} blockSize={blockSize}
        stepping={stepping} held={held} onRacing={onRacing} gpt={generation.gpt} />}</WithLimits>
    </div>
  );
}
