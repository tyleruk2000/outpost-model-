/**
 * Step through: the prompt continued one token at a time.
 *
 * "Next token" asks `/api/generate` for one step on the text so far; "Run 20" asks
 * for twenty in one request and shows them as they stream in, and Stop ends it. Each
 * step's candidates are listed, and clicking another one branches: that step is asked
 * for again with the token forced and the steps after it are dropped (Undo puts them
 * back). Choosing a generated token opens every panel above at that point. Under it,
 * the inference view draws the chosen step as a turn of the loop.
 *
 * The text lives here, not in the address, and starts again when the prompt or the
 * checkpoint changes (the screen gives this panel a new key).
 */

import { useEffect, useId, useRef, useState } from "react";
import type { GenStep, InspectResult, Token } from "../../api/types";
import { BarList } from "../../components/BarList";
import { formatCount } from "../../components/format";
import { ErrorState } from "../../components/StateViews";
import { exactText, type TokenMark, TokenStrip, visibleText } from "../../components/TokenStrip";
import { applyStep, type BranchState, branchAt, marksOf, startState, stepSeed, textOf, tokensOf } from "./branching";
import { InferenceView, MAX_NEW_TOKENS } from "./InferenceView";
import { formatPercent } from "./odds";
import { Panel } from "./Panel";
import { generate } from "./queries";

const RUN_LENGTH = 20;
/** The routes' limit (`sampling.py` `MAX_TEMPERATURE`). */
const MAX_TEMPERATURE = 100;
/** The largest seed whose step seeds this page can still count exactly (the server takes up to 2^63 − 1). */
const MAX_SEED = Number.MAX_SAFE_INTEGER - MAX_NEW_TOKENS;

/** A moment of the generated text, for the panels above to show. */
export interface Moment {
  /** The step chosen. */
  step: number;
  /** The prompt and the generated text up to and including that step. */
  text: string;
  /** The prompt's tokens and the generated ones up to that step, with their marks. */
  tokens: Token[];
  marks: Record<number, TokenMark>;
}

export interface StepThroughProps {
  runId: string;
  step: number;
  prompt: string;
  /** The prompt run through the checkpoint: its tokens and the model's shape. */
  promptResult: InspectResult;
  /** The step whose moment the panels show, if any. */
  chosenStep: number | null;
  onChooseMoment: (moment: Moment | null) => void;
}

function precise(prob: number): string {
  if (prob > 0 && prob < 0.0005) return "<0.1%";
  return `${(prob * 100).toFixed(1)}%`;
}

function momentOf(state: BranchState, index: number): Moment {
  const tokens = tokensOf(state).slice(0, state.promptTokens.length + index + 1);
  const all = marksOf(state);
  const marks: Record<number, TokenMark> = {};
  for (const [key, mark] of Object.entries(all)) if (Number(key) < tokens.length) marks[Number(key)] = mark;
  return { step: index, text: textOf(state, index), tokens, marks };
}

export function StepThrough({ runId, step: checkpoint, prompt, promptResult, chosenStep, onChooseMoment }: StepThroughProps) {
  const [state, setState] = useState<BranchState>(() => startState(prompt, promptResult.tokens));
  const [undo, setUndo] = useState<BranchState | null>(null);
  const [busy, setBusy] = useState<"one" | "run" | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [temperature, setTemperature] = useState(1);
  const [topK, setTopK] = useState(0);
  const [seed, setSeed] = useState(0);
  const [useCache, setUseCache] = useState(true);
  const controller = useRef<AbortController | null>(null);
  const ids = { temperature: useId(), topK: useId(), seed: useId() };
  useEffect(() => () => controller.current?.abort(), []);

  const { arch } = promptResult;
  const settings = { runId, step: checkpoint, temperature, topK: topK === 0 ? null : topK, seed };
  const offset = state.promptTokens.length;
  const shownIndex = chosenStep !== null && chosenStep < state.steps.length ? chosenStep : state.steps.length - 1;
  const shown: GenStep | null = state.steps[shownIndex] ?? null;

  /** Ask for `count` steps from step `from` of `base`, with a token forced at the first if given. */
  const request = async (base: BranchState, from: number, count: number, forced?: number) => {
    controller.current?.abort();
    const control = new AbortController();
    controller.current = control;
    setBusy(count === 1 ? "one" : "run");
    setError(null);
    try {
      await generate(
        {
          run_id: runId,
          step: checkpoint,
          text: textOf(base, from - 1),
          max_new_tokens: count,
          temperature,
          top_k: settings.topK,
          seed: stepSeed(seed, from),
          use_cache: useCache,
          ...(forced !== undefined ? { forced: { 0: forced } } : {}),
        },
        (step) => setState((current) => applyStep(current, { ...step, index: from + step.index })),
        control.signal,
      );
    } catch (caught) {
      if (!control.signal.aborted) setError(caught);
    } finally {
      if (controller.current === control) {
        controller.current = null;
        setBusy(null);
      }
    }
  };

  const next = (count: number) => void request(state, state.steps.length, Math.min(count, MAX_NEW_TOKENS));

  const branch = (index: number, tokenId: number) => {
    const current = state.steps[index];
    if (!current || current.token.id === tokenId) return;
    controller.current?.abort();
    const branched = branchAt(state, index, tokenId);
    setUndo(state);
    setState(branched);
    onChooseMoment(null);
    void request(branched, index, 1, tokenId);
  };

  const undoBranch = () => {
    if (!undo) return;
    controller.current?.abort();
    setState(undo);
    setUndo(null);
    onChooseMoment(null);
  };

  const startAgain = () => {
    controller.current?.abort();
    setState(startState(prompt, promptResult.tokens));
    setUndo(null);
    setError(null);
    onChooseMoment(null);
  };

  const choose = (index: number) => {
    if (index < offset) onChooseMoment(null);
    else onChooseMoment(momentOf(state, index - offset));
  };

  const tokens = tokensOf(state);
  const selected = chosenStep !== null && chosenStep < state.steps.length ? offset + chosenStep : undefined;
  const chosenCandidate = shown ? shown.candidates.findIndex((candidate) => candidate.id === shown.token.id) : -1;
  const forcedHere = shown ? state.forced[shown.index] === shown.token.id : false;

  return (
    <Panel
      section="step"
      title="Step through"
      lede="And then one token is picked and the loop runs again: the prompt continued a token at a time, with every step's candidates, so you can take another and see where it leads."
      topics={["generation_loop", "sampling", "kv_cache"]}
    >
      <div className="step-controls">
        <label className="field" htmlFor={ids.temperature}>
          <span className="field__label">Temperature</span>
          <input
            id={ids.temperature}
            type="number"
            className="field__input field__input--mono field__input--short"
            min={0}
            max={MAX_TEMPERATURE}
            step={0.05}
            value={temperature}
            onChange={(event) => {
              const value = Number(event.target.value);
              if (event.target.value !== "" && Number.isFinite(value)) setTemperature(Math.max(0, Math.min(MAX_TEMPERATURE, value)));
            }}
          />
        </label>
        <label className="field" htmlFor={ids.topK}>
          <span className="field__label">Top-k</span>
          <input
            id={ids.topK}
            type="number"
            className="field__input field__input--mono field__input--short"
            min={0}
            max={arch.vocab_size}
            value={topK}
            onChange={(event) => {
              const value = Math.floor(Number(event.target.value));
              setTopK(Number.isFinite(value) && value > 0 ? Math.min(value, arch.vocab_size) : 0);
            }}
          />
        </label>
        <label className="field" htmlFor={ids.seed}>
          <span className="field__label">Seed</span>
          <input
            id={ids.seed}
            type="number"
            className="field__input field__input--mono field__input--short"
            min={0}
            max={MAX_SEED}
            value={seed}
            onChange={(event) => {
              const value = Math.floor(Number(event.target.value));
              setSeed(Number.isFinite(value) ? Math.max(0, Math.min(MAX_SEED, value)) : 0);
            }}
          />
        </label>
        <div className="step-controls__actions">
          <button type="button" className="button button--primary" disabled={busy !== null} onClick={() => next(1)}>
            Next token
          </button>
          <button type="button" className="button" disabled={busy !== null} onClick={() => next(RUN_LENGTH)}>
            Run {RUN_LENGTH}
          </button>
          {busy !== null ? (
            <button type="button" className="button" onClick={() => controller.current?.abort()}>
              Stop
            </button>
          ) : null}
          <button type="button" className="button button--small" disabled={undo === null} onClick={undoBranch}>
            Undo the branch
          </button>
          <button type="button" className="button button--small" disabled={state.steps.length === 0 && busy === null} onClick={startAgain}>
            Start again
          </button>
        </div>
        <span className="field__help step-controls__help" aria-live="polite">
          {busy === "run"
            ? `Writing: ${formatCount(state.steps.length)} tokens so far…`
            : busy === "one"
              ? "Asking for the next token…"
              : `Step i is drawn with seed + i (now ${formatCount(stepSeed(seed, state.steps.length))} for step ${formatCount(state.steps.length + 1)}), so the same steps give the same text.`}
        </span>
      </div>

      {error ? <ErrorState error={error} /> : null}

      <div className="step-strip">
        <TokenStrip tokens={tokens} marks={marksOf(state)} selected={selected} onSelect={choose} label="The text so far" />
        <p className="explore-panel__note">
          {state.steps.length === 0
            ? "Only the prompt so far. Next token adds one."
            : `${formatCount(state.steps.length)} ${state.steps.length === 1 ? "token" : "tokens"} generated after the prompt's ${formatCount(offset)}. Choose a generated token to see every panel above at that point; choose a token of the prompt to go back to the prompt.`}
        </p>
      </div>

      {shown ? (
        <div className="step-candidates">
          <h3 className="explore-panel__subtitle">
            Step {formatCount(shown.index + 1)}: <code>{exactText(shown.token.text)}</code>
            {forcedHere ? " (chosen by you)" : chosenCandidate >= 0 ? `, drawn at ${formatPercent(shown.candidates[chosenCandidate]?.prob ?? 0)}` : ""}
          </h3>
          <p className="explore-panel__note">The 20 likeliest tokens at this step, with the probabilities it drew from. Click another to branch the text from here.</p>
          <BarList
            items={shown.candidates.map((candidate) => ({ key: candidate.id, label: visibleText(candidate.text) || "∅", value: candidate.prob }))}
            label={`Candidates at step ${shown.index + 1}`}
            max={shown.candidates[0]?.prob ?? 1}
            format={precise}
            selected={chosenCandidate >= 0 ? chosenCandidate : undefined}
            onSelect={(index) => {
              const candidate = shown.candidates[index];
              if (candidate) branch(shown.index, candidate.id);
            }}
          />
        </div>
      ) : null}

      <InferenceView
        step={shown}
        promptLength={offset}
        promptTruncated={promptResult.truncated}
        blockSize={arch.block_size}
        useCache={useCache}
        onUseCache={setUseCache}
        settings={settings}
        prompt={prompt}
      />
    </Panel>
  );
}
