import type { GenerateRequest } from "../../api/types";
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
 * With parts of the model switched off (`ablation`), every step is written by the
 * damaged model, which the server runs without the key-value cache.
 *
 * The text lives here, not in the address, and starts again when the prompt, the
 * checkpoint or what is switched off changes (the screen gives this panel a new key).
 */

import { Explained } from "../../components/ControlHelp";
import { type ReactNode, useEffect, useLayoutEffect, useRef, useState } from "react";
import type { AblationRequest, ArchInfo, Token } from "../../api/types";
import type { ExplainTopic } from "../../content/explain";
import { BarList } from "../../components/BarList";
import { ReproduceThis } from "../../components/ReproduceThis";
import { formatCount, formatProbability } from "../../components/format";
import { GenerationSettings } from "../../components/GenerationSettings";
import { useLimits } from "../../api/limits";
import { WithLimits } from "../../components/WithLimits";
import { ErrorState } from "../../components/StateViews";
import { exactText, type TokenMark, TokenStrip, visibleText } from "../../components/TokenStrip";
import { applyStep, type BranchState, branchAt, idsOf, marksOf, startState, stepSeed, textOf, tokensOf } from "./branching";
import { InferenceView } from "./InferenceView";
import { formatPercent } from "./odds";
import { Panel } from "./Panel";
import { generate } from "./queries";

const RUN_LENGTH = 20;
/** The largest seed whose step seeds this page can still count exactly (the server takes up to 2^63 − 1). */
function seedCeiling(room: number) {
  return { value: Number.MAX_SAFE_INTEGER - room, reason: "step i uses seed + i, and the page must count on from it exactly." };
}

export const STEP_LEDE =
  "And then one token is picked and the loop runs again: the prompt continued a token at a time, with every step's candidates, so you can take another and see where it leads.";
export const STEP_TOPICS: ExplainTopic[] = ["generation_loop", "sampling", "kv_cache"];

/** A moment of the generated text, for the panels above to show. */
export interface Moment {
  /** The step chosen. */
  step: number;
  /** The prompt and the generated text up to and including that step, as text (for reading, and for another tokeniser). */
  text: string;
  /** The same as token ids: exactly what the model generated from, which is what the panels are given. */
  ids: number[];
  /** The prompt's tokens and the generated ones up to that step, with their marks. */
  tokens: Token[];
  marks: Record<number, TokenMark>;
}

export interface StepThroughProps {
  consent: { blocked: boolean; confirmed: boolean; notice: ReactNode };
  runId: string;
  step: number;
  prompt: string;
  /** The prompt run through the checkpoint: the model's shape. */
  arch: ArchInfo;
  /** Every token of the prompt, not cut to the context: what the first request sends. */
  promptTokens: Token[];
  /** The step whose moment the panels show, if any. */
  chosenStep: number | null;
  onChooseMoment: (moment: Moment | null) => void;
  /** Parts switched off while it writes; null for the whole model. */
  ablation?: AblationRequest | null;
  pinned?: { revision: string; format?: GenerateRequest["format"]; authorise: () => boolean };
}

function momentOf(state: BranchState, index: number): Moment {
  const tokens = tokensOf(state).slice(0, state.promptTokens.length + index + 1);
  const all = marksOf(state);
  const marks: Record<number, TokenMark> = {};
  for (const [key, mark] of Object.entries(all)) if (Number(key) < tokens.length) marks[Number(key)] = mark;
  return { step: index, text: textOf(state, index), ids: idsOf(state, index), tokens, marks };
}

export function StepThrough({ consent, runId, step: checkpoint, prompt, arch, promptTokens, chosenStep, onChooseMoment, ablation = null, pinned }: StepThroughProps) {
  const [state, setState] = useState<BranchState>(() => startState(prompt, promptTokens));
  const [racing, setRacing] = useState(false);
  const [undo, setUndo] = useState<BranchState | null>(null);
  const [busy, setBusy] = useState<"one" | "run" | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [{ temperature, topK, seed }, setValues] = useState({ temperature: 1, topK: 0, seed: 0 });
  const limits = useLimits();
  const [settingsValid, setSettingsValid] = useState(true);
  // Nothing is asked for until the server's limits are known and every setting is within them.
  const held = !limits.data || !settingsValid;
  const [requestCache, setUseCache] = useState(true);
  const controller = useRef<AbortController | null>(null);
  useLayoutEffect(() => {
    if (consent.blocked) controller.current?.abort();
  }, [consent.blocked]);
  useEffect(() => () => controller.current?.abort(), []);

  const useCache = requestCache && arch.has_causal_mask !== false;
  const settings = { consent, runId, step: checkpoint, temperature, topK: topK === 0 ? null : topK, seed };
  const offset = state.promptTokens.length;
  const shownIndex = chosenStep !== null && chosenStep < state.steps.length ? chosenStep : state.steps.length - 1;
  const shown = state.steps[shownIndex] ?? null;

  const draw = shown?.draw;
  const forcedAtStart = draw && state.forced[draw.from];
  const wroteWhole = Boolean(ablation && shown?.ablated === false);
  const confirmed = !ablation || shown?.ablated !== undefined;
  const snippet = shown && draw && confirmed ? {
    run_id: runId,
    step: checkpoint,
    ids: idsOf(state, draw.from - 1),
    new_tokens: shown.index - draw.from + 1,
    temperature: draw.temperature,
    top_k: draw.top_k,
    seed: draw.seed,
    // The first step says how this request began. Once the context slides, the sampler recomputes it.
    use_cache: state.steps[draw.from]?.cache_used,
    ...(forcedAtStart !== undefined ? { forced: { 0: forcedAtStart } } : {}),
    ...(ablation && shown.ablated ? { ablation } : {}),
  } : null;

  /** Ask for `count` steps from step `from` of `base`, with a token forced at the first if given. */
  const request = async (base: BranchState, from: number, count: number, forced?: number) => {
    if (consent.blocked || (pinned && !pinned.authorise())) return;
    controller.current?.abort();
    const control = new AbortController();
    controller.current = control;
    setBusy(count === 1 ? "one" : "run");
    setError(null);
    const draw = { from, temperature, top_k: settings.topK, seed: stepSeed(seed, from), cache: useCache };
    try {
      const done = await generate(
        {
          run_id: runId,
          ...(consent.confirmed ? { confirm_private: true } : {}),
          step: checkpoint,
          ids: pinned ? idsOf(base, from - 1).slice(-arch.block_size) : idsOf(base, from - 1),
          ...(pinned ? { expected_revision: pinned.revision, format: pinned.format } : {}),
          max_new_tokens: count,
          temperature,
          top_k: settings.topK,
          seed: draw.seed,
          use_cache: draw.cache,
          ...(forced !== undefined ? { forced: { 0: forced } } : {}),
          ...(ablation ? { ablation } : {}),
        },
        (step) => {
          setState((current) => applyStep(current, { ...step, index: from + step.index, draw }));
        },
        control.signal,
      );
      // Older streams confirm only at the end. Keep that answer with this draw across selection and undo.
      if (ablation && done?.ablated !== undefined && controller.current === control) {
        const applied = done.ablated;
        setState((current) => ({
          ...current,
          steps: current.steps.map((step) => step.draw === draw && step.ablated === undefined ? { ...step, ablated: applied } : step),
        }));
      }
    } catch (caught) {
      if (!control.signal.aborted) setError(caught);
    } finally {
      if (controller.current === control) {
        controller.current = null;
        setBusy(null);
      }
    }
  };

  const next = (count: number) => {
    if (!limits.data || held) return;
    void request(state, state.steps.length, Math.min(count, Number(limits.data.generation.gpt.max_new_tokens.maximum)));
  };

  // Only while nothing is running, so Undo always holds the whole text from before the branch.
  const branch = (index: number, tokenId: number) => {
    const current = state.steps[index];
    if (consent.blocked || held || busy !== null || racing || !current || current.token.id === tokenId) return;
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
    setState(startState(prompt, promptTokens));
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
    <Panel section="step" title="Step through" lede={STEP_LEDE} topics={STEP_TOPICS}>
      {consent.notice}
      <div className="step-controls">
        <WithLimits>{({ generation }) => <GenerationSettings
          values={{ temperature, topK, seed }}
          limits={generation.gpt}
          onChange={(changes) => setValues((current) => ({ ...current, ...changes }))}
          seedCeiling={seedCeiling(Number(generation.gpt.max_new_tokens.maximum))}
          vocabSize={arch.vocab_size}
          onValidityChange={setSettingsValid}
        />}</WithLimits>
        <div className="step-controls__actions">
          <Explained action="explore.step.next">
            {control => <button {...control} type="button" className="button button--primary" disabled={consent.blocked || held || busy !== null || racing} onClick={() => next(1)}>
              Next token
            </button>}
          </Explained>
          <Explained action="explore.step.run">
            {control => <button {...control} type="button" className="button" disabled={consent.blocked || held || busy !== null || racing} onClick={() => next(RUN_LENGTH)}>
              {`Run ${RUN_LENGTH}`}
            </button>}
          </Explained>
          {busy !== null ? (
            <Explained action="explore.step.stop">
              {control => <button {...control} type="button" className="button" onClick={() => controller.current?.abort()}>
                Stop
              </button>}
            </Explained>
          ) : null}
          <Explained action="explore.step.undo">
            {control => <button {...control} type="button" className="button button--small" disabled={undo === null} onClick={undoBranch}>
              Undo the branch
            </button>}
          </Explained>
          <Explained action="explore.step.start_again">
            {control => <button {...control} type="button" className="button button--small" disabled={state.steps.length === 0 && busy === null} onClick={startAgain}>
              Start again
            </button>}
          </Explained>
        </div>
        <span className="field__help step-controls__help" aria-live="polite">
          {busy === "run"
            ? `Writing: ${formatCount(state.steps.length)} tokens so far…`
            : busy === "one"
              ? "Asking for the next token…"
              : racing
                ? "The race is running; the steps wait until it ends."
                : limits.data && !settingsValid
                  ? "Correct the settings above to write more."
                : `Next token draws step i with seed + i (step ${formatCount(state.steps.length + 1)}: ${formatCount(stepSeed(seed, state.steps.length))}); Run ${RUN_LENGTH} from step n draws all its steps from one generator seeded seed + n.`}
        </span>
      </div>

      {ablation && !wroteWhole ? (
        <p className="explore-panel__note step-damaged">
          Written by the model with <span className="num">{formatCount(ablation.components.length)}</span> {ablation.components.length === 1 ? "part" : "parts"} switched off (see
          the banner above), so the server writes it without the key-value cache. The race below uses the whole model. Changing what is switched off starts the text again.
        </p>
      ) : null}
      {wroteWhole ? (
        <p className="explore-panel__note step-damaged" role="status">
          Parts were asked to be switched off, but the server says it wrote this text with the whole model.
        </p>
      ) : null}
      {error ? <ErrorState error={error} /> : null}

      <div className="step-strip">
        <TokenStrip tokens={tokens} marks={marksOf(state)} selected={selected} onSelect={choose} explain="explore.step.moment" label="The text so far" />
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
          <p className="explore-panel__note">
            The 20 likeliest tokens at this step, with the probabilities it drew from.{" "}
            {consent.blocked ? "Confirm the private model above to branch from this step." :
              busy !== null || racing ? "Branching waits until the text has finished arriving." : "Click another to branch the text from here."}
          </p>
          <BarList
            items={shown.candidates.map((candidate) => ({ key: candidate.id, label: visibleText(candidate.text) || "∅", value: candidate.prob }))}
            label={`Candidates at step ${shown.index + 1}`}
            action="explore.step.branch"
            max={shown.candidates[0]?.prob ?? 1}
            format={formatProbability}
            selected={chosenCandidate >= 0 ? chosenCandidate : undefined}
            onSelect={
              consent.blocked || busy !== null || racing
                ? undefined
                : (index) => {
                    const candidate = shown.candidates[index];
                    if (candidate) branch(shown.index, candidate.id);
                  }
            }
          />
        </div>
      ) : null}
      {!pinned && <ReproduceThis
        name="generate"
        request={snippet}
        emptyReason={shown && !confirmed ? "The server has not confirmed whether it switched off the requested parts for this draw." : "Choose Next token or Run 20 to generate some text first."}
      />}

      <InferenceView
        step={shown}
        cacheAsked={draw?.cache ?? useCache}
        previousUsed={Boolean(shown && draw && shown.index > draw.from && state.steps[shown.index - 1]?.cache_used)}
        causal={arch.has_causal_mask}
        positions={arch.has_position_embeddings}
        firstOfRequest={draw !== undefined && draw.from === shown?.index}
        promptLength={offset}
        blockSize={arch.block_size}
        useCache={useCache}
        onUseCache={setUseCache}
        settings={settings}
        promptIds={state.promptTokens.map((token) => token.id)}
        stepping={busy !== null}
        held={held}
        onRacing={setRacing}
      />
    </Panel>
  );
}
