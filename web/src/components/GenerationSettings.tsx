/**
 * How a model samples as it writes: temperature, top-k, the seed and (where a screen
 * asks for it) the most new tokens to write. Used by Explore's Step through and by
 * Chat; the other screens' sampling fields use `useLimitedNumber` and `FieldProblem`
 * from here, so every screen checks a value the same way.
 *
 * The limits are the server's (`GET /api/limits`, `server/modellab/generation_limits.py`),
 * passed in by the screen. A value outside them is not changed as it is typed: the
 * field keeps it, says what the server accepts, and the screen waits until it is fixed
 * (`onValidityChange`).
 *
 * Renders the fields alone, so each screen lays them out among its own controls.
 */

import { type ReactNode, useEffect, useId, useState } from "react";
import type { GenerationLimits, Limit } from "../api/limits";
import { Explained } from "./ControlHelp";
import { checkNumber, type CheckOptions, formatLimit } from "./limits";

export interface GenerationValues {
  temperature: number;
  /** 0 keeps every token. */
  topK: number;
  seed: number;
  /** Shown only when set. */
  maxNewTokens?: number;
}

/** The largest number a page can count on from exactly, and why (for `seedCeiling`). */
export const EXACT_IN_A_BROWSER = {
  value: Number.MAX_SAFE_INTEGER,
  reason: "beyond it a browser cannot hold a whole number exactly.",
};

export interface GenerationSettingsProps {
  values: GenerationValues;
  onChange: (changes: Partial<GenerationValues>) => void;
  /** The server's limits for this kind of model (`useLimits().data.generation.gpt`). */
  limits: GenerationLimits;
  /** The largest seed the screen can still count up from exactly, and why. */
  seedCeiling: { value: number; reason: string };
  /** The vocabulary's size, beyond which top-k keeps every token; unknown when left out. */
  vocabSize?: number;
  /** A line under the seed saying how the screen uses it. */
  seedHelp?: ReactNode;
  disabled?: boolean;
  /** Told whether every field holds a value the server accepts; the screen acts only then. */
  onValidityChange: (valid: boolean) => void;
}

/**
 * A number field's text, checked against a server limit as it is typed. A value the
 * limit allows goes to `accept` at once; any other stays in the field with `problem`
 * saying why, and nothing is clamped. When the screen changes the value itself (a reset,
 * a seed counted on), the field shows the screen's value.
 */
export function useLimitedNumber(value: number, accept: (value: number) => void, limit: Limit,
  options: CheckOptions & { emptyValue?: number }) {
  // What was typed, and the value the screen held then: when the screen changes the
  // value itself (a reset, a slider, a seed counted on), the typed text gives way to it.
  const [draft, setDraft] = useState<{ text: string; base: number } | null>(null);
  const check = (text: string) => text.trim() === "" && options.emptyValue !== undefined
    ? { ok: true as const, value: options.emptyValue }
    : checkNumber(text, limit, options);
  const live = draft !== null && Object.is(draft.base, value) ? draft : null;
  const checked = live === null ? null : check(live.text);
  return {
    text: live?.text ?? String(value),
    problem: checked !== null && !checked.ok ? checked.problem : null,
    change(text: string) {
      const next = check(text);
      setDraft({ text, base: next.ok ? next.value : value });
      if (next.ok) accept(next.value);
    },
  };
}

/** A field's problem, outside its label, so it is read as the field's description. */
export function FieldProblem({ id, problem }: { id: string; problem: string | null }) {
  return problem ? <span className="field__help" id={id} role="alert">{problem}</span> : null;
}

/** `aria-describedby` for a field with its help and, when there is one, its problem. */
export function describedBy(control: { "aria-describedby"?: string }, ...ids: (string | false | null | undefined)[]) {
  return [...ids.filter(Boolean), control["aria-describedby"]].filter(Boolean).join(" ") || undefined;
}

export function GenerationSettings({ values, onChange, limits, seedCeiling, vocabSize, seedHelp, disabled = false, onValidityChange }: GenerationSettingsProps) {
  const ids = {
    temperature: useId(), topK: useId(), maxNewTokens: useId(), seed: useId(), seedHelp: useId(),
    temperatureProblem: useId(), topKProblem: useId(), maxNewTokensProblem: useId(), seedProblem: useId(), topKNote: useId(),
  };
  const temperature = useLimitedNumber(values.temperature, value => onChange({ temperature: value }), limits.temperature, { name: "temperature" });
  const topK = useLimitedNumber(values.topK, value => onChange({ topK: value }), limits.top_k, { name: "top-k", emptyValue: 0 });
  const maxNewTokens = useLimitedNumber(values.maxNewTokens ?? 0, value => onChange({ maxNewTokens: value }), limits.max_new_tokens,
    { name: "number of new tokens" });
  const seed = useLimitedNumber(values.seed, value => onChange({ seed: value }), limits.seed, { name: "seed", pageMaximum: seedCeiling });
  const shown = values.maxNewTokens !== undefined;
  const valid = !temperature.problem && !topK.problem && !seed.problem && !(shown && maxNewTokens.problem);
  useEffect(() => onValidityChange(valid), [valid, onValidityChange]);
  const keepsEvery = vocabSize !== undefined && limits.top_k_beyond_vocabulary && values.topK >= vocabSize && !topK.problem;
  return (
    <>
      <Explained id="components.generation.temperature">
      {control => <div className="field">
        <label className="field__label" htmlFor={ids.temperature}>Temperature</label>
        <input
          {...control}
          id={ids.temperature}
          type="number"
          className="field__input field__input--mono field__input--short"
          min={Number(limits.temperature.minimum)}
          max={limits.temperature.maximum === null ? undefined : Number(limits.temperature.maximum)}
          step={0.05}
          value={temperature.text}
          disabled={disabled}
          aria-invalid={temperature.problem !== null || undefined}
          aria-describedby={describedBy(control, temperature.problem && ids.temperatureProblem)}
          onChange={(event) => temperature.change(event.target.value)}
        />
        <FieldProblem id={ids.temperatureProblem} problem={temperature.problem} />
      </div>}
      </Explained>
      <Explained id="components.generation.top_k">
      {control => <div className="field">
        <label className="field__label" htmlFor={ids.topK}>Top-k</label>
        <input
          {...control}
          id={ids.topK}
          type="number"
          className="field__input field__input--mono field__input--short"
          min={Number(limits.top_k.minimum)}
          value={topK.text}
          disabled={disabled}
          aria-invalid={topK.problem !== null || undefined}
          aria-describedby={describedBy(control, topK.problem && ids.topKProblem, keepsEvery && ids.topKNote)}
          onChange={(event) => topK.change(event.target.value)}
        />
        <FieldProblem id={ids.topKProblem} problem={topK.problem} />
        {keepsEvery ? <span className="field__help" id={ids.topKNote}>
          The vocabulary has {formatLimit(vocabSize)} tokens, so this keeps every token, as 0 does.
        </span> : null}
      </div>}
      </Explained>
      {shown ? (
        <Explained id="components.generation.max_new_tokens">
        {control => <div className="field">
          <label className="field__label" htmlFor={ids.maxNewTokens}>Maximum new tokens</label>
          <input
            {...control}
            id={ids.maxNewTokens}
            type="number"
            className="field__input field__input--mono field__input--short"
            min={Number(limits.max_new_tokens.minimum)}
            max={limits.max_new_tokens.maximum === null ? undefined : Number(limits.max_new_tokens.maximum)}
            value={maxNewTokens.text}
            disabled={disabled}
            aria-invalid={maxNewTokens.problem !== null || undefined}
            aria-describedby={describedBy(control, maxNewTokens.problem && ids.maxNewTokensProblem)}
            onChange={(event) => maxNewTokens.change(event.target.value)}
          />
          <FieldProblem id={ids.maxNewTokensProblem} problem={maxNewTokens.problem} />
        </div>}
        </Explained>
      ) : null}
      {/* A div, so the help line describes the field rather than joining its name. */}
      <Explained id="components.generation.seed">
      {control => <div className="field">
        <label className="field__label" htmlFor={ids.seed}>
          Seed
        </label>
        <input
          {...control}
          id={ids.seed}
          type="number"
          className="field__input field__input--mono field__input--short"
          min={Number(limits.seed.minimum)}
          max={seedCeiling.value}
          value={seed.text}
          disabled={disabled}
          aria-invalid={seed.problem !== null || undefined}
          aria-describedby={describedBy(control, seed.problem && ids.seedProblem, seedHelp ? ids.seedHelp : null)}
          onChange={(event) => seed.change(event.target.value)}
        />
        <FieldProblem id={ids.seedProblem} problem={seed.problem} />
        {seedHelp ? (
          <span className="field__help" id={ids.seedHelp}>
            {seedHelp}
          </span>
        ) : null}
      </div>}
      </Explained>
    </>
  );
}
