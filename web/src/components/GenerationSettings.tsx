/**
 * How a model samples as it writes: temperature, top-k, the seed and (where a screen
 * asks for it) the most new tokens to write. Used by Explore's Step through and by
 * Chat. Each value is kept within what `chat/routes.py` accepts as it is typed.
 *
 * Renders the fields alone, so each screen lays them out among its own controls.
 */

import { type ReactNode, useId } from "react";
import { Explained } from "./ControlHelp";

/** The routes' limit on temperature (`sampling.py` `MAX_TEMPERATURE`). */
export const MAX_TEMPERATURE = 100;
/** The routes' limit on new tokens (`chat/routes.py` `MAX_NEW_TOKENS`). */
export const MAX_NEW_TOKENS = 500;

export interface GenerationValues {
  temperature: number;
  /** 0 keeps every token. */
  topK: number;
  seed: number;
  /** Shown only when set. */
  maxNewTokens?: number;
}

export interface GenerationSettingsProps {
  values: GenerationValues;
  onChange: (changes: Partial<GenerationValues>) => void;
  /** The largest seed the screen can still count up from exactly. */
  maxSeed: number;
  /** The vocabulary's size, the most top-k can keep; no limit when unknown. */
  vocabSize?: number;
  /** A line under the seed saying how the screen uses it. */
  seedHelp?: ReactNode;
  disabled?: boolean;
}

/** A whole number from a field, or null if it holds none. */
function wholeNumber(text: string): number | null {
  const value = Math.floor(Number(text));
  return text !== "" && Number.isFinite(value) ? value : null;
}

export function GenerationSettings({ values, onChange, maxSeed, vocabSize, seedHelp, disabled = false }: GenerationSettingsProps) {
  const ids = { temperature: useId(), topK: useId(), maxNewTokens: useId(), seed: useId(), seedHelp: useId() };
  return (
    <>
      <Explained id="components.generation.temperature">
      {control => <label className="field" htmlFor={ids.temperature}>
        <span className="field__label">Temperature</span>
        <input
          {...control}
          id={ids.temperature}
          type="number"
          className="field__input field__input--mono field__input--short"
          min={0}
          max={MAX_TEMPERATURE}
          step={0.05}
          value={values.temperature}
          disabled={disabled}
          onChange={(event) => {
            const value = Number(event.target.value);
            if (event.target.value !== "" && Number.isFinite(value)) onChange({ temperature: Math.max(0, Math.min(MAX_TEMPERATURE, value)) });
          }}
        />
      </label>}
      </Explained>
      <Explained id="components.generation.top_k">
      {control => <label className="field" htmlFor={ids.topK}>
        <span className="field__label">Top-k</span>
        <input
          {...control}
          id={ids.topK}
          type="number"
          className="field__input field__input--mono field__input--short"
          min={0}
          max={vocabSize}
          value={values.topK}
          disabled={disabled}
          onChange={(event) => {
            const value = wholeNumber(event.target.value) ?? 0;
            onChange({ topK: value > 0 ? Math.min(value, vocabSize ?? value) : 0 });
          }}
        />
      </label>}
      </Explained>
      {values.maxNewTokens !== undefined ? (
        <Explained id="components.generation.max_new_tokens">
        {control => <label className="field" htmlFor={ids.maxNewTokens}>
          <span className="field__label">Maximum new tokens</span>
          <input
            {...control}
            id={ids.maxNewTokens}
            type="number"
            className="field__input field__input--mono field__input--short"
            min={1}
            max={MAX_NEW_TOKENS}
            value={values.maxNewTokens}
            disabled={disabled}
            onChange={(event) => {
              const value = wholeNumber(event.target.value);
              if (value !== null) onChange({ maxNewTokens: Math.max(1, Math.min(MAX_NEW_TOKENS, value)) });
            }}
          />
        </label>}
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
          min={0}
          max={maxSeed}
          value={values.seed}
          disabled={disabled}
          aria-describedby={seedHelp ? `${ids.seedHelp} ${control["aria-describedby"]}` : control["aria-describedby"]}
          onChange={(event) => onChange({ seed: Math.max(0, Math.min(maxSeed, wholeNumber(event.target.value) ?? 0)) })}
        />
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
