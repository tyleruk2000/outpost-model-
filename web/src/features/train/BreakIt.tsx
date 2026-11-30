/**
 * The "Break it" group of the Train form: a switch per part of the model that a run
 * can be built without, each with what it removes, what happened when it was
 * measured, and why.
 *
 * A switch that `removes` its part is shown on when the part is left out, so the
 * value sent is false (`use_mlp: false` for "No MLP"); see `form.ts` `switchIsOn`.
 */

import type { SettingField } from "../../api/types";
import { type FormValues, switchIsOn, switchValue, trainFieldId } from "./form";

export interface BreakItProps {
  /** The kind's "switch" fields, in the form's order. */
  fields: SettingField[];
  values: FormValues;
  onChange: (name: string, value: string) => void;
  /** Prefix for the help ids, unique to the form. */
  idPrefix: string;
}

export function BreakIt({ fields, values, onChange, idPrefix }: BreakItProps) {
  if (fields.length === 0) return null;
  const title = fields[0]?.group ?? "Break it";
  const removed = fields.filter((field) => switchIsOn(field, values[field.name] ?? "")).map((field) => field.label);
  return (
    <fieldset className="train__group break-it">
      <legend className="train__group-title">{title}</legend>
      <p className="break-it__intro">
        Each switch builds the model without one of its parts, to see what the part is for. What to look for is what happened when each was measured:
        Tiny size, the built-in sample, three seeds, unless the switch says otherwise. To train a model with every part beside it, use a guided experiment.
      </p>
      <p className="break-it__removed" role="status">
        {removed.length > 0
          ? `Removed: ${removed.join(", ")}. The run will be marked as built with parts removed.`
          : "Every part is in: nothing is removed."}
      </p>
      <ul className="break-it__list">
        {fields.map((field) => {
          const inputId = trainFieldId(field.name);
          const helpId = `${idPrefix}-${field.name}-help`;
          const on = switchIsOn(field, values[field.name] ?? "");
          return (
            <li key={field.name} className={`switch${on ? " switch--on" : ""}`}>
              <div className="switch__control">
                <input
                  type="checkbox"
                  className="switch__input"
                  id={inputId}
                  checked={on}
                  aria-describedby={helpId}
                  onChange={(event) => onChange(field.name, switchValue(field, event.target.checked))}
                />
                <label className="switch__label" htmlFor={inputId}>
                  {field.label}
                </label>
                {on ? <span className="switch__state">removed</span> : null}
              </div>
              <div className="switch__about">
                <p className="field__help" id={helpId}>
                  {field.help}
                </p>
                {field.look_for ? (
                  <dl className="switch__facts">
                    <dt>What to look for</dt>
                    <dd>{field.look_for}</dd>
                  </dl>
                ) : null}
                {field.why ? (
                  <details className="switch__why">
                    <summary>Why it happens</summary>
                    <p>{field.why}</p>
                  </details>
                ) : null}
              </div>
            </li>
          );
        })}
      </ul>
    </fieldset>
  );
}
