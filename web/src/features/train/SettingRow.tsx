/**
 * One setting of the Train form: its label and control, its help beside it, what goes
 * wrong when it is set too low or too high (while it has focus), and any problem with
 * what was typed or refusal from the server about it.
 */

import { type ReactNode, useState } from "react";
import { ApiError } from "../../api/client";
import type { SettingField } from "../../api/types";
import { formatCount } from "../../components/format";

export interface SettingRowProps {
  field: SettingField;
  /** The id the control carries, so the label names it. */
  inputId: string;
  helpId: string;
  problemId: string;
  /** What is wrong with the value typed, checked as it is typed. */
  problem?: string | undefined;
  /** The server's refusal, when it is about this setting. */
  refusal?: unknown;
  children: ReactNode;
}

function limit(value: number): string {
  return Number.isInteger(value) ? formatCount(value) : String(value);
}

export function SettingRow({ field, inputId, helpId, problemId, problem, refusal, children }: SettingRowProps) {
  const [focused, setFocused] = useState(false);
  const numeric = field.type === "int" || field.type === "float";
  const range = numeric && field.min !== null && field.max !== null ? `${limit(field.min)} to ${limit(field.max)}` : null;
  return (
    <div
      className={`setting${problem ? " setting--problem" : ""}`}
      onFocus={() => setFocused(true)}
      onBlur={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setFocused(false);
      }}
    >
      <div className="setting__control">
        <div className="setting__label-row">
          <label className="field__label" htmlFor={inputId}>
            {field.label}
          </label>
          {range ? <span className="setting__range">{range}</span> : null}
        </div>
        {children}
        {problem ? (
          <p className="setting__problem" id={problemId}>
            {problem}
          </p>
        ) : null}
        {refusal ? (
          <div className="setting__refusal" role="alert">
            <p>{refusal instanceof Error ? refusal.message : "The server refused this setting."}</p>
            {refusal instanceof ApiError && refusal.hint ? <p className="setting__refusal-hint">{refusal.hint}</p> : null}
          </div>
        ) : null}
      </div>
      <div className="setting__about">
        <p className="field__help" id={helpId}>
          {field.help}
        </p>
        {focused ? (
          numeric ? (
            <dl className="setting__limits">
              <dt>Too low</dt>
              <dd>{field.too_low}</dd>
              <dt>Too high</dt>
              <dd>{field.too_high}</dd>
            </dl>
          ) : (
            <div className="setting__limits">
              <p>{field.too_low}</p>
              <p>{field.too_high}</p>
            </div>
          )
        ) : null}
      </div>
    </div>
  );
}
