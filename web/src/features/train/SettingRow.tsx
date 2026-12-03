/**
 * One Train control with its purpose, choice trade-offs and any validation problems.
 */

import type { ReactNode } from "react";
import { ApiError } from "../../api/client";
import type { SettingField } from "../../api/types";
import { formatCount } from "../../components/format";
import { ControlAdvice } from "./ControlAdvice";
import { settingGuidance } from "./settingGuidance";

export interface SettingRowProps {
  kind?: "gpt" | "embedding" | "minilm";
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

export function SettingRow({ kind = "gpt", field, inputId, helpId, problemId, problem, refusal, children }: SettingRowProps) {
  const guidance = settingGuidance(kind, field.name);
  const numeric = ["int", "float", "integer", "number"].includes(field.type);
  const range = numeric && field.min != null && field.max != null ? `${limit(field.min)} to ${limit(field.max)}` : null;
  return (
    <div className={`setting${problem ? " setting--problem" : ""}`}>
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
      {guidance ? <ControlAdvice guidance={guidance} helpId={helpId} /> : (
        <div className="setting__about">
          <p className="field__help" id={helpId}>{field.help}</p>
          {(field.too_low || field.too_high) && <details className="setting__technical">
            <summary>Technical detail</summary>
            {field.too_low && <p>{field.too_low}</p>}
            {field.too_high && <p>{field.too_high}</p>}
          </details>}
        </div>
      )}
    </div>
  );
}
