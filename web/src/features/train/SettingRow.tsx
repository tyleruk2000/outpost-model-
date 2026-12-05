/**
 * One Train control with its label, range, any validation problem, and its
 * explanation from the controls registry (`content/controls`, id
 * `train.<kind>.<field name>`) through the shared `ControlHelp`.
 *
 * The server's own field text (`help`, `too_low`, `too_high`) is passed along: an
 * entry whose measurement is in that text shows it (`measured: { server }`), a draft
 * shows the server's description beside its own, and a field the registry does not
 * know yet shows the server's text alone. So the server's measured numbers are never
 * hidden, and nothing is said twice.
 */

import type { ReactNode } from "react";
import { ApiError } from "../../api/client";
import type { SettingField } from "../../api/types";
import { ControlHelp } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { trainControlId } from "../../content/controls";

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
      <div className="setting__about">
        <ControlHelp id={trainControlId(kind, field.name)} describedId={helpId} server={field} />
      </div>
    </div>
  );
}
