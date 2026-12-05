import { useId, useState } from "react";
import type { PrivateModelWarning, RunInfo, TrainedOn } from "../api/types";
import { Explained } from "./ControlHelp";
import "./PrivateModelConsent.css";

/** Read the provenance saved with this run, even if the original dataset has gone. */
export function runPrivacyWarning(run: RunInfo): PrivateModelWarning | undefined {
  const record = run.config.trained_on as Partial<TrainedOn> | null | undefined;
  if (record?.dataset_private !== true) return;
  const name = record.dataset_name || record.dataset_id || "Unknown dataset";
  return {
    code: "private_training_data",
    dataset_id: record.dataset_id ?? "",
    dataset_name: name,
    message: `This run uses the private dataset “${name}”. A model trained on it may repeat parts of its writing word for word.`,
  };
}

export function privateModelConsentScope(model: string | undefined, warning?: PrivateModelWarning) {
  return JSON.stringify([model, warning?.dataset_id, warning?.dataset_name]);
}

/** Clear the choice as soon as a different run or set of training data is displayed. */
export function usePrivateModelConsent(model: string | undefined, warning?: PrivateModelWarning) {
  const scope = privateModelConsentScope(model, warning);
  const [choice, setChoice] = useState({ scope, checked: false });
  if (choice.scope !== scope) setChoice({ scope, checked: false });
  const confirmed = warning !== undefined && choice.scope === scope && choice.checked;
  return {
    scope, confirmed, blocked: !!warning && !confirmed,
    notice: warning && <PrivateModelConsent warning={warning} checked={confirmed} onChange={checked => setChoice({ scope, checked })} />,
  };
}

export function PrivateModelConsent({ warning, checked, onChange }: {
  warning: PrivateModelWarning;
  checked: boolean;
  onChange: (checked: boolean) => void;
}) {
  const description = useId();
  return (
    <div className="private-writing">
      <p id={description}>{warning.message}</p>
      <Explained id="components.private_model.consent">
        {control => <label className="choice">
          <input type="checkbox" {...control} checked={checked} aria-describedby={`${description} ${control["aria-describedby"]}`} onChange={event => onChange(event.target.checked)} />
          Use this private model
        </label>}
      </Explained>
    </div>
  );
}
