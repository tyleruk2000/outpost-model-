/** A run and one of its checkpoints, chosen from two lists. */

import { Explained } from "../../components/ControlHelp";
import type { RunInfo } from "../../api/types";
import { formatCount } from "../../components/format";
import { runOptionLabel, useRecordNames } from "../../components/recordNames";
import { describeShape, RUN_STATUS_LABELS } from "../../api/runQueries";
import { savedSteps } from "./state";

export interface CheckpointPickerProps {
  /** Runs to offer: those with a checkpoint, and the one chosen. */
  runs: RunInfo[];
  run: RunInfo | undefined;
  step: number | null;
  runLabel: string;
  stepLabel: string;
  /** A run chosen (its latest checkpoint), or a checkpoint of the same run. */
  onChange: (runId: string, step: number | null) => void;
  /** Offered first when no run is chosen yet. */
  placeholder?: string;
}

export function CheckpointPicker({ runs, run, step, runLabel, stepLabel, onChange, placeholder }: CheckpointPickerProps) {
  const choosable = runs.filter((one) => savedSteps(one).length > 0 || one.id === run?.id);
  const steps = run ? savedSteps(run) : [];
  const names = useRecordNames();
  return (
    <>
      <Explained id="explore.checkpoint.run">
        {control => <label className="field">
        <span className="field__label">{runLabel}</span>
        <select {...control} className="field__input" value={run?.id ?? ""} onChange={(event) => onChange(event.target.value, null)}>
          {run === undefined ? <option value="">{placeholder ?? "Choose a run"}</option> : null}
          {choosable.map((one) => {
            const shape = describeShape(one.config);
            const archive = one.archived ? (one.archive_connected === false ? "archive not connected" : "archived") : "";
            return (
              <option key={one.id} value={one.id}>
                {runOptionLabel(one, names, [shape, RUN_STATUS_LABELS[one.status] ?? one.status, archive].filter(Boolean))}
              </option>
            );
          })}
        </select>
      </label>}
      </Explained>
      {run && step !== null ? (
        <Explained id="explore.checkpoint.step">
          {control => <label className="field">
          <span className="field__label">{`${stepLabel}${run.snapshots?.length ? " or snapshot" : ""}`}</span>
          <select {...control} className="field__input field__input--mono" value={String(step)} onChange={(event) => onChange(run.id, Number(event.target.value))}>
            {!steps.includes(step) ? <option value={String(step)}>step {formatCount(step)}</option> : null}
            {[...steps].reverse().map((one, index) => (
              <option key={one} value={String(one)}>
                step {formatCount(one)}
                {!run.checkpoints.includes(one) && " · snapshot"}
                {index === 0 ? " (latest)" : ""}
              </option>
            ))}
          </select>
        </label>}
        </Explained>
      ) : null}
    </>
  );
}
