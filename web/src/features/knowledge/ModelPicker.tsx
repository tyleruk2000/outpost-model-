import { useMutation, useQuery } from "@tanstack/react-query";
import { type ChangeEvent, useLayoutEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { readOnlyRunsQuery } from "../../api/queries";
import type { RunInfo } from "../../api/types";
import { Explained } from "../../components/ControlHelp";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { stepTitle } from "../microscope/index.steps";
import { knowledge } from "./api";
import { type RecordNames, runOptionLabel, shortId, useRecordNames } from "../../components/recordNames";
import type { PinnedEncoder, PinnedNative } from "./types";
import { ApiError } from "../../api/client";

const steps = (run: RunInfo) => [...new Set(run.steps_available ?? [...run.checkpoints, ...(run.snapshots ?? [])])].sort((a, b) => a - b);
/** A run's own name if it has one, else the lab's shared run name ("Falcon notes · 3e7327", or "Run 3e7327"). */
const title = (run: RunInfo, names: RecordNames) => typeof run.config.name === "string" && run.config.name.trim()
  ? `${run.config.name} · ${shortId(run.id, "run")}` : runOptionLabel(run, names);
type Point = { run_id: string; step: number; confirm_private: boolean };
type BaseProps = { disabled: boolean; onChange: () => void; initial?: { run_id: string; step: number } | undefined };
type Props = BaseProps & (
  { purpose: "answer"; onPinned: (value: PinnedNative) => void } |
  { purpose: "search"; onPinned: (value: PinnedEncoder) => void }
);

export function ModelPicker(props: Props) {
  const { purpose, disabled, onChange, initial } = props;
  const runs = useQuery(readOnlyRunsQuery);
  const names = useRecordNames();
  const [runId, setRun] = useState(initial?.run_id ?? "");
  const [step, setStep] = useState(initial ? String(initial.step) : "");
  const [consent, setConsent] = useState(false);
  const eligible = runs.data?.filter(run => run.kind === (purpose === "answer" ? "gpt" : "embedding") && steps(run).length) ?? [];
  const run = eligible.find(item => item.id === runId);
  const selected = run && steps(run).includes(Number(step)) && step !== "";
  const label = purpose === "answer" ? "Answer model" : "Search encoder";
  const latest = useRef(props);
  const active = useRef(false);
  useLayoutEffect(() => { latest.current = props; });
  useLayoutEffect(() => {
    active.current = true;
    return () => { active.current = false; };
  }, []);
  const pin = useMutation({ mutationFn: async (point: Point) => {
    if (props.purpose === "answer") {
      const result = await knowledge.pinNative(point);
      if (active.current && latest.current.purpose === "answer") latest.current.onPinned(result);
    } else {
      const result = await knowledge.pinEncoder(point);
      if (active.current && latest.current.purpose === "search") latest.current.onPinned(result);
    }
  } });
  const change = () => { setConsent(false); pin.reset(); onChange(); };
  const chooseRun = (event: ChangeEvent<HTMLSelectElement>) => {
    const next = eligible.find(item => item.id === event.target.value);
    setRun(event.target.value); setStep(next ? String(steps(next).at(-1)) : ""); change();
  };
  const chooseStep = (event: ChangeEvent<HTMLSelectElement>) => { setStep(event.target.value); change(); };
  const pinStep = () => pin.mutate({ run_id: runId, step: Number(step), confirm_private: consent });
  const runOptions = <><option value="">Choose a run</option>
    {runId && !run && <option value={runId} disabled>Run {shortId(runId, "run")} unavailable</option>}
    {eligible.map(item => <option value={item.id} key={item.id}>{title(item, names)}</option>)}</>;
  const stepOptions = <><option value="">Choose a saved step</option>
    {run && steps(run).map(value => <option key={value} value={value}>{stepTitle(run, value)}</option>)}</>;
  return <div className="kb-stack">
    {runs.isPending && <Loading label={`Loading saved ${label.toLowerCase()} runs`} />}
    {runs.isError && <ErrorState error={runs.error} retry={() => void runs.refetch()} />}
    {runs.isSuccess && !eligible.length && <Empty title={purpose === "answer" ? "No saved GPT checkpoints" : "No saved scratch encoders"}
      hint={purpose === "answer" ? "Train a GPT and save a step, or connect to local Ollama." : "Train a scratch encoder, or use word search."}
      action={<Link to={purpose === "answer" ? "/train" : "/embeddings"}>{purpose === "answer" ? "Open Train" : "Open Embeddings"}</Link>} />}
    <fieldset className="kb-fields" disabled={disabled || pin.isPending}>
      {purpose === "answer" ? <>
        <Explained id="knowledge.model.answer_run">
          {control => <label>Answer model run<select {...control} value={runId} onChange={chooseRun}>{runOptions}</select></label>}
        </Explained>
        <Explained id="knowledge.model.answer_step">
          {control => <label>Answer model saved step<select {...control} value={step} disabled={!run} onChange={chooseStep}>{stepOptions}</select></label>}
        </Explained>
        <Explained action="knowledge.model.answer_pin">
          {control => <button {...control} className="button kb-field-action" type="button" disabled={!selected || pin.isPending} onClick={pinStep}>Pin answer model</button>}
        </Explained>
      </> : <>
        <Explained id="knowledge.model.search_run">
          {control => <label>Search encoder run<select {...control} value={runId} onChange={chooseRun}>{runOptions}</select></label>}
        </Explained>
        <Explained id="knowledge.model.search_step">
          {control => <label>Search encoder saved step<select {...control} value={step} disabled={!run} onChange={chooseStep}>{stepOptions}</select></label>}
        </Explained>
        <Explained action="knowledge.model.search_pin">
          {control => <button {...control} className="button kb-field-action" type="button" disabled={!selected || pin.isPending} onClick={pinStep}>Pin search encoder</button>}
        </Explained>
      </>}
    </fieldset>
    {((run?.config.trained_on as { dataset_private?: boolean } | null)?.dataset_private === true || privacyRefusal(pin.error) && !consent) && <Explained id="knowledge.model.consent">
      {control => <label className="kb-check">
        <input {...control} type="checkbox" disabled={disabled || pin.isPending} checked={consent} onChange={event => setConsent(event.target.checked)} />
        I agree to use this saved model if it contains private training material.
      </label>}
    </Explained>}
    {pin.isPending && <Loading label={`Checking the saved ${label.toLowerCase()}`} />}
    {pin.isError && <ErrorState error={pin.error} />}
  </div>;
}

/** Only a refusal for private training material asks for the agreement (lab-12e); any
 * other failed pin is shown as it is, with no box that would not change it. */
function privacyRefusal(error: unknown): boolean {
  return error instanceof ApiError && (error.code === "private_training_data" || error.code === "embedding_private_confirmation");
}
