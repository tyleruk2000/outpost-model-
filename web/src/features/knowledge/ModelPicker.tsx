import { useMutation, useQuery } from "@tanstack/react-query";
import { useLayoutEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { readOnlyRunsQuery } from "../../api/queries";
import type { RunInfo } from "../../api/types";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { stepTitle } from "../microscope/stepLabels";
import { knowledge } from "./api";
import { short } from "./Teaching";
import type { PinnedEncoder, PinnedNative } from "./types";

const steps = (run: RunInfo) => [...new Set(run.steps_available ?? [...run.checkpoints, ...(run.snapshots ?? [])])].sort((a, b) => a - b);
const title = (run: RunInfo) => typeof run.config.name === "string" && run.config.name.trim() ? run.config.name : short(run.id);
type Point = { run_id: string; step: number; confirm_private: boolean };
type BaseProps = { disabled: boolean; onChange: () => void; initial?: { run_id: string; step: number } | undefined };
type Props = BaseProps & (
  { purpose: "answer"; onPinned: (value: PinnedNative) => void } |
  { purpose: "search"; onPinned: (value: PinnedEncoder) => void }
);

export function ModelPicker(props: Props) {
  const { purpose, disabled, onChange, initial } = props;
  const runs = useQuery(readOnlyRunsQuery);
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
  return <div className="kb-stack">
    {runs.isPending && <Loading label={`Loading saved ${label.toLowerCase()} runs`} />}
    {runs.isError && <ErrorState error={runs.error} retry={() => void runs.refetch()} />}
    {runs.isSuccess && !eligible.length && <Empty title={purpose === "answer" ? "No saved GPT checkpoints" : "No saved scratch encoders"}
      hint={purpose === "answer" ? "Train a GPT and save a step, or connect to local Ollama." : "Train a scratch encoder, or use word search."}
      action={<Link to={purpose === "answer" ? "/train" : "/embeddings"}>{purpose === "answer" ? "Open Train" : "Open Embeddings"}</Link>} />}
    <fieldset className="kb-fields" disabled={disabled || pin.isPending}>
      <label>{label} run<select value={runId} onChange={event => {
        const next = eligible.find(item => item.id === event.target.value);
        setRun(event.target.value); setStep(next ? String(steps(next).at(-1)) : ""); change();
      }}><option value="">Choose a run</option>
        {runId && !run && <option value={runId} disabled>Run {short(runId)} unavailable</option>}
        {eligible.map(item => <option value={item.id} key={item.id}>{title(item)} · {short(item.id)}</option>)}
      </select></label>
      <label>{label} saved step<select value={step} disabled={!run} onChange={event => { setStep(event.target.value); change(); }}>
        <option value="">Choose a saved step</option>
        {run && steps(run).map(value => <option key={value} value={value}>{stepTitle(run, value)}</option>)}
      </select></label>
      <button className="button kb-field-action" type="button" disabled={!selected || pin.isPending} onClick={() =>
        pin.mutate({ run_id: runId, step: Number(step), confirm_private: consent })}>Pin {label.toLowerCase()}</button>
    </fieldset>
    {((run?.config.trained_on as { dataset_private?: boolean } | null)?.dataset_private === true || pin.error && !consent) && <label className="kb-check">
      <input type="checkbox" disabled={disabled || pin.isPending} checked={consent} onChange={event => setConsent(event.target.checked)} />
      I agree to use this saved model if it contains private training material.
    </label>}
    {pin.isPending && <Loading label={`Checking the saved ${label.toLowerCase()}`} />}
    {pin.isError && <ErrorState error={pin.error} />}
  </div>;
}
