import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router";
import { readOnlyRunsQuery } from "../../api/queries";
import type { RunInfo } from "../../api/types";
import { Explained } from "../../components/ControlHelp";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { savedSteps } from "../explore/index.state";
import { modelQuery, type Evidence, type Model } from "../ngram";
import { useClassicJob, type FitResult, type Limits } from "./api";
import { JobStatus } from "./JobStatus";
import { shortId } from "../../components/recordNames";

/** Why a GPT run cannot be scored beside this count model, or undefined when it can. */
export function referenceProblem(run: RunInfo, model: Model): string | undefined {
  if (run.kind !== "gpt") return "Not a GPT run.";
  if (!savedSteps(run).length) return "No saved step yet.";
  if (run.config.use_causal_mask === false) return "Trained without the causal mask, so it could see the answer.";
  if (run.config.dataset_id !== model.dataset_id || run.config.tokeniser_id !== model.tokeniser_id) return "Trained on another dataset or tokeniser.";
  const evidence = run.config.input_evidence as Partial<Evidence> | undefined;
  const expected = model.input_evidence;
  const same = !!evidence?.splits && (["train", "val"] as const).every(split =>
    evidence.splits?.[split]?.ids_sha256 === expected.splits[split].ids_sha256 && evidence.splits[split].tokens === expected.splits[split].tokens);
  return same ? undefined : "Trained on a different version of the token IDs.";
}

/** Choose the count model whose inputs every model will use, an optional GPT, and the boosting settings. */
export function FitForm({ limits, job }: { limits: Limits; job: ReturnType<typeof useClassicJob<FitResult>> }) {
  const catalogue = useQuery(modelQuery);
  const runs = useQuery(readOnlyRunsQuery);
  // ?model=, ?run= and ?step= choose the inputs, so a link can open this form ready to fit.
  const [search] = useSearchParams();
  const [modelId, setModelId] = useState(search.get("model") ?? "");
  const [runId, setRunId] = useState(search.get("run") ?? "");
  const [step, setStep] = useState<number | undefined>(search.has("step") ? Number(search.get("step")) : undefined);
  const [rounds, setRounds] = useState("50");
  const [depth, setDepth] = useState("3");
  const models = (catalogue.data?.models ?? []).filter((m): m is Model => !("error" in m));
  const model = models.find(m => m.id === modelId) ?? models[0];
  const eligible = model ? (runs.data ?? []).filter(run => !referenceProblem(run, model)) : [];
  const run = eligible.find(r => r.id === runId);
  const steps = run ? savedSteps(run) : [];
  const chosenStep = step !== undefined && steps.includes(step) ? step : steps.at(-1);
  const roundCount = Number(rounds);
  const valid = Number.isInteger(roundCount) && roundCount >= 1 && roundCount <= limits.max_rounds;
  function fit() {
    if (!model || !valid || job.busy) return;
    void job.start("/api/classic/fit", {
      model_id: model.id, boost_rounds: roundCount, boost_depth: Number(depth),
      reference: run && chosenStep !== undefined ? { run_id: run.id, step: chosenStep } : null,
    });
  }
  if (catalogue.isError) return <ErrorState error={catalogue.error} retry={() => void catalogue.refetch()} />;
  if (catalogue.isPending) return <Loading label="Loading saved count models" />;
  if (!models.length) return <Empty title="No saved count model yet"
    hint="Every model here learns from the exact token IDs a count model was fitted on, so they all answer on the same held-back positions. Fit one in the N-gram lab first; it takes about a second on the built-in sample."
    action={<Link className="button" to="/ngram">Open the N-gram lab</Link>} />;
  return <form className="classic-form" onSubmit={event => { event.preventDefault(); fit(); }}>
    <fieldset disabled={job.busy} className="classic-fields">
      <legend>Inputs</legend>
      <Explained id="classic.fit.model">{control => <label>Saved count model<select {...control} value={model!.id} onChange={e => { setModelId(e.target.value); setRunId(""); }}>
        {models.map(m => <option key={m.id} value={m.id}>{m.dataset_name} · {m.order === 2 ? "bigram" : "trigram"} · {m.tokeniser_type} tokeniser · {shortId(m.id, "countModel")}</option>)}
      </select></label>}</Explained>
      {runs.isError ? <ErrorState error={runs.error} retry={() => void runs.refetch()} /> : runs.isPending ? <Loading label="Loading GPT runs" /> : <>
        <Explained id="classic.fit.reference">{control => <label>GPT to compare<select {...control} value={run?.id ?? ""} onChange={e => { setRunId(e.target.value); setStep(undefined); }}>
          <option value="">None</option>
          {eligible.map(r => <option key={r.id} value={r.id}>{r.id}{r.experiment ? " · " + r.experiment.name : ""}</option>)}
        </select></label>}</Explained>
        {run && <Explained id="classic.fit.reference_step">{control => <label>GPT saved step<select {...control} value={chosenStep} onChange={e => setStep(Number(e.target.value))}>
          {steps.map(s => <option key={s} value={s}>{s}</option>)}
        </select></label>}</Explained>}
      </>}
      <Explained id="classic.fit.rounds">{control => <label>Boosting rounds<input {...control} type="number" min={1} max={limits.max_rounds} step={1} required value={rounds} onChange={e => setRounds(e.target.value)} /></label>}</Explained>
      <Explained id="classic.fit.boost_depth">{control => <label>Depth of each boosting tree<select {...control} value={depth} onChange={e => setDepth(e.target.value)}>
        {[...Array(limits.max_boost_depth).keys()].map(i => i + 1).map(d => <option key={d} value={d}>{d}</option>)}
      </select></label>}</Explained>
    </fieldset>
    {model && !eligible.length && runs.isSuccess && <p>No saved GPT was trained on exactly these token IDs, so the comparison will show the count model and the three classic models only. <Link to={`/train?dataset_id=${model.dataset_id}&tokeniser_id=${model.tokeniser_id}`}>Set up a GPT on the same inputs</Link>.</p>}
    {!valid && <p role="alert">Choose from 1 to {limits.max_rounds} boosting rounds.</p>}
    <div className="classic-actions">
      <Explained action="classic.fit.fit">{control => <button {...control} className="button button--primary" disabled={!valid || job.busy}>Build the table and fit</button>}</Explained>
      {job.busy && <Explained action="classic.fit.cancel">{control => <button {...control} type="button" className="button" disabled={!job.jobId} onClick={job.cancel}>Stop fitting</button>}</Explained>}
    </div>
    <JobStatus job={job} retry={valid ? fit : undefined} />
  </form>;
}
