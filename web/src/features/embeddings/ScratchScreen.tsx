import { useQuery } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router";
import { runsQuery } from "../../api/queries";
import type { RunInfo } from "../../api/types";
import { Page } from "../../components/Page";
import { usePrivateModelConsent } from "../../components/PrivateModelConsent";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { ArchiveNotice, archiveOffline } from "../storage/ArchiveNotice";
import { prepareEvidencePath } from "./evidenceLinks";
import { BundleHeading } from "./Bundle";
import { EncoderStudy } from "./EncoderStudy";
import { EncoderRanks } from "./EncoderRanks";
import { DevelopmentEvaluation } from "./DevelopmentEvaluation";
import { MiniLMBase, MiniLMRun } from "./MiniLMViews";
import { isEncoderRun, miniLMInput } from "./minilmApi";
import { inputEvidence } from "./scratchApi";
import { evaluateEncoderPath, inspectEncoderPath } from "./scratchLinks";
import { StepSelect } from "./ScratchControls";
import { fullStep } from "./scratchState";
import "./corpus.css";
import "./scratch.css";

export function EncoderInspect() { return <ScratchScreen mode="inspect" />; }
export function EncoderEvaluate() { return <ScratchScreen mode="evaluate" />; }

function ScratchScreen({ mode }: { mode: "inspect" | "evaluate" }) {
  const [search, setSearch] = useSearchParams();
  const runs = useQuery(runsQuery);
  const requested = search.get("run");
  const base = search.get("base") === "minilm";
  const encoders = runs.data?.filter(isEncoderRun) ?? [];
  const run = base ? undefined : requested === null
    ? encoders.find(candidate => candidate.checkpoints.length && !archiveOffline(candidate)) ?? encoders[0]
    : runs.data?.find(candidate => candidate.id === requested);
  const title = mode === "inspect" ? "Inspect encoder" : "Evaluate encoder";
  const full = search.get("step");
  const linkRun = requested ?? run?.id;
  const change = (runId: string, exact?: string) => setSearch(runId === "base" ? { base: "minilm" }
    : { run: runId, ...(exact !== undefined ? { step: exact } : {}) });
  const bundles = run?.config.pair_bundle_id;
  const inspectPath = base ? "/embeddings/inspect?base=minilm" : inspectEncoderPath(linkRun, full);
  const evaluatePath = base ? "/embeddings/evaluate?base=minilm" : evaluateEncoderPath(linkRun, full);
  return <Page title={title} lede={mode === "inspect"
    ? "See how one saved encoder turns a question and a passage into numbers the search can compare."
    : "Check whether the same document search returns more useful passages after training."}
    actions={<Link className="button" to="/guides/embedding-training">Encoder training guide</Link>}>
    <div className="corpus corpus-stack">
      <nav className="corpus-view-switch" aria-label="Embeddings stages">
        <Link className="button" to={typeof bundles === "string" ? prepareEvidencePath(bundles) : "/embeddings"}>Prepare</Link>
        <Link className="button" aria-current={mode === "inspect" ? "page" : undefined}
          to={inspectPath}>Inspect</Link>
        <Link className="button" aria-current={mode === "evaluate" ? "page" : undefined}
          to={evaluatePath}>Evaluate</Link>
      </nav>
      {runs.isPending && <Loading label="Loading encoder runs" />}
      {runs.isError && <ErrorState error={runs.error} retry={() => void runs.refetch()} />}
      {(runs.isSuccess || base) && <label className="scratch-run-choice">{base || encoders.some(item => item.kind === "minilm") ? "Encoder run or base" : "Scratch encoder run"}
        <select value={base ? "base" : run?.id ?? requested ?? ""} onChange={event => change(event.target.value)}>
          <option value="" disabled>Choose a run</option>
          <option value="base">Untouched MiniLM</option>
          {(requested && (!run || !isEncoderRun(run))) && <option value={requested} disabled>Requested run · {requested}</option>}
          {encoders.map(item => <option key={item.id} value={item.id}>
            {item.kind === "minilm" ? "MiniLM · " + (miniLMInput(item)?.corpus_label ?? "Saved encoder")
              : inputEvidence(item)?.corpus_label ?? "Scratch encoder"} · {item.id.slice(0, 8)} · {item.status}
          </option>)}
        </select>
      </label>}
      {base && <MiniLMBase mode={mode} />}
      {runs.isSuccess && !base && !run && <Empty title={requested === null ? "No scratch encoder yet" : "Requested run unavailable"}
        hint={requested === null ? "Train an encoder on prepared questions and passages, then open its saved updates." : "Choose another run or return to Runs."}
        action={<Link to={requested === null ? "/train?kind=embedding" : "/runs"}>{requested === null ? "Train an encoder" : "Back to Runs"}</Link>} />}
      {run && !isEncoderRun(run) && <Empty title="This run is a different model kind"
        hint="Choose a saved encoder to inspect. Open this run to see the views it supports."
        action={<Link to={`/runs/${encodeURIComponent(run.id)}`}>Open the requested run</Link>} />}
      {run?.kind === "embedding" && <ScratchRun key={run.id} run={run} mode={mode} requested={full}
        setStep={step => change(run.id, step)} />}
      {run?.kind === "minilm" && <MiniLMRun key={run.id} run={run} mode={mode} requested={full}
        setStep={step => change(run.id, step)} />}
      {mode === "evaluate" && <DevelopmentEvaluation />}
      <Link to="/guides/embedding-training#follow-the-same-calculation-outside-the-app">Repeat a measured calculation in the terminal</Link>
    </div>
  </Page>;
}

function ScratchRun({ run, mode, requested, setStep }: {
  run: RunInfo; mode: "inspect" | "evaluate"; requested: string | null; setStep: (step: string) => void;
}) {
  const evidence = inputEvidence(run);
  const consent = usePrivateModelConsent(run.id, evidence?.private ? {
    code: "private_training_data", dataset_id: evidence.bundle_id, dataset_name: evidence.corpus_label,
    message: "This run uses a private corpus. Inspecting or evaluating a save can show its text and measurements, including when you choose the starting weights.",
  } : undefined);
  const steps = [...run.checkpoints].sort((a, b) => a - b);
  const selected = requested ?? steps.at(-1)?.toString() ?? "";
  const step = fullStep(selected);
  const valid = step !== null && steps.includes(step);
  const permission = JSON.stringify([consent.scope, consent.confirmed, evidence?.bundle_id, evidence?.private]);
  const bundleId = evidence?.bundle_id;
  const actionBlocked = consent.blocked || archiveOffline(run) || !steps.length || !bundleId;
  return <section className="corpus-panel scratch-workspace" aria-label={mode === "inspect" ? "Saved encoder inspection" : "Saved encoder evaluation"}>
    <BundleHeading>{mode === "inspect" ? "Follow one saved encoder" : "Compare two saved updates"}</BundleHeading>
    <div className="corpus-actions">
      {evidence && <Link to={prepareEvidencePath(evidence.bundle_id)}>{evidence.corpus_label}</Link>}
      <Link to={`/runs/${encodeURIComponent(run.id)}`}>Open run and checkpoints</Link>
    </div>
    <ArchiveNotice run={run} />
    {!bundleId && <Empty title="Saved corpus identity unavailable" hint="Open Runs to check this encoder’s recorded settings." />}
    {mode === "inspect" && !!steps.length && <StepSelect label="Saved update" steps={steps} value={selected} select={setStep} />}
    {!steps.length && <Empty title="No full checkpoint yet" hint="Wait for the run to save its starting weights." />}
    {mode === "inspect" && !!steps.length && !valid && <p className="corpus-warning" role="status">
      {selected ? `Update ${selected}` : "The requested update"} is unavailable. Choose a full saved checkpoint.
    </p>}
    {consent.notice}
    {!actionBlocked && bundleId && (mode === "evaluate"
      ? <EncoderRanks key={JSON.stringify(requested)} run={run} bundle={bundleId} requested={requested} steps={steps}
        confirmed={consent.confirmed} permission={permission} />
      : valid && step !== null && <EncoderStudy key={step} run={run} bundle={bundleId} step={step}
        confirmed={consent.confirmed} permission={permission} />)}
  </section>;
}
