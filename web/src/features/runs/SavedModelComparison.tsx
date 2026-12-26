import { useCallback, useEffect, useId, useRef, useState } from "react";
import { Explained } from "../../components/ControlHelp";
import { Link } from "react-router";
import { ApiError } from "../../api/client";
import type { PrivateModelWarning, RunInfo } from "../../api/types";
import { formatCount } from "../../components/format";
import { runPrivacyWarning, usePrivateModelConsent } from "../../components/PrivateModelConsent";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { accessRequired, sessionGeneration, useAccessRequired } from "../../api/accessSession";
import { isEncoderRun } from "../embeddings/index.minilm";
import { evaluateEncoderPath, inspectEncoderPath } from "../embeddings";
import { observeStep, type SavedObservation } from "../microscope/index.modelState";
import { microscopeSearch } from "../microscope/index.paths";
import { archiveOffline } from "../../components/ArchiveNotice";
import { shortId } from "../../api/runQueries";
import { ComparedArrays, ComparedPrompts } from "./ComparedPrompts";
import { MatchedValidation } from "./MatchedValidation";
import { savedChoices, sameSave, type SaveChoice } from "./savedComparison";

type ArmResult = { observation: SavedObservation } | { error: unknown };
type PairResult = { scope: string; deadline: number; left?: ArmResult; right?: ArmResult; working: boolean };

const shortDate = new Intl.DateTimeFormat("en-GB", { dateStyle: "medium", timeZone: "UTC" });
const consentRequired: PrivateModelWarning = {
  code: "private_training_data", dataset_id: "", dataset_name: "Recorded private dataset",
  message: "The selected save uses private training data. Confirm access before reading it.",
};

function SelectionCard({ name, run, selected, result, notice, choose }: {
  name: "A" | "B"; run: RunInfo; selected: SaveChoice | undefined; result: ArmResult | undefined;
  notice: React.ReactNode; choose: (next: SaveChoice | undefined) => void;
}) {
  const choices = savedChoices(run);
  const encoder = isEncoderRun(run);
  const offline = archiveOffline(run) || run.checkpoint_location_connected === false;
  const kind = run.kind === "gpt" ? "GPT" : run.kind === "embedding" ? "Scratch encoder"
    : run.kind === "minilm" ? "MiniLM encoder" : run.kind;
  const date = new Date(run.created_at);
  const manifest = result && "observation" in result ? result.observation.manifest : undefined;
  const architecture = manifest?.architecture;
  return <section className="compare-model-card" aria-label={`Model ${name}`}>
    <h3>{name} · {kind} · {shortId(run.id)}</h3>
    <p>{encoder ? "Ranks passages for a question. A search assistant can use those passages as evidence."
      : run.kind === "gpt" ? "Predicts the next token. Chat uses those predictions to write a reply."
        : "See this model’s own saved evaluation for the task it supports."}</p>
    <p>Run created {Number.isNaN(date.valueOf()) ? "on an unavailable date" : shortDate.format(date)}. <Link to={`/runs/${run.id}`}>Open run {name}</Link>.</p>
    {choices.length > 0 && <Explained id="runs.saved.step">
      {control => <label className="field">
      <span className="field__label">{`Saved step for ${name}`}</span>
      <select {...control} className="field__input" value={selected?.step ?? ""} onChange={event =>
        choose(choices.find(choice => choice.step === Number(event.target.value)))}>
        <option value="" disabled>Choose a saved step</option>
        {choices.map(choice => <option value={choice.step} key={choice.step}>
          {choice.step === 0 ? "Step 0 · starting weights" : `Step ${formatCount(choice.step)} · ${choice.format}`}
        </option>)}
      </select>
    </label>}
    </Explained>}
    {offline ? <p role="status">The saved weights are disconnected. Reconnect the recorded storage to verify them.</p>
      : !selected ? <p>No saved weights are available for this run.</p>
      : encoder ? <div className="compare-model-links">
        <Link to={evaluateEncoderPath(run.id, selected.step)}>Evaluate this encoder · {shortId(run.id)}</Link>
        <Link to={inspectEncoderPath(run.id, selected.step)}>Inspect the saved encoder</Link>
      </div> : notice}
    {result && "error" in result && <ErrorState error={result.error} />}
    {manifest && architecture && <>
      <dl className="compare-model-facts">
        <div><dt>Saved type</dt><dd>{manifest.format === "checkpoint" ? "Full checkpoint" : "Weights-only snapshot"}</dd></div>
        <div><dt>Model build</dt><dd>{architecture.n_layer} layers · {architecture.n_head} heads per layer · width {architecture.n_embd}</dd></div>
        <div><dt>Input limit</dt><dd>{formatCount(architecture.block_size)} tokens</dd></div>
        <div><dt>Frozen vocabulary</dt><dd>{formatCount(architecture.vocab_size)} entries · {manifest.tokeniser.type}</dd></div>
        <div><dt>Unique parameters</dt><dd>{formatCount(architecture.parameter_count)}</dd></div>
        <div><dt>Saved weight data</dt><dd>{formatCount(architecture.parameter_bytes)} bytes</dd></div>
        <div><dt>Actual file size</dt><dd>{formatCount(manifest.file_bytes)} bytes</dd></div>
        <div><dt>Revision</dt><dd><code>{manifest.revision}</code></dd></div>
        <div><dt>Vocabulary fingerprint</dt><dd><code>{manifest.tokeniser.sha256}</code></dd></div>
      </dl>
      <details><summary>Exact source record for {name}</summary>
        <p>Shared arrays count once. The weight payload and full saved file describe storage. Runtime memory needs its own measurement.</p>
        <pre>{result && "observation" in result && result.observation.raw}</pre>
      </details>
      <p>Opening a panel verifies the currently available saved file in that workspace.</p>
      <div className="compare-model-links">
        <Link to={`/microscope?${microscopeSearch({ runId: run.id, step: manifest.step, view: "architecture" })}`}>Open architecture for {name}</Link>
        <Link to={`/microscope?${microscopeSearch({ runId: run.id, step: manifest.step, view: "tensors" })}`}>Open saved tensors for {name}</Link>
      </div>
    </>}
  </section>;
}

export function SavedModelComparison({ left, right }: { left: RunInfo; right: RunInfo }) {
  const title = useId();
  const [choiceA, setA] = useState(() => savedChoices(left).at(-1));
  const [choiceB, setB] = useState(() => savedChoices(right).at(-1));
  const [refusedA, setRefusedA] = useState(false);
  const [refusedB, setRefusedB] = useState(false);
  const a = usePrivateModelConsent(left.id, runPrivacyWarning(left) ?? (refusedA ? consentRequired : undefined));
  const b = usePrivateModelConsent(right.id, runPrivacyWarning(right) ?? (refusedB ? consentRequired : undefined));
  const active = useRef<AbortController | null>(null);
  const [record, setRecord] = useState<PairResult>();
  const [sourceFailure, setSourceFailure] = useState<{ scope: string; side: "A" | "B" | "both"; message: string }>();
  const locked = useAccessRequired();
  const generation = sessionGeneration();
  const availableA = savedChoices(left).some(choice => sameSave(choice, choiceA));
  const availableB = savedChoices(right).some(choice => sameSave(choice, choiceB));
  const eligibleA = left.kind === "gpt" && availableA && !archiveOffline(left) && left.checkpoint_location_connected !== false;
  const eligibleB = right.kind === "gpt" && availableB && !archiveOffline(right) && right.checkpoint_location_connected !== false;
  const scope = JSON.stringify([left.id, right.id, choiceA, choiceB, a.scope, b.scope, a.confirmed, b.confirmed,
    eligibleA, eligibleB, generation, locked]);
  const ready = record?.scope === scope && record.deadline > Date.now() ? record : undefined;
  const deadline = ready?.deadline;
  useEffect(() => {
    if (deadline === undefined) return;
    const expires = deadline;
    function expire() {
      if (expires <= Date.now()) setRecord(current => current?.deadline === expires ? undefined : current);
    }
    const timer = window.setTimeout(expire, Math.max(0, expires - Date.now()));
    window.addEventListener("focus", expire);
    return () => { window.clearTimeout(timer); window.removeEventListener("focus", expire); };
  }, [deadline]);
  const observationA = ready?.left && "observation" in ready.left ? ready.left.observation : undefined;
  const observationB = ready?.right && "observation" in ready.right ? ready.right.observation : undefined;
  const sourceScope = useRef(scope);
  sourceScope.current = scope;
  const authorise = useCallback(() => sourceScope.current === scope && Date.now() < (deadline ?? 0) &&
    !accessRequired() && sessionGeneration() === generation, [scope, deadline, generation]);
  const sourceChanged = useCallback((side: "A" | "B" | "both", error: unknown) => {
    if (error instanceof ApiError && error.code === "private_training_data") {
      if (side !== "B") setRefusedA(true);
      if (side !== "A") setRefusedB(true);
    }
    setSourceFailure({ scope, side, message: "Verify the saved models again before comparing." });
    setRecord(undefined);
  }, [scope]);
  useEffect(() => {
    setRecord(current => current?.scope === scope ? current : undefined);
    return () => active.current?.abort();
  }, [scope]);

  async function verify() {
    if (locked || (!eligibleA && !eligibleB) || (eligibleA && a.blocked) || (eligibleB && b.blocked)) return;
    active.current?.abort();
    const controller = new AbortController();
    active.current = controller;
    const { signal } = controller;
    const deadline = Date.now() + 15 * 60_000;
    function authorised() {
      return active.current === controller && Date.now() < deadline && !signal.aborted && !accessRequired() && sessionGeneration() === generation;
    }
    async function read(run: RunInfo, choice: SaveChoice, confirm: boolean, refuse: (value: boolean) => void): Promise<ArmResult> {
      try {
        const observation = await observeStep(run.id, choice.step, confirm, undefined, signal, undefined, choice.format);
        return { observation };
      } catch (error) {
        if (authorised() && error instanceof ApiError && error.code === "private_training_data") refuse(true);
        return { error };
      }
    }
    setSourceFailure(undefined);
    setRecord({ scope, deadline, working: true });
    try {
      const leftResult = eligibleA && choiceA ? await read(left, choiceA, a.confirmed, setRefusedA) : undefined;
      if (!authorised()) return;
      setRecord({ scope, deadline, left: leftResult, working: true });
      const rightResult = eligibleB && choiceB ? await read(right, choiceB, b.confirmed, setRefusedB) : undefined;
      if (authorised()) setRecord({ scope, deadline, left: leftResult, right: rightResult, working: false });
    } finally {
      if (active.current === controller) active.current = null;
    }
  }

  const twoDecoders = left.kind === "gpt" && right.kind === "gpt";
  const twoEncoders = isEncoderRun(left) && isEncoderRun(right);
  return <section className="compare-section compare-saved-models" aria-labelledby={title}>
    <h2 className="section__title" id={title}>Compare saved models</h2>
    <p>{twoDecoders ? "Choose two saves to see what each model reads and predicts. Independently trained weights have their own feature coordinates."
      : twoEncoders ? "See what each encoder ranks for a question. Open its saved evaluation to read the actual candidate passages and ranks."
        : "These models have different tasks or saved evidence. Follow each result to the task it measures."}</p>
    <div className="compare-model-grid">
      <SelectionCard name="A" run={left} selected={choiceA} result={ready?.left} notice={a.notice} choose={setA} />
      <SelectionCard name="B" run={right} selected={choiceB} result={ready?.right} notice={b.notice} choose={setB} />
    </div>
    {twoEncoders
      ? <p>Both models rank passages. Compare their results when the question, candidate passages and relevance grades match.</p>
      : !twoDecoders && <p>Different tasks need separate evidence. A next-token probability and a passage rank answer different questions.</p>}
    {locked ? <Empty title="Access required" hint="Unlock the lab before verifying a saved model." />
      : (eligibleA || eligibleB) && <Explained action="runs.saved.verify">
        {control => <button {...control} type="button" className="button button--primary"
          disabled={ready?.working || (eligibleA && a.blocked) || (eligibleB && b.blocked)}
          onClick={() => void verify()}>{twoDecoders ? "Verify saved GPT models" : "Verify saved GPT model"}</button>}
      </Explained>}
    {ready?.working && <Loading label="Verifying the selected saved weights" />}
    {sourceFailure?.scope === scope && <p role="status">{sourceFailure.side === "both" ? "The paired sources need checking." : `Model ${sourceFailure.side} needs checking.`} {sourceFailure.message}</p>}
    {observationA && observationB && !ready?.working && <>
      <ComparedPrompts left={{ run: left, observation: observationA }} right={{ run: right, observation: observationB }}
        authorise={authorise} onFailure={sourceChanged} />
      <ComparedArrays left={{ run: left, observation: observationA }} right={{ run: right, observation: observationB }}
        authorise={authorise} onFailure={sourceChanged} />
      <MatchedValidation left={{ run: left, observation: observationA }} right={{ run: right, observation: observationB }}
        authorise={authorise} onFailure={error => sourceChanged("both", error)} />
    </>}
  </section>;
}
