import { useQuery } from "@tanstack/react-query";
import { useId, useLayoutEffect, useRef, useState, useSyncExternalStore } from "react";
import { Link, useLocation, useSearchParams } from "react-router";
import { readOnlyRunsQuery } from "../../api/queries";
import { ApiError } from "../../api/client";
import type { SavedModelFormat } from "../../api/types";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { runPrivacyWarning, usePrivateModelConsent } from "../../components/PrivateModelConsent";
import { LearningFlow } from "../../components/LearningFlow";
import { formatCount } from "../../components/format";
import { runOptionLabel, useRecordNames } from "../../components/recordNames";
import { RUN_STATUS_LABELS } from "../runs/queries";
import { datasetQuery } from "../datasets/queries";
import { savedSteps } from "../explore/state";
import { observeStep } from "../microscope/modelState";
import { readSavedModelFormat } from "../microscope/paths";
import { readLessonInputs } from "./inputs";
import { startCapture, readCapture, cancelCapture } from "../microscope/debugger/debuggerApi";
import { generatePrompt, observePrompt } from "../microscope/prompt/promptApi";
import { clearLesson, createLesson, changeLesson, readLesson, subscribeLesson, sameLesson, selectLessonInput, type Lesson } from "./session";
import { readCatalogue } from "../microscope/tensors/tensorApi";
import { CapturedReplay } from "../microscope/debugger/CapturedReplay";
import { ProbeControls, lessonProbe } from "./ProbeControls";
import { StageEvidence } from "./StageEvidence";
import { ReadingModes } from "../learning/ReadingModes";
import { ReadingPlayback } from "../learning/ReadingPlayback";
import { TrainingExample, pieceName } from "../learning/TrainingExample";
import { ArchitectureEvidence } from "./ArchitectureEvidence";
import type { TargetData } from "../microscope/targets/targetsApi";
import { stages } from "./stages";
import "../microscope/targets/targets.css";
import "../microscope/debugger/debugger.css";
import "./follow.css";
import { partNumber } from "../../components/partNumbers";

function pause(signal: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    const done = () => { signal.removeEventListener("abort", abort); resolve(); };
    const timer = window.setTimeout(done, 450);
    const abort = () => { clearTimeout(timer); reject(signal.reason); };
    signal.addEventListener("abort", abort, { once: true });
    if (signal.aborted) abort();
  });
}
type LinkedSave = { run: string; step: number; format?: SavedModelFormat; revision?: string };

const batchUnavailable: Record<NonNullable<TargetData["next_batch"]["reason"]>, string> = {
  weights_only: "This file saved only the weights. Recreating the next batch needs a training checkpoint.",
  no_scheduled_update: "This save is at the end of the training schedule. There is no next batch.",
  invalid_batch_state: "The saved state cannot recreate its next batch.",
  invalid_sampling: "The lab could not choose the next batch from this saved training split.",
};

export function FollowScreen() {
  const [search] = useSearchParams(), location = useLocation();
  const [run] = search.getAll("run"), [rawStep] = search.getAll("step");
  const revision = location.state?.revision;
  const format = readSavedModelFormat(search);
  const validRevision = typeof revision === "string" && /^[0-9a-f]{64}$/.test(revision);
  const validSource = search.getAll("run").length === 1 && search.getAll("step").length === 1
    && run && /^[0-9a-f]{12}$/.test(run) && rawStep && /^(0|[1-9][0-9]*)$/.test(rawStep) && Number.isSafeInteger(Number(rawStep));
  if (format !== undefined && (format === "invalid" || !validSource || (revision !== undefined && !validRevision))) {
    return <Page title="Follow one example"><Empty title="Requested save unavailable"
      hint="Open the saved model from its run to choose a verified training example."
      action={<Link to="/runs">Back to every run</Link>} /></Page>;
  }
  const link: LinkedSave | undefined = validSource ? {
    run, step: Number(rawStep), format, revision: validRevision ? revision : undefined,
  } : undefined;
  return <FollowWorkspace key={JSON.stringify(link) ?? "unlinked"} link={link}/>;
}

function FollowWorkspace({link}: {link?:LinkedSave}) {
  const runs = useQuery({ ...readOnlyRunsQuery, refetchOnMount: "always" });
  const lesson = useSyncExternalStore(subscribeLesson, readLesson);
  const [runId, setRunId] = useState(link?.run ?? lesson?.observation.selection.runId ?? "");
  const [step, setStep] = useState(link?.step ?? lesson?.observation.selection.step ?? 0);
  const linkedRun = link?.run, linkedStep = link?.step, linkedFormat = link?.format, linkedRevision = link?.revision;
  useLayoutEffect(() => {
    const previous = readLesson()?.observation;
    const selection = previous?.selection;
    if (selection && linkedRun && (selection.runId !== linkedRun || selection.step !== linkedStep ||
      (linkedFormat && previous.manifest.format !== linkedFormat) ||
      (linkedRevision && selection.revision !== linkedRevision))) clearLesson();
  }, [linkedRun, linkedStep, linkedFormat, linkedRevision]);
  const [mode, setMode] = useState<"next_batch" | "stream_window">("stream_window");
  const [offset, setOffset] = useState("0");
  const help = useId();
  const explain = {
    example: useExplained("follow.setup.example"), start: useExplained("follow.setup.start"), begin: useExplained("follow.setup.begin", "action"),
    clear: useExplained("follow.lesson.clear", "action"), pin: useExplained("follow.lesson.pin", "action"), unpin: useExplained("follow.lesson.unpin", "action"),
    calculate: useExplained("follow.lesson.calculate", "action"), capture: useExplained("follow.lesson.capture", "action"), generate: useExplained("follow.lesson.generate", "action"),
  };
  const names = useRecordNames();
  const [busy, setBusy] = useState(""); const [error, setError] = useState<unknown>();
  const pending = useRef<AbortController | null>(null);
  const [privateRefusal, setPrivateRefusal] = useState(false);
  const run = runs.data?.find(value => value.id === runId);
  const datasetId = typeof run?.config.dataset_id === "string" ? run.config.dataset_id : lesson?.targets.dataset?.id;
  const dataset = useQuery({ ...datasetQuery(datasetId ?? ""), enabled: !!datasetId, refetchOnMount: "always" });
  const privacyReady = (!datasetId || (dataset.isSuccess && dataset.isFetchedAfterMount)) && runs.isSuccess && runs.isFetchedAfterMount;
  const warning = (run && runPrivacyWarning(run)) ?? (dataset.data?.private ? {
    code: "private_training_data" as const, dataset_id: datasetId!, dataset_name: dataset.data.name,
    message: "The current source dataset is private. This lesson can reveal its writing and the model’s learned values.",
  } : undefined);
  const consent = usePrivateModelConsent(runId, warning ?? (privateRefusal ? {
    code: "private_training_data", dataset_id: "", dataset_name: "",
    message: "The server reports private training data. This lesson can reveal the original writing and learned values.",
  } : undefined));
  const retainedConsent = !!lesson?.observation.selection.confirmPrivate && lesson.consentScope === consent.scope;
  const blocked = consent.blocked && !retainedConsent;
  const confirmed = consent.confirmed || retainedConsent;
  const sourceMissing = !!lesson && runs.isSuccess && runs.isFetchedAfterMount && (!run || !savedSteps(run).includes(lesson.observation.selection.step));
  const heading = useRef<HTMLHeadingElement>(null);
  useLayoutEffect(() => () => { pending.current?.abort(); pending.current = null; }, []);
  const changedDataset = !!lesson?.targets.dataset?.current_fingerprint && !!dataset.data?.fingerprint
    && lesson.targets.dataset.current_fingerprint !== dataset.data.fingerprint;
  useLayoutEffect(() => {
    if (blocked || changedDataset || dataset.isError || sourceMissing || runs.isError) { pending.current?.abort(); clearLesson(); }
  }, [blocked, changedDataset, dataset.isError, sourceMissing, runs.isError]);
  const permitted = !blocked && privacyReady && !!run;
  async function action(label: string, work: (signal: AbortSignal) => Promise<void>) {
    if (pending.current || !permitted) return;
    const controller = new AbortController(); pending.current = controller;
    setBusy(label); setError(undefined);
    try { await work(controller.signal); }
    catch (failure) {
      if (!controller.signal.aborted) {
        if (failure instanceof ApiError && ["private_training_data", "private_target_dataset"].includes(failure.code)) {
          setPrivateRefusal(true); clearLesson();
        }
        if (failure instanceof ApiError && /checkpoint_changed|checkpoint_not_found|identity_mismatch|input_evidence_mismatch|target_dataset_changed|target_dataset_missing|source_changed|run_not_found/.test(failure.code)) clearLesson();
        setError(failure);
      }
    } finally { if (pending.current === controller) { pending.current = null; setBusy(""); } }
  }
  function clear() { pending.current?.abort(); clearLesson(); setError(undefined); }
  async function begin() {
    clearLesson();
    await action("Verifying the saved model and its training inputs", async signal => {
      const requested = link?.run === runId && link.step === step ? link : undefined;
      const observation = await observeStep(runId, step, confirmed, requested?.revision, signal, undefined, requested?.format);
      const selection = mode === "next_batch" ? { mode, split: "train" as const, row: 0, column: 0 }
        : { mode, split: "train" as const, start: Number(offset), width: Math.min(24, observation.manifest.architecture.block_size) };
      const targets = await readLessonInputs(observation.selection, selection, signal, confirmed);
      signal.throwIfAborted();
      if (targets.next_batch.status === "unavailable") {
        const reason = targets.next_batch.reason;
        throw new Error(`${reason ? batchUnavailable[reason] : "The lab could not recreate the next batch."} Choose a short passage from training text to inspect this save.`);
      }
      createLesson(observation, targets, Date.now(), consent.scope);
    });
  }
  async function calculate(value: Lesson) {
    await action("Calculating this saved input without changing weights", async signal => {
      const row = value.targets.rows[value.row]!;
      const prompt = await observePrompt({ primary: value.observation.selection }, {
        input: { kind: "ids", ids: row.inputs, tokeniser_sha256: value.targets.tokeniser.sha256 },
        position: value.position, window_policy: "require_fit", view: { kind: "prediction" },
      }, signal);
      if (sameLesson(value)) changeLesson({ prompt });
    });
  }
  async function capture(value: Lesson) {
    await action("Capturing one isolated training update", async signal => {
      const row = value.targets.rows[value.row]!;
      const source = value.observation.selection;
      const probe = lessonProbe(value);
      const chosen = value.targets.mode === "stream_window";
      const started = await startCapture(source, probe, { arithmetic: true,
        ...(chosen ? { window: { version: 1, start: row.stream_start!, width: row.inputs.length } } : {}) });
      let ready = false;
      try {
        for (let attempt = 0; attempt < 120; attempt++) {
          signal.throwIfAborted();
          const result = await readCapture(source, started.token, probe, signal);
          if (result.phase === "ready") {
            ready = true;
            const savedWindow = result.capture.record.chosen_window;
            if (!result.capture.record.arithmetic || (chosen ? savedWindow?.start !== row.stream_start || savedWindow.width !== row.inputs.length : savedWindow !== undefined)) {
              throw new Error("The capture did not verify the requested lesson variant.");
            }
            const captured = result.capture.record.prepare.batch.inputs[probe.batch_row];
            if (!row.inputs.every((id, i) => captured?.[row.column + i] === id)) throw new Error("The captured batch does not match the lesson’s input.");
            if (sameLesson(value)) changeLesson({ capture: result.capture, previousCapture: undefined, layer: probe.layer, head: probe.head });
            return;
          }
          if (result.phase === "cancelled") throw new Error("The capture was cancelled. Your saved model is unchanged.");
          await pause(signal);
        }
        throw new Error("The capture did not finish within the lesson’s wait limit. Try again after the worker stops.");
      } finally { if (!ready) await cancelCapture(source, started.token).catch(() => {}); }
    });
  }
  async function generate(value: Lesson) {
    await action("Generating three pieces from the named saved model", async signal => {
      const result = await generatePrompt(value.observation.selection, {
        input: { kind: "ids", ids: value.targets.rows[value.row]!.inputs, tokeniser_sha256: value.targets.tokeniser.sha256 },
        settings: { mode: "greedy", steps: 3 }, window_policy: "require_fit",
      }, signal);
      if (sameLesson(value)) changeLesson({ generation: result });
    });
  }
  async function loadWeights(value: Lesson) {
    await action("Reading saved weight names", async signal => {
      const result = await readCatalogue(value.observation.selection, signal);
      if (sameLesson(value)) changeLesson({ catalogue: result.catalogue });
    });
  }
  const manifest = lesson?.observation.manifest;
  const build = manifest?.architecture;
  const captureUnavailable = manifest && (manifest.format !== "checkpoint" ? "This weights-only file has no optimiser state for a training update."
    : manifest.step >= manifest.settings.steps ? "This is the final scheduled step: it has no next training update."
    : build && (build.parameter_count > 262144 || build.vocab_size > 512 || build.block_size > 64 || build.n_embd > 128 || build.n_layer > 4 || build.n_head > 4 || manifest.settings.batch_size > 4 || manifest.file_bytes > 8 * 1024 * 1024)
      ? "This model exceeds the isolated debugger’s small-model limits." : null);
  function visit(stage: number) { changeLesson({ stage }); heading.current?.focus(); }
  const current = stages[lesson?.stage ?? 0]!;
  const row = lesson?.targets.rows[lesson.row];
  const readingMode = lesson?.readingMode ?? "Learn";
  const scheduled = lesson?.targets.next_batch;
  const reproduced = scheduled?.status === "reproduced";
  const sourceDescription = reproduced
    ? `Reproduced batch for update ${scheduled.update} from saved step ${manifest?.step}`
    : `Chosen passage from the training split · saved step ${manifest?.step}`;
  const sourceFormat = manifest?.format === "snapshot" ? " · weights-only snapshot" : "";
  const sourcePosition = row?.stream_start != null ? ` · starts at token ${formatCount(row.stream_start)}` : "";
  const sourceRow = row?.batch_row != null ? ` · batch row ${partNumber(row.batch_row)}` : "";
  const predictionAvailable = !!lesson && lesson.stage >= 6 && lesson.stage <= 12 && !lesson.capture;
  const captureAvailable = !!lesson && lesson.stage >= 6 && lesson.stage <= 16 && !captureUnavailable;
  return <Page title="Follow one example" lede="Keep the same real training example in view: where its numbers came from, what each operation does, and what learning changes.">
    {!lesson && <>
      <p className="follow-intro">You will take one short passage the model practised on and follow it through 18 stages: text becomes token IDs, each ID becomes a list of numbers (a vector), the model scores every possible next piece, the chance it gave the right answer becomes a loss, and one training update changes the weights of a temporary copy. Every number shown is read from your saved model and its training data, or calculated from them.</p>
      <p>Pick a saved model. The lab checks its exact saved file and training inputs. This temporary lesson lasts 15 minutes; reload ends it without deleting your saved models.</p>
      {runs.isPending ? <Loading label="Loading saved models" /> : runs.isError ? <ErrorState error={runs.error} />
        : !runs.data?.some(value => value.kind === "gpt" && savedSteps(value).length) ? <Empty title="No saved model yet" hint="Initialise a tiny model to see its numbers before any training."
          action={<Link to="/tiny-laboratory">Open the tiny laboratory</Link>} /> : <form className="follow-setup" onSubmit={event => { event.preventDefault(); void begin(); }}>
          <Explained id="follow.setup.run">{control => <label className="field"><span>Training run</span><select {...control} disabled={!!busy} value={runId} onChange={event => {
            setRunId(event.target.value); setPrivateRefusal(false); const next = runs.data!.find(value => value.id === event.target.value); setStep(next ? savedSteps(next)[0] ?? 0 : 0);
          }}><option value="">Choose a saved GPT</option>{runs.data.filter(value => value.kind === "gpt" && savedSteps(value).length).map(value =>
            <option key={value.id} value={value.id}>{runOptionLabel(value, names, [RUN_STATUS_LABELS[value.status] ?? value.status,
              `${formatCount(savedSteps(value).length)} ${savedSteps(value).length === 1 ? "save" : "saves"} up to step ${formatCount(Math.max(...savedSteps(value)))}`])}</option>)}</select></label>}</Explained>
          <Explained id="follow.setup.step">{control => <label className="field"><span>Saved step</span><select {...control} value={step} disabled={!run || !!busy} onChange={event => setStep(Number(event.target.value))}>
            {(run ? savedSteps(run) : [0]).map(value => <option key={value} value={value}>{value === 0 ? "0 · before updates" : value}</option>)}</select></label>}</Explained>
          <div className="field follow-example-choice"><label htmlFor={`${help}-example`}>Example</label>
            <select id={`${help}-example`} data-explain="follow.setup.example" aria-describedby={`${explain.example.help.describedId} ${help}-example-hint`} disabled={!!busy} value={mode}
              onChange={event => setMode(event.target.value as typeof mode)}>
              <option value="stream_window">Choose a short passage from training text</option>
              <option value="next_batch">Recreate the next training batch</option>
            </select>
            <p id={`${help}-example-hint`} className="field__help">{mode === "stream_window"
              ? "Read one stretch of the text used for practice, up to 24 input pieces."
              : "The lab recreates the next batch from the checkpoint’s saved position in training. A batch is a group of passages used for one update. No training starts here."}</p>
            <ControlHelp {...explain.example.help} />
          </div>
          {mode === "stream_window" && <div className="field"><label htmlFor={`${help}-start`}>Start at token</label>
            <input id={`${help}-start`} data-explain="follow.setup.start" aria-describedby={`${explain.start.help.describedId} ${help}-start-hint`} disabled={!!busy} type="number"
              min={0} max={8388608} step={1} required value={offset} onChange={event => setOffset(event.target.value)} />
            <p id={`${help}-start-hint`} className="field__help">0 starts at the first piece. 1 skips one piece. Each piece can be a letter, word, space or other token.</p>
            <ControlHelp {...explain.start.help} />
          </div>}
          {consent.notice}<button className="button button--primary" data-action="follow.setup.begin" aria-describedby={explain.begin.help.describedId} disabled={!permitted || !!busy}>Follow this example</button>
          <ControlHelp {...explain.begin.help} />
        </form>}
    </>}
    {busy && <Loading label={busy} />}{error !== undefined && <ErrorState error={error} />}
    {datasetId && dataset.isPending && <Loading label="Checking current dataset privacy" />}
    {dataset.isError && <ErrorState error={dataset.error} />}
    {lesson && privacyReady && !blocked && !changedDataset && !sourceMissing && <>
      <ReadingModes mode={readingMode} change={readingMode => changeLesson({readingMode})} />
      {row && <TrainingExample key={`${lesson.row}-${lesson.position}`} inputs={row.inputs} targets={row.targets} pieces={row.pieces}
        decoded={row.decoded_text} position={lesson.position} select={position => selectLessonInput({position})} disabled={!!busy}
        exercise={readingMode === "Learn" && lesson.stage === 0}
        source={`${sourceDescription}${sourceFormat}${sourcePosition}${sourceRow}`} />}
      <div className="follow-actions">
        <button type="button" className="button" data-action="follow.lesson.clear" aria-describedby={explain.clear.help.describedId} onClick={clear}>Clear lesson</button>
        {row && <button type="button" className="button" data-action="follow.lesson.pin" aria-describedby={explain.pin.help.describedId} onClick={() => changeLesson({pinned: {row: lesson.row, position: lesson.position,
          token: row.inputs[lesson.position]!, target: row.targets[lesson.position]!, probability: lesson.capture?.record.prediction.target_probability,
          origin: lesson.capture ? `isolated capture ${lesson.capture.checksum}` : "verified training window"}})}>{lesson.pinned ? "Replace pinned example" : "Pin this example"}</button>}
      </div>
      <ControlHelp {...explain.clear.help} />
      {row && <ControlHelp {...explain.pin.help} />}
      {lesson.pinned && <aside className="learning-example" aria-label="Pinned example">
        <strong>Pinned at saved step {lesson.observation.selection.step}, row {partNumber(lesson.pinned.row)}, position {partNumber(lesson.pinned.position)}</strong>
        <p>Input ID {lesson.pinned.token} → expected ID {lesson.pinned.target}. Source: {lesson.pinned.origin}.
          {lesson.pinned.probability !== undefined && <> Recorded target probability {lesson.pinned.probability}.</>}</p>
        <button className="button" type="button" data-action="follow.lesson.unpin" aria-describedby={explain.unpin.help.describedId} onClick={() => changeLesson({pinned:undefined})}>Remove pin</button>
        <ControlHelp {...explain.unpin.help} /></aside>}
      <div className="follow-controls">
        <Explained id="follow.lesson.detail">{control => <label>Detail <select {...control} value={lesson.depth} onChange={event => changeLesson({ depth: event.target.value as Lesson["depth"] })}>
          <option value="beginner">Beginner · what, why and how</option><option value="technical">Technical · actual numbers</option><option value="developer">Developer · source and manual commands</option></select></label>}</Explained>
        <Explained id="follow.lesson.position">{control => <label>Prediction position <select {...control} disabled={!!busy} value={lesson.position} onChange={event => selectLessonInput({ position: Number(event.target.value) })}>
          {lesson.targets.rows[lesson.row]!.inputs.map((id, i) => {
            const piece = lesson.targets.rows[lesson.row]!.pieces[i];
            return <option key={i} value={i}>{partNumber(i)} · {piece ? pieceName(piece) : "piece"} · ID {id}</option>;
          })}</select></label>}</Explained>
      </div>
      <div className="follow-workspace"><nav aria-label="Follow the data stages"><ol className="follow-stations">
        {stages.map((entry, index) => <li key={entry.title}><button type="button" data-no-explain="navigation" aria-current={index === lesson.stage ? "step" : undefined}
          onClick={() => visit(index)}>{index + 1}. {entry.title}</button></li>)}</ol></nav>
        <article className="follow-stage"><p>Stage {lesson.stage + 1} of {stages.length}</p><h2 ref={heading} tabIndex={-1}>{current.title}</h2>
          <p className="follow-what">{current.what}</p>
          <LearningFlow label="Input, operation and output" steps={[
            { label: "Input", detail: current.input, why: "", visual: "text" },
            { label: current.title, detail: "", why: current.why, visual: current.visual },
            { label: "Output", detail: current.output, why: "", visual: "scores",
              next: lesson.stage < stages.length - 1 ? `${stages[lesson.stage + 1]!.title} (stage ${lesson.stage + 2}).` : "This is the last stage." },
          ]} />
          <details open={lesson.depth !== "beginner"}><summary>How this operation works</summary><p>{current.how}</p></details>
          <p><strong>What changes? </strong>{current.change}</p>
          {lesson.capture && <p><strong>Displayed recording:</strong> layer {partNumber(lesson.capture.record.probe.layer)}, head {partNumber(lesson.capture.record.probe.head)}, position {partNumber(lesson.capture.record.probe.position)}, weight <code>{lesson.capture.record.probe.name}</code>, row {lesson.capture.record.probe.row}, column {lesson.capture.record.probe.column}. Draft controls below affect only the next capture.</p>}
          {readingMode === "Explore" && lesson.stage !== 5 && <ArchitectureEvidence manifest={lesson.observation.manifest} inputIds={row!.inputs} technical={false} />}
          {lesson.stage===0 && readingMode==="Learn" && <button className="button" type="button" data-no-explain="navigation" onClick={()=>visit(6)}>Follow this piece into its embedding</button>}
          <StageEvidence lesson={readingMode === "Inspect" ? {...lesson, depth:"technical"} : lesson}
            datasetName={dataset.data?.id === lesson.targets.dataset?.id ? dataset.data?.name : undefined} />
          {readingMode === "Learn" && <button className="button" type="button" data-no-explain="view" onClick={() => changeLesson({readingMode:"Inspect"})}>How was this calculated?</button>}
          {lesson.stage >= 6 && lesson.stage <= 16 && <>{captureUnavailable ? <p>{captureUnavailable} You can still inspect saved predictions. <Link to="/tiny-laboratory">Initialise a Tiny model for a captured update</Link>.</p> :
            <ProbeControls lesson={lesson} busy={!!busy} load={() => void loadWeights(lesson)} />}</>}
          {lesson.previousCapture && <details><summary>Previous recording · its original selection</summary>
            <p>This retained recording uses its own labelled input position, layer and head. It does not describe the newly selected token.</p>
            <CapturedReplay capture={lesson.previousCapture} /></details>}
          {predictionAvailable && <p id={`${help}-prediction`} className="field__help">This uses the saved weights in evaluation mode to make a fresh prediction for the displayed input. The weights stay fixed.</p>}
          {captureAvailable && <p id={`${help}-capture`} className="field__help">This runs one update on a temporary copy using {reproduced
            ? `the reproduced batch for update ${scheduled.update}` : "just this chosen passage and the run’s next learning rate"}. This action leaves the original run and its checkpoints alone.</p>}
          <div className="follow-actions">
            {predictionAvailable && <button className="button" disabled={!!busy} data-action="follow.lesson.calculate" aria-describedby={`${explain.calculate.help.describedId} ${help}-prediction`}
              onClick={() => void calculate(lesson)}>Calculate this prediction</button>}
            {captureAvailable && <button className="button" disabled={!!busy} data-action="follow.lesson.capture" aria-describedby={`${explain.capture.help.describedId} ${help}-capture`}
              onClick={() => void capture(lesson)}>{lesson.capture ? "Replace recording with selected probe" : "Capture one isolated update"}</button>}
            {lesson.stage === 17 && <button className="button" disabled={!!busy} data-action="follow.lesson.generate" aria-describedby={explain.generate.help.describedId} onClick={() => void generate(lesson)}>Generate three pieces</button>}
          </div>
          {predictionAvailable && <ControlHelp {...explain.calculate.help} />}
          {captureAvailable && <ControlHelp {...explain.capture.help} />}
          {lesson.stage === 17 && <ControlHelp {...explain.generate.help} />}
          {(readingMode === "Inspect" || lesson.depth !== "beginner") && <details open><summary>Exact evidence and identity</summary>
            <p>This shows the verified input and any results you have deliberately run. A prediction uses fixed saved weights in evaluation mode. An isolated capture records a new update on a temporary copy.</p>
            <pre className="follow-raw" tabIndex={0}>{JSON.stringify({ source: lesson.observation.selection, tokeniser: lesson.targets.tokeniser,
              input: lesson.targets.rows[lesson.row], capture: lesson.capture, prediction: lesson.prompt }, null, 2)}</pre></details>}
          {lesson.depth === "developer" && <div><h3>Run this yourself</h3><p>The server runs Python in the project’s server environment. The guide includes terminal commands, input files and output checks.</p>
            <Link to="/guides/inspect-training-update">Run and inspect an isolated update from your terminal</Link><br />
            <Link to="/guides/source/server/modellab/model/gpt.py">Read the native GPT implementation</Link></div>}
          <Link to={`/guides/${current.guide}`}>Read the detailed lesson</Link>
          <ReadingPlayback unit="stage" index={lesson.stage} count={stages.length} move={stage => changeLesson({stage})} />
          <nav className="follow-actions" aria-label="Move through this example"><button className="button" data-no-explain="navigation" disabled={lesson.stage === 0} onClick={() => visit(lesson.stage - 1)}>Previous stage</button>
            <button className="button button--primary" data-no-explain="navigation" disabled={lesson.stage === stages.length - 1} onClick={() => visit(lesson.stage + 1)}>Next stage</button></nav>
        </article></div>
    </>}
    <Link to="/learn">Learning path</Link>
  </Page>;
}
