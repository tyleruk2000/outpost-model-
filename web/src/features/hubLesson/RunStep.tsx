/**
 * Step 3, Run it here (`/hub-model/run`): the example picture or the person's own, one to
 * four phrases, Run, the stages as they finish, Stop, and the result: the picture with
 * each phrase's mask over it, a threshold, the numbers in a table, what was measured, and
 * a link back to the code step, which then shows the run's shapes beside its lines.
 *
 * The run itself is the lab's (`server/modellab/hub_lesson/runs.py`): it takes the lab's
 * one model slot at once or is refused, never queued. Every refusal and every way a run
 * can end is shown with the server's own sentence and what to do. Opening the step reads
 * only `GET /api/hub-lesson`, and `GET /api/hub-lesson/runs/latest` once the status names
 * a run; nothing here connects off this computer. The picture and phrases never go in an
 * address or the browser's storage.
 */
import { lazy, type ReactNode, Suspense, useDeferredValue, useEffect, useId, useMemo, useRef, useState } from "react";
import { Link } from "react-router";
import { ApiError } from "../../api/client";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { formatTime } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { MacOnly, useNotMac } from "../../components/MacOnly";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import "../../components/CodeExcerpt.css";
import reproduce from "../../../../examples/hub_models/reproduce.json";
import { stepPath } from "./HubSteps";
import limits from "./fixtures/runLimits.json";
import { measuredFromStages } from "./LineExplainer";
import { MaskOverlay } from "./MaskOverlay";
import { MaskTable } from "./MaskTable";
import { decodeScores, GRID, statisticsAt } from "./maskMaths";
import { deadlineNote, runExpectations } from "./measured";
import { Attribution, type OwnPicture, PictureChooser, type PictureChoice, readPicture } from "./PictureChooser";
import { useClearRun, useLatestRun, useRunEvents, useRunPicture, useStartRun, useStopRun } from "./queries";
import type { HubLessonStatus, RunResult, RunSummary } from "../../api/types/hubLesson";

/** The recorded result and its 1.5 MB of scores, loaded only when the person opens it. */
const RecordedExample = lazy(() => import("./RecordedExample"));

/** The run's stages in order (`process.STAGES`), as the page names them. */
export const STAGE_NAMES: Record<string, string> = {
  check_model_files: "Check the model files",
  start_process: "Start the model process",
  load_processor: "Load the processor",
  load_model: "Load the weights",
  prepare: "Prepare the inputs",
  call: "Call the model",
  post: "Turn the logits into scores",
};
const STAGE_ORDER = Object.keys(STAGE_NAMES);
/** The model process's own five stages, which protocol 1 sends only with its reply. */
const CHILD_STAGES = new Set(["load_processor", "load_model", "prepare", "call", "post"]);

const seconds = (value: number) => `${value.toFixed(2)} s`;
const gibibytes = (bytes: number) => {
  const value = bytes / 1024 ** 3;
  return `${Number.isInteger(value) ? value : value.toFixed(1)} GiB`;
};
const mebibytes = (bytes: number) => `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
const tensorType = (dtype: string) => dtype.replace(/^torch\./, "");
const clockTime = (epochSeconds: number) => formatTime(new Date(epochSeconds * 1000).toISOString());

/** The time a run finished, as the code step marks its shapes ("from your run at 14:02:09"). */
export function runTime(run: Pick<RunResult, "finished_at" | "started_at">): string {
  return clockTime(run.finished_at ?? run.started_at);
}

/** A finished run's tensors for the code step's lines (`measuredFromStages`). */
export function runTensors(run: RunResult) {
  return run.reply ? measuredFromStages(run.reply.stages.map((stage) => ({
    ...stage, dtypes: Object.fromEntries(Object.entries(stage.dtypes).map(([name, dtype]) => [name, tensorType(dtype)])),
  }))) : undefined;
}

const toStep1 = <Link to={stepPath("card")} state={{ focusStep: true }}>Step 1, Read the card</Link>;
const toStep4 = <Link to={stepPath("yourself")} state={{ focusStep: true }}>Step 4, Run it yourself</Link>;

// ---------------------------------------------------------------- what keeps the step from running

/** No `sandbox-exec`: said with `MacOnly` off macOS (it reads `/api/system` for the system's name). */
function NoSandbox({ container }: { container: boolean }) {
  const notMac = useNotMac();
  const why = <>the lab starts its model process under macOS’s <code>sandbox-exec</code>, which keeps it offline. {container
    ? "Step 4 shows the commands to run on a Mac with Apple silicon or a Linux computer outside the container, and steps 1, 2 and 5 work here."
    : "Step 4’s commands can run CLIPSeg from Terminal, and steps 1, 2 and 5 work here."} Below, a recorded result of the example picture shows what a run gives.</>;
  return notMac
    ? <MacOnly feature="This step" why={why} />
    : <Empty title="Not available on this computer" hint={<>This computer has no <code>/usr/bin/sandbox-exec</code>. This step runs only where it has: {why}</>} />;
}

function Readiness({ status }: { status: HubLessonStatus }) {
  // Without sandbox-exec nothing installed or downloaded lets the step run here, so that is all it says.
  if (!status.sandbox) {
    return <section className="hub-panel hub-readiness" aria-label="Before this step can run"><NoSandbox container={status.downloads_off} /></section>;
  }
  const blocks: ReactNode[] = [];
  if (status.environment.absolute === false) {
    blocks.push(<Empty key="environment" title="MODELLAB_HUB_MODELS_PYTHON is not a full path" hint={<>
      It is set to <code className="hub-address">{status.environment.python}</code>. The model process starts in a folder of its
      own, where a path that does not start at <code>/</code> names nothing, so the lab does not use it. Set it to the
      environment’s Python from <code>/</code>, or unset it to use the lab’s own <code>examples/hub_models/.venv</code>, then
      restart the lab.
    </>} />);
  } else if (!status.environment.present) {
    const [cd, sync] = reproduce.commands;
    blocks.push(<Empty key="environment" title="The lesson’s environment is not installed" hint={<>
      The model runs in its own locked Python environment. In Terminal, from the lab’s folder: <code>{cd}</code>, then{" "}
      <code>{sync}</code> (the first time, this downloads the locked packages from PyPI, and on Linux PyTorch from the PyTorch index). Or
      set <code>MODELLAB_HUB_MODELS_PYTHON</code> to that environment’s Python; the lab looks for{" "}
      <code className="hub-address">{status.environment.python}</code>. Then reload this page: Run appears here once the lab
      finds it. A changed <code>MODELLAB_HUB_MODELS_PYTHON</code> needs the lab restarted first. {toStep4}, explains Terminal and
      gives these commands with a Copy button: its commands 1 to 3.
    </>} />);
  }
  const files: Partial<Record<HubLessonStatus["model_files"], string>> = {
    absent: "CLIPSeg is not downloaded yet",
    downloading: "CLIPSeg is still downloading",
    verifying: "CLIPSeg is still downloading",
    failed: "CLIPSeg’s download did not finish",
    changed: "CLIPSeg’s files changed after they were checked",
  };
  const title = files[status.model_files];
  if (title) {
    blocks.push(<Empty key="files" title={title} hint={<>A run needs CLIPSeg’s 8 files, downloaded and checked. {toStep1} shows them and their download.</>} />);
  }
  if (blocks.length === 0) return null;
  return <section className="hub-panel hub-readiness" aria-label="Before this step can run">{blocks}</section>;
}

// ---------------------------------------------------------------- refusals and endings

const REFUSAL_TITLES: Record<string, string> = {
  training_busy: "The model slot is busy",
  model_slot_busy: "The model slot is busy",
  hub_run_running: "A run is already running",
  hub_memory_low: "Too little free memory",
  hub_picture_too_many_bytes: "The picture was refused",
  hub_picture_too_large: "The picture was refused",
  hub_picture_unreadable: "The picture was refused",
  hub_phrases_invalid: "The phrases were refused",
  hub_run_request_invalid: "The request was refused",
  hub_environment_missing: "The lesson’s environment is not installed",
  hub_environment_relative: "MODELLAB_HUB_MODELS_PYTHON is not a full path",
  unsupported_platform: "Not available on this computer",
  hub_run_teardown_unconfirmed: "The model slot is still held",
  hub_run_slot_still_held: "The model slot is still held",
  hub_model_not_downloaded: "CLIPSeg is not downloaded yet",
  hub_model_downloading: "CLIPSeg is still downloading",
  hub_model_files_changed: "CLIPSeg’s files changed after they were checked",
  hub_picture_not_downloaded: "The example picture is not fetched yet",
  hub_picture_changed: "The example picture changed after it was checked",
};
const NEEDS_STEP_1 = new Set(["hub_model_not_downloaded", "hub_model_downloading", "hub_model_files_changed", "hub_picture_not_downloaded", "hub_picture_changed"]);

function Refusal({ error }: { error: unknown }) {
  const code = error instanceof ApiError ? error.code : "";
  return <div className="hub-outcome">
    <h4>{REFUSAL_TITLES[code] ?? "The run did not start"}</h4>
    <ErrorState error={error} />
    {NEEDS_STEP_1.has(code) && <p>{toStep1} has the files and their state.</p>}
  </div>;
}

function failureTitle(code: string, run: RunResult): string {
  switch (code) {
    case "hub_picture_unreadable": return "The picture could not be read";
    case "hub_picture_too_large": return "The picture is too large";
    case "hub_phrase_too_long": return "A phrase is too long";
    case "hub_model_files_unreadable": return "The model’s files could not be loaded";
    case "hub_model_files_changed": return "The model’s files changed";
    case "hub_model_not_downloaded": return "CLIPSeg is not downloaded yet";
    case "hub_run_deadline": return `The run passed its time limit of ${run.limits.deadline_seconds} s`;
    case "hub_run_memory": return `The run passed its memory limit of ${gibibytes(run.limits.rss_backstop_bytes)}`;
    case "hub_run_wrote_too_much": return "The model process wrote too much";
    case "hub_run_reply_too_large":
    case "hub_run_bad_reply":
    case "hub_run_maps_invalid": return "The model process’s reply was refused";
    case "hub_run_token_refused": return "The model process refused to start";
    case "hub_run_ended_itself": return "The model process ended itself";
    case "hub_run_crashed": return "The model process ended with an error";
    case "hub_run_slot_held": return "The model slot was held until the lab restarted";
    default: return "The run could not be completed";
  }
}

function asError(error: NonNullable<RunSummary["error"]>) {
  return new ApiError({ status: 409, code: error.code, message: error.message, hint: error.hint });
}

function Ending({ run }: { run: RunResult }) {
  if (run.state === "stopped") {
    return <div className="hub-outcome">
      <h4>Stopped</h4>
      <p>{run.error ? `${run.error.message} ` : "The model process was ended. "}No result is kept from a stopped run.</p>
    </div>;
  }
  if (run.state === "teardown_unconfirmed" && run.error?.code === "hub_run_slot_still_held") {
    // The model process's exit was confirmed; only the slot could not be given back (lab-4dn).
    return <div className="hub-outcome">
      <h4>The model slot is held until the lab restarts</h4>
      <ErrorState error={asError(run.error)} />
      <p>Until then, training and other jobs that need the model slot do not start.</p>
    </div>;
  }
  if (run.state === "teardown_unconfirmed") {
    const earlier = run.error?.code === "hub_run_still_ending";
    return <div className="hub-outcome">
      <h4>{earlier ? "An earlier run may still be ending" : "The model process may still be running"}</h4>
      {run.error && <ErrorState error={asError(run.error)} />}
      <p>The lab keeps the model slot held, so no other model work starts beside it.</p>
    </div>;
  }
  if (run.state === "failed" && run.error) {
    return <div className="hub-outcome">
      <h4>{failureTitle(run.error.code, run)}</h4>
      <ErrorState error={asError(run.error)} />
      {run.error.code === "hub_run_deadline" && <p>{deadlineNote()}</p>}
    </div>;
  }
  return null;
}

// ---------------------------------------------------------------- stages

function StageList({ run }: { run: RunResult }) {
  const done = new Map<string, number>(run.stages.map((stage) => [stage.name, stage.seconds]));
  const replied = new Map((run.reply?.stages ?? []).map((stage) => [stage.name, stage]));
  const running = run.state === "running";
  const next = STAGE_ORDER.find((name) => !done.has(name));
  const waiting = running && run.stage === "running_model" && [...CHILD_STAGES].some((name) => !done.has(name));
  return <>
  <ol className="hub-stages" aria-label="Stages of this run">
    {STAGE_ORDER.map((name) => {
      const took = done.get(name);
      const detail = replied.get(name);
      let state: string;
      if (took !== undefined) state = "Done";
      // Protocol 1 sends the model process's own stages only with its reply: without one,
      // the page cannot tell how far the process got.
      else if (!running) state = CHILD_STAGES.has(name) ? "Not reported" : "Not reached";
      else if (CHILD_STAGES.has(name) && run.stage === "running_model") state = "In the model process";
      else state = name === next ? "Under way" : "Waiting";
      return <li key={name} className={took !== undefined ? "hub-stages__item hub-stages__item--done" : "hub-stages__item"}>
        <span className="hub-stages__name">{name === "post"
          ? <>Turn the <GlossaryTerm term="Logit">logits</GlossaryTerm> into scores</>
          : STAGE_NAMES[name]}</span>
        <span className="hub-stages__state">{state}</span>
        {took !== undefined && <span className="hub-stages__seconds">{seconds(took)}</span>}
        {detail && Object.keys(detail.shapes).length > 0 && <span className="hub-stages__shapes">
          {Object.entries(detail.shapes).map(([tensor, shape], index) => <span key={tensor}>
            {index > 0 && "; "}<code>{tensor}</code> {tensorType(detail.dtypes[tensor] ?? "")} [{shape.join(", ")}]
          </span>)}
        </span>}
      </li>;
    })}
  </ol>
  {waiting && <p className="hub-quiet">The model process sends the times of its own five stages with its reply, when it ends.</p>}
  </>;
}

function announcement(run: RunResult | null): string {
  if (!run) return "";
  if (run.state === "running") {
    const last = run.stages.at(-1);
    return last ? `Running: ${STAGE_NAMES[last.name]?.toLowerCase() ?? last.name} done in ${seconds(last.seconds)}.` : "Running: checking the model files.";
  }
  if (run.state === "finished") return run.seconds !== null ? `Finished in ${seconds(run.seconds)}.` : "Finished.";
  if (run.state === "stopped") return "Stopped.";
  if (run.error) return `Ended: ${run.error.message}`;
  return "";
}

// ---------------------------------------------------------------- the result

function Measured({ run, recorded }: { run: RunResult; recorded?: string }) {
  const id = useId();
  const reply = run.reply!;
  return <section className="hub-measured" aria-labelledby={id}>
    <h4 id={id}>What was measured</h4>
    <dl className="hub-measured__list">
      {recorded ? <div><dt>Recorded</dt><dd>{recorded}</dd></div>
        : run.finished_at !== null && <div><dt>Finished</dt><dd>{clockTime(run.finished_at)}, by this computer’s clock</dd></div>}
      {run.seconds !== null && <div><dt>The model process, from its start to its end</dt><dd>{seconds(run.seconds)}</dd></div>}
      {run.peak_rss_bytes !== null && <div><dt>Its peak <GlossaryTerm term="Resident set size (RSS)">resident memory</GlossaryTerm></dt><dd>
        {mebibytes(run.peak_rss_bytes)}, the highest of {run.rss_sample_count ?? 0} samples taken every {run.sample_interval_ms} ms; sampled, so a short peak can be missed.
      </dd></div>}
      <div><dt>Device</dt><dd><code>{run.device}</code> (the <GlossaryTerm term="CPU" />); this lesson does not use the graphics processor.</dd></div>
      <div><dt>Model</dt><dd>CIDAS/clipseg-rd64-refined at <GlossaryTerm term="Revision">revision</GlossaryTerm> <code className="hub-address">{run.model_revision}</code></dd></div>
      <div><dt>Libraries</dt><dd>{Object.entries(reply.versions).map(([name, version], index) => <span key={name}>{index > 0 && ", "}<code>{name}</code> {version}</span>)}</dd></div>
      <div><dt>Classes the processor built</dt><dd><code>{reply.classes.tokenizer}</code> and <code>{reply.classes.image_processor}</code></dd></div>
      <div><dt>Limits</dt><dd>The lab ends a run after {run.limits.deadline_seconds} s, or when its model process holds more than {gibibytes(run.limits.rss_backstop_bytes)} of memory.</dd></div>
    </dl>
  </section>;
}

export function Result({ run, examplePicture, onClear, clearing, recorded, recordedScores }: {
  run: RunResult;
  examplePicture: HubLessonStatus["example_picture"];
  onClear: ReactNode;
  clearing?: boolean;
  /** For a recorded run, not this computer's: what to call it. Its picture is not read, and nothing links to the code step. */
  recorded?: string;
  /** A recorded run's scores, already read from their file. */
  recordedScores?: Float32Array;
}) {
  const reply = run.reply!;
  const explanation = useId();
  const [threshold, setThreshold] = useState(0.5);
  const shownThreshold = useDeferredValue(threshold);
  const [shown, setShown] = useState<boolean[]>(() => run.phrases.map(() => true));
  const picture = useRunPicture(recorded ? null : run.id);
  const decoded = useMemo(() => {
    const started = performance.now();
    try {
      if (reply.phrases !== run.phrases.length || reply.grid !== GRID) {
        throw new Error(`the reply is for ${reply.phrases} phrases on a ${reply.grid} × ${reply.grid} grid, the run has ${run.phrases.length} on ${GRID} × ${GRID}.`);
      }
      const values = recordedScores ?? decodeScores(run.maps!);
      if (values.length !== reply.phrases * GRID * GRID) {
        throw new Error(`expected ${reply.phrases} × 123,904 scores, one for each square of each phrase; got ${values.length.toLocaleString("en-GB")}.`);
      }
      return { scores: values, error: null };
    } catch (error) {
      return { scores: null, error: error instanceof Error ? error.message : String(error) };
    } finally {
      performance.measure("hub-lesson.decode", { start: started });
    }
  }, [run.maps, recordedScores, run.phrases.length, reply.phrases, reply.grid]);
  const scores = decoded.scores;
  const stats = useMemo(() => {
    if (!scores) return [];
    const started = performance.now();
    const rows = statisticsAt(scores, reply.phrases, shownThreshold, reply.image_width, reply.image_height);
    performance.measure("hub-lesson.statistics", { start: started });
    return rows;
  }, [scores, reply.phrases, reply.image_width, reply.image_height, shownThreshold]);
  if (!scores) {
    return <div className="hub-result">
      <div className="hub-outcome">
        <p className="hub-refusal" role="alert">The run’s scores could not be read: {decoded.error}</p>
        <p>Clear this run and run again; if this happens again, restart the lab.</p>
      </div>
      {onClear}
    </div>;
  }
  const whose = recorded ? "the example picture" : "your picture";
  const across = (reply.image_width / GRID).toFixed(2);
  const down = (reply.image_height / GRID).toFixed(2);
  return <div className="hub-result" aria-busy={clearing || undefined}>
    <p className="hub-prose" id={explanation}>
      Each phrase has its colour, named in the list under the picture. CLIPSeg gives
      a <GlossaryTerm term="Logit">logit</GlossaryTerm> for each of 352 × 352 squares. The lab turns each into a score between 0 and 1
      with a <GlossaryTerm term="Sigmoid">sigmoid</GlossaryTerm> and colours the squares whose score is at least
      the <GlossaryTerm term="Mask threshold">threshold</GlossaryTerm>: they make the phrase’s{" "}
      <GlossaryTerm term="Segmentation mask">mask</GlossaryTerm>, filled lightly and outlined at full strength. The squares are
      coarse: the model read {whose} resized to 352 × 352 without keeping its proportions, so each square covers {across} × {down} of{" "}
      {whose}’s pixels{recorded ? "" : ", stretched back over it here"}. A score is the model’s output for that square; it does not say how likely
      the thing is to be there, and the lab has not checked it against the picture. The library’s example stops before this step.
    </p>
    {picture.isError && <p className="hub-refusal" role="alert">The picture could not be read back from the lab, so only the masks are drawn.</p>}
    {recorded && <p className="hub-quiet">The lab does not ship the example picture, so only its masks are drawn here, at its size.</p>}
    <MaskOverlay bitmap={picture.data ?? null} pictureAbsent={recorded !== undefined} subject={recorded ? "The example picture’s masks" : undefined} width={reply.image_width} height={reply.image_height} scores={scores}
      phrases={run.phrases} stats={stats} threshold={shownThreshold} shown={shown} describedBy={explanation}
      onShown={(index, show) => setShown((was) => was.map((value, at) => at === index ? show : value))} />
    {run.picture === "example" && <Attribution picture={examplePicture} />}
    <Explained id="hubLesson.run.threshold">
      {(control) => <div className="field hub-threshold">
        <label className="field__label" htmlFor={`${explanation}-threshold`}>Threshold</label>
        <span className="hub-threshold__row">
          <input {...control} id={`${explanation}-threshold`} type="range" min={0.05} max={0.95} step={0.05} value={threshold}
            onChange={(event) => setThreshold(Math.round(Number(event.target.value) * 100) / 100)} />
          <output className="hub-threshold__value" htmlFor={`${explanation}-threshold`} aria-live="off">{threshold.toFixed(2)}</output>
        </span>
      </div>}
    </Explained>
    <MaskTable phrases={run.phrases} stats={stats} threshold={shownThreshold} logitsMin={reply.logits_min}
      logitsMax={reply.logits_max} tokenCounts={reply.token_counts} />
    {!recorded && <p><Link to={stepPath("code")} state={{ focusStep: true }}>See these shapes beside the example’s lines: step 2, Read the code</Link></p>}
    <Measured run={run} recorded={recorded} />
    {onClear}
  </div>;
}

/** A recorded run of the example picture, opened on request: its scores are read only then. */
function RecordedDisclosure({ examplePicture }: { examplePicture: HubLessonStatus["example_picture"] }) {
  const [open, setOpen] = useState(false);
  return <details className="source-disclosure hub-recorded" onToggle={(event) => setOpen(event.currentTarget.open)}>
    <summary>See a recorded result of the example picture</summary>
    {open && <Suspense fallback={<Loading label="Loading the recorded result" />}>
      <RecordedExample examplePicture={examplePicture} />
    </Suspense>}
  </details>;
}

// ---------------------------------------------------------------- the step

function Phrases({ phrases, onChange, own }: { phrases: string[]; onChange: (phrases: string[]) => void; own: boolean }) {
  const theExample = phrases.every((phrase, index) => phrase === examplePhrases()[index]);
  const id = useId();
  const { help } = useExplained("hubLesson.run.phrase");
  return <fieldset className="hub-phrases" aria-labelledby={`${id}-legend`}>
    <legend id={`${id}-legend`}>Phrases</legend>
    <p className="hub-quiet">
      {own ? "Write what to look for, one thing a box, in a few words: “a dog”, “the sky”. " : theExample ? "The library example’s three phrases. " : ""}
      One to {limits.max_phrases} phrases of up to {limits.max_phrase_characters} characters; empty boxes are left out.
    </p>
    <div className="hub-phrases__fields">
      {phrases.map((phrase, index) => {
        const length = characters(phrase);
        const near = length >= limits.max_phrase_characters - 10;
        return <label key={index} className="field">
          <span className="field__label"><span id={`${id}-word-${index}`}>Phrase</span> <span id={`${id}-n-${index}`}>{index + 1}</span></span>
          {/* No maxLength: it counts UTF-16 units, so an emoji would count twice; the server counts characters. */}
          <input data-explain="hubLesson.run.phrase" aria-describedby={[help.describedId, near ? `${id}-count-${index}` : ""].filter(Boolean).join(" ")}
            type="text" value={phrase} autoComplete="off" spellCheck={false}
            aria-labelledby={`${id}-word-${index} ${id}-n-${index}`}
            onChange={(event) => onChange(phrases.map((value, at) => at === index ? firstCharacters(event.target.value, limits.max_phrase_characters) : value))} />
          {near && <span className="hub-quiet" id={`${id}-count-${index}`}>{length} of {limits.max_phrase_characters} characters</span>}
        </label>;
      })}
    </div>
    <ControlHelp {...help} />
  </fieldset>;
}

/** A phrase's length as the server counts it (`len` in Python): characters, not UTF-16 units. */
const characters = (text: string) => [...text].length;
const firstCharacters = (text: string, most: number) => characters(text) > most ? [...text].slice(0, most).join("") : text;

const blank = () => Array.from({ length: limits.max_phrases }, () => "");
const examplePhrases = () => blank().map((_, index) => reproduce.phrases[index] ?? "");

export function RunStep({ status }: { status: HubLessonStatus }) {
  useRunEvents();
  const [asked, setAsked] = useState(false);
  const latest = useLatestRun(status.latest_run !== null || asked);
  const run = latest.data ?? null;
  const start = useStartRun();
  const stop = useStopRun();
  const clear = useClearRun();
  const [choice, setChoice] = useState<PictureChoice>("example");
  const [own, setOwn] = useState<OwnPicture | null>(null);
  const [phrases, setPhrases] = useState<string[]>(examplePhrases);
  const seeded = useRef(false);
  // Only a run the status named when the step opened is reopened into the form: a run that
  // starts later, in another tab, must not overwrite what is being written here.
  const reopening = useRef(status.latest_run !== null);
  const [reopenedOwn, setReopenedOwn] = useState(false);
  const chosenAt = useRef(0);
  const runId = useId();
  const resultId = useId();
  const resultHeading = useRef<HTMLHeadingElement>(null);
  const { help: startHelp } = useExplained("hubLesson.run.start", "action");
  const { help: stopHelp } = useExplained("hubLesson.run.stop", "action");

  // A run reopened after a reload (not one started here) shows its own phrases and picture
  // choice. The browser does not keep a chosen file across a reload, so an own picture has
  // to be chosen again to run on it; its result stays below.
  useEffect(() => {
    if (seeded.current || !run) return;
    seeded.current = true;
    if (asked || !reopening.current) return;
    setChoice(run.picture);
    setReopenedOwn(run.picture === "own");
    setPhrases(blank().map((_, index) => run.phrases[index] ?? ""));
  }, [run, asked]);
  // A picture decoded for a preview is let go when another replaces it, and when the step closes.
  const decoded = useRef<ImageBitmap | null>(null);
  const keep = (bitmap: ImageBitmap | null) => {
    if (decoded.current && decoded.current !== bitmap) decoded.current.close();
    decoded.current = bitmap;
  };
  useEffect(() => () => keep(null), []);

  const chooseFile = (file: File | null) => {
    const at = ++chosenAt.current;
    if (!file) { setOwn(null); return; }
    setOwn({ state: "reading", name: file.name });
    void readPicture(file).then((read) => {
      if (at !== chosenAt.current) {
        if (read.state === "ready") read.bitmap.close();
        return;
      }
      keep(read.state === "ready" ? read.bitmap : null);
      setOwn(read);
    });
  };
  const choose = (next: PictureChoice) => {
    setChoice(next);
    start.reset();
    const isExample = phrases.every((phrase, index) => phrase === examplePhrases()[index]);
    if (next === "own" && isExample) setPhrases(blank());
    if (next === "example" && phrases.every((phrase) => phrase.trim() === "")) setPhrases(examplePhrases());
  };

  const runnable = status.sandbox && status.environment.present && status.model_files === "ready";
  const wanted = phrases.map((phrase) => phrase.trim()).filter((phrase) => phrase !== "");
  const pictureReady = choice === "example" ? status.picture === "ready" : own?.state === "ready";
  const running = run ? run.state === "running" : status.latest_run?.state === "running";
  let missing: string | null = null;
  if (!pictureReady) {
    missing = choice !== "own" ? null
      : own?.state === "refused" ? "Choose another picture to run."
      : reopenedOwn && own === null ? "Choose the picture again to run on it: a reloaded page does not keep the file you chose. This run’s result is below."
      : "Choose a picture to run.";
  }
  else if (wanted.length === 0) missing = "Write at least one phrase to run.";
  const offerButton = running || (runnable && missing === null && pictureReady);
  const busy = start.isPending || stop.isPending;

  const press = () => {
    if (busy) return;
    if (running) {
      const id = run?.id ?? status.latest_run?.id;
      if (id) stop.mutate(id);
      return;
    }
    clear.reset();
    start.mutate({
      phrases: wanted,
      picture: choice === "own" && own?.state === "ready" ? { blob: own.file, type: own.type } : null,
    }, { onSuccess: () => setAsked(true) });
  };

  const ended = run && run.state !== "running";
  const finished = run?.state === "finished" && run.reply !== null && run.maps !== null;
  const clearButton = run && ended && run.state !== "teardown_unconfirmed"
    ? <Explained action="hubLesson.run.clear">
      {(control) => <button type="button" className="button" {...control} aria-disabled={clear.isPending || undefined}
        onClick={() => {
          // The button goes with the run, so the focus moves to the panel's heading.
          if (!clear.isPending) clear.mutate(run.id, { onSuccess: () => resultHeading.current?.focus() });
        }}>Clear this run</button>}
    </Explained>
    : null;

  return <div className="hub-run-step">
    <p className="hub-prose">
      Run CLIPSeg here, on this computer, on a picture and up to {limits.max_phrases} phrases. For each phrase the lab draws the
      squares the model scores at or above a threshold you choose, and gives their numbers, so you can see what the example’s
      last line, <code>outputs.logits</code>, holds.
    </p>
    <p className="hub-prose hub-quiet">{runExpectations()}</p>
    <Readiness status={status} />
    <section className="hub-panel" aria-labelledby={`${runId}-picture`}>
      <h3 id={`${runId}-picture`}>Picture and phrases</h3>
      <PictureChooser choice={choice} onChoice={choose} own={own} onFile={chooseFile}
        examplePicture={status.example_picture} exampleReady={status.picture === "ready"} />
      <Phrases phrases={phrases} onChange={setPhrases} own={choice === "own"} />
      {offerButton
        // One button that changes from Run to Stop and back: the same element in the same
        // place, so the keyboard focus stays on it. It is never disabled while pressed;
        // while a request is on its way it says so with aria-disabled and ignores presses.
        ? <div className="explained">
          {running
            ? <button type="button" className="button" data-action="hubLesson.run.stop" aria-describedby={stopHelp.describedId}
              aria-disabled={busy || undefined} onClick={press}>Stop</button>
            : <button type="button" className="button button--primary" data-action="hubLesson.run.start" aria-describedby={startHelp.describedId}
              aria-disabled={busy || undefined} onClick={press}>Run</button>}
          <ControlHelp {...(running ? stopHelp : startHelp)} />
        </div>
        : runnable && missing && <p className="hub-quiet">{missing}</p>}
      {start.isError && <Refusal error={start.error} />}
      {stop.isError && <ErrorState error={stop.error} />}
      {clear.isError && <ErrorState error={clear.error} />}
    </section>
    <p className="visually-hidden" aria-live="polite" data-testid="run-announcer">{announcement(run)}</p>
    <section className="hub-panel" aria-labelledby={resultId}>
      <h3 id={resultId} ref={resultHeading} tabIndex={-1}>{finished ? "Result" : "The run"}</h3>
      {latest.isPending && latest.fetchStatus !== "idle" ? <Loading label="Reading the latest run" />
        : latest.isError ? <ErrorState error={latest.error} retry={() => void latest.refetch()} />
        : !run ? <>
          <Empty title="No run yet" hint="Choose a picture and phrases, then press Run. The stages, the masks and their numbers appear here." />
          <RecordedDisclosure examplePicture={status.example_picture} />
        </>
        : <>
          <StageList run={run} />
          {finished
            ? <Result run={run} examplePicture={status.example_picture} onClear={clearButton} clearing={clear.isPending} />
            : <><Ending run={run} />{clearButton}</>}
        </>}
    </section>
  </div>;
}
