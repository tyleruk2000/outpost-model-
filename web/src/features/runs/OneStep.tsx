/**
 * One training step in slow motion (`/runs/<id>/one-step`): a real step of the run's
 * own training loop, taken in memory on the server from a full checkpoint (or the
 * fresh weights a new run starts from), stopped between its parts to show the
 * numbers, in five stages down the page:
 *
 * 1. the batch: windows of the training text, inputs above targets, shifted by one;
 * 2. forward: the loss, and the loss at each position shaded over the targets;
 * 3. backward: each tensor's gradient norm, from the output back to the embeddings,
 *    and the total against the clipping limit;
 * 4. the update: one weight's AdamW update written out with every number labelled;
 * 5. after: the loss on the same batch once the weights have moved, and each step's
 *    losses so far.
 *
 * Each stage has its code beside it, the line that does it marked, and its teaching
 * text. "Step again" asks for one more step (the server keeps the stepped model, so
 * only the new one is taken); "New batch" changes the seed. The state is the address
 * (see `oneStep.ts`), so a reload or a shared link shows the same step.
 */

import { Explained } from "../../components/ControlHelp";
import { isEncoderRun } from "../embeddings/minilmApi";
import { ArchiveNotice } from "../../components/ArchiveNotice";
import { type QueryKey, useQuery } from "@tanstack/react-query";
import { type FormEvent, type KeyboardEvent, type ReactNode, useEffect, useId, useMemo, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router";
import { ApiError } from "../../api/client";
import { useLiveEvents } from "../../api/events";
import type { OneStepRequest, OneStepResult, RunInfo } from "../../api/types";
import { formatCount } from "../../components/format";
import { Page } from "../../components/Page";
import { ReproduceThis } from "../../components/ReproduceThis";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { inspectEncoderPath } from "../embeddings/scratchLinks";
import { kindsQuery } from "../../api/trainQueries";
import { MAX_STEPS, oneStepQuery, readRequest, sameWeight, writeRequest } from "./oneStepHelpers";
import { isActive, runQuery, shortId } from "../../api/runQueries";
import { AfterStage, BackwardStage, BatchStage, ForwardStage, STAGES, stageAnchor, UpdateStage } from "./OneStepStages";


/** Elements whose own arrow keys must not move between stages. */
const OWN_ARROWS = "input, select, textarea, [contenteditable], pre, [data-own-arrows]";


/** A query key's request, for keeping the last answer on screen while the next step of the same start loads. */
function requestOf(key: QueryKey | undefined): OneStepRequest | undefined {
  return key?.[3] as OneStepRequest | undefined;
}

function prefersReducedMotion(): boolean {
  return typeof window.matchMedia === "function" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

// ---------------------------------------------------------------- waiting, and why there is nothing to show

/** While the step is taken: the training text's encoding progress, if the server has to encode it first. */
function Waiting({ run, label }: { run: RunInfo; label: string }) {
  const [progress, setProgress] = useState<{ split: string; done: number; total: number } | null>(null);
  useLiveEvents((event) => {
    if (event.type !== "encoding.progress") return;
    if (event.dataset_id !== run.config.dataset_id || event.tokeniser_id !== run.config.tokeniser_id) return;
    setProgress({ split: event.split, done: event.done, total: event.total });
  });
  if (!progress) return <Loading label={label} />;
  const split = progress.split === "train" ? "training" : progress.split === "val" ? "validation" : progress.split;
  return (
    <div className="one-step-waiting" role="status" aria-live="polite">
      <p className="one-step__text">
        Cutting the {split} text into this tokeniser's ids first (done once, then kept): {formatCount(progress.done)} of {formatCount(progress.total)} characters.
      </p>
      <progress className="one-step-waiting__bar" max={progress.total || 1} value={progress.done} aria-label={`Encoding the ${split} text`} />
    </div>
  );
}

function StartLinks({ run }: { run: RunInfo }) {
  const base = `/runs/${encodeURIComponent(run.id)}/one-step`;
  return (
    <ul className="one-step-starts">
      <li>
        <Link to={base}>From fresh weights</Link>
      </li>
      {run.checkpoints.map((step) => (
        <li key={step}>
          <Link to={`${base}?step=${step}`}>From the checkpoint at step {formatCount(step)}</Link>
        </li>
      ))}
    </ul>
  );
}

// ---------------------------------------------------------------- the page

export function OneStep() {
  const { id = "" } = useParams();
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const request = useMemo(() => readRequest(params), [params]);
  const run = useQuery(runQuery(id));
  const kinds = useQuery(kindsQuery);
  const [stage, setStage] = useState(0);

  const info = run.data;
  const kind = info ? kinds.data?.find((one) => one.id === info.kind) : undefined;
  const offered = (!info || !isEncoderRun(info)) && (kind?.abilities?.includes("one_step") ?? false);
  const snapshot = info !== undefined && request.step !== null && !info.checkpoints.includes(request.step) && (info.snapshots ?? []).includes(request.step);
  const missing = info !== undefined && request.step !== null && !info.checkpoints.includes(request.step) && !snapshot;
  const ready = info !== undefined && !info.archived && kinds.isSuccess && offered && !snapshot && !missing;

  const step = useQuery({
    ...oneStepQuery(id, request),
    enabled: ready,
    // While the next step of the same start (or another weight) loads, the last answer stays on screen.
    placeholderData: (previous: OneStepResult | undefined, previousQuery: { queryKey: QueryKey } | undefined) => {
      const before = requestOf(previousQuery?.queryKey);
      return before && before.step === request.step && before.seed === request.seed ? previous : undefined;
    },
  });

  const go = (change: Partial<OneStepRequest>, replace = true) => {
    const next = { ...request, ...change };
    const query = writeRequest(next);
    navigate({ search: query ? `?${query}` : "" }, { replace });
  };

  const moveTo = (index: number) => {
    const next = Math.max(0, Math.min(STAGES.length - 1, index));
    setStage(next);
    const target = STAGES[next];
    const heading = target ? document.getElementById(`${stageAnchor(target.id)}-title`) : null;
    heading?.focus({ preventScroll: true });
    heading?.closest("section")?.scrollIntoView?.({ behavior: prefersReducedMotion() ? "auto" : "smooth", block: "start" });
  };
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    if ((event.target as HTMLElement).closest(OWN_ARROWS)) return;
    event.preventDefault();
    moveTo(stage + (event.key === "ArrowRight" ? 1 : -1));
  };
  // Focus inside a stage makes it the current one, so Next and Previous go on from there.
  const onFocus = () => {
    const active = document.activeElement;
    const section = active instanceof HTMLElement ? active.closest<HTMLElement>(".one-step-stage") : null;
    const at = STAGES.findIndex((one) => section?.id === stageAnchor(one.id));
    if (at >= 0 && at !== stage) setStage(at);
  };

  const title = `One step · run ${shortId(id)}`;
  useEffect(() => setStage(0), [request.step, request.seed]);

  if (run.isPending) {
    return (
      <Page title={title}>
        <Loading label="Loading the run" />
      </Page>
    );
  }
  if (run.isError) {
    const gone = run.error instanceof ApiError && run.error.code === "run_not_found";
    return (
      <Page title={title}>
        <ErrorState error={run.error} retry={gone ? undefined : () => void run.refetch()} />
        {gone ? <Link to="/runs">Back to every run</Link> : null}
      </Page>
    );
  }

  const runInfo = run.data;
  if (isEncoderRun(runInfo)) {
    return <Page title={title}>
      <ArchiveNotice run={runInfo} />
      <Empty title="Replay an encoder update in Embeddings"
        hint="This model learns to score question and passage pairs. The encoder inspector can replay its next update from a saved checkpoint."
        action={<Link className="button" to={inspectEncoderPath(id, params.get("step") ?? 0)}>Inspect encoder</Link>}
      />
    </Page>;
  }
  const runLink = <Link to={`/runs/${encodeURIComponent(id)}`}>run {shortId(id)}</Link>;
  const lede = (
    <>
      A real training step of {runLink}, taken apart: on the CPU, in memory, without changing the run.
    </>
  );

  let body: ReactNode;
  if (runInfo.archived) body = <ArchiveNotice run={runInfo} restore />;
  else if (kinds.isPending) body = <Loading label="Checking what this model can show" />;
  else if (kinds.isError) body = <ErrorState error={kinds.error} retry={() => void kinds.refetch()} />;
  else if (!offered) {
    body = (
      <Empty
        title="Not for this kind of model"
        hint={`A ${kind?.name ?? runInfo.kind} model cannot show one training step in slow motion: this view follows the hand-written GPT's own training loop, step by step. Open a run of the hand-written GPT.`}
      />
    );
  } else if (snapshot) {
    body = (
      <Empty
        title={`Step ${formatCount(request.step ?? 0)} is a snapshot`}
        hint="A snapshot holds the weights alone. A training step also needs AdamW's running averages of every weight's gradients, which only a full checkpoint keeps. Start from fresh weights or from one of the run's full checkpoints:"
        action={<StartLinks run={runInfo} />}
      />
    );
  } else if (missing) {
    body = <Empty title={`The run has no checkpoint at step ${formatCount(request.step ?? 0)}`} hint="It may have been removed, or the run carried on from an earlier one. Start from:" action={<StartLinks run={runInfo} />} />;
  } else {
    body = <Steps run={runInfo} request={request} step={step} go={go} stage={stage} moveTo={moveTo} />;
  }

  return (
    <Page title={title} lede={lede}>
      <div className="one-step" onKeyDown={onKeyDown} onFocus={onFocus}>
        {runInfo.status === "queued" ? (
          <p className="note">This run is waiting to train. It has no checkpoints yet, but one step from its fresh weights works now.</p>
        ) : isActive(runInfo) ? (
          <p className="note">This run is training. One step reads the checkpoints it has saved so far into a copy in memory, and does not touch the run.</p>
        ) : null}
        {offered && !runInfo.archived ? <StepIntro run={runInfo} /> : null}
        {offered && !runInfo.archived ? <Controls run={runInfo} request={request} go={go} /> : null}
        {body}
      </div>
    </Page>
  );
}

/**
 * What one training step is, in four boxes, with this run's own batch and window sizes,
 * before any control: the loop in `server/modellab/training/loop.py` (`get_batch`,
 * `compute_gradients`, `update_weights`), which the stages below take apart.
 */
function StepIntro({ run }: { run: RunInfo }) {
  const heading = useId();
  const { batch_size: batch, block_size: window, grad_clip: clip } = run.config;
  const sized = typeof batch === "number" && typeof window === "number";
  const steps = run.total_steps ?? run.config.steps;
  const parts: [string, string][] = [
    ["Batch", sized
      ? `Take ${formatCount(batch)} windows of ${formatCount(window)} tokens from the training text.`
      : "Take a batch of windows from the training text."],
    ["Forward", "The model guesses each next token; the loss measures how wrong it was."],
    ["Backward", "Every weight gets a gradient: which way, and how strongly, to move to lower the loss."],
    ["Update", "AdamW moves every weight a small step, steered by its gradients so far; the learning rate sets how far."
      + (typeof clip === "number" && clip > 0 ? ` If the gradients' total size is over ${clip}, they are all scaled down together to about ${clip} first.` : "")],
  ];
  return (
    <section className="step-intro" aria-labelledby={heading}>
      <h2 id={heading} className="step-intro__title">What one training step does</h2>
      <ol className="step-intro__flow">
        {parts.map(([name, text]) => (
          <li key={name} className="step-intro__part"><strong>{name}</strong><span>{text}</span></li>
        ))}
      </ol>
      {typeof steps === "number" && <p className="step-intro__note">
        Training is this loop, repeated. This run is set to repeat it {formatCount(steps)} times. Below, take one of its steps apart with its real numbers.
      </p>}
    </section>
  );
}

/** Where to start from and which batch; changing either starts afresh. */
/** Why `text` cannot be a batch seed, or null if it can (empty is the run's own batch). */
export function seedProblemOf(text: string): string | null {
  if (text === "") return null;
  // The server takes up to 2^62; a browser counts whole numbers exactly only up to 2^53 − 1, a smaller limit.
  if (!/^\d+$/.test(text) || !Number.isSafeInteger(Number(text))) return `A seed is a whole number from 0 to ${formatCount(Number.MAX_SAFE_INTEGER)}.`;
  return null;
}

function Controls({ run, request, go }: { run: RunInfo; request: OneStepRequest; go: (change: Partial<OneStepRequest>, replace?: boolean) => void }) {
  const startId = useId();
  const seedId = useId();
  const seedHelpId = useId();
  const [seed, setSeed] = useState(request.seed === null ? "" : String(request.seed));
  const [seedProblem, setSeedProblem] = useState<string | null>(null);
  useEffect(() => setSeed(request.seed === null ? "" : String(request.seed)), [request.seed]);
  const starts = request.step === null || run.checkpoints.includes(request.step) ? run.checkpoints : [...run.checkpoints, request.step].sort((a, b) => a - b);
  const useSeed = (event: FormEvent) => {
    event.preventDefault();
    const text = seed.trim();
    const problem = seedProblemOf(text);
    setSeedProblem(problem);
    if (problem === null) go({ seed: text === "" ? null : Number(text), steps: 1 }, false);
  };
  return (
    <div className="one-step-controls">
      <Explained id="runs.one_step.start">
        {control => <label className="field" htmlFor={startId}>
        <span className="field__label">Start from</span>
        <select
          {...control}
          id={startId}
          className="field__input"
          value={request.step === null ? "fresh" : String(request.step)}
          onChange={(event) => go({ step: event.target.value === "fresh" ? null : Number(event.target.value), steps: 1 }, false)}
        >
          <option value="fresh">Fresh weights, as the run began</option>
          {starts.map((one) => (
            <option key={one} value={one} disabled={!run.checkpoints.includes(one)}>
              {run.checkpoints.includes(one) ? `The checkpoint at step ${formatCount(one)}` : `Step ${formatCount(one)} (a snapshot: no optimiser state)`}
            </option>
          ))}
        </select>
      </label>}
      </Explained>
      <form className="one-step-controls__seed" onSubmit={useSeed}>
        <Explained id="runs.one_step.seed">
          {control => <label className="field" htmlFor={seedId}>
          <span className="field__label">Batch seed (empty: the run's own next batch)</span>
          <input
            {...control}
            id={seedId}
            className="field__input field__input--short field__input--mono"
            inputMode="numeric"
            value={seed}
            aria-invalid={seedProblem !== null || undefined}
            aria-describedby={seedProblem ? `${control["aria-describedby"]} ${seedHelpId}` : control["aria-describedby"]}
            onChange={(event) => setSeed(event.target.value)}
          />
        </label>}
        </Explained>
        {/* Outside the label, so the problem is read as the box's description and not as part of its name. */}
        {seedProblem ? (
          <span className="field__help" id={seedHelpId} role="alert">
            {seedProblem}
          </span>
        ) : null}
        <Explained action="runs.one_step.use_batch">
          {control => <button {...control} type="submit" className="button">
            Use this batch
          </button>}
        </Explained>
      </form>
      <Explained action="runs.one_step.new_batch">
        {control => <button {...control} type="button" className="button" onClick={() => go({ seed: request.seed === null || request.seed >= Number.MAX_SAFE_INTEGER ? 1 : request.seed + 1, steps: 1 }, false)}>
          New batch
        </button>}
      </Explained>
      {request.seed !== null ? (
        <Explained action="runs.one_step.own_batch">
          {control => <button {...control} type="button" className="button" onClick={() => go({ seed: null, steps: 1 }, false)}>
            The run's own batch
          </button>}
        </Explained>
      ) : null}
    </div>
  );
}

/**
 * What a step on the run's own batch has in common with the run's own step: always
 * the batch; the numbers too only when that is known to hold. It holds when the run
 * has no dropout and trained on the CPU throughout. The run records the device of its
 * last session only (`hardware_summary`, and nothing until a session ends), so the
 * CPU is known only when the run's settings name it (`device: "cpu"`, the same for
 * every session); with "auto" a session may have used a GPU.
 */
export function sameAsTheRun(result: OneStepResult, run: RunInfo): string {
  const fresh = result.from_step === null;
  const batch = fresh ? "the run's very first batch" : "the run's very next batch";
  const setting = typeof run.config.device === "string" ? run.config.device : null;
  const last = run.hardware_summary?.device ?? null;
  const gpu = setting === "cuda" || setting === "mps" ? setting : last !== null && last !== "cpu" ? last : null;
  if (result.dropout > 0) {
    return `It is ${batch}. One step starts a fresh CPU dropout stream from the seed. The training debugger can use recorded dropout state from eligible saves.`;
  }
  if (gpu) {
    return `It is ${batch}. The run trained on ${gpu}, which rounds its arithmetic a little differently from the CPU used here, so the numbers may differ from the run's own step in their last figures.`;
  }
  if (setting === "cpu" && (last === null || last === "cpu")) {
    return fresh ? "It is the run's own first step, number for number." : "It is the very step the run took next, number for number.";
  }
  return `It is ${batch}; if the run trained on a GPU, its own step differs a little, in the last figures.`;
}

interface StepsProps {
  run: RunInfo;
  request: OneStepRequest;
  step: ReturnType<typeof useQuery<OneStepResult>>;
  go: (change: Partial<OneStepRequest>, replace?: boolean) => void;
  stage: number;
  moveTo: (index: number) => void;
}

function Steps({ run, request, step, go, stage, moveTo }: StepsProps) {
  const result = step.data;
  if (step.isError && !result) {
    const code = step.error instanceof ApiError ? step.error.code : null;
    return (
      <div className="one-step-error">
        <ErrorState error={step.error} retry={code === "too_many_steps" || code === "bad_weight" ? undefined : () => void step.refetch()} />
        {code === "too_many_steps" ? (
          <Explained action="runs.one_step.one_again">
            {control => <button {...control} type="button" className="button" onClick={() => go({ steps: 1 })}>
              Start again with one step
            </button>}
          </Explained>
        ) : null}
        {code === "bad_weight" ? (
          <Explained action="runs.one_step.largest_after_error">
            {control => <button {...control} type="button" className="button" onClick={() => go({ weight: "largest" })}>
              Show the weight with the largest gradient
            </button>}
          </Explained>
        ) : null}
        {code === "checkpoint_not_found" ? <StartLinks run={run} /> : null}
      </div>
    );
  }
  if (!result) return <Waiting run={run} label="Taking the step" />;

  const updating = step.isFetching;
  const shownSteps = result.steps;
  const vocab = result.parameters.find((one) => one.name === "tok_emb.weight")?.shape[0] ?? null;
  const from = result.from_step === null ? "fresh weights" : `the checkpoint at step ${formatCount(result.from_step)}`;
  const batch = result.seed === null ? "the run's own batches" : `batches from seed ${result.seed}${shownSteps > 1 ? ` onwards` : ""}`;
  const stepAgain = (
    <div className="one-step-again">
      <Explained action="runs.one_step.step_again">
        {control => <button {...control} type="button" className="button button--primary" disabled={request.steps >= MAX_STEPS || updating} onClick={() => go({ steps: request.steps + 1 })}>
          Step again
        </button>}
      </Explained>
      {request.steps > 1 ? (
        <Explained action="runs.one_step.first_step">
          {control => <button {...control} type="button" className="button" disabled={updating} onClick={() => go({ steps: 1 })}>
            Back to the first step
          </button>}
        </Explained>
      ) : null}
      {request.steps >= MAX_STEPS ? <span className="one-step__text">This page takes at most {MAX_STEPS} steps from one start.</span> : null}
    </div>
  );

  return (
    <>
      <p className="one-step__summary" aria-live="polite">
        Step <span className="num">{formatCount(result.step)}</span> of the run{shownSteps > 1 ? `, the last of ${formatCount(shownSteps)} taken here` : ""}, from {from} on {batch}.
        {result.seed === null && shownSteps === 1 ? ` ${sameAsTheRun(result, run)}` : ""}
      </p>
      {!result.deterministic && result.note ? <p className="note">{result.note}</p> : null}
      {updating ? (
        <p className="one-step__updating" role="status">
          {request.steps > shownSteps ? `Taking step ${formatCount((result.from_step ?? 0) + request.steps)}…` : "Updating…"}
        </p>
      ) : null}
      {step.isError ? <ErrorState error={step.error} retry={() => void step.refetch()} /> : null}
      <nav className="one-step-nav" aria-label="Stages of the step">
        <ol className="one-step-nav__stages">
          {STAGES.map((one, index) => (
            <li key={one.id}>
              <a
                href={`#${stageAnchor(one.id)}`}
                aria-current={index === stage ? "step" : undefined}
                onClick={(event) => {
                  event.preventDefault();
                  moveTo(index);
                }}
              >
                {one.title}
              </a>
            </li>
          ))}
        </ol>
        <div className="one-step-nav__buttons">
          <button type="button" className="button button--small" data-no-explain="navigation" disabled={stage === 0} onClick={() => moveTo(stage - 1)}>
            Previous stage
          </button>
          <button type="button" className="button button--small" data-no-explain="navigation" disabled={stage === STAGES.length - 1} onClick={() => moveTo(stage + 1)}>
            Next stage
          </button>
          <span className="one-step-nav__keys">or the ← and → keys</span>
        </div>
        {stepAgain}
      </nav>
      <div className="one-step-stages" aria-busy={updating || undefined}>
        <BatchStage result={result} />
        <ForwardStage key={`${result.step}:${result.seed}`} result={result} vocab={vocab} />
        <BackwardStage result={result} />
        <UpdateStage result={result} request={request} run={run} onChoose={(weight) => (sameWeight(weight, request.weight) ? undefined : go({ weight }))} />
        <AfterStage result={result} controls={stepAgain} />
      </div>
      <ReproduceThis
        name="one_step"
        request={result.deterministic ? {
          run_id: result.run_id,
          step: result.from_step,
          seed: result.seed,
          train_steps: result.steps,
          weight: { parameter: result.update.parameter, index: result.update.index },
        } : null}
        emptyReason={result.note ?? undefined}
      />
    </>
  );
}
