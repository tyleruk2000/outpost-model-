import { chatTuningPath } from "../tuning/chatTuningPaths";
/**
 * One run, live (`/runs/<id>`). First the run at a glance (what was trained, on what,
 * for how long, the first and latest loss against a uniform guess, whether it
 * finished), then its status and controls, then the loss curve, large. Everything else
 * it recorded (what the loss measures, gradients by layer, the learning rate, speed,
 * gradient norm, samples, weights and gradients layer by layer, hardware, where the
 * time goes) is a grid of tiles that open in place to the full chart and its teaching
 * text. Then the checkpoints, and deleting the run or its snapshots. A failed run shows
 * what went wrong above the metrics it kept. An encoder run, and a run with no recorded
 * steps, keep the plain column with the teaching text gathered at the end.
 */

import { useQuery } from "@tanstack/react-query";
import { memo, type MouseEvent, type ReactNode } from "react";
import { Link, useLocation, useNavigate, useParams } from "react-router";
import { ApiError } from "../../api/client";
import type { RunStepRow } from "../../api/types";
import type { ExplainTopic } from "../../content/explain";
import { RunTrainingByHand } from "../../components/RunTrainingByHand";
import { ExplainPanel, useExplainTitle } from "../../components/ExplainPanel";
import { formatDate, formatLearningRate } from "../../components/format";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { archiveOffline } from "../../components/ArchiveNotice";
import { tokeniserQuery } from "../../api/tokeniserQueries";
import { kindsQuery } from "../../api/trainQueries";
import { LineChart } from "../../components/LineChart";
import { microscopeSearch, readMicroscopeRoute, readSavedModelFormat } from "../microscope/index.paths";
import { inputEvidence } from "../embeddings/index.scratch";
import { isEncoderRun, miniLMInput } from "../embeddings/index.minilm";
import { MiniLMPreparation, prepareEvidencePath, FitSummary } from "../embeddings";
import { CheckpointList } from "./CheckpointList";
import { DeleteRun } from "./DeleteRun";
import { TrainingLoopFlow } from "./TrainingLoopFlow";
import { WhereTimeGoes } from "./WhereTimeGoes";
import { Hardware } from "./Hardware";
import { useRunMetrics } from "./metrics";
import { removedCheckpointsFor } from "./RemovedSaves";
import { describeShape, isActive, runQuery, shortId, trainedOnName } from "../../api/runQueries";
import { latestSavedEvaluation, LossChart } from "./RunCharts";
import { RunSummary } from "./RunSummary";
import { RunTiles } from "./RunTiles";
import { RunHeader } from "./RunHeader";
import { timelinePath } from "./Timeline";
import { TrainingLessonResult } from "./TrainingLessonResult";
import { isTrainingLesson } from "./trainingLessonModel";
import { savedSteps } from "../explore/index.state";
import { SendRun } from "../fleet/SendRun";
import { GlossaryTerm } from "../../components/GlossaryTerm";

/** The teaching topics of the run view, in the order of the sections they explain. */
const TOPICS: ExplainTopic[] = ["loss", "learning_rate", "training_loop", "gradients", "checkpoints", "hardware", "bottlenecks"];

function explainId(topic: ExplainTopic): string {
  return `explain-${topic}`;
}

/** One part of the run, with a link down to the text that explains it. */
function RunSection({ title, topic, children }: { title: string; topic?: ExplainTopic; children: ReactNode }) {
  return (
    <section className="run-section" aria-label={title}>
      {children}
      {topic ? <ExplainLink topic={topic} /> : null}
    </section>
  );
}

/** A link down to a section's teaching text, named after its topic once the text has loaded. */
function ExplainLink({ topic }: { topic: ExplainTopic }) {
  const title = useExplainTitle(topic);
  return (
    <a className="run-section__explain-link" href={`#${explainId(topic)}`}>
      How to read this{title ? `: ${title.toLowerCase()}` : ""}
    </a>
  );
}

/** The teaching text for every section; it never changes, so live rows do not redraw it. */
const RunExplanations = memo(function RunExplanations() {
  return (
    <section className="run-explain" aria-label="What you are looking at">
      <div className="explain-pair">
        {TOPICS.map((topic) => (
          <div key={topic} id={explainId(topic)}>
            <ExplainPanel topic={topic} />
          </div>
        ))}
      </div>
    </section>
  );
});

function EncoderRunExplanations() {
  return <section className="run-explain" aria-label="What you are looking at">
    <div className="explain-pair">
      <aside className="explain" id="explain-encoder-loss" aria-labelledby="encoder-loss-title">
        <h2 className="explain__title" id="encoder-loss-title">How to read contrastive batch loss</h2>
        <p className="explain__body">The chart has one series. Each point records the loss on the question and passage batch used for one update.</p>
        <details className="explain__details">
          <summary>Read the loss and update explanation</summary>
          <div className="explain__body">
            <p>A question can have several useful answers. Add their shares of the allowed probability. A larger combined share gives a smaller penalty. The loss averages these penalties over the questions in this batch.</p>
            <p>The batches can change between updates. Use Evaluate to compare search ranks with the same question and passages. The encoder uses one learning rate throughout this run.</p>
            <Link to="/guides/embedding-training#6-turn-scores-into-a-penalty-then-change-the-weights">Follow the measured loss and weight change</Link>
          </div>
        </details>
      </aside>
      <aside className="explain" id="explain-encoder-checkpoints" aria-labelledby="encoder-checkpoints-title">
        <h2 className="explain__title" id="encoder-checkpoints-title">What a saved encoder update holds</h2>
        <p className="explain__body">Update 0 saves the starting weights. Each full checkpoint also keeps the state needed to continue training. Inspect reads one exact checkpoint. Evaluate compares two.</p>
        <Link to="/guides/embedding-training#7-judge-the-result-on-questions-kept-out-of-updates">Read how the saved ranks are measured</Link>
      </aside>
    </div>
  </section>;
}

const EMPTY_STEPS: RunStepRow[] = [];

function numberSetting(config: Record<string, unknown>, name: string): number | null {
  const value = config[name];
  return typeof value === "number" ? value : null;
}

export function RunView() {
  const { id = "" } = useParams();
  const location = useLocation();
  const navigate = useNavigate();
  const search = new URLSearchParams(location.search);
  const run = useQuery(runQuery(id));
  const metrics = useRunMetrics(id);
  const removed = run.data ? removedCheckpointsFor(run.data, metrics.data?.saved) : [];
  const tokeniserId = run.data?.kind === "gpt" && typeof run.data.config.tokeniser_id === "string" ? run.data.config.tokeniser_id : null;
  const tokeniser = useQuery({ ...tokeniserQuery(tokeniserId ?? ""), enabled: tokeniserId !== null });
  const kinds = useQuery(kindsQuery);

  const title = `Run ${shortId(id)}`;
  // Opened by Start short training run, whose button is gone with the lesson page.
  const arrived = (location.state as { focusTitle?: boolean } | null)?.focusTitle === true;
  if (run.isPending) {
    return (
      <Page title={title} focusTitle={arrived}>
        <Loading label="Loading the run" />
      </Page>
    );
  }
  if (run.isError) {
    const missing = run.error instanceof ApiError && run.error.status === 404 && run.error.code === "run_not_found";
    return (
      <Page title={title}>
        <ErrorState error={run.error} retry={missing ? undefined : () => void run.refetch()} />
        {missing && <Link to="/runs">Back to every run</Link>}
      </Page>
    );
  }

  const info = run.data;
  const config = info.config;
  const encoder = isEncoderRun(info);
  const evidence = info.kind === "embedding" ? inputEvidence(info) : undefined;
  const minilm = miniLMInput(info);
  const shape = describeShape(config);
  const datasetName = encoder ? null : trainedOnName(config);
  const lede = (
    <>
      <span className="run-lede__id">{info.id}</span> · {encoder ? (info.kind === "minilm" ? "MiniLM encoder · " : "Scratch encoder · ") : shape ? `${shape} · ` : ""}started {formatDate(info.created_at)}
      {datasetName && <> · trained on {typeof config.dataset_id === "string"
        ? <Link to={`/datasets/${encodeURIComponent(config.dataset_id)}`}>{datasetName}</Link> : datasetName}</>}
      {info.kind === "gpt" && <span className="run-lede__purpose">This run's record: what training measured and what it saved.
        Compare its losses with another run's in <Link to="/runs">Runs</Link>, or open one of its saves below in Explore or Chat to try the model it made.</span>}
    </>
  );

  let body: ReactNode;
  // A run with recorded steps shows its loss, then every other measure as tiles that open in place.
  let tiles = false;
  // A refetch that fails after the first answer keeps what was shown, with the error above it.
  const refetchError = metrics.isError && metrics.data !== undefined ? <ErrorState error={metrics.error} retry={() => void metrics.refetch()} /> : null;
  if (metrics.data === undefined) {
    body = metrics.isError ? <ErrorState error={metrics.error} retry={() => void metrics.refetch()} /> : <Loading label="Loading the metrics" />;
  } else if (encoder && metrics.data.steps.length) {
    const steps = metrics.data.steps;
    const current = steps.at(-1)!;
    body = <RunSection title="Contrastive batch loss">
      <h2 className="section__title">Contrastive batch loss</h2>
      <p>Each update uses a group of questions. Loss is smaller when the known useful passages receive more of the allowed probability.
        Different updates can see different questions. Open evaluation to compare the same question and candidates.</p>
      <LineChart xLabel="Updates" yLabel="Contrastive loss"
        series={[{ name: "Measured batch loss", points: steps.map(row => ({ x: row.step, y: row.loss })), colour: 1, dots: true }]}
        markers={info.checkpoints.map(step => ({ x: step, label: "Saved weights" }))} />
      <dl className="scratch-facts" aria-label="Latest measured update">
        <div><dt>Update</dt><dd>{current.step}</dd></div>
        {current.input_tokens !== undefined && <div><dt>Input tokens</dt><dd>{current.input_tokens}</dd></div>}
        <div><dt>Input tokens per second</dt><dd>{current.tokens_per_s.toPrecision(5)}</dd></div>
        <div><dt>Learning rate</dt><dd>{formatLearningRate(current.lr)}</dd></div>
        <div><dt>Gradient norm before clipping</dt><dd>{current.grad_norm.toPrecision(5)}</dd></div>
      </dl>
      <a className="run-section__explain-link" href="#explain-encoder-loss">How to read contrastive batch loss</a>
    </RunSection>;
  } else if (metrics.data.steps.length === 0 && metrics.data.evals.length === 0) {
    body = (
      <Empty
        title="No steps yet"
        hint={
          isActive(info)
            ? "The first update and any saved evaluations appear here as they are recorded."
            : "This run ended without an update or recorded evaluation."
        }
      />
    );
  } else {
    const { steps, evals } = metrics.data;
    const weightsOffline = archiveOffline(info);
    const available = weightsOffline ? [] : savedSteps(info);
    const latestSaved = latestSavedEvaluation(evals, available, info.id);
    const lossParams = search.getAll("lossStep");
    const lossFormat = readSavedModelFormat(search, "lossFormat");
    const hasLossChoice = lossParams.length > 0 || lossFormat !== undefined;
    const requestedLoss = lossParams.length === 1 && /^(0|[1-9][0-9]*)$/.test(lossParams[0]!)
      ? Number(lossParams[0]) : NaN;
    const choiceExists = Number.isSafeInteger(requestedLoss) && (available.includes(requestedLoss)
      || steps.some(row => row.step === requestedLoss) || evals.some(row => row.step === requestedLoss));
    const select = (step: number) => {
      if (lossParams.length === 1 && requestedLoss === step && lossFormat && lossFormat !== "invalid") return;
      const next = new URLSearchParams(search);
      next.set("lossStep", String(step));
      if (available.includes(step)) next.set("lossFormat", info.checkpoints.includes(step) ? "checkpoint" : "snapshot");
      else next.delete("lossFormat");
      if (next.toString() === search.toString()) return;
      return navigate({ search: `?${next}`, hash: location.hash }, {
        replace: true, preventScrollReset: true, state: location.state,
      });
    };
    const selection = {
      step: !hasLossChoice ? latestSaved?.step ?? evals.at(-1)?.step ?? steps.at(-1)?.step
        : choiceExists ? requestedLoss : undefined,
      format: lossFormat,
      select,
      open: async (event: MouseEvent<HTMLAnchorElement>, path: string, step: number) => {
        if (lossFormat || event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        // The current reading can follow live results until a person chooses to open it.
        await select(step);
        await navigate(path);
      },
    };
    tiles = true;
    body = (
      <>
        <section className="run-section run-section--loss" aria-label="Loss">
          {hasLossChoice && !choiceExists &&
            <p className="run-chart__note" role="status">The requested loss step is unavailable. Choose a step on the chart or in the table.</p>}
          <LossChart
            steps={steps}
            evals={evals}
            checkpoints={info.checkpoints}
            vocabSize={tokeniser.data?.vocab_size ?? null}
            reproduceRunId={info.kind === "gpt" && !weightsOffline ? info.id : undefined}
            savedSteps={available}
            snapshots={info.snapshots}
            selection={selection}
            foldDetail
            detail={<div className="explain-pair"><ExplainPanel topic="loss" /></div>}
          />
        </section>
        <section className="run-more" aria-labelledby="run-more-title">
          <h2 className="section__title" id="run-more-title">Everything else this run recorded</h2>
          <p className="run-chart__note">Each tile shows one measure&apos;s latest number and shape. Open a tile to see its full chart and how to read it.</p>
          <RunTiles run={info} steps={steps} evals={evals} vocabSize={tokeniser.data?.vocab_size ?? null} vocabLoading={tokeniser.isLoading}
            gradClip={numberSetting(config, "grad_clip")} selection={selection} />
        </section>
      </>
    );
  }

  const lesson = !encoder && isTrainingLesson(info);
  const saved = savedSteps(info);
  const earliest = saved[0];
  const { step: requestedSave, compare: requestedComparison } = readMicroscopeRoute(search);
  const anchor = requestedSave === undefined ? saved.at(-1)
    : typeof requestedSave === "number" && saved.includes(requestedSave) ? requestedSave : undefined;
  const comparison = typeof requestedComparison === "number" && requestedComparison !== anchor
    && saved.includes(requestedComparison) ? requestedComparison : undefined;
  const savesStartingWeights = info.kind === "gpt" && (lesson || config.save_initial === true);
  const initialSaveState = savesStartingWeights && info.step === 0 ? (isActive(info) ? "waiting" : "ended") : undefined;

  return (
    <Page title={title} lede={lede} focusTitle={arrived}>
      {!encoder && metrics.data !== undefined && <RunSummary run={info} kindName={kinds.data?.find((kind) => kind.id === info.kind)?.name ?? null}
        steps={metrics.data.steps} evals={metrics.data.evals} vocabSize={tokeniser.data?.vocab_size ?? null} vocabLoading={tokeniser.isLoading}
        tokeniserMissing={tokeniser.error instanceof ApiError && tokeniser.error.code === "tokeniser_not_found"} />}
      <RunHeader key={`header-${info.id}`} run={info} latest={metrics.data?.steps[metrics.data.steps.length - 1]} />
      {evidence && <section className="section corpus corpus-stack" aria-label="Encoder training evidence">
        <h2 className="section__title">Saved training corpus</h2>
        <Link to={prepareEvidencePath(evidence.bundle_id)}>{evidence.corpus_label}</Link>
        <FitSummary evidence={evidence} />
      </section>}
      {minilm && <section className="section corpus corpus-stack" aria-label="MiniLM training evidence">
        <h2 className="section__title">Saved MiniLM training corpus</h2>
        {typeof config.pair_bundle_id === "string" && <Link to={prepareEvidencePath(config.pair_bundle_id)}>{minilm.corpus_label}</Link>}
        <MiniLMPreparation prepared={minilm} />
      </section>}
      {info.kind === "gpt2_lora" && <p><Link to={`/train/fine-tune?origin=local&gpt2_run=${info.id}`}>Open GPT-2 fine-tuning</Link></p>}
      {info.kind === "chat_tuning" && <p><Link to={chatTuningPath(info.id, info.checkpoints.at(-1))}>Open chat model lesson</Link> · Qwen3 adapter lesson</p>}
      {info.kind === "gpt" && config.native_fine_tuning != null && <p><Link to={`/train/fine-tune?child=${info.id}`}>Open fine-tuning before and after</Link></p>}
      {lesson && <TrainingLessonResult key={info.id} run={info} metrics={metrics} />}
      {refetchError}
      {body}
      {/* When the metrics cannot be read at all, the error above says so once; the loop waits for them. */}
      {info.kind === "gpt" && !encoder && !(metrics.isError && metrics.data === undefined) && <RunSection title="The training loop" topic="training_loop">
        <h2 className="section__title">The training loop</h2>
        <p className="run-chart__note">Every step runs the same five parts in this order, so they are drawn once, with how many times the loop went round. Between them the code also sets the step’s <GlossaryTerm term="Learning rate">learning rate</GlossaryTerm> and clears the last step’s <GlossaryTerm term="Gradient">gradients</GlossaryTerm>; neither is timed on its own, so neither has a box. Evaluating and saving run only on the steps their intervals pick.</p>
        <TrainingLoopFlow run={info} metrics={metrics.data} />
      </RunSection>}
      {/* After the loss curve, so the run's picture comes first, on a phone too. */}
      {info.kind === "gpt" && !archiveOffline(info) && (anchor !== undefined ? <>
        <p className="run-chart__note"><Link to={`/microscope?${microscopeSearch({
          runId: info.id, step: anchor, ...(comparison !== undefined ? { compare: comparison } : {}), view: "metrics",
        })}`}>Read training measurements at saved step {anchor}</Link></p>
        {requestedComparison !== undefined && comparison === undefined &&
          <p className="run-chart__note">The requested comparison save is unavailable.</p>}
      </> : requestedSave !== undefined
        ? <p className="run-chart__note">The saved step requested for training measurements is unavailable.</p> : null)}
      {info.kind === "gpt" && <RunTrainingByHand key={`terminal-${info.id}`} stage={lesson ? "comparison" : "training"} />}
      {/* Until the metrics answer, it is not known whether these become tiles, so neither is drawn yet. */}
      {!tiles && (encoder || metrics.data !== undefined || metrics.isError) && <>
        <RunSection title="Hardware" topic={encoder ? undefined : "hardware"}>
          <Hardware run={info} steps={metrics.data?.steps ?? EMPTY_STEPS} />
        </RunSection>
        <RunSection title="Where the time goes" topic={encoder ? undefined : "bottlenecks"}>
          <WhereTimeGoes run={info} />
        </RunSection>
      </>}
      <RunSection title="Checkpoints">
        <h2 className="section__title">Checkpoints</h2>
        {!encoder && !lesson && earliest !== undefined && earliest > 0 &&
          <p className="run-chart__note">Earliest saved step {earliest} follows {earliest} {earliest === 1 ? "update" : "updates"}.</p>}
        {!archiveOffline(info) && kinds.data?.find((kind) => kind.id === info.kind)?.abilities?.includes("timeline") ? (
          <p className="run-chart__note">
            <Link to={timelinePath(info.id)}>Open the timeline</Link>: the run's saved steps played in order, to watch the model learn.
          </p>
        ) : null}
        <CheckpointList runId={info.id} checkpoints={info.checkpoints} removed={removed} evals={metrics.data?.evals ?? []} interval={numberSetting(config, "checkpoint_interval")} embedding={encoder}
          initialSaveState={initialSaveState}
          offline={archiveOffline(info)} oneStep={info.token_location_connected !== false && !archiveOffline(info) && !info.archived && (kinds.data?.find((kind) => kind.id === info.kind)?.abilities?.includes("one_step") ?? false)}
        />
        {encoder && <a className="run-section__explain-link" href="#explain-encoder-checkpoints">What a saved encoder update holds</a>}
      </RunSection>
      {info.kind === "gpt" && <SendRun runId={info.id} />}
      <RunSection title="Delete">
        <h2 className="section__title">Delete</h2>
        <DeleteRun run={info} />
      </RunSection>
      {encoder ? <EncoderRunExplanations /> : tiles ? null : <RunExplanations />}
    </Page>
  );
}
