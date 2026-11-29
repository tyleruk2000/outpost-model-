/**
 * The timeline (`/runs/<id>/timeline`): a run's saved steps, its checkpoints and
 * snapshots, played in order to watch the model learn. One scrubber drives every
 * view:
 *
 * - the vocabulary map, Explore's, each frame turned to match one reference step,
 *   gliding from frame to frame while it plays;
 * - one attention head's row for one token of a prompt (layer, head and token chosen
 *   here), shaded over the prompt, every step's row in a heatmap, and its entropy;
 * - the surprise of a passage, token by token, and its mean;
 * - the sample written at the evaluation nearest the step;
 * - and every step's figures in a table.
 *
 * The server reads at most 12 steps a request; each view reads its steps a dozen at a
 * time (`timeline.ts`) and the scrubber moves through those already read while the rest
 * arrive. A run with fewer than three saved steps says how to save more.
 */

import { ArchiveNotice, archiveOffline } from "../storage/ArchiveNotice";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { type FormEvent, type ReactNode, useCallback, useId, useMemo, useState } from "react";
import { Link, useParams } from "react-router";
import { ApiError } from "../../api/client";
import type { RunInfo } from "../../api/types";
import type { ExplainTopic } from "../../content/explain";
import { ExplainPanel } from "../../components/ExplainPanel";
import { formatCount } from "../../components/format";
import { Page } from "../../components/Page";
import { SeeElsewhere } from "../../components/SeeElsewhere";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { datasetQuery } from "../datasets/queries";
import { defaultPrompt } from "../explore/state";
import { twentySnapshots } from "../train/form";
import { kindsQuery } from "../train/queries";
import { isActive, lossesQuery, runQuery, shortId } from "./queries";
import { FRAME_MS, Scrubber, type Speed } from "./Scrubber";
import {
  type Assembled,
  type AttentionAsk,
  attentionKey,
  attentionSource,
  framesInOrder,
  listSteps,
  mapKey,
  mapSource,
  nearestStep,
  surpriseKey,
  surpriseSource,
  type TimelineText,
  adoptLatest,
  newSteps,
  useTimeline,
} from "./timelineHelpers";
import { TimelineMap } from "./TimelineMap";
import { AttentionView, Figures, PassageForm, SampleAtStep, SurpriseView } from "./TimelineViews";
import "./timeline.css";

/** The fewest saved steps worth playing. */
export const FEWEST_STEPS = 3;

/** The teaching text, gathered at the end of the page. */
const TOPICS: ExplainTopic[] = ["timeline", "timeline_map", "attention", "surprise"];

export function timelinePath(runId: string): string {
  return `/runs/${encodeURIComponent(runId)}/timeline`;
}

/** The Train form's address, filled with this run's settings and a snapshot about every twentieth of its steps. */
export function snapshotAddress(run: RunInfo): string {
  const params = new URLSearchParams();
  for (const [name, value] of Object.entries(run.config)) {
    if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") params.set(name, String(value));
  }
  const steps = typeof run.config.steps === "number" ? run.config.steps : run.total_steps;
  params.set("snapshot_interval", String(twentySnapshots(steps)));
  return `/train?${params}`;
}

function sortedUnion(lists: number[][]): number[] {
  return [...new Set(lists.flat())].sort((a, b) => a - b);
}

function explainId(topic: ExplainTopic): string {
  return `explain-${topic}`;
}

/** One view of the timeline, with its heading and what it shows. */
function Section({ title, lede, children, topic }: { title: string; lede: ReactNode; children: ReactNode; topic?: ExplainTopic }) {
  const headingId = useId();
  return (
    <section className="timeline-section" aria-labelledby={headingId}>
      <header className="timeline-section__header">
        <h2 className="section__title" id={headingId}>
          {title}
        </h2>
        <p className="timeline-section__lede">{lede}</p>
      </header>
      {children}
      {topic ? (
        <a className="run-section__explain-link" href={`#${explainId(topic)}`}>
          How to read this
        </a>
      ) : null}
    </section>
  );
}

// ---------------------------------------------------------------- a run with too few steps

function FewSteps({ run }: { run: RunInfo }) {
  const steps = run.steps_available ?? run.checkpoints;
  const total = typeof run.config.steps === "number" ? run.config.steps : run.total_steps;
  const interval = twentySnapshots(total);
  const saved = steps.length === 0 ? "no steps yet" : `${steps.length === 1 ? "one step" : `${steps.length} steps`}: ${listSteps(steps, formatCount)}`;
  return (
    <Empty
      title={steps.length === 0 ? "Nothing saved to play yet" : "Too few saved steps to watch"}
      hint={
        <>
          The timeline plays a run's saved steps in order, and this run has saved {saved}. A run saves a checkpoint every <strong>Save every</strong> steps and at the end;
          for more frames, set <strong>Snapshot every</strong> (under "Evaluations, checkpoints and snapshots" on the Train form) when you train: a snapshot is the weights
          alone, about a third of a checkpoint's size. {isActive(run) ? "This run is still training: its next saves will appear here. " : ""}
          <a href={`#${explainId("snapshots")}`}>How snapshots work</a>.
        </>
      }
      action={
        <Link className="button button--primary" to={snapshotAddress(run)}>
          Train again with a snapshot every {formatCount(interval)} steps
        </Link>
      }
    />
  );
}

// ---------------------------------------------------------------- the prompt and the head

interface PromptFormProps {
  text: string;
  onText: (text: string) => void;
  layer: number;
  head: number;
  layers: number;
  heads: number;
  onHead: (layer: number, head: number) => void;
}

function PromptForm({ text, onText, layer, head, layers, heads, onHead }: PromptFormProps) {
  const [draft, setDraft] = useState(text);
  const promptId = useId();
  const layerId = useId();
  const headId = useId();
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (draft !== "") onText(draft);
  };
  return (
    <form className="timeline-form timeline-form--row" onSubmit={submit}>
      <div className="field timeline-form__prompt">
        <label className="field__label" htmlFor={promptId}>
          Prompt
        </label>
        <span className="timeline-form__with-action">
          <input id={promptId} className="field__input field__input--mono" value={draft} spellCheck={false} autoComplete="off" onChange={(event) => setDraft(event.target.value)} />
          <button type="submit" className="button" disabled={draft === "" || draft === text}>
            Follow
          </button>
        </span>
      </div>
      <div className="field">
        <label className="field__label" htmlFor={layerId}>
          Layer
        </label>
        <select id={layerId} className="field__input field__input--short" value={layer} onChange={(event) => onHead(Number(event.target.value), head)}>
          {Array.from({ length: layers }, (_, index) => (
            <option key={index} value={index}>
              {index + 1}
            </option>
          ))}
        </select>
      </div>
      <div className="field">
        <label className="field__label" htmlFor={headId}>
          Head
        </label>
        <select id={headId} className="field__input field__input--short" value={head} onChange={(event) => onHead(layer, Number(event.target.value))}>
          {Array.from({ length: heads }, (_, index) => (
            <option key={index} value={index}>
              {index + 1}
            </option>
          ))}
        </select>
      </div>
    </form>
  );
}

// ---------------------------------------------------------------- the page

interface ViewState<F, M> {
  data: Assembled<F, M> | undefined;
  isPending: boolean;
  isError: boolean;
  isFetching: boolean;
  error: unknown;
  refetch: () => unknown;
}

/**
 * A view's loading and error states around what it has read so far. `refusal`, when
 * it gives something for the error, is shown in place of the usual error and its
 * Try again (for an error trying again cannot mend).
 */
function ViewStates<F, M>({
  query,
  label,
  refusal,
  children,
}: {
  query: ViewState<F, M>;
  label: string;
  refusal?: (error: unknown) => ReactNode;
  children: (data: Assembled<F, M> & { meta: M }) => ReactNode;
}) {
  const retry = () => void query.refetch();
  const failed = query.isError ? (refusal?.(query.error) ?? <ErrorState error={query.error} retry={retry} />) : null;
  if (query.data === undefined) return failed ?? <Loading label={label} />;
  const { data } = query;
  return (
    <>
      {/* Steps read before the error stay; trying again carries on from them. */}
      {failed}
      {data.notes.map((note) => (
        <p key={note} className="note">
          {note}
        </p>
      ))}
      {data.meta !== null ? (
        children({ ...data, meta: data.meta })
      ) : data.complete ? (
        <p className="timeline__note">None of the timeline's steps could be opened.</p>
      ) : (
        <Loading label={label} />
      )}
    </>
  );
}

function numberSetting(run: RunInfo, name: string): number {
  const value = run.config[name];
  return typeof value === "number" && value > 0 ? value : 1;
}

function TimelineBody({ run, preview }: { run: RunInfo; preview: string | null }) {
  const client = useQueryClient();
  const firstPrompt = defaultPrompt(run, preview ?? undefined);
  const [promptText, setPromptText] = useState(firstPrompt);
  const [ask, setAsk] = useState<AttentionAsk>({ prompt: { text: firstPrompt }, position: null, layer: 0, head: 0 });
  const [passage, setPassage] = useState<string>(preview ?? firstPrompt);
  const [chosen, setChosen] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<Speed>(1);

  const passageText: TimelineText = { text: passage };
  const listed = run.steps_available ?? run.checkpoints;
  const attention = useTimeline(attentionKey(run.id, ask), attentionSource(run.id, ask), listed);
  const map = useTimeline(mapKey(run.id), mapSource(run.id), listed);
  const surprise = useTimeline(surpriseKey(run.id, passageText), surpriseSource(run.id, passageText), listed);
  const losses = useQuery(lossesQuery(run.id));
  const views = [attention, map, surprise];

  const attentionFrames = useMemo(() => (attention.data ? framesInOrder(attention.data) : []), [attention.data]);
  const mapFrames = useMemo(() => (map.data ? framesInOrder(map.data) : []), [map.data]);
  const surpriseFrames = useMemo(() => (surprise.data ? framesInOrder(surprise.data) : []), [surprise.data]);
  const steps = useMemo(
    () => sortedUnion([attentionFrames, mapFrames, surpriseFrames].map((frames) => frames.map((one) => one.step))),
    [attentionFrames, mapFrames, surpriseFrames],
  );
  // The step chosen stays put as more arrive; before any is chosen, the first.
  const found = chosen === null ? 0 : steps.indexOf(chosen);
  const index = found >= 0 ? found : Math.max(0, nearestStep(steps, chosen ?? 0));
  const step = steps[index];
  const onIndex = useCallback((to: number) => setChosen(steps[to] ?? null), [steps]);
  const onStep = useCallback((to: number) => {
    setPlaying(false);
    setChosen(to);
  }, []);

  // The views read the same steps side by side: a step counts as read once any view has it.
  const working = views.filter((query) => !(query.isError && query.data === undefined));
  const covered = sortedUnion(working.map((query) => query.data?.covered ?? []));
  const doneIn = (query: (typeof views)[number], at: number) => query.data !== undefined && (at in query.data.frames || query.data.missing.includes(at));
  const read = covered.filter((at) => working.some((query) => doneIn(query, at))).length;
  const loading = working.some((query) => !query.isError && (query.data === undefined || !query.data.complete)) ? { read, of: covered.length } : null;

  const missing = sortedUnion(views.map((query) => query.data?.missing ?? []));
  const unreadable = sortedUnion(views.map((query) => query.data?.unreadable ?? []));
  const gone = missing.filter((at) => !unreadable.includes(at));
  // What reading the run's newest list would change: steps it reads that this timeline does not
  // (from the latest answer), and steps saved since (from the run, kept live by its events).
  const last = covered.at(-1);
  const savedSince = last === undefined ? 0 : listed.filter((at) => at > last).length;
  const changed = Math.max(0, ...views.map((query) => (query.data ? newSteps(query.data) : 0)));
  const newer = savedSince > 0 || changed > 0;

  // Static queries are left alone by the client's refetch and reset, so each view's own refetch reads again.
  const keys = [attentionKey(run.id, ask), mapKey(run.id), surpriseKey(run.id, passageText)];
  const readAgain = (fresh: boolean) => {
    setPlaying(false);
    for (const key of keys) {
      // From the start (the map's reference too), or taking on the run's newest list of steps.
      if (fresh) void client.resetQueries({ queryKey: key, exact: true });
      else adoptLatest(client, key);
    }
    for (const query of views) void query.refetch();
  };
  const mapAgain = () => {
    setPlaying(false);
    void client.resetQueries({ queryKey: mapKey(run.id), exact: true });
    void map.refetch();
  };
  /** The map's reference step was removed while it was read: trying again cannot mend that. */
  const referenceGone = (error: unknown) =>
    error instanceof ApiError && error.code === "bad_reference_step" ? (
      <div className="note timeline__missing" role="alert">
        <p>
          The step every frame of the map is turned to match{map.data?.meta ? ` (step ${formatCount(map.data.meta.reference_step)})` : ""} is no longer saved, so the rest of the
          map cannot be turned to match it. The frames read so far are kept.
        </p>
        <button type="button" className="button button--small" onClick={mapAgain}>
          Read the map again against the latest step
        </button>
      </div>
    ) : null;

  const attentionMeta = attention.data?.meta;
  const snippetRunId = run.kind === "gpt" ? run.id : null;
  const layers = numberSetting(run, "n_layer");
  const heads = numberSetting(run, "n_head");

  return (
    <div className="timeline">
      <div className="timeline__scrubber">
        <Scrubber steps={steps} index={index} onIndex={onIndex} playing={playing} onPlaying={setPlaying} speed={speed} onSpeed={setSpeed} loading={loading} />
        {step !== undefined ? (
          <p className="timeline__open">
            <Link to={`/explore?run=${encodeURIComponent(run.id)}&step=${step}`}>Open step {formatCount(step)} in Explore</Link>
          </p>
        ) : null}
      </div>
      {missing.length > 0 ? (
        <div className="note timeline__missing">
          <p>
            {gone.length > 0 ? `${listSteps(gone, formatCount)} could not be opened: ${gone.length === 1 ? "its file was" : "their files were"} removed after the timeline listed ${gone.length === 1 ? "it" : "them"}. ` : ""}
            {unreadable.length > 0 ? `${listSteps(unreadable, formatCount)} could not be read: the file is there but damaged, or from a version of the lab that cannot rebuild it. ` : ""}
            The scrubber passes over {missing.length === 1 ? "it" : "them"}.
          </p>
          <button type="button" className="button button--small" onClick={() => readAgain(true)}>
            Read the timeline again
          </button>
        </div>
      ) : null}
      {newer ? (
        <div className="note timeline__missing">
          <p>
            The run has saved {savedSince > 0 ? `${formatCount(savedSince)} more ${savedSince === 1 ? "step" : "steps"}` : "more steps"} since the timeline's steps were listed
            {changed > 0 ? `; reading them would change ${formatCount(changed)} of its ${formatCount(covered.length)} steps (past 60 saved steps, the timeline spreads its 60 evenly over all of them)` : ""}.
            The timeline keeps the steps it started with until you ask.
          </p>
          <button type="button" className="button button--small" onClick={() => readAgain(false)}>
            Read the new steps
          </button>
        </div>
      ) : null}

      <Section title="The vocabulary map" lede="Every token's embedding as a point, step by step: watch tokens that behave alike gather." topic="timeline_map">
        <ViewStates query={map} label="Reading the map at each step" refusal={referenceGone}>
          {(data) =>
            step === undefined ? null : (
              <TimelineMap
                snippetRunId={snippetRunId}
                meta={data.meta}
                frames={mapFrames}
                step={step}
                missing={data.missing.includes(step)}
                labels={attentionMeta?.tokens ?? []}
                position={attentionMeta?.position ?? 0}
                playing={playing}
                frameMs={FRAME_MS / speed}
                loading={!data.complete}
              />
            )
          }
        </ViewStates>
      </Section>

      <Section title="Attention" lede="One head's attention from one token of a prompt, step by step: watch where it learns to look." topic="timeline">
        <PromptForm
          text={promptText}
          onText={(text) => {
            setPromptText(text);
            setAsk((current) => ({ ...current, prompt: { text }, position: null }));
          }}
          layer={ask.layer}
          head={ask.head}
          layers={layers}
          heads={heads}
          onHead={(layer, head) => setAsk((current) => ({ ...current, layer, head }))}
        />
        <ViewStates query={attention} label="Reading the head's attention at each step">
          {(data) =>
            step === undefined ? null : (
              <AttentionView
                snippetRunId={snippetRunId}
                meta={data.meta}
                frames={attentionFrames}
                step={step}
                missing={data.missing.includes(step)}
                onStep={onStep}
                onPosition={(position) =>
                  // The very tokens read already, as ids, so the prompt is not cut up again.
                  setAsk((current) => ({ ...current, prompt: { ids: data.meta.tokens.map((token) => token.id) }, position }))
                }
              />
            )
          }
        </ViewStates>
      </Section>

      <Section title="Surprise" lede="How unexpected the model finds each token of a passage, step by step: the loss, token by token." topic="timeline">
        <PassageForm passage={passage} preview={preview} onPassage={setPassage} />
        <ViewStates query={surprise} label="Scoring the passage at each step">
          {(data) => step === undefined ? null : (
            <SurpriseView snippetRunId={snippetRunId} meta={data.meta} frames={surpriseFrames} step={step} missing={data.missing.includes(step)} />
          )}
        </ViewStates>
      </Section>

      <Section title="The sample" lede="What the model wrote at the evaluation nearest the step.">
        {losses.isPending ? (
          <Loading label="Loading the samples" />
        ) : losses.isError ? (
          <ErrorState error={losses.error} retry={() => void losses.refetch()} />
        ) : step === undefined ? null : (
          <SampleAtStep runId={run.id} evals={losses.data.evals} step={step} prompt={typeof run.config.sample_prompt === "string" ? run.config.sample_prompt : ""} />
        )}
      </Section>

      <Section title="Every step in figures" lede="The figures behind the views, one row per step read.">
        {steps.length === 0 ? (
          <p className="timeline__note">No step has been read yet.</p>
        ) : (
          <Figures
            steps={steps}
            step={step ?? -1}
            attention={attention.data?.frames ?? {}}
            map={map.data?.frames ?? {}}
            surprise={surprise.data?.frames ?? {}}
            onStep={onStep}
          />
        )}
      </Section>
    </div>
  );
}

export function Timeline() {
  const { id = "" } = useParams();
  const run = useQuery(runQuery(id));
  const kinds = useQuery(kindsQuery);
  const info = run.data;
  const datasetId = typeof info?.config.dataset_id === "string" ? info.config.dataset_id : null;
  const dataset = useQuery({ ...datasetQuery(datasetId ?? ""), enabled: datasetId !== null, retry: false });

  const title = `Timeline · run ${shortId(id)}`;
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
  const kind = kinds.data?.find((one) => one.id === runInfo.kind);
  const offered = kind?.abilities?.includes("timeline") ?? false;
  const saved = runInfo.steps_available ?? runInfo.checkpoints;
  const few = saved.length < FEWEST_STEPS;
  const preview = dataset.data?.preview?.trim() ? dataset.data.preview : null;
  const lede = (
    <>
      <Link to={`/runs/${encodeURIComponent(id)}`}>Run {shortId(id)}</Link>'s saved steps played in order: watch the model learn.
    </>
  );

  let body: ReactNode;
  if (archiveOffline(runInfo)) body = null;
  else if (kinds.isPending) body = <Loading label="Checking what this model can show" />;
  else if (kinds.isError) body = <ErrorState error={kinds.error} retry={() => void kinds.refetch()} />;
  else if (!offered) {
    body = (
      <Empty
        title="Not for this kind of model"
        hint={`A ${kind?.name ?? runInfo.kind} model does not offer the timeline: it needs to open each saved step and read its attention, embeddings and losses, which this kind does not report.`}
      />
    );
  } else if (few) body = <FewSteps run={runInfo} />;
  else if (datasetId !== null && dataset.isPending) body = <Loading label="Finding a passage of the training text" />;
  else body = <TimelineBody key={runInfo.id} run={runInfo} preview={preview} />;

  const topics: ExplainTopic[] = offered && few ? ["timeline", "snapshots"] : TOPICS;
  return (
    <Page title={title} lede={lede}>
      <ArchiveNotice run={runInfo} />
      {body}
      <SeeElsewhere topic="timeline" />
      <section className="run-explain" aria-label="What you are looking at">
        <div className="explain-pair">
          {topics.map((topic) => (
            <div key={topic} id={explainId(topic)}>
              <ExplainPanel topic={topic} />
            </div>
          ))}
        </div>
      </section>
    </Page>
  );
}
