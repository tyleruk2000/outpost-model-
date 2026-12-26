import { useQuery, useQueryClient } from "@tanstack/react-query";
import { type FormEvent, useId, useLayoutEffect, useRef, useState } from "react";
import { Link, useLocation, useNavigate, useSearchParams } from "react-router";
import { api, ApiError } from "../../api/client";
import type { DatasetInfo, RunInfo, TokeniserInfo } from "../../api/types";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { newestDatasetAndTokeniser } from "../../components/newest";
import { tokeniserOptionLabel } from "../../components/recordNames";
import { keepLessonPhrase } from "./lessonPhrase";
import { RunTrainingByHand } from "../../components/RunTrainingByHand";
import { LearningFlow, type FlowStep } from "../../components/LearningFlow";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { datasetIsUsable, datasetsQuery } from "../../api/datasetQueries";
import { guideHref } from "../../content/guideSlugs";
import { runQuery } from "../../api/runQueries";
import { tokenisersQuery } from "../../api/tokeniserQueries";
import "./trainingLesson.css";

const stages: FlowStep[] = [
  { label: "Save the starting weights", detail: "Step 0 · before any updates", visual: "save",
    why: "A checkpoint keeps the actual untrained model, including weights drawn at random." },
  { label: "Practise on training text", detail: "24 updates · one cycle at a time", visual: "adjust",
    why: "Each update uses the next tokens in the text to work out how to adjust the weights." },
  { label: "Check what changed", detail: "Saved measurements at 0, 12 and 24", visual: "compare",
    why: "Checking the same stretch of held-back text lets you see how well the practice carries over." },
];

interface SavedInputs {
  dataset_id?: string;
  tokeniser_id?: string;
}

type Admission = { status: "idle" | "pending" | "uncertain" } | { status: "refused"; error: ApiError };

function LessonInputs({ datasets, tokenisers, initial }: {
  datasets: DatasetInfo[]; tokenisers: TokeniserInfo[]; initial: SavedInputs;
}) {
  const navigate = useNavigate();
  const client = useQueryClient();
  const helpId = useId();
  const datasetHelp = useExplained("train.lesson.dataset");
  const tokeniserHelp = useExplained("train.lesson.tokeniser");
  const startHelp = useExplained("train.lesson.start", "action");
  const checkedHelp = useExplained("train.lesson.checked_runs", "action");
  const [choice, setChoice] = useState(initial);
  const [phrase, setPhrase] = useState("");
  const [admission, setAdmission] = useState<Admission>({ status: "idle" });
  const request = useRef<AbortController | null>(null);
  const dataset = datasets.find(item => item.id === choice.dataset_id);
  const matching = tokenisers.filter(item => item.dataset_id === dataset?.id && item.status === "ready");
  const tokeniser = matching.find(item => item.id === choice.tokeniser_id);
  const unavailable = !!((choice.dataset_id && !dataset) || (choice.tokeniser_id && !tokeniser));
  const pending = admission.status === "pending";
  const canStart = !!dataset && !!tokeniser && !pending && admission.status !== "uncertain";

  useLayoutEffect(() => () => {
    request.current?.abort();
    request.current = null;
  }, []);

  const start = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!canStart || !dataset || !tokeniser || request.current) return;
    const control = new AbortController();
    request.current = control;
    setAdmission({ status: "pending" });
    try {
      const admitted = await api.post<RunInfo>("/api/training-lesson/runs",
        { dataset_id: dataset.id, tokeniser_id: tokeniser.id }, { signal: control.signal });
      if (control.signal.aborted) return;
      if (typeof admitted?.id !== "string" || !admitted.id || admitted.config?.dataset_id !== dataset.id ||
        admitted.config?.tokeniser_id !== tokeniser.id) {
        throw new Error("Invalid training receipt.");
      }
      // The receipt already includes queue position. Keep it visible while Run
      // fetches the latest status, even if admission happened behind another job.
      client.setQueryData(runQuery(admitted.id).queryKey, admitted);
      keepLessonPhrase(admitted.id, phrase);
      void client.invalidateQueries({ queryKey: ["runs"], exact: true });
      void navigate(`/runs/${encodeURIComponent(admitted.id)}`, { state: { focusTitle: true } });
    } catch (error) {
      if (control.signal.aborted) return;
      if (error instanceof ApiError && error.status >= 400 && error.status < 500 && error.code !== "server_error") {
        setAdmission({ status: "refused", error });
        void client.invalidateQueries({ queryKey: ["datasets"], exact: true });
        void client.invalidateQueries({ queryKey: ["tokenisers"], exact: true });
      } else {
        // A missing or unreadable reply says nothing about whether a run started.
        setAdmission({ status: "uncertain" });
        void client.invalidateQueries({ queryKey: ["runs"], exact: true });
      }
    } finally {
      if (request.current === control) request.current = null;
    }
  };

  const changeInputs = (inputs: SavedInputs) => {
    setChoice(inputs);
    if (admission.status === "refused") setAdmission({ status: "idle" });
  };

  return <form className="training-lesson__input" onSubmit={start}>
    <div className="training-lesson__fields">
      {/* Each field is followed by its own help, so Tab reaches a field and then its help. */}
      <div className="explained">
      <label className="field">
        <span className="field__label">Saved dataset</span>
        <select className="field__input" value={dataset?.id ?? ""} disabled={pending} data-explain="train.lesson.dataset"
          aria-describedby={`${datasetHelp.help.describedId} ${helpId}-dataset`}
          onChange={event => changeInputs({ dataset_id: event.target.value })}>
          <option value="">Choose a ready dataset</option>
          {datasets.map(item => <option key={item.id} value={item.id}>{item.name}{item.private ? " (private)" : ""}</option>)}
        </select>
      </label>
      <ControlHelp {...datasetHelp.help} />
      </div>
      <div className="explained">
      <label className="field">
        <span className="field__label">Saved tokeniser</span>
        <select className="field__input" value={tokeniser?.id ?? ""} disabled={pending || matching.length === 0}
          data-explain="train.lesson.tokeniser" aria-describedby={`${tokeniserHelp.help.describedId} ${helpId}`}
          onChange={event => changeInputs({ ...choice, tokeniser_id: event.target.value })}>
          <option value="">Choose a tokeniser fitted on this dataset</option>
          {matching.map(item => <option key={item.id} value={item.id}>{tokeniserOptionLabel(item)}</option>)}
        </select>
      </label>
      <ControlHelp {...tokeniserHelp.help} />
      </div>
    </div>
    <p id={`${helpId}-dataset`} className="field__help">Choose the text to practise on. Start with the built-in sample for a short comparison between starting and trained weights.</p>
    {unavailable && <p className="field__help" role="status">The saved selection is unavailable. Choose a ready dataset and one of its own ready tokenisers.</p>}
    <p id={helpId} className="field__help">
      {dataset && matching.length === 0
        ? <>There is no ready tokeniser for this dataset. <Link to="/tokenisers">Open Tokenisers</Link> to fit one or check its progress.</>
        : "The tokeniser must have been fitted on the chosen dataset. Choose Character for individual characters, Whole-word for known words, or Byte-pair for learned tokens."}
    </p>
    <Explained id="train.lesson.phrase">
      {control => <label className="field">
        <span className="field__label">Your phrase (optional)</span>
        <input {...control} className="field__input" type="text" value={phrase} maxLength={200} autoComplete="off" disabled={pending}
          placeholder="For example, the first few words of a line in your dataset" onChange={event => setPhrase(event.target.value)} />
      </label>}
    </Explained>
    <div className="training-lesson__actions">
      <button type="submit" className="button button--primary" disabled={!canStart} data-action="train.lesson.start"
        aria-describedby={startHelp.help.describedId}>Start short training run</button>
      {pending && <Loading label="Asking the training queue" />}
    </div>
    <ControlHelp {...startHelp.help} />
    {admission.status === "refused" && <ErrorState error={admission.error} />}
    {admission.status === "uncertain" && <div className="state state--error" role="alert">
      <p className="state__message">The lab could not confirm this start.</p>
      <p className="state__hint">The run may already be in Runs. Check there before starting another. I’ve checked Runs lets you start again. If the earlier start did go through, that makes a second run.</p>
      <div className="training-lesson__actions">
        <Link className="button button--small" to="/runs">Check Runs</Link>
        <button type="button" className="button button--small" data-action="train.lesson.checked_runs"
          aria-describedby={checkedHelp.help.describedId} onClick={() => setAdmission({ status: "idle" })}>I’ve checked Runs</button>
      </div>
    </div>}
    {admission.status === "uncertain" && <ControlHelp {...checkedHelp.help} />}
  </form>;
}

export function TrainingLesson() {
  const datasets = useQuery(datasetsQuery);
  const tokenisers = useQuery(tokenisersQuery);
  const [search] = useSearchParams();
  const location = useLocation();
  const fromCatalogue = location.state as SavedInputs | undefined;
  // Saved catalogue links can supply a selection. It is resolved against real
  // ready records. This view keeps subsequent choices off the address.
  const ready = datasets.data?.filter(datasetIsUsable) ?? [];
  const linked = fromCatalogue?.dataset_id ?? search.get("dataset_id") ?? undefined;
  // With no link choosing them, start from the newest ready dataset and its newest ready
  // tokeniser, so a learner with one of each can press Start at once.
  const initial = linked ? {
    dataset_id: linked,
    tokeniser_id: fromCatalogue?.tokeniser_id ?? search.get("tokeniser_id") ?? undefined,
  } : newestDatasetAndTokeniser(ready, tokenisers.data ?? []);
  const error = datasets.error ?? tokenisers.error;

  return <section aria-labelledby="training-lesson-prediction" className="training-lesson">
    <header className="training-lesson__intro">
      <h2 id="training-lesson-prediction">Will 24 updates change the most likely next token?</h2>
      <p>Write a phrase from your <GlossaryTerm term="Dataset">dataset</GlossaryTerm> in the box below and guess which <GlossaryTerm term="Token">token</GlossaryTerm> the model will think most likely to come next, before and after training. Afterwards you give exactly the same text to two saved versions of the model and check what changed.</p>
      <p>A <strong>weight</strong> is a number the model uses to make its guesses. An <strong>update</strong> is one practice and correction cycle that adjusts weights.</p>
    </header>
    <LearningFlow label="What the run will do" steps={stages} />
    <div className="training-lesson__card">
      <h3>Choose what the model practises on</h3>
      <p>A <GlossaryTerm term="Tokeniser">tokeniser</GlossaryTerm> cuts text into tokens (words, parts of words or single characters) and gives each token a number called an ID. The <Link to="/learn?lesson=text-and-tokenisation">tokeniser lesson</Link> keeps its practice example in memory. Training here needs a saved dataset and a saved tokeniser fitted on it.</p>
      {datasets.isError || tokenisers.isError ? <ErrorState error={error} retry={() => {
        if (datasets.isError) void datasets.refetch();
        if (tokenisers.isError) void tokenisers.refetch();
      }} /> : datasets.isPending || tokenisers.isPending ? <Loading label="Loading saved datasets and tokenisers" />
        : ready.length === 0 ? <Empty title="No dataset is ready yet"
          hint={datasets.data?.length ? "Wait for a dataset to finish building or reconnect its source." : "Save some text as a dataset and fit its tokeniser first."}
          action={<Link to="/datasets" className="button">Open Datasets</Link>} />
        : <LessonInputs key={location.key} initial={initial} datasets={ready} tokenisers={tokenisers.data} />}
    </div>
    <RunTrainingByHand stage="training" />
    <div className="training-lesson__card">
      <h3>Fixed settings for this experiment</h3>
      <dl className="training-lesson__facts">
        <div><dt>Model</dt><dd><GlossaryTerm term="Tiny GPT">Tiny GPT</GlossaryTerm> · <GlossaryTerm term="CPU">CPU</GlossaryTerm></dd></div>
        <div><dt>Shape</dt><dd>2 layers · 2 <GlossaryTerm term="Attention heads">heads</GlossaryTerm> · <GlossaryTerm term="Width">width</GlossaryTerm> 64</dd></div>
        <div><dt>Practice</dt><dd>4 text windows per update · 64 input tokens per window</dd></div>
        <div><dt>Saved steps</dt><dd>0, 12 and 24</dd></div>
      </dl>
      <details>
        <summary>What happens in one update?</summary>
        <p>The model guesses the next token at each position. The actual next token in the text gives it a known answer. It checks the guesses, then adjusts many weights.</p>
        <p><Link to={guideHref("docs/concepts/one-training-step.md")}>Follow one training update</Link> · <Link to={guideHref("docs/standard-tools.md")}>Read the standard tools guide</Link></p>
      </details>
    </div>
  </section>;
}
