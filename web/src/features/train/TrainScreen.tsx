/**
 * The Train screen (`/train`): a new run's settings, and starting it; and, as a second
 * tab (`/train/experiments`), the guided experiments, each a pair of runs to compare.
 */

import { useQuery } from "@tanstack/react-query";
import { lazy, Suspense } from "react";
import { Link, NavLink, Route, Routes, useSearchParams } from "react-router";
import type { KindInfo } from "../../api/types";
import { RunTrainingByHand } from "../../components/RunTrainingByHand";
import { ExplainPanel } from "../../components/ExplainPanel";
import { LearningGuide } from "../../components/LearningGuide";
import { Page } from "../../components/Page";
import { SeeElsewhere } from "../../components/SeeElsewhere";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { UnavailableDatasets } from "../../components/DatasetPickerOptions";
import { datasetIsUsable, datasetsQuery } from "../../api/datasetQueries";
import { tokenisersQuery } from "../../api/tokeniserQueries";
import { Experiments } from "./Experiments";
import { MiniLMTrainForm } from "./MiniLMTrainForm";
import { EmbeddingTrainForm } from "./EmbeddingTrainForm";
import { EncoderAdmissionNotice, useEncoderAdmission, type EncoderAdmission } from "./EncoderAdmission";
import { kindsQuery } from "../../api/trainQueries";
import { Explained } from "../../components/ControlHelp";
import { TrainForm } from "./TrainForm";
import { TrainingDiagrams } from "./TrainingDiagrams";
import { TrainingLesson } from "./TrainingLesson";
import "./train.css";
import { FineTuning } from "../fineTuning";

const ChatTuning = lazy(() => import("../tuning/ChatTuning"));
const RunElsewhere = lazy(() => import("../remoteRun"));

/**
 * In learner order: the short experiment first (fixed settings, done in seconds), then a
 * run of your own, the guided comparisons, the two fine-tunes, the chat model's
 * (which needs a 1.5 GB download) after the other, and last whether an adapter could
 * run on another provider's machines.
 */
function Tabs() {
  return (
    <nav className="train-tabs" aria-label="Train">
      <NavLink className="train-tabs__tab" to="/train/lesson">
        Short training experiment
      </NavLink>
      <NavLink className="train-tabs__tab" to="/train" end>
        A run of your own
      </NavLink>
      <NavLink className="train-tabs__tab" to="/train/experiments">
        Guided experiments
      </NavLink>
      <NavLink className="train-tabs__tab" to="/train/fine-tune">Fine-tune a saved model</NavLink>
      <NavLink className="train-tabs__tab" to="/train/chat-tuning">Fine-tune a chat model</NavLink>
      <NavLink className="train-tabs__tab" to="/train/run-elsewhere">Run elsewhere</NavLink>
    </nav>
  );
}

export function TrainScreen() {
  const admission = useEncoderAdmission();
  return <Routes>
    <Route path="chat-tuning" element={<Suspense fallback={<Loading label="Loading the chat model lesson" />}><ChatTuning navigation={<Tabs />} /></Suspense>} />
    <Route path="fine-tune" element={<FineTuning navigation={<Tabs />} />} />
    <Route path="run-elsewhere" element={<Suspense fallback={<Loading label="Loading Run elsewhere" />}><RunElsewhere navigation={<Tabs />} /></Suspense>} />
    <Route path="lesson" element={
      <Page title="Watch training change a model" lede="Train one small model and compare its actual starting numbers with what it saves later.">
        <Tabs />
        <EncoderAdmissionNotice admission={admission} />
        <TrainingLesson />
      </Page>
    } />
    <Route path="experiments" element={<TrainSettings admission={admission} experiments />} />
    <Route path="*" element={<TrainSettings admission={admission} />} />
  </Routes>;
}

/** The names the model kind select shows; the registry entry `train.screen.kind` explains each. */
const modelKindLabels: Record<string, string> = {
  gpt: "Text generator (GPT)",
  embedding: "Embedding model from scratch",
  minilm: "Adapt a pretrained embedding model",
};

function TrainSettings({ admission, experiments = false }: { admission: EncoderAdmission; experiments?: boolean }) {
  const kinds = useQuery(kindsQuery);
  const [params, setParams] = useSearchParams();
  const id = experiments ? "gpt" : (params.get("kind") ?? "gpt");
  const available = kinds.data?.filter(item => item.id === "gpt" || item.id === "embedding" || item.id === "minilm") ?? [];
  const kind = available.find(item => item.id === id);
  const embedding = kind?.id === "embedding";
  let form;
  if (kinds.isError) form = <ErrorState error={kinds.error} retry={() => void kinds.refetch()} />;
  else if (kinds.isPending) form = <Loading label="Loading the settings" />;
  else if (!available.length) form = <Empty title="No model kinds" hint="The server lists no supported kind of model to train." />;
  else if (!kind) form = <Empty title="This model kind is unavailable" hint="Choose a model kind listed by this lab." />;
  else if (embedding) form = <EmbeddingTrainForm kind={kind} bundleId={params.get("bundle") ?? ""} admission={admission}
    selectBundle={bundle => setParams({ kind: "embedding", ...(bundle ? { bundle } : {}) })} />;
  else if (kind.id === "minilm") form = <MiniLMTrainForm kind={kind} bundleId={params.get("bundle") ?? ""} admission={admission}
    selectBundle={bundle => setParams({ kind: "minilm", ...(bundle ? { bundle } : {}) })} />;
  else form = <GptSettings kind={kind} experiments={experiments} />;

  const lede = experiments
    ? "Choose a question. Train two models on the same text and compare what happens when you change one setting."
    : "Set up and start a new experiment. Follow its progress and saved results in Runs.";
  return <Page title="Train" lede={lede}>
    {!experiments && !!available.length && <div className="train-kind">
      <Explained id="train.screen.kind">
        {control => <label className="field">
          <span className="field__label">Model kind</span>
          <select className="field__input" value={id} {...control} onChange={event => {
            // Preserve GPT URLs used by retry links. Changing model kind starts that form afresh.
            setParams(event.target.value === "gpt" ? {} : { kind: event.target.value });
          }}>
            {!kind && <option value={id} disabled>{id || "No model kind selected"} · unavailable</option>}
            {available.map(item => <option value={item.id} key={item.id}>{modelKindLabels[item.id] ?? item.name}</option>)}
          </select>
        </label>}
      </Explained>
    </div>}
    {!experiments && id === "gpt" && <LearningGuide topic="train" />}
    <p><Link to="/learn/follow">Follow one example through the model</Link> · See why each stage exists, using the same saved inputs.</p>
    <Tabs />
    <EncoderAdmissionNotice admission={admission} />
    {form}
    {!experiments && id === "gpt" && <p><Link to="/microscope">Open Model microscope</Link> to follow a saved model from text to updated weights.</p>}
    {!experiments && kind?.id === "gpt" && <RunTrainingByHand stage="training" />}
    {!experiments && id === "gpt" && <p><Link to="/ngram">Open the N-gram lab</Link> to learn how a count table predicts the next token.</p>}
    {id === "gpt" && <details className="train__deeper">
      <summary>Go deeper: the code behind training, and tools outside the lab</summary>
      <SeeElsewhere topic="training" />
      <div className="explain-pair">
        {experiments ? <ExplainPanel topic="experiments" /> : <>
          <ExplainPanel topic="training_loop" />
          <ExplainPanel topic="learning_rate" />
          <ExplainPanel topic="snapshots" />
        </>}
        <ExplainPanel topic="break_it" />
      </div>
    </details>}
  </Page>;
}

function GptSettings({ kind, experiments }: { kind: KindInfo; experiments: boolean }) {
  const datasets = useQuery(datasetsQuery);
  const tokenisers = useQuery(tokenisersQuery);
  if (datasets.isError || tokenisers.isError) {
    const failed = datasets.isError ? datasets : tokenisers;
    return <ErrorState error={failed.error} retry={() => void failed.refetch()} />;
  }
  if (datasets.isPending || tokenisers.isPending) return <Loading label="Loading the settings" />;
  const ready = datasets.data.filter(datasetIsUsable);
  const notReady = datasets.data.filter(item => !datasetIsUsable(item));
  if (!ready.length) {
    const empty = !datasets.data.length;
    return <>
      <Empty title={empty ? "Nothing to train on yet" : "No dataset is ready yet"}
        hint={empty
          ? "A model learns from a dataset, cut into tokens by a tokeniser. Make a dataset from the built-in sample, then a character tokeniser for it."
          : <UnavailableDatasets items={notReady} hasReady={false} />}
        action={<Link className="button button--primary" to="/datasets">{empty ? "Make a dataset" : "See the datasets"}</Link>} />
      {experiments ? <RunTrainingByHand stage="comparison" /> : <TrainingDiagrams />}
    </>;
  }
  return experiments
    ? <Experiments kind={kind} datasets={ready} notReady={notReady} tokenisers={tokenisers.data} />
    : <TrainForm key={kind.id} kind={kind} datasets={ready} notReady={notReady} tokenisers={tokenisers.data} />;
}
