/**
 * The Train screen (`/train`): a new run's settings, and starting it; and, as a second
 * tab (`/train/experiments`), the guided experiments, each a pair of runs to compare.
 */

import { useQuery } from "@tanstack/react-query";
import { Link, NavLink, Route, Routes } from "react-router";
import { ExplainPanel } from "../../components/ExplainPanel";
import { Page } from "../../components/Page";
import { SeeElsewhere } from "../../components/SeeElsewhere";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { UnavailableDatasets } from "../datasets/DatasetPickerOptions";
import { datasetIsUsable, datasetsQuery } from "../datasets/queries";
import { tokenisersQuery } from "../tokenisers/queries";
import { Experiments } from "./Experiments";
import { kindsQuery } from "./queries";
import { TrainForm } from "./TrainForm";
import { TrainingDiagrams } from "./TrainingDiagrams";
import { TrainingLesson } from "./TrainingLesson";
import "./train.css";

function Tabs() {
  return (
    <nav className="train-tabs" aria-label="Train">
      <NavLink className="train-tabs__tab" to="/train" end>
        A run of your own
      </NavLink>
      <NavLink className="train-tabs__tab" to="/train/lesson">
        Short training experiment
      </NavLink>
      <NavLink className="train-tabs__tab" to="/train/experiments">
        Guided experiments
      </NavLink>
    </nav>
  );
}

export function TrainScreen() {
  return <Routes>
    <Route path="lesson" element={
      <Page title="Watch training change a model" lede="Train one small model and compare its actual starting numbers with what it saves later.">
        <Tabs />
        <TrainingLesson />
      </Page>
    } />
    <Route path="*" element={<TrainSettings />} />
  </Routes>;
}

function TrainSettings() {
  const kinds = useQuery(kindsQuery);
  const datasets = useQuery(datasetsQuery);
  const tokenisers = useQuery(tokenisersQuery);

  const queries = [kinds, datasets, tokenisers];
  const retry = () => {
    for (const query of queries) if (query.isError) void query.refetch();
  };

  const makeDataset = (
    <Link className="button button--primary" to="/datasets">
      Make a dataset
    </Link>
  );

  let form;
  let experiments;
  if (kinds.isError) form = <ErrorState error={kinds.error} retry={retry} />;
  else if (datasets.isError) form = <ErrorState error={datasets.error} retry={retry} />;
  else if (tokenisers.isError) form = <ErrorState error={tokenisers.error} retry={retry} />;
  else if (kinds.isPending || datasets.isPending || tokenisers.isPending) form = <Loading label="Loading the settings" />;
  else {
    const ready = datasets.data.filter(datasetIsUsable);
    const notReady = datasets.data.filter((item) => !datasetIsUsable(item));
    // One kind today (the GPT); a picker arrives with the second.
    const kind = kinds.data[0];
    if (datasets.data.length === 0) {
      form = (
        <Empty
          title="Nothing to train on yet"
          hint="A model learns from a dataset, cut into tokens by a tokeniser. Make a dataset from the built-in sample, then a character tokeniser for it."
          action={makeDataset}
        />
      );
    } else if (ready.length === 0) {
      form = (
        <Empty
          title="No dataset is ready yet"
          hint={<UnavailableDatasets items={notReady} hasReady={false} />}
          action={
            <Link className="button button--primary" to="/datasets">
              See the datasets
            </Link>
          }
        />
      );
    } else if (!kind) {
      form = <Empty title="No model kinds" hint="The server lists no kind of model to train; its log in the terminal says why." />;
    } else {
      form = <TrainForm key={kind.id} kind={kind} datasets={ready} notReady={notReady} tokenisers={tokenisers.data} />;
      experiments = <Experiments kind={kind} datasets={ready} notReady={notReady} tokenisers={tokenisers.data} />;
    }
  }

  return (
    <Routes>
      <Route
        path="experiments"
        element={
          <Page
            title="Train"
            lede="Choose a question. Train two models on the same text and compare what happens when you change one setting."
          >
            <Tabs />
            {experiments ?? form}
            <SeeElsewhere topic="training" />
            <div className="explain-pair">
              <ExplainPanel topic="experiments" />
              <ExplainPanel topic="break_it" />
            </div>
          </Page>
        }
      />
      <Route
        path="*"
        element={
          <Page title="Train" guide="train" lede="Set up and start a new experiment. Follow its progress and saved results in Runs.">
            <Tabs />
            {form}
            {kinds.data?.[0]?.id === "gpt" && datasets.isSuccess && !datasets.data.some(datasetIsUsable) && <TrainingDiagrams />}
            <p><Link to="/ngram">Open the N-gram lab</Link> to learn how a count table predicts the next token.</p>
            <SeeElsewhere topic="training" />
            <div className="explain-pair">
              <ExplainPanel topic="training_loop" />
              <ExplainPanel topic="learning_rate" />
              <ExplainPanel topic="break_it" />
              <ExplainPanel topic="snapshots" />
            </div>
          </Page>
        }
      />
    </Routes>
  );
}
