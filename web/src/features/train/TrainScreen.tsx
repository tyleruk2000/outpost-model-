/** The Train screen (`/train`): a new run's settings, and starting it. */

import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router";
import { ExplainPanel } from "../../components/ExplainPanel";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { datasetsQuery } from "../datasets/queries";
import { tokenisersQuery } from "../tokenisers/queries";
import { kindsQuery } from "./queries";
import { TrainForm } from "./TrainForm";
import "./train.css";

export function TrainScreen() {
  const kinds = useQuery(kindsQuery);
  const datasets = useQuery(datasetsQuery);
  const tokenisers = useQuery(tokenisersQuery);

  const queries = [kinds, datasets, tokenisers];
  const retry = () => {
    for (const query of queries) if (query.isError) void query.refetch();
  };

  let content;
  if (kinds.isError) content = <ErrorState error={kinds.error} retry={retry} />;
  else if (datasets.isError) content = <ErrorState error={datasets.error} retry={retry} />;
  else if (tokenisers.isError) content = <ErrorState error={tokenisers.error} retry={retry} />;
  else if (kinds.isPending || datasets.isPending || tokenisers.isPending) content = <Loading label="Loading the settings" />;
  else if (datasets.data.length === 0) {
    content = (
      <Empty
        title="Nothing to train on yet"
        hint="A model learns from a dataset, cut into tokens by a tokeniser. Make a dataset from the built-in sample, then a character tokeniser for it."
        action={
          <Link className="button button--primary" to="/datasets">
            Make a dataset
          </Link>
        }
      />
    );
  } else {
    // One kind today (the GPT); a picker arrives with the second.
    const kind = kinds.data[0];
    content = kind ? (
      <TrainForm key={kind.id} kind={kind} datasets={datasets.data} tokenisers={tokenisers.data} />
    ) : (
      <Empty title="No model kinds" hint="The server lists no kind of model to train; its log in the terminal says why." />
    );
  }

  return (
    <Page title="Train" lede="A model's settings, and a training run started from them. The run opens as it starts, so you can watch it learn.">
      {content}
      <div className="explain-pair">
        <ExplainPanel topic="training_loop" />
        <ExplainPanel topic="learning_rate" />
      </div>
    </Page>
  );
}
