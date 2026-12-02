/** Every dataset, with its key numbers; "New dataset" opens the form above the list. */

import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";
import { RunTrainingByHand } from "../../components/RunTrainingByHand";
import { ExplainPanel } from "../../components/ExplainPanel";
import { formatCount, formatDate } from "../../components/format";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { NewDatasetForm } from "./NewDatasetForm";
import { datasetIsReady, datasetsQuery, datasetStateLabel, sourceDescription } from "./queries";
import { TableScroll } from "../../components/TableScroll";

export function DatasetList() {
  const datasets = useQuery(datasetsQuery);
  const [creating, setCreating] = useState(false);
  const [madeId, setMadeId] = useState<string | null>(null);

  const newButton = (
    <button type="button" className="button button--primary" onClick={() => setCreating(true)}>
      New dataset
    </button>
  );

  let content;
  if (datasets.isPending) content = <Loading label="Loading datasets" />;
  else if (datasets.isError) content = <ErrorState error={datasets.error} retry={() => void datasets.refetch()} />;
  else if (datasets.data.length === 0)
    content = creating ? null : (
      <Empty
        title="No datasets yet"
        hint="Gather the text your model will learn from. Start with the Outpost guides, choose the built-in sample, or add your own sources."
      />
    );
  else
    content = (
      <><p className="section__note">Each row names one dataset and its recorded original sources. The character counts cover text saved for practice and for later checks. A dash means the build has not supplied that total on this list.</p><TableScroll label="Datasets">
        <table className="data-table">
          <caption className="visually-hidden">Datasets</caption>
          <thead>
            <tr>
              <th scope="col">Name</th>
              <th scope="col">State</th>
              <th scope="col" className="data-table__num">
                Files
              </th>
              <th scope="col" className="data-table__num">
                Training characters
              </th>
              <th scope="col" className="data-table__num">
                Validation characters
              </th>
              <th scope="col">Text from</th>
              <th scope="col">Made</th>
            </tr>
          </thead>
          <tbody>
            {datasets.data.map((dataset) => (
              <tr key={dataset.id} className={dataset.id === madeId ? "data-table__row--new" : undefined}>
                <th scope="row">
                  <Link to={dataset.id}>{dataset.name}</Link>
                  {dataset.private && <span className="dataset-private">Private</span>}
                </th>
                <td><span className={`status status--${dataset.status ?? "ready"}`}>{datasetStateLabel(dataset)}</span></td>
                <td className="data-table__num">{datasetIsReady(dataset) ? formatCount(dataset.files.length) : "—"}</td>
                <td className="data-table__num">{datasetIsReady(dataset) ? formatCount(dataset.train_chars) : "—"}</td>
                <td className="data-table__num">{datasetIsReady(dataset) ? formatCount(dataset.val_chars) : "—"}</td>
                <td className="data-table__path">{sourceDescription(dataset)}</td>
                <td className="data-table__meta">{formatDate(dataset.created_at)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </TableScroll></>
    );

  return (
    <Page title="Datasets" guide="datasets" lede="Collect examples before teaching a model to predict text." actions={creating ? null : newButton}>
      <p><Link to="/learn/follow">Follow one example through the model</Link> · See why each stage exists, using the same saved inputs.</p>
      {creating ? (
        <NewDatasetForm
          onCreated={(dataset) => {
            setCreating(false);
            setMadeId(dataset.id);
          }}
          onCancel={() => setCreating(false)}
        />
      ) : null}
      {content}
      {datasets.isSuccess && <RunTrainingByHand stage="data" />}
      <ExplainPanel topic="datasets" />
    </Page>
  );
}
