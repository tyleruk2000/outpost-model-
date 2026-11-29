/** Every dataset, with its key numbers; "New dataset" opens the form above the list. */

import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";
import { ExplainPanel } from "../../components/ExplainPanel";
import { formatCount, formatDate } from "../../components/format";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { NewDatasetForm } from "./NewDatasetForm";
import { datasetsQuery } from "./queries";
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
        hint="A dataset is the text a model learns from. Make one from a folder of Markdown or plain text, or from the built-in sample."
        action={newButton}
      />
    );
  else
    content = (
      <TableScroll label="Datasets">
        <table className="data-table">
          <caption className="visually-hidden">Datasets</caption>
          <thead>
            <tr>
              <th scope="col">Name</th>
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
                </th>
                <td className="data-table__num">{formatCount(dataset.files.length)}</td>
                <td className="data-table__num">{formatCount(dataset.train_chars)}</td>
                <td className="data-table__num">{formatCount(dataset.val_chars)}</td>
                <td className="data-table__path">{dataset.source_dir ?? <span className="data-table__meta">The built-in sample</span>}</td>
                <td className="data-table__meta">{formatDate(dataset.created_at)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </TableScroll>
    );

  return (
    <Page title="Datasets" lede="Text gathered from a folder, split for training and validation." actions={creating ? null : newButton}>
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
      <ExplainPanel topic="datasets" />
    </Page>
  );
}
