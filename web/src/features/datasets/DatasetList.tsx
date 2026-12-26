/** Every dataset, with its key numbers; "New dataset" opens the form above the list. */

import { Explained } from "../../components/ControlHelp";
import { useQuery } from "@tanstack/react-query";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router";
import { RunTrainingByHand } from "../../components/RunTrainingByHand";
import { ExplainPanel } from "../../components/ExplainPanel";
import { formatCount, formatDate } from "../../components/format";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { NewDatasetForm } from "./NewDatasetForm";
import { datasetIsReady, datasetsQuery, datasetStateClass, datasetStateLabel, sourceDescription } from "../../api/datasetQueries";
import { TableScroll } from "../../components/TableScroll";

export function DatasetList() {
  const datasets = useQuery(datasetsQuery);
  const [params] = useSearchParams();
  const [draft, setDraft] = useState<"blank" | "sample" | "upload" | null>(
    params.get("new") === "upload" ? "upload" : params.get("new") === "sample" ? "sample" : null,
  );
  const [madeId, setMadeId] = useState<string | null>(null);
  // The form that had focus is gone once the dataset is made: focus its new row's link
  // before paint, so the keyboard carries on from the result.
  const madeLink = useRef<HTMLAnchorElement>(null);
  const focusedMade = useRef<string | null>(null);
  useLayoutEffect(() => {
    if (!madeId || focusedMade.current === madeId || !madeLink.current) return;
    focusedMade.current = madeId;
    madeLink.current.focus();
  });
  const zipButton = useRef<HTMLButtonElement>(null);
  const returnToZip = useRef(false);
  useEffect(() => {
    if (draft || !returnToZip.current) return;
    returnToZip.current = false;
    zipButton.current?.focus();
  }, [draft]);

  const newButton = (
    <button type="button" className="button button--primary" data-no-explain="disclosure" onClick={() => setDraft("blank")}>
      New dataset
    </button>
  );

  let content;
  if (datasets.isPending) content = <Loading label="Loading datasets" />;
  else if (datasets.isError) content = <ErrorState error={datasets.error} retry={() => void datasets.refetch()} />;
  else if (datasets.data.length === 0)
    content = draft ? null : (
      <Empty
        title="No datasets yet"
        hint="A dataset is the text a model learns from. Press Try the built-in sample above, then Make dataset: it makes one from a short plain-English guide that is already on this machine, so nothing is downloaded. You can also bring your own files or pasted text with New dataset."
      />
    );
  else
    content = (
      <><p className="section__note">Each row names one dataset and its recorded original sources. Training characters is the text the model practises on; validation characters is the text held back to check it (for a new file, its last tenth). A dash means the build has not supplied that total on this list.</p><TableScroll label="Datasets">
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
                  <Link to={dataset.id} ref={dataset.id === madeId ? madeLink : undefined}>{dataset.name}</Link>
                  {dataset.private && <span className="dataset-private">Private</span>}
                </th>
                <td><span className={`status status--${datasetStateClass(dataset)}`}>{datasetStateLabel(dataset)}</span></td>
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
    <Page title="Datasets" guide="datasets" lede="Collect the text a model learns from, such as a folder of your notes or a pasted article, and keep part of it back to check the model’s guesses." actions={draft ? null : <>
      {newButton}
      <button className="button" type="button" data-no-explain="disclosure" onClick={() => setDraft("sample")}>Try the built-in sample</button>
      <Explained action="datasets.list.import_zip">
        {control => <button {...control} className="button" type="button" ref={zipButton} onClick={() => setDraft("upload")}>Import ZIP</button>}
      </Explained>
    </>}>
      <p><Link to="/tiny-laboratory">Start with a tiny model</Link> · Try a complete built-in training experiment without preparing a dataset first.</p>
      <p><Link to="/learn/follow">Follow one example through the model</Link> · See why each stage exists, using the same saved inputs.</p>
      <p><Link to="/datasets/one-format">One format for every source</Link> · See a row from each of your sources land in the same six columns, and why.</p>
      {draft ? (
        <NewDatasetForm initialUpload={draft === "upload"} startWithSample={draft === "sample"}
          onCreated={(dataset) => {
            setDraft(null);
            setMadeId(dataset.id);
          }}
          onCancel={() => {
            returnToZip.current = draft === "upload";
            setDraft(null);
          }}
        />
      ) : null}
      {content}
      {datasets.isSuccess && <RunTrainingByHand stage="data" />}
      <ExplainPanel topic="datasets" />
    </Page>
  );
}
