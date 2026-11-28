/**
 * One dataset: where its text came from, the files read and skipped, how the text was
 * split for training and validation, and the start of the text itself.
 */

import { useQuery } from "@tanstack/react-query";
import { Link, useParams } from "react-router";
import type { DatasetInfo } from "../../api/types";
import { ExplainPanel } from "../../components/ExplainPanel";
import { charCount, formatCount, formatDate } from "../../components/format";
import { Page } from "../../components/Page";
import { ErrorState, Loading } from "../../components/StateViews";
import { datasetQuery, heldBack } from "./queries";

function SplitBar({ train, val }: { train: number; val: number }) {
  const total = train + val;
  const trainShare = total > 0 ? train / total : 0;
  return (
    <figure className="split">
      <div className="split__bar" aria-hidden="true">
        <span className="split__train" style={{ flexGrow: trainShare }} />
        <span className="split__val" style={{ flexGrow: 1 - trainShare }} />
      </div>
      <figcaption className="split__legend">
        <span className="split__key split__key--train">
          Training <span className="num">{formatCount(train)}</span> characters ({Math.round(trainShare * 100)}%)
        </span>
        <span className="split__key split__key--val">
          Validation <span className="num">{formatCount(val)}</span> characters ({Math.round((1 - trainShare) * 100)}%)
        </span>
      </figcaption>
    </figure>
  );
}

function DatasetBody({ dataset }: { dataset: DatasetInfo }) {
  const fileTotal = dataset.files.reduce((sum, file) => sum + file.chars, 0);
  return (
    <>
      <dl className="facts">
        <div>
          <dt>Text from</dt>
          <dd className={dataset.source_dir ? "facts__path" : undefined}>{dataset.source_dir ?? "The built-in sample"}</dd>
        </div>
        <div>
          <dt>Files read</dt>
          <dd className="num">{formatCount(dataset.files.length)}</dd>
        </div>
        <div>
          <dt>Characters in them</dt>
          <dd className="num">{formatCount(fileTotal)}</dd>
        </div>
        <div>
          <dt>Made</dt>
          <dd>{formatDate(dataset.created_at)}</dd>
        </div>
      </dl>

      <section className="section" aria-labelledby="split-title">
        <h2 className="section__title" id="split-title">
          Training and validation
        </h2>
        <SplitBar train={dataset.train_chars} val={dataset.val_chars} />
        <p className="section__note">
          The last tenth of each file is held back for validation; each side's pieces are joined with a blank line, which adds two
          characters between files.
        </p>
      </section>

      <section className="section" aria-labelledby="files-title">
        <h2 className="section__title" id="files-title">
          Files
        </h2>
        <div className="table-scroll">
          <table className="data-table" aria-labelledby="files-title">
            <thead>
              <tr>
                <th scope="col">File</th>
                <th scope="col" className="data-table__num">
                  Characters
                </th>
                <th scope="col" className="data-table__num">
                  Training
                </th>
                <th scope="col" className="data-table__num">
                  Held back
                </th>
              </tr>
            </thead>
            <tbody>
              {dataset.files.map((file) => (
                <tr key={file.path}>
                  <td className="data-table__path">{file.path}</td>
                  <td className="data-table__num">{formatCount(file.chars)}</td>
                  <td className="data-table__num">{formatCount(file.chars - heldBack(file.chars))}</td>
                  <td className="data-table__num">{formatCount(heldBack(file.chars))}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="section" aria-labelledby="skipped-title">
        <h2 className="section__title" id="skipped-title">
          Skipped files
        </h2>
        {dataset.skipped.length === 0 ? (
          <p className="section__note">No files were skipped.</p>
        ) : (
          <table className="data-table" aria-labelledby="skipped-title">
            <thead>
              <tr>
                <th scope="col">File</th>
                <th scope="col">Why</th>
              </tr>
            </thead>
            <tbody>
              {dataset.skipped.map((file) => (
                <tr key={file.path}>
                  <td className="data-table__path">{file.path}</td>
                  <td>{file.reason}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>

      <section className="section" aria-labelledby="preview-title">
        <h2 className="section__title" id="preview-title">
          The start of the text
        </h2>
        <p className="section__note">
          The first {formatCount(charCount(dataset.preview))} characters of all the files' text, joined with blank lines, before the
          split: Markdown and line breaks are as written, and a short file's held-back validation part can appear here too.
        </p>
        <pre className="preview" tabIndex={0}>
          {dataset.preview}
        </pre>
      </section>
    </>
  );
}

export function DatasetDetail() {
  const { id = "" } = useParams();
  const dataset = useQuery(datasetQuery(id));

  let content;
  if (dataset.isPending) content = <Loading label="Loading the dataset" />;
  else if (dataset.isError) content = <ErrorState error={dataset.error} retry={() => void dataset.refetch()} />;
  else content = <DatasetBody dataset={dataset.data} />;

  return (
    <Page
      title={dataset.data?.name ?? "Dataset"}
      lede={
        <>
          <Link to="/datasets">All datasets</Link>
          {dataset.data ? (
            <>
              {" · "}
              <span className="num">{dataset.data.id}</span>
            </>
          ) : null}
        </>
      }
      actions={
        dataset.data ? (
          <Link className="button" to={`/tokenisers?dataset=${dataset.data.id}`}>
            Make a tokeniser from it
          </Link>
        ) : null
      }
    >
      {content}
      <ExplainPanel topic="datasets" />
    </Page>
  );
}
