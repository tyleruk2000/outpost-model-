/** Every tokeniser with its status; "New tokeniser" opens the form above the list. */

import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useSearchParams } from "react-router";
import { RunTrainingByHand } from "../../components/RunTrainingByHand";
import { ExplainPanel } from "../../components/ExplainPanel";
import { formatCount, formatDate } from "../../components/format";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { datasetsQuery } from "../datasets/queries";
import { NewTokeniserForm } from "./NewTokeniserForm";
import { tokenisersQuery, typeLabel } from "./queries";
import { TokeniserStatus } from "./TokeniserStatus";
import { TableScroll } from "../../components/TableScroll";

export function TokeniserList() {
  const tokenisers = useQuery(tokenisersQuery);
  const datasets = useQuery(datasetsQuery);
  // `?dataset=<id>` (from a dataset's page) opens the form with that dataset chosen.
  const [params, setParams] = useSearchParams();
  const fromDataset = params.get("dataset");
  const [creating, setCreating] = useState(fromDataset !== null);
  const [madeId, setMadeId] = useState<string | null>(null);

  const close = () => {
    setCreating(false);
    if (fromDataset !== null) setParams({}, { replace: true });
  };

  const datasetName = (id: string) => datasets.data?.find((dataset) => dataset.id === id)?.name;

  const newButton = (
    <button type="button" className="button button--primary" onClick={() => setCreating(true)}>
      New tokeniser
    </button>
  );

  let content;
  if (tokenisers.isPending) content = <Loading label="Loading tokenisers" />;
  else if (tokenisers.isError) content = <ErrorState error={tokenisers.error} retry={() => void tokenisers.refetch()} />;
  else if (tokenisers.data.length === 0)
    content = creating ? null : (
      <Empty
        title="No tokenisers yet"
        hint="A tokeniser cuts a dataset's text into the tokens a model reads. Make a character tokeniser for a first model."
        action={newButton}
      />
    );
  else
    content = (
      <TableScroll label="Tokenisers">
        <table className="data-table">
          <caption className="visually-hidden">Tokenisers</caption>
          <thead>
            <tr>
              <th scope="col">Tokeniser</th>
              <th scope="col">Type</th>
              <th scope="col">Trained on</th>
              <th scope="col" className="data-table__num">
                Vocabulary
              </th>
              <th scope="col">Status</th>
              <th scope="col">Made</th>
            </tr>
          </thead>
          <tbody>
            {tokenisers.data.map((tokeniser) => (
              <tr key={tokeniser.id} className={tokeniser.id === madeId ? "data-table__row--new" : undefined}>
                <th scope="row" className="data-table__mono">
                  <Link to={tokeniser.id}>{tokeniser.id}</Link>
                </th>
                <td>{typeLabel(tokeniser.type)}</td>
                <td>{datasetName(tokeniser.dataset_id) ?? <span className="data-table__mono">{tokeniser.dataset_id}</span>}</td>
                <td className="data-table__num">{formatCount(tokeniser.vocab_size)}</td>
                <td>
                  <TokeniserStatus tokeniser={tokeniser} />
                </td>
                <td className="data-table__meta">{formatDate(tokeniser.created_at)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </TableScroll>
    );

  return (
    <Page title="Tokenisers" guide="tokenisers" lede="Turn writing into numbered pieces for the model." actions={creating ? null : newButton}>
      <p><Link to="/learn?lesson=text-and-tokenisation">Follow the guided tokeniser lesson</Link>
        {" · "}<Link to="/tokenisers/compare">Compare saved tokenisers</Link></p>
      {creating ? (
        <NewTokeniserForm
          datasetId={fromDataset}
          onCreated={(tokeniser) => {
            close();
            setMadeId(tokeniser.id);
          }}
          onCancel={close}
        />
      ) : null}
      {content}
      {tokenisers.isSuccess && <RunTrainingByHand stage="tokens" />}
      <div className="explain-pair">
        <ExplainPanel topic="tokens_char" />
        <ExplainPanel topic="tokens_bpe" />
      </div>
    </Page>
  );
}
