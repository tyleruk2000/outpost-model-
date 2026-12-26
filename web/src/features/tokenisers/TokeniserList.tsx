/** Every tokeniser with its status; "New tokeniser" opens the form above the list. */

import { useQuery } from "@tanstack/react-query";
import { type Ref, useEffect, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router";
import { RunTrainingByHand } from "../../components/RunTrainingByHand";
import { ExplainPanel } from "../../components/ExplainPanel";
import { formatCount, formatDate } from "../../components/format";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { NewTokeniserForm } from "./NewTokeniserForm";
import { tokeniserName, useRecordNames, shortId } from "../../components/recordNames";
import { tokeniserReceivedFrom, tokenisersQuery } from "../../api/tokeniserQueries";
import { TokeniserStatus } from "./TokeniserStatus";
import { TableScroll } from "../../components/TableScroll";

function TokeniserMethods() {
  const label = "How tokenisers split the same text";
  return <section className="section" aria-labelledby="tokeniser-methods">
    <h2 className="section__title" id="tokeniser-methods">{label}</h2>
    <TableScroll label={label}>
      <table className="data-table" aria-labelledby="tokeniser-methods">
        <thead><tr><th scope="col">Method</th><th scope="col">Encoding <code>ab</code></th><th scope="col">Saved for reuse</th></tr></thead>
        <tbody>
          <tr><th scope="row">Character</th><td>One ID per character, <code>a</code> then <code>b</code>.</td>
            <td>Characters in ID order, starting at 1. ID 0 represents an unknown character.</td></tr>
          <tr><th scope="row">Whole-word</th><td>One ID for <code>ab</code> if it is in the vocabulary. Otherwise it uses the unknown ID.</td>
            <td>Known words and other tokens in ID order. Spaces and punctuation stay separate.</td></tr>
          <tr><th scope="row">Byte-pair</th><td>Starts with the bytes for <code>a</code> and <code>b</code>. A matching saved rule can join them into <code>ab</code>.</td>
            <td>Pairs of IDs in merge order, with each pair’s count during fitting. Loading the pairs rebuilds the tokens and their IDs.</td></tr>
        </tbody>
      </table>
    </TableScroll>
    <details className="explain__details">
      <summary>Read how the tokenisers work</summary>
      <div className="explain-pair">
        <ExplainPanel topic="tokens_char" />
        <ExplainPanel topic="tokens_word" />
        <ExplainPanel topic="tokens_bpe" />
      </div>
    </details>
  </section>;
}

export function TokeniserList() {
  const tokenisers = useQuery(tokenisersQuery);
  // `?dataset=<id>` (from a dataset's page) opens the form with that dataset chosen.
  const [params, setParams] = useSearchParams();
  const fromDataset = params.get("dataset");
  const [creating, setCreating] = useState(fromDataset !== null);
  const [madeId, setMadeId] = useState<string | null>(null);
  const openButton = useRef<HTMLButtonElement>(null);
  const emptyButton = useRef<HTMLButtonElement>(null);
  const openedFromEmpty = useRef(false);
  const returnToOpener = useRef(false);
  useEffect(() => {
    if (creating || !returnToOpener.current) return;
    returnToOpener.current = false;
    (openedFromEmpty.current ? emptyButton.current ?? openButton.current : openButton.current)?.focus();
  }, [creating]);

  const close = () => {
    returnToOpener.current = true;
    setCreating(false);
    if (fromDataset !== null) setParams({}, { replace: true });
  };

  const names = useRecordNames();

  const newButton = (ref?: Ref<HTMLButtonElement>, fromEmpty = false) => (
    <button type="button" className="button button--primary" data-no-explain="disclosure" ref={ref} onClick={() => {
      openedFromEmpty.current = fromEmpty;
      setCreating(true);
    }}>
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
        action={newButton(emptyButton, true)}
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
                <th scope="row" className="tokeniser-list__name">
                  <Link to={tokeniser.id}>{tokeniserName(tokeniser, names)}</Link>
                  {" "}<span className="data-table__meta data-table__mono">{shortId(tokeniser.id, "tokeniser")}</span>
                  {tokeniser.received_from && <span className="data-table__meta tokeniser-received">{tokeniserReceivedFrom(tokeniser.received_from)}</span>}
                </th>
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
    <Page title="Tokenisers" guide="tokenisers" lede="Turn a dataset’s writing into the numbered tokens a model reads and writes. A chat app does the same to every message before its model sees it, and turns the reply’s numbers back into text." actions={creating ? null : newButton(openButton)}>
      <p><Link to="/learn/follow">Follow one example through the model</Link> · See why each stage exists, using the same saved inputs.</p>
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
      {!creating && <TokeniserMethods />}
      {tokenisers.isSuccess && <RunTrainingByHand stage="tokens" />}
    </Page>
  );
}
