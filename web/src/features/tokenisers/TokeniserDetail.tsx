/**
 * One tokeniser: what it was trained on, its status (with progress while it trains,
 * or why it failed), and once ready a text box shown as tokens, the merge replay for
 * byte-pair, and the vocabulary.
 */

import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useParams } from "react-router";
import { ApiError } from "../../api/client";
import type { TokeniserInfo } from "../../api/types";
import { ExplainPanel } from "../../components/ExplainPanel";
import { LearningFlow } from "../../components/LearningFlow";
import { formatCount, formatDate } from "../../components/format";
import { Page } from "../../components/Page";
import { ErrorState, Loading } from "../../components/StateViews";
import { TokeniserDataViewer } from "../datasets/DataViewer";
import { datasetQuery } from "../datasets/queries";
import { EncodeBox } from "./EncodeBox";
import { MergeReplay } from "./MergeReplay";
import { OtherTokenisers } from "./OtherTokenisers";
import { mergesQuery, tokeniserQuery, typeLabel } from "./queries";
import { FALLBACK_TEXT, sampleSentence } from "./sampleText";
import { StatusWord, TrainingProgress } from "./TokeniserStatus";
import { useDebounced } from "./useDebounced";
import { VocabTable } from "./VocabTable";

/** How long typing must pause before the text is sent to be encoded. */
const ENCODE_DELAY_MS = 250;

function Workbench({ tokeniser, initialText }: { tokeniser: TokeniserInfo; initialText: string }) {
  const [text, setText] = useState(initialText);
  const settled = useDebounced(text, ENCODE_DELAY_MS);
  const bpe = tokeniser.type === "bpe";
  const merges = useQuery({ ...mergesQuery(tokeniser.id), enabled: bpe });

  return (
    <>
      <EncodeBox tokeniser={tokeniser} text={text} settledText={settled} onTextChange={setText} />
      {bpe ? (
        merges.isPending ? (
          <Loading label="Loading the merges" />
        ) : merges.isError ? (
          <ErrorState error={merges.error} retry={() => void merges.refetch()} />
        ) : (
          <MergeReplay merges={merges.data} text={settled} />
        )
      ) : null}
      <VocabTable tokeniserId={tokeniser.id} type={tokeniser.type} merges={bpe ? (merges.data ?? []) : []} />
    </>
  );
}

/** The ready tokeniser's tools, started with a sentence from its dataset. */
function ReadyTokeniser({ tokeniser }: { tokeniser: TokeniserInfo }) {
  const dataset = useQuery(datasetQuery(tokeniser.dataset_id));
  if (dataset.isPending) return <Loading label="Finding a sentence to start with" />;
  const initialText = dataset.data ? sampleSentence(dataset.data.preview) : FALLBACK_TEXT;
  return <Workbench tokeniser={tokeniser} initialText={initialText} />;
}

function TokeniserBody({ tokeniser }: { tokeniser: TokeniserInfo }) {
  const dataset = useQuery(datasetQuery(tokeniser.dataset_id));
  return (
    <>
      <section className="section" aria-labelledby="tokeniser-purpose">
        <h2 className="section__title" id="tokeniser-purpose">A bridge from text to numbers</h2>
        <p>A tokeniser cuts text into pieces called tokens and gives each piece a number, its token id. A model uses those numbers to look up the pieces. An id is a label, not a score or a meaning.</p>
        <LearningFlow label="How text reaches a model" steps={[
          { label: "Text", detail: "The text you type", why: "Your exact spelling and spaces determine what gets split.", visual: "text" },
          { label: "Pieces", detail: "Characters or groups of bytes", why: "The model needs units it can read and predict one at a time.", visual: "pieces" },
          { label: "Token ids", detail: "A number for each piece", why: "The saved vocabulary keeps each piece’s number consistent between training and use.", visual: "lookup" },
          { label: "Model", detail: "Uses the ids to predict the next piece", why: "Each id selects learned numbers the model can use in its calculation.", visual: "layers" },
        ]} />
        <details><summary>How this tokeniser learned its pieces</summary>
        <p>{tokeniser.type === "char"
          ? "This character tokeniser builds its list from characters in the dataset’s training text, with an extra unknown token for characters it has not seen. Spaces and punctuation count too."
          : "This byte-pair tokeniser starts with bytes, the small units used to store text. It learns to join frequent neighbouring pairs from the dataset’s training text. A piece can be part of a word, a whole word, or include a space; it need not be a word."}</p>
        <p>Its vocabulary is the complete list of pieces and their ids. Training a tokeniser builds that list and its splitting rules. It does not train a language model to predict text.</p>
        </details>
      </section>
      <dl className="facts">
        <div>
          <dt>Type</dt>
          <dd>{typeLabel(tokeniser.type)}</dd>
        </div>
        <div>
          <dt>Trained on</dt>
          <dd>
            <Link to={`/datasets/${tokeniser.dataset_id}`}>{dataset.data?.name ?? tokeniser.dataset_id}</Link>
          </dd>
        </div>
        <div>
          <dt>{tokeniser.status === "ready" ? "Vocabulary" : "Vocabulary asked for"}</dt>
          <dd>
            <span className="num">{formatCount(tokeniser.vocab_size)}</span> tokens
          </dd>
        </div>
        <div>
          <dt>Status</dt>
          <dd>
            <StatusWord status={tokeniser.status} />
          </dd>
        </div>
        <div>
          <dt>Made</dt>
          <dd>{formatDate(tokeniser.created_at)}</dd>
        </div>
      </dl>

      {tokeniser.status === "ready" && <TokeniserDataViewer key={tokeniser.id} tokeniser={tokeniser} />}
      {tokeniser.status === "training" ? (
        <section className="section" aria-label="Training">
          <TrainingProgress id={tokeniser.id} />
          <p className="section__note">Training runs in the background, one merge at a time. This page shows the tokeniser when it is ready.</p>
        </section>
      ) : null}
      {tokeniser.status === "failed" ? (
        <ErrorState
          error={
            new ApiError({
              status: 0,
              code: tokeniser.error?.code ?? "training_failed",
              message: tokeniser.error?.message ?? "Training this tokeniser failed.",
              hint: tokeniser.error?.hint ?? "Make the tokeniser again.",
            })
          }
        />
      ) : null}
      {tokeniser.status === "ready" ? <ReadyTokeniser tokeniser={tokeniser} /> : null}
      <section className="section" aria-labelledby="tokeniser-project">
        <h2 className="section__title" id="tokeniser-project">Where this fits in a real project</h2>
        <p>Applications that use an existing model use its matching tokeniser: changing the list would change what its numbers refer to. Text goes in as ids; predicted ids turn back into text. In this lab you make both parts yourself, so the next step after a tokeniser is ready is choosing it with its dataset on <Link to="/train">Train</Link>.</p>
        <p className="section__note">Self-check: if two tokenisers give a piece different ids, why can’t you swap them under the same trained model?</p>
        <OtherTokenisers />
      </section>
    </>
  );
}

export function TokeniserDetail() {
  const { id = "" } = useParams();
  const tokeniser = useQuery(tokeniserQuery(id));

  let content;
  if (tokeniser.isPending) content = <Loading label="Loading the tokeniser" />;
  else if (tokeniser.isError) content = <ErrorState error={tokeniser.error} retry={() => void tokeniser.refetch()} />;
  else content = <TokeniserBody tokeniser={tokeniser.data} />;

  const type = tokeniser.data?.type;
  return (
    <Page
      title={type ? `${typeLabel(type)} tokeniser` : "Tokeniser"}
      lede={
        <>
          <Link to="/tokenisers">All tokenisers</Link>
          {tokeniser.data ? (
            <>
              {" · "}
              <span className="num">{tokeniser.data.id}</span>
            </>
          ) : null}
        </>
      }
    >
      {content}
      {type === "bpe" ? (
        <div className="explain-pair">
          <ExplainPanel topic="tokens_bpe" />
          <ExplainPanel topic="tokens_bpe_encode" />
        </div>
      ) : (
        <ExplainPanel topic="tokens_char" />
      )}
    </Page>
  );
}
