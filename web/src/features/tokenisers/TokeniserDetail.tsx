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
import { formatCount, formatDate } from "../../components/format";
import { Page } from "../../components/Page";
import { ErrorState, Loading } from "../../components/StateViews";
import { datasetQuery } from "../datasets/queries";
import { EncodeBox } from "./EncodeBox";
import { MergeReplay } from "./MergeReplay";
import { mergesQuery, tokeniserQuery, typeLabel } from "./queries";
import { FALLBACK_TEXT, sampleSentence } from "./sampleText";
import { TokeniserStatus, TrainingProgress } from "./TokeniserStatus";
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
      <EncodeBox tokeniserId={tokeniser.id} text={text} settledText={settled} onTextChange={setText} />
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
            <TokeniserStatus tokeniser={{ ...tokeniser, error: null }} />
          </dd>
        </div>
        <div>
          <dt>Made</dt>
          <dd>{formatDate(tokeniser.created_at)}</dd>
        </div>
      </dl>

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
