/**
 * One tokeniser: what it was trained on, its status (with progress while it trains,
 * or why it failed), and once ready a text box shown as tokens, the merge replay for
 * byte-pair, and the vocabulary.
 */

import { useQuery, type UseQueryResult } from "@tanstack/react-query";
import { useCallback, useMemo, useRef, useState } from "react";
import { Link, useParams } from "react-router";
import { ApiError } from "../../api/client";
import type { DatasetInfo, TokeniserInfo } from "../../api/types";
import { RunTrainingByHand } from "../../components/RunTrainingByHand";
import { ExplainPanel } from "../../components/ExplainPanel";
import { formatCount, formatDate } from "../../components/format";
import { Page } from "../../components/Page";
import { ErrorState, Loading } from "../../components/StateViews";
import { TokeniserDataViewer } from "../datasets/DataViewer";
import { datasetIsUsable, datasetQuery } from "../../api/datasetQueries";
import { EncodeBox } from "./EncodeBox";
import { FittingInputCheck } from "./FittingInputCheck";
import { MergeReplay } from "./MergeReplay";
import { OtherTokenisers } from "./OtherTokenisers";
import { originMergesQuery, originVocabQuery, tokeniserQuery, typeLabel } from "../../api/tokeniserQueries";
import { FALLBACK_TEXT, sampleSentence } from "./sampleText";
import { StatusWord, TrainingProgress } from "./TokeniserStatus";
import { useDebounced } from "../../components/useDebounced";
import { VocabTable } from "./VocabTable";
import { TokeniserOrigin } from "./TokeniserOrigin";
import { buildRuleIndex, inputSpan, type OriginPick, type SourcePage } from "./tokeniserOriginModel";
import "./tokeniserOrigin.css";

/** How long typing must pause before the text is sent to be encoded. */
const ENCODE_DELAY_MS = 250;

function Workbench({ tokeniser, dataset, initialText }: {
  tokeniser: TokeniserInfo;
  dataset: DatasetInfo | undefined;
  initialText: string;
}) {
  const [text, setText] = useState(initialText);
  const [starter, setStarter] = useState(initialText === FALLBACK_TEXT
    ? "Starter sentence for trying the saved tokeniser."
    : "Starter sentence adapted from the linked dataset’s preview.");
  const [read, setRead] = useState(0);
  const [selection, setSelection] = useState<{ pick: OriginPick; serial: number } | null>(null);
  const [vocabOpen, setVocabOpen] = useState(false);
  const [replayOpen, setReplayOpen] = useState(false);
  const heading = useRef<HTMLHeadingElement>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  const settled = useDebounced(text, ENCODE_DELAY_MS);
  const sourceAvailable = dataset !== undefined && datasetIsUsable(dataset);
  const datasetPrivate = Boolean(dataset?.private);
  const bpe = tokeniser.type === "bpe";
  const vocab = useQuery(originVocabQuery(tokeniser.id, read));
  const merges = useQuery({ ...originMergesQuery(tokeniser.id, read), enabled: bpe });
  const pick = selection?.pick;
  const vocabRevision = vocab.data?.revision;
  const rulesRevision = bpe ? merges.data?.revision : undefined;
  const pending = vocab.isPending || (bpe && merges.isPending);
  const error = vocab.error ?? (bpe ? merges.error : null);
  const mismatchedRules = Boolean(bpe && vocabRevision && rulesRevision && vocabRevision !== rulesRevision);
  const mismatch = mismatchedRules || Boolean(pick && (
    (vocabRevision && pick.revision !== vocabRevision) || (rulesRevision && pick.revision !== rulesRevision)));
  const revision = !pending && !error && !mismatch ? vocabRevision : undefined;
  const fittingContext = [tokeniser.id, read, revision, tokeniser.has_fitting_input,
    Boolean(tokeniser.fitting_input_private || datasetPrivate)].join("/");
  const rules = revision && merges.data?.revision === revision ? merges.data.merges : undefined;
  const graph = useMemo(() => rules ? buildRuleIndex(rules) : undefined, [rules]);
  const token = revision && pick ? vocab.data?.tokens.find(token => token.id === pick.token.id) : undefined;
  const span = useMemo(() => pick && pick.kind !== "vocabulary" && token && token.text === pick.token.text
    ? inputSpan(pick.encoded, pick.index, tokeniser.type, graph) : null, [pick, token, tokeniser.type, graph]);

  const onPick = (pick: OriginPick) => setSelection(current => ({ pick, serial: (current?.serial ?? 0) + 1 }));
  const onForget = useCallback((page: SourcePage) => setSelection(current =>
    current?.pick.kind === "source" && current.pick.excerpt.page === page ? null : current), []);
  const updateText = (next: string) => {
    if (next !== text) setSelection(current => current?.pick.kind === "newText" ? null : current);
    setText(next);
    setStarter("");
  };
  const inspect = () => heading.current?.focus();
  const reload = () => {
    inspect();
    setSelection(null);
    setRead(value => value + 1);
  };
  const datasetPath = `/datasets/${encodeURIComponent(tokeniser.dataset_id)}`;

  return (
    <section className="section tokeniser-origin" aria-labelledby="tokeniser-origin-title">
      <h2 className="section__title" id="tokeniser-origin-title">Where its tokens come from</h2>
      <p>Follow saved text into tokens with numbered IDs. The same token keeps its ID when it appears somewhere else.</p>
      <ol className="tokeniser-origin__flow" aria-label="From dataset source to new text">
        <li><strong>Dataset source</strong>{dataset
          ? <Link to={datasetPath}>{dataset.name}</Link> : <span>Linked dataset</span>}</li>
        <li><strong>Prepared training text</strong><span>Training examples shape the tokens and rules.</span></li>
        <li><strong>Saved vocabulary</strong><span>Each token has its own ID.</span></li>
        <li><strong>New text</strong><span>The same rules cut your text into tokens.</span></li>
      </ol>
      <div className="tokeniser-origin__workspace">
        <div className="tokeniser-origin__inputs">
          <EncodeBox key={read} tokeniser={tokeniser} text={text} settledText={settled} onTextChange={updateText} inputRef={input}
            starterLabel={starter} origin={{ read, revision, graph, selection: pick?.kind === "newText" ? pick : undefined, onPick, onInspect: inspect }} />
          <div className="tokeniser-origin__source">
            {sourceAvailable ? <>
              <p className="section__note">{bpe
                ? "Byte-pair fitting reads up to the first 50 million characters of the training split."
                : tokeniser.type === "word"
                  ? "Whole-word fitting reads up to the first million characters of the training split."
                  : "Character fitting reads the full training split."}
                {" "}<Link to={`${datasetPath}?view=pipeline`}>See how the dataset was prepared</Link>
              </p>
              <TokeniserDataViewer tokeniser={tokeniser} origin={{
                dataset, read, revision, graph, span, selection: pick?.kind === "source" ? pick : undefined,
                onPick, onForget, onInspect: inspect,
                onCopy: next => { updateText(next); input.current?.focus(); },
              }} />
            </> : <div className="tokeniser-origin__offline">
              <p role="status">The linked dataset is unavailable. {dataset?.source_availability?.message}</p>
              <button type="button" className="button" data-no-explain="view" disabled>View dataset as tokens</button>
            </div>}
            {/* An integrity check, not the first thing a learner needs: one action away, after Try it. */}
            <details className="tokeniser-origin__check">
              <summary>Check the training text has not changed since fitting</summary>
              <FittingInputCheck key={fittingContext} tokeniser={tokeniser}
                revision={revision} datasetPrivate={datasetPrivate} />
            </details>
          </div>
        </div>
        <TokeniserOrigin tokeniser={tokeniser} dataset={dataset} sourceAvailable={sourceAvailable} headingRef={heading}
          selection={selection} span={span} graph={graph} token={token} pending={pending} error={error} mismatch={mismatch} onReload={reload} />
      </div>
      <details onToggle={event => setVocabOpen(event.currentTarget.open)}>
        <summary>Browse the saved vocabulary</summary>
        {vocabOpen && <VocabTable type={tokeniser.type} vocab={vocab} graph={graph}
          selectedId={revision && pick?.kind === "vocabulary" ? pick.token.id : undefined}
          onSelect={(token, revision) => onPick({ kind: "vocabulary", tokeniserId: tokeniser.id, token, revision })} onInspect={inspect} />}
      </details>
      {bpe && <details onToggle={event => setReplayOpen(event.currentTarget.open)}>
        <summary>Replay the saved rules</summary>
        {replayOpen && (mismatch ? <p className="section__note">Reload saved tokens to replay the current rules.</p>
          : pending ? <Loading label="Loading the merges" />
          : error ? <ErrorState error={error} retry={reload} />
          : rules && graph ? <MergeReplay key={revision} merges={rules} text={settled} graph={graph} /> : null)}
      </details>}
    </section>
  );
}

function ReadyTokeniser({ tokeniser, dataset }: { tokeniser: TokeniserInfo; dataset: UseQueryResult<DatasetInfo, Error> }) {
  if (dataset.isPending) return <Loading label="Finding the linked dataset" />;
  const linked = dataset.isError ? undefined : dataset.data;
  const initialText = linked && !linked.private && datasetIsUsable(linked) ? sampleSentence(linked.preview) : FALLBACK_TEXT;
  return <Workbench tokeniser={tokeniser} dataset={linked} initialText={initialText} />;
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
        {tokeniser.status !== "ready" && <div>
          <dt>Trained on</dt>
          <dd><Link to={`/datasets/${tokeniser.dataset_id}`}>{dataset.data?.name ?? tokeniser.dataset_id}</Link></dd>
        </div>}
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
        {tokeniser.received_from && <div>
          <dt>Received from</dt>
          <dd className="tokeniser-received">{tokeniser.received_from.controller_name || "a control lab"}</dd>
        </div>}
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
      {tokeniser.status === "ready" ? <ReadyTokeniser key={tokeniser.id} tokeniser={tokeniser} dataset={dataset} /> : null}
      <section className="section" aria-labelledby="tokeniser-project">
        <h2 className="section__title" id="tokeniser-project">Where this fits in a real project</h2>
        <p>Applications that use an existing model use its matching tokeniser: changing the list would change what its numbers refer to. Text goes in as ids; predicted ids turn back into text. In this lab you make both parts yourself, so the next step after a tokeniser is ready is choosing it with its dataset on <Link to="/train">Train</Link>.</p>
        {tokeniser.status === "ready" && dataset.data && datasetIsUsable(dataset.data) &&
          <Link className="button" to="/train/lesson" state={{ dataset_id: dataset.data.id, tokeniser_id: tokeniser.id }}>
            Try the short training experiment with this tokeniser
          </Link>}
        <p className="section__note">Self-check: if two tokenisers give a token different ids, why can’t you swap them under the same trained model?</p>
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
      actions={tokeniser.data?.status === "ready" &&
        <Link className="button" to={`/tokenisers/compare?a=${encodeURIComponent(tokeniser.data.id)}`}>Compare saved tokenisers</Link>}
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
      {tokeniser.isSuccess && <RunTrainingByHand stage="tokens" />}
      {type === "bpe" ? (
        <div className="explain-pair">
          <ExplainPanel topic="tokens_bpe" />
          <ExplainPanel topic="tokens_bpe_encode" />
        </div>
      ) : (
        <ExplainPanel topic={type === "word" ? "tokens_word" : "tokens_char"} />
      )}
    </Page>
  );
}
