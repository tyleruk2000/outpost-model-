import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { useQuery } from "@tanstack/react-query";
import { useId, useLayoutEffect, useMemo, useState } from "react";
import { api } from "../../api/client";
import type { DatasetInfo, TokeniserInfo } from "../../api/types";
import { charCount, formatCount } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import { TokenStrip, type TokenMark } from "../../components/TokenStrip";
import { originEncodeQuery, type RevisionEncoded } from "../tokenisers/queries";
import { HighlightedText } from "../tokenisers/TokeniserOrigin";
import {
  displayPiece, documentLabel, pieceIsPartial,
  type EncodedOriginPick, type InputSpan, type RuleIndex, type SourceExcerpt, type SourcePage, type SourceSplit,
} from "../tokenisers/tokeniserOriginModel";
import { AllSavedText } from "./AllSavedText";
import { DatasetSplitHelp, splitMeaning } from "./DatasetTeaching";
import "./DataViewer.css";

export interface DataViewerOrigin {
  dataset: DatasetInfo | undefined;
  read: number;
  revision: string | undefined;
  selection?: Extract<EncodedOriginPick, { kind: "source" }>;
  span: InputSpan | null;
  graph?: RuleIndex;
  onPick: (pick: EncodedOriginPick) => void;
  onForget: (page: SourcePage) => void;
  onCopy: (text: string) => void;
  onInspect: () => void;
}

type ViewerProps = { datasetId: string; tokeniser?: TokeniserInfo; origin?: DataViewerOrigin };

function PageTokens({ tokeniser, text, excerpt, origin, whole }: {
  tokeniser: TokeniserInfo;
  text: string;
  excerpt: SourceExcerpt;
  origin: DataViewerOrigin;
  whole: boolean;
}) {
  const channel = useId();
  const [requested, setRequested] = useState(false);
  const encoded = useQuery({ ...originEncodeQuery(tokeniser.id, text, channel, origin.read), enabled: requested });
  const noun = whole ? "page" : "excerpt";
  const explanation = tokeniser.type === "char"
    ? `This character tokeniser gives each character on the ${noun} one token ID.`
    : `Encoding this ${noun} on its own can change the first or last piece compared with encoding the complete document.`;
  const actions = <div className="data-viewer__buttons">
    <Explained action="datasets.viewer.tokenise">
      {control => <button {...control} className="button" type="button" aria-disabled={requested} tabIndex={requested ? -1 : undefined}
        onClick={() => { if (!requested) setRequested(true); }}>{`Tokenise this ${noun}`}</button>}
    </Explained>
    <Explained action="datasets.viewer.copy">
      {control => <button {...control} className="button button--small" type="button" onClick={() => origin.onCopy(text)}>{`Use this ${noun} in Try it`}</button>}
    </Explained>
  </div>;
  let body;
  if (!requested) body = null;
  else if (encoded.isPending) body = <Loading label={`Tokenising this ${noun}`} />;
  else if (encoded.isError) body = <ErrorState error={encoded.error} retry={() => void encoded.refetch()} />;
  else body = <PageEncoding tokeniser={tokeniser} answer={encoded.data} excerpt={excerpt} origin={origin} noun={noun} />;
  return <>
    <p className="section__note">{explanation}</p>
    {actions}
    {body}
  </>;
}

function PageEncoding({ tokeniser, answer, excerpt, origin, noun }: {
  tokeniser: TokeniserInfo;
  answer: RevisionEncoded;
  excerpt: SourceExcerpt;
  origin: DataViewerOrigin;
  noun: "page" | "excerpt";
}) {
  const selected = origin.selection?.encoded === answer && answer.revision === origin.revision
    ? origin.selection.index : undefined;
  const marks: Record<number, TokenMark> = {};
  for (const index of answer.unknown) marks[index] = "unknown";
  return <div className="data-viewer__results">
    <h3>Token pieces</h3>
    <p className="section__note">A token is one piece of text. Choose a piece to highlight its place in the saved text.</p>
    <p aria-live="polite">{formatCount(answer.tokens.length)} {answer.tokens.length === 1 ? "token" : "tokens"} on this {noun}
      {answer.unknown.length > 0 && <> · {formatCount(answer.unknown.length)} unknown</>}</p>
    <div className="data-viewer__pieces"><TokenStrip label="Token pieces" qualifier={`on this ${noun}`} explain="datasets.viewer.piece"
      tokens={answer.tokens.map(displayPiece)} marks={marks} selected={selected}
      isPartial={token => answer.revision === origin.revision && pieceIsPartial(origin.graph, token)}
      onSelect={index => {
        const token = answer.tokens[index];
        if (token) origin.onPick({
          kind: "source", excerpt, tokeniserId: tokeniser.id, revision: answer.revision,
          token, encoded: answer, index, unknown: answer.unknown.includes(index),
        });
      }} /></div>
    {origin.selection?.encoded === answer && <button className="button button--small data-viewer__inspect" type="button" data-no-explain="navigation"
      onClick={origin.onInspect}>Read selected source piece</button>}
    <h3>Token IDs in the same order</h3>
    <p className="section__note">Each ID names an entry in this tokeniser’s vocabulary, its saved list of pieces.
      A model initialised with this vocabulary uses each ID to look up a row of weights, its adjustable numbers.</p>
    <pre className="data-viewer__text" tabIndex={0} aria-label={`Token ids on this ${noun}`}>{answer.tokens.map(token => token.id).join(" ")}</pre>
  </div>;
}

function OriginPage({ page, tokeniser, split, origin }: {
  page: SourcePage;
  tokeniser: TokeniserInfo;
  split: SourceSplit;
  origin: DataViewerOrigin;
}) {
  const [segmentIndex, setSegment] = useState(-1);
  const { onForget } = origin;
  useLayoutEffect(() => () => onForget(page), [page, onForget]);
  const characters = useMemo(() => Array.from(page.text), [page.text]);
  const segment = page.segments?.[segmentIndex];
  const start = segment?.start ?? 0;
  const end = segment?.end ?? characters.length;
  const text = segment ? characters.slice(start, end).join("") : page.text;
  const selectedExcerpt = origin.selection?.excerpt;
  const span = selectedExcerpt?.page === page && selectedExcerpt.start === start && selectedExcerpt.end === end ? origin.span : null;
  const spanStart = span?.characterStart ?? 0;
  const spanEnd = span?.characterEnd ?? 0;
  const splitName = split === "train" ? "training" : "held-back validation";
  return <>
    <p className="section__note"><strong>{split === "train" ? "Current saved training text" : "Held-back validation text"}</strong>
      {split === "train"
        ? tokeniser.has_fitting_input
          ? " · Verify fitting text compares the recorded fitting input with the relevant part of this split."
          : " · This older tokeniser has no saved fitting record."
        : " · Fitting uses the training split. You can use the saved tokeniser on this validation text."}</p>
    {page.segments && page.segments.length > 0 && <Explained id="datasets.viewer.excerpt">{control => <label className="field data-viewer__source-field">
      <span className="field__label">Excerpt from this page</span>
      <select {...control} className="field__input" value={segmentIndex} onChange={event => {
        origin.onForget(page);
        setSegment(Number(event.target.value));
      }}>
        <option value={-1}>Whole page</option>
        {(page.segments ?? []).map((part, index) => <option key={part.kind === "document"
          ? `${part.source_index}/${part.doc_index}/${part.start}` : `${part.kind}/${part.start}`} value={index}>
          {part.kind === "document" ? documentLabel(part.document, origin.dataset, part.source_index, part.doc_index)
            : part.kind === "separator" ? "Inserted blank lines" : `Saved ${splitName} text`}
          {part.kind !== "document" && ` · Page characters ${part.start + 1}–${part.end}`}
        </option>)}
      </select>
    </label>}</Explained>}
    {segment?.kind === "document" && <p className="section__note" role="status">
      Cleaned document characters {formatCount(segment.document_start + 1)}–{formatCount(segment.document_start + end - start)}
      {" · "}Page characters {formatCount(start + 1)}–{formatCount(end)}
    </p>}
    {segment && segment.kind !== "document" && <p className="section__note" role="status">
      {segment.kind === "separator" ? "Inserted blank lines" : `Saved ${splitName} text`} · Page characters {formatCount(start + 1)}–{formatCount(end)}
    </p>}
    <pre className="data-viewer__text data-viewer__origin-text" tabIndex={0} aria-label={segment ? "Saved text in this excerpt" : "Saved text on this page"}>{span
      ? <HighlightedText before={characters.slice(start, start + spanStart).join("")}
        selected={characters.slice(start + spanStart, start + spanEnd).join("")}
        after={characters.slice(start + spanEnd, end).join("")} />
      : text}</pre>
    <PageTokens key={segmentIndex} tokeniser={tokeniser} text={text} excerpt={{ page, split, start, end }} origin={origin} whole={!segment} />
  </>;
}

function SplitPages({ datasetId, split, tokeniser, origin }: ViewerProps & { split: SourceSplit }) {
  const [previous, setPrevious] = useState<string[]>([]);
  const cursor = previous.at(-1);
  const params = new URLSearchParams({ split });
  if (origin) params.set("with_origin", "true");
  if (cursor) params.set("cursor", cursor);
  const page = useQuery({
    queryKey: ["datasets", datasetId, "data", split, cursor ?? "", origin ? "origin" : "text"],
    queryFn: ({ signal }) => api.get<SourcePage>(`/api/datasets/${encodeURIComponent(datasetId)}/data?${params}`, { signal }),
    gcTime: 0, staleTime: 0, retry: false, refetchOnWindowFocus: false,
  });
  const name = split === "train" ? "training" : "validation";
  const data = page.data;
  return <>
    <div className="data-viewer__buttons">
      <button className="button button--small" type="button" data-no-explain="paging" disabled={!origin && !cursor}
        aria-disabled={!cursor} onClick={() => {
          if (cursor) {
            if (data) origin?.onForget(data);
            setPrevious(list => list.slice(0, -1));
          }
        }}>Previous page</button>
      <button className="button button--small" type="button" data-no-explain="paging" disabled={!origin && (!data?.next || page.isError)}
        aria-disabled={!data?.next || page.isError} onClick={() => {
          if (data?.next && !page.isError) {
            origin?.onForget(data);
            setPrevious([...previous, data.next]);
          }
        }}>Next page</button>
    </div>
    {page.isPending ? <Loading label="Reading the saved text" /> : page.isError ? <>
      <ErrorState error={page.error} retry={() => void page.refetch()} />
      {cursor && <button className="button button--small" data-no-explain="paging" onClick={() => setPrevious([])}>Back to first page</button>}
    </> : data && (data.text === "" ? <p role="status">The {name} split is empty.</p> : <>
      <p className="section__note" role="status">
        Characters {formatCount(data.start + 1)}–{formatCount(data.start + charCount(data.text))} of the {name} split.
        {data.next === null && <> End of the {name} split.</>}
      </p>
      {origin && tokeniser
        ? <OriginPage key={data.start} tokeniser={tokeniser} page={data} split={split} origin={origin} />
        : <pre className="data-viewer__text" tabIndex={0} aria-label="Saved text on this page">{data.text}</pre>}
    </>)}
  </>;
}

export function DataViewer({ datasetId, tokeniser, origin, dataset }: ViewerProps & { dataset?: DatasetInfo }) {
  const [split, setSplit] = useState<SourceSplit>("train");
  const splitId = useId();
  const meaningId = useId();
  const splitHelp = useExplained("datasets.viewer.split");
  const pages = <>
    <div className="field">
      <div className="context-help-row">
        <label className="field__label" htmlFor={splitId}>Dataset split</label>
        <DatasetSplitHelp term="why text is held back" />
      </div>
      <select className="field__input data-viewer__split" id={splitId} data-explain="datasets.viewer.split"
        aria-describedby={`${splitHelp.control["aria-describedby"]} ${meaningId}`} value={split}
        onChange={event => setSplit(event.target.value as SourceSplit)}>
        <option value="train">Training</option><option value="val">{origin ? "Validation (held back)" : "Validation"}</option>
      </select>
      <p className="section__note" id={meaningId} aria-live="polite">{splitMeaning[split]}</p>
      <ControlHelp {...splitHelp.help} />
    </div>
    <figure className="data-viewer__branch" aria-label="What the saved splits are used for">
      <figcaption>Saved text</figcaption>
      <ul role="list">
        <li><strong>Training</strong>Practise and update</li>
        <li><strong>Validation</strong>Check predictions</li>
      </ul>
    </figure>
    <p className="section__note">Browsing either split leaves the model unchanged.
      Encoding with the chosen tokeniser turns the saved text into token IDs.</p>
    <SplitPages key={`${datasetId}/${split}`} datasetId={datasetId} split={split} tokeniser={tokeniser} origin={origin} />
  </>;
  return <section className="section data-viewer" aria-label="Saved dataset text">
    <h2 className="section__title">Saved dataset text</h2>
    {dataset && !origin ? <AllSavedText key={dataset.id} dataset={dataset}>{pages}</AllSavedText> : pages}
  </section>;
}

export function TokeniserDataViewer({ tokeniser, origin }: { tokeniser: TokeniserInfo; origin: DataViewerOrigin }) {
  const [open, setOpen] = useState(false);
  return <div>
    <button type="button" className="button" aria-expanded={open} onClick={() => setOpen(!open)}>
      {open ? "Close dataset viewer" : "View dataset as tokens"}
    </button>
    {open && <DataViewer datasetId={tokeniser.dataset_id} tokeniser={tokeniser} origin={origin} />}
  </div>;
}
