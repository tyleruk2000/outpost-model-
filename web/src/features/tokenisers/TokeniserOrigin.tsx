import { Explained } from "../../components/ControlHelp";
import { useId, useLayoutEffect, useRef, useState, type Ref } from "react";
import { useQuery } from "@tanstack/react-query";
import { ApiError } from "../../api/client";
import type { DatasetInfo, Token, TokeniserInfo } from "../../api/types";
import { formatCount } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import { exactText, VisibleWhitespace } from "../../components/TokenStrip";
import {
  byteHex, bytesOf, documentLabel, literalPiece, pieceCaption, pieceIsPartial, pieceLength,
  type EncodedOriginPick, type InputSpan, type OriginPick, type RuleIndex,
} from "./tokeniserOriginModel";
import { originOccurrenceQuery } from "../../api/tokeniserQueries";

const BYTE_PREVIEW = 64;
const utf8 = new TextEncoder();

export function HighlightedText({ before, selected, after }: { before: string; selected: string; after: string }) {
  return <>{before}<mark>{selected}</mark>{after}</>;
}

function SelectedInput({ pick, span, dataset, followingRule }: {
  pick: EncodedOriginPick;
  span: InputSpan | null;
  dataset: DatasetInfo | undefined;
  followingRule: boolean;
}) {
  const source = pick.kind === "source";
  const label = source ? "Selected in the saved excerpt" : "Selected in new text";
  const title = followingRule ? `Original selected token, ID ${pick.token.id}` : label;
  if (!span) return <p className="section__note">{title}. An exact position could not be verified.</p>;
  const { characterStart: start, characterEnd: end, byteStart, byteEnd, enclosingByteStart, partial } = span;
  const chars = Array.from(pick.encoded.text);
  const before = Math.max(0, start - 16);
  const after = Math.min(end + 16, chars.length);
  const pageStart = source ? pick.excerpt.start + start : 0;
  const pageEnd = source ? pick.excerpt.start + end : 0;
  const locations = source ? pick.excerpt.page.segments?.filter(segment => segment.start < pageEnd && pageStart < segment.end) : undefined;
  const placed = locations?.length === 1 ? locations[0] : undefined;
  const enclosure = partial ? utf8.encode(chars.slice(start, Math.min(start + BYTE_PREVIEW, end)).join("")) : null;
  const partialBytes = enclosure?.subarray(0, BYTE_PREVIEW);
  const croppedBytes = enclosure && (enclosure.length > BYTE_PREVIEW || end - start > BYTE_PREVIEW);
  const from = (byteStart ?? 0) - (enclosingByteStart ?? 0);
  const to = (byteEnd ?? 0) - (enclosingByteStart ?? 0);
  return <div className="piece-origin__input">
    <h3>{title}</h3>
    {followingRule && <p className="section__note">{label}.</p>}
    <pre aria-label={partial ? "Enclosing input characters" : "Matching input characters"}>
      {before > 0 && "…"}<HighlightedText
        before={chars.slice(before, start).join("")}
        selected={chars.slice(start, Math.min(start + 64, end)).join("")}
        after={(end - start > 64 ? "…" : "") + chars.slice(end, after).join("")}
      />{after < chars.length && "…"}
    </pre>
    {partialBytes && <pre aria-label="Bytes in the enclosing input characters">
      <HighlightedText before={from > 0 ? byteHex(partialBytes.subarray(0, from)) + " " : ""}
        selected={byteHex(partialBytes.subarray(from, to))}
        after={to < partialBytes.length ? " " + byteHex(partialBytes.subarray(to)) : ""} />
      {croppedBytes && " …"}
    </pre>}
    <p className="section__note">
      {partial ? "Enclosing input characters " : "Input characters "}
      {formatCount(start + 1)}–{formatCount(end)}.
      {byteStart !== undefined && byteEnd !== undefined && <> Selected UTF-8 bytes {formatCount(byteStart + 1)}–{formatCount(byteEnd)}.</>}
    </p>
    {source && placed?.kind === "document" && <p className="section__note">
      {documentLabel(placed.document, dataset, placed.source_index, placed.doc_index)} · Cleaned document character {formatCount(placed.document_start + pageStart - placed.start + 1)}
    </p>}
    {source && placed?.kind === "separator" && <p className="section__note">Inserted blank lines between documents.</p>}
    {source && (!placed || placed.kind === "legacy") && <p className="section__note">
      {pick.excerpt.split === "train" ? "Training" : "Held-back validation"} split character {formatCount(pick.excerpt.page.start + pageStart + 1)}.
    </p>}
  </div>;
}

function OccurrenceSearch({ datasetId, dataset, query }: {
  datasetId: string;
  dataset: DatasetInfo | undefined;
  query: string;
}) {
  const channel = useId();
  const findButton = useRef<HTMLButtonElement>(null);
  const searchHeading = useRef<HTMLHeadingElement>(null);
  const started = useRef(false);
  const [part, setPart] = useState<{ number: number; cursor: string | null; read: number } | null>(null);
  const results = useQuery({
    ...originOccurrenceQuery(datasetId, query, `${channel}/${part?.read ?? 0}`, part?.cursor ?? null),
    enabled: part !== null,
  });
  const open = part !== null;
  useLayoutEffect(() => {
    if (started.current) (open ? searchHeading.current : findButton.current)?.focus();
  }, [open]);
  const first = () => {
    started.current = true;
    searchHeading.current?.focus();
    setPart({ number: 1, cursor: null, read: (part?.read ?? 0) + 1 });
  };
  const stale = results.error instanceof ApiError && results.error.code === "search_page_changed";
  const data = results.data;
  return <div className="piece-origin__search">
    {part === null ? <Explained action="tokenisers.detail.find_in_split">
      {control => <button {...control} className="button button--small piece-origin__find" type="button" ref={findButton} onClick={first}>
        Find this text in the current training split
      </button>}
    </Explained> : <>
      <h3 ref={searchHeading} tabIndex={-1}>Current saved training text</h3>
      <p className="section__note">Literal matches show where this text occurs in the current training split. Its token boundaries in the full document may differ. Finding a historical merge’s position would require a saved trace of the fitting process.</p>
      <p className="section__note">Exact search for <code>{exactText(query)}</code> · Part {part.number}</p>
      {results.isPending ? <Loading label="Searching this part of the training split" /> : results.isError ? <>
        <ErrorState error={results.error} retry={stale ? undefined : () => void results.refetch()} />
        {stale && <Explained action="tokenisers.detail.search_again">
          {control => <button {...control} type="button" className="button button--small" onClick={first}>Start search again</button>}
        </Explained>}
      </> : data && <>
        <p role="status">
          {data.count === 0 ? "No exact matches in this part." : `${formatCount(data.count)} exact ${data.count === 1 ? "match" : "matches"} in this part.`}
          {data.exact_next === null ? " End of the training split." : " More training text remains."}
          {data.count > data.matches.length && <> Showing {formatCount(data.matches.length)} examples.</>}
        </p>
        {data.matches.length > 0 && <ol className="piece-origin__matches" tabIndex={0} aria-label="Exact matches in this part">
          {data.matches.map((match, index) => {
            const modern = match.source_index != null && match.doc_index != null;
            return <li key={index}>
              <p>{modern ? documentLabel(match.document, dataset, match.source_index!, match.doc_index!) : match.document}</p>
              <p className="section__note">{data.position_unit === "byte"
                ? `UTF-8 byte offset ${formatCount(match.position)} in the training split`
                : `Character offset ${formatCount(match.position)} in the cleaned document`} · Starts at 0</p>
              <pre><VisibleWhitespace text={match.before} /><mark><VisibleWhitespace text={match.match} /></mark><VisibleWhitespace text={match.after} /></pre>
            </li>;
          })}
        </ol>}
      </>}
      <div className="piece-origin__actions">
        {part.number > 1 && !stale && <button type="button" className="button button--small" data-no-explain="paging" onClick={first}>First search part</button>}
        {(part.number > 1 || data?.exact_next != null) && <button type="button" className="button button--small" data-no-explain="paging"
          aria-disabled={data?.exact_next == null}
          onClick={() => {
            if (data?.exact_next != null) setPart({ ...part, number: part.number + 1, cursor: data.exact_next });
          }}>Next search part</button>}
        <button type="button" className="button button--small" data-no-explain="disclosure" onClick={() => setPart(null)}>Close search</button>
      </div>
    </>}
  </div>;
}

function BpeRule({ token, graph, follow }: { token: Token; graph: RuleIndex; follow: (token: Token) => void }) {
  const rule = graph.rules.get(token.id);
  const length = pieceLength(graph, token.id);
  const bytes = bytesOf(graph, token.id, BYTE_PREVIEW);
  if (!length) return <p role="status">The saved bytes for this ID are unavailable.</p>;
  const shared = rule && rule.left.id === rule.right.id;
  return <>
    <div className="piece-origin__byte-card">
      <div><span className="section__note">{length > BYTE_PREVIEW ? "First 64 UTF-8 bytes" : "UTF-8 bytes"} (hexadecimal)</span>
        <code className="piece-origin__hex">{byteHex(bytes)}{length > BYTE_PREVIEW && " …"}</code></div>
      {rule ? <div><span className="section__note">Saved rule</span><strong>{formatCount(rule.index + 1)}</strong></div>
        : <div><span className="section__note">Starting byte ID</span><strong>{token.id}</strong></div>}
    </div>
    <details className="piece-origin__byte-help">
      <summary>How to read the bytes</summary>
      <p className="section__note">Hexadecimal uses the digits 0–9 and the letters a–f. For example, <code>20</code> means 32, the byte for an ordinary space.</p>
    </details>
    {rule ? <>
      <p className="section__note">This rule joined the left and right tokens, in that order.</p>
      <div className="piece-origin__operands" aria-label="Ordered tokens">
        <div><span className="piece-origin__edge"><span aria-hidden="true">↙</span> Left token</span>
          {shared ? <span className="piece-origin__edge-id">ID {rule.left.id}</span>
            : <button className="button button--small" type="button" data-no-explain="navigation" onClick={() => follow(rule.left)} aria-label={`Follow left token, ID ${rule.left.id}`}>
              <code>{exactText(pieceCaption(rule.left.text))}</code> <span>ID {rule.left.id}</span>
            </button>}
        </div>
        <div><span className="piece-origin__edge"><span aria-hidden="true">↘</span> Right token</span>
          {shared ? <span className="piece-origin__edge-id">ID {rule.right.id}</span>
            : <button className="button button--small" type="button" data-no-explain="navigation" onClick={() => follow(rule.right)} aria-label={`Follow right token, ID ${rule.right.id}`}>
              <code>{exactText(pieceCaption(rule.right.text))}</code> <span>ID {rule.right.id}</span>
            </button>}
        </div>
        {shared && <button className="button button--small piece-origin__shared" type="button" data-no-explain="navigation" onClick={() => follow(rule.left)}>
          Follow shared ID {rule.left.id} <code>{exactText(pieceCaption(rule.left.text))}</code>
        </button>}
      </div>
      <p className="piece-origin__count"><strong>{formatCount(rule.count)}</strong> neighbouring pairs counted when this rule was learned.</p>
      <p className="section__note">Overlaps count. In “aaa”, the pair “aa” appears twice and can be joined once.</p>
    </> : <p className="section__note">This single byte was available from the start.</p>}
  </>;
}

function PieceDetails({ tokeniser, dataset, sourceAvailable, pick, token: pickedToken, graph, span }: {
  tokeniser: TokeniserInfo;
  dataset: DatasetInfo | undefined;
  sourceAvailable: boolean;
  pick: OriginPick;
  token: Token;
  graph?: RuleIndex;
  span: InputSpan | null;
}) {
  const heading = useRef<HTMLHeadingElement>(null);
  type RulePath = { token: Token; parent: RulePath | null };
  const [path, setPath] = useState<RulePath>({ token: pickedToken, parent: null });
  const { token, parent } = path;
  const move = (next: RulePath) => {
    heading.current?.focus();
    setPath(next);
  };
  const type = tokeniser.type;
  const known = type === "bpe" || token.id !== 0;
  const query = literalPiece(token, type, graph);
  const partial = pieceIsPartial(graph, token) || (!parent && span?.partial === true);
  return <>
    {pick.kind !== "vocabulary" && <SelectedInput pick={pick} span={span} dataset={dataset} followingRule={parent !== null} />}
    <div className="piece-origin__entry">
      <div className="piece-origin__entry-heading">
        <h3 tabIndex={-1} ref={heading} aria-live="polite">Saved ID {token.id}</h3>
        {parent && <button className="button button--small" type="button" data-no-explain="navigation" onClick={() => move(parent)}>Back to parent ID {parent.token.id}</button>}
      </div>
      <div className="piece-origin__caption">
        <code>{partial ? "Partial UTF-8" : known ? exactText(pieceCaption(token.text)) : type === "word" ? "Unknown token" : "Unknown character"}</code>
      </div>
      {type === "char" && <p>{known
        ? "This exact character has this ID in the saved lookup."
        : "The saved lookup uses ID 0 for a character it cannot find."}</p>}
      {type === "word" && <p>{known
        ? "This exact token has this ID in the saved lookup."
        : "The saved lookup uses ID 0 for a token missing from the vocabulary."}</p>}
      {type === "bpe" && graph && <BpeRule token={token} graph={graph} follow={child => move({ token: child, parent: path })} />}
    </div>
    {query !== null && sourceAvailable
      ? <OccurrenceSearch key={token.id} datasetId={tokeniser.dataset_id} dataset={dataset} query={query} />
      : <p className="section__note">{query !== null ? "The linked dataset is unavailable for text search." :
        !known ? (type === "word" ? "The unknown ID stands in for different tokens." : "The unknown ID stands in for different characters.") :
        partial ? "These bytes form only part of a character. Literal search needs complete text." :
        "Literal search needs a complete token of at most 200 characters."}</p>}
  </>;
}

export function TokeniserOrigin({ tokeniser, dataset, sourceAvailable, headingRef, selection, span, graph, token, pending,
  error, mismatch, onReload }: {
  tokeniser: TokeniserInfo;
  dataset: DatasetInfo | undefined;
  sourceAvailable: boolean;
  headingRef: Ref<HTMLHeadingElement>;
  selection: { pick: OriginPick; serial: number } | null;
  span: InputSpan | null;
  graph?: RuleIndex;
  token?: Token;
  pending: boolean;
  error: Error | null;
  mismatch: boolean;
  onReload: () => void;
}) {
  const title = useId();
  let body;
  if (mismatch) body = <div className="piece-origin__actions">
    <p role="alert">The saved tokeniser changed. Read this token again.</p>
    <Explained action="tokenisers.detail.reload">
      {control => <button {...control} type="button" className="button button--small" onClick={onReload}>Reload saved tokens</button>}
    </Explained>
  </div>;
  else if (!selection) body = <p className="section__note">Choose a token in the saved text, in Try it or in the vocabulary to see its saved ID here.</p>;
  else if (error) body = <ErrorState error={error} retry={onReload} />;
  else if (pending) body = <Loading label="Reading the saved token" />;
  else if (token) body = <PieceDetails key={selection.serial} tokeniser={tokeniser} dataset={dataset} sourceAvailable={sourceAvailable}
    pick={selection.pick} token={token} span={span} graph={graph} />;
  else body = <p role="status">This ID has no matching entry in the saved vocabulary.</p>;
  return <section className="section piece-origin" aria-labelledby={title}>
    <h2 className="section__title" tabIndex={-1} id={title} ref={headingRef}>Inspect a token</h2>
    {body}
  </section>;
}
