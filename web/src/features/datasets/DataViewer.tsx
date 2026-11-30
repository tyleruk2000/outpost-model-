import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { api } from "../../api/client";
import type { TokeniserInfo } from "../../api/types";
import { charCount, formatCount } from "../../components/format";
import { ErrorState, Loading } from "../../components/StateViews";
import { TokenStrip, type TokenMark } from "../../components/TokenStrip";
import { encodeQuery } from "../tokenisers/queries";
import "./DataViewer.css";

type Split = "train" | "val";
type ViewerProps = { datasetId: string; tokeniser?: TokeniserInfo | undefined };
type Page = { text: string; start: number; next: string | null };

function PageTokens({ tokeniser, text }: { tokeniser: TokeniserInfo; text: string }) {
  const [requested, setRequested] = useState(false);
  const encoded = useQuery({ ...encodeQuery(tokeniser.id, text), enabled: requested, gcTime: 0 });
  const explanation = tokeniser.type === "bpe"
    ? "A page can start or end inside a word. Encoding this page separately can change the byte-pair pieces at its edges."
    : "This character tokeniser gives each character on the page one token id.";
  if (!requested) return <div>
    <p className="section__note">{explanation} The token count covers only this page.</p>
    <button className="button" type="button" onClick={() => setRequested(true)}>Tokenise this page</button>
  </div>;
  if (encoded.isPending) return <Loading label="Tokenising this page" />;
  if (encoded.isError) return <ErrorState error={encoded.error} retry={() => void encoded.refetch()} />;
  const { tokens, unknown } = encoded.data;
  const marks: Record<number, TokenMark> = {};
  for (const index of unknown) marks[index] = "unknown";
  return <div className="data-viewer__results">
    <h3>Token pieces</h3>
    <p aria-live="polite">{formatCount(tokens.length)} {tokens.length === 1 ? "token" : "tokens"} on this page
      {unknown.length > 0 && <> · {formatCount(unknown.length)} unknown</>}</p>
    <p className="section__note">Each box is one piece. {explanation}</p>
    <div className="data-viewer__pieces"><TokenStrip label="Token pieces on this page" tokens={tokens} marks={marks} /></div>
    <h3>Token ids in the same order</h3>
    <pre className="data-viewer__text" tabIndex={0} aria-label="Token ids on this page">{tokens.map(token => token.id).join(" ")}</pre>
  </div>;
}

function SplitPages({ datasetId, split, tokeniser }: ViewerProps & { split: Split }) {
  const [previous, setPrevious] = useState<string[]>([]);
  const cursor = previous.at(-1);
  const params = new URLSearchParams({ split });
  if (cursor) params.set("cursor", cursor);
  const page = useQuery({
    queryKey: ["datasets", datasetId, "data", split, cursor ?? ""],
    queryFn: ({ signal }) => api.get<Page>(`/api/datasets/${encodeURIComponent(datasetId)}/data?${params}`, { signal }),
    gcTime: 0, staleTime: 0, retry: false, refetchOnWindowFocus: false,
  });
  const name = split === "train" ? "training" : "validation";
  const data = page.data;
  return <>
    <div className="data-viewer__buttons">
      <button className="button button--small" type="button" disabled={!cursor}
        onClick={() => setPrevious(list => list.slice(0, -1))}>Previous page</button>
      <button className="button button--small" type="button" disabled={!data?.next || page.isError}
        onClick={() => { if (data?.next) setPrevious([...previous, data.next]); }}>Next page</button>
    </div>
    {page.isPending ? <Loading label="Reading the saved text" /> : page.isError ? <>
      <ErrorState error={page.error} retry={() => void page.refetch()} />
      {cursor && <button className="button button--small" onClick={() => setPrevious([])}>Back to first page</button>}
    </> : data && (data.text === "" ? <p role="status">The {name} split is empty.</p> : <>
      <p className="section__note" role="status">
        Characters {formatCount(data.start + 1)}–{formatCount(data.start + charCount(data.text))} of the {name} split.
        {data.next === null && <> End of the {name} split.</>}
      </p>
      <pre className="data-viewer__text" tabIndex={0} aria-label="Saved text on this page">{data.text}</pre>
      {tokeniser && <PageTokens key={`${tokeniser.id}/${data.start}/${data.text}`} tokeniser={tokeniser} text={data.text} />}
    </>)}
  </>;
}

export function DataViewer({ datasetId, tokeniser }: ViewerProps) {
  const [split, setSplit] = useState<Split>("train");
  return <section className="section data-viewer" aria-label="Saved dataset text">
    <h2 className="section__title">Saved dataset text</h2>
    <label className="field">
      <span className="field__label">Dataset split</span>
      <select className="field__input" value={split} onChange={event => setSplit(event.target.value as Split)}>
        <option value="train">Training</option><option value="val">Validation</option>
      </select>
    </label>
    <SplitPages key={`${datasetId}/${split}`} datasetId={datasetId} split={split} tokeniser={tokeniser} />
  </section>;
}

export function TokeniserDataViewer({ tokeniser }: { tokeniser: TokeniserInfo }) {
  const [open, setOpen] = useState(false);
  return <div>
    <button type="button" className="button" aria-expanded={open} onClick={() => setOpen(!open)}>
      {open ? "Close dataset viewer" : "View dataset as tokens"}
    </button>
    {open && <DataViewer datasetId={tokeniser.dataset_id} tokeniser={tokeniser} />}
  </div>;
}
