/** The choices and measurements saved with each source, including partial Hub splits and site visits. */
import { useState } from "react";
import type { DatasetInfo } from "../../api/types";
import { formatCount, formatDate } from "../../components/format";
import { TableScroll } from "../../components/TableScroll";
import { Link } from "react-router";
import { sourceDescription } from "../../api/datasetQueries";

type Source = NonNullable<DatasetInfo["sources"]>[number];
type Visits = NonNullable<Source["pages"]>;

function VisitedPages({ pages }: { pages: Visits }) {
  const [open, setOpen] = useState(false);
  const [limit, setLimit] = useState(25);
  return <details onToggle={(event) => setOpen(event.currentTarget.open)}>
    <summary>Visited pages ({formatCount(pages.length)})</summary>
    {open && <>
      <p className="section__note">Showing {formatCount(Math.min(limit, pages.length))} of {formatCount(pages.length)} recorded visits. Each row names a visited address and the saved result. Use the details to find a redirect, duplicate or reason text was left out.</p>
      <TableScroll label="Visited pages">
        <table className="data-table">
          <caption className="visually-hidden">Site visits</caption>
          <thead><tr><th scope="col">Web address</th><th scope="col">Result</th><th scope="col">Details</th></tr></thead>
          <tbody>{pages.slice(0, limit).map((page) => <tr key={page.url}>
            <th scope="row">{page.url}{page.final_url && page.final_url !== page.url && <div>Final address {page.final_url}</div>}</th>
            <td>{page.status}</td><td>{page.reason ?? (page.duplicate_of ? <>Same text as {page.duplicate_of}</> : "—")}</td>
          </tr>)}</tbody>
        </table>
      </TableScroll>
      {limit < pages.length && <button type="button" className="button" data-no-explain="paging" onClick={() => setLimit(limit + 25)}>Show more pages</button>}
    </>}
  </details>;
}

function SourceFacts({ source }: { source: Source }) {
  // Imported manifests carry historical fields whose values may be missing or malformed.
  const receipt = source.type === "outpost_mcp" ? source : undefined;
  const text = (value: unknown) => typeof value === "string" ? value : undefined;
  const captured = text(receipt?.captured_at);
  const facts = [
    ["Hub dataset", source.hub_id], ["Previously named", source.renamed_from], ["Revision", source.revision],
    ["Configuration", source.config], ["Split", source.split], ["Columns", source.columns?.join(", ")],
    ["Rows taken", source.taken], ["Licence", source.licence], ["Origin", source.origin],
    ["Address", source.url], ["Final address", source.final_url !== source.url && source.final_url],
    ["Fetched", source.fetched_at && formatDate(source.fetched_at)], ["Content type", source.content_type],
    ["Bytes", source.bytes != null ? formatCount(source.bytes) : null], ["Folder or archive", source.path],
    ["Extra extensions", source.extensions?.join(", ")], ["Text column", source.text_column], ["Starting address", source.start_url],
    ["Path prefix", source.path_prefix], ["Page limit", source.max_pages], ["Notes export", source.notes_export],
    ["Title prefix", source.title_prefix], ["Article limit", source.article_count], ["Titles", source.titles?.join(", ")],
    ["Outpost endpoint", text(receipt?.endpoint)], ["Passage number", typeof receipt?.passage_id === "number" && receipt.passage_id],
    ["Returned heading", text(receipt?.heading)], ["Captured", captured && formatDate(captured)],
    ["Raw reply SHA-256", text(receipt?.sha256)],
    ["Imported from", source.imported_from], ["Uploaded ZIP", text(source.archive_name)], ["File inside ZIP", text(source.archive_path)],
  ] as const;
  return <>
    <dl className="dataset-origin__facts">
      {facts.map(([label, value]) => value != null && value !== false && value !== "" &&
        <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
    </dl>
    {source.storage_mode && <p className="note">{source.storage_mode === "copy"
      ? "The lab copied the originals into this dataset. You can use its prepared passages after disconnecting the source drive."
      : "The originals stay on their registered drive. The lab keeps its prepared passages and source record in the data folder."}</p>}
    {source.note && <p className="note">{source.note}</p>}
    {source.download_id && <Link to={`/downloads/${encodeURIComponent(source.download_id)}`}>See the download</Link>}
    {source.pages && <VisitedPages pages={source.pages} />}
  </>;
}

const labels: Record<string, string> = {
  folder: "Folder", upload: "Uploaded file", sample: "Built-in sample", text: "Pasted text", url: "Web address",
  public: "Public text", hub: "Hugging Face", site: "Website", zim: "ZIM archive", outpost: "Outpost library", outpost_mcp: "Outpost passage", export: "Exported dataset",
};

export function DatasetOrigins({ dataset }: { dataset: DatasetInfo }) {
  const sources = dataset.sources ?? [];
  return <section className="section" aria-labelledby="origins-title">
    <h2 className="section__title" id="origins-title">Sources</h2>
    {sources.length === 0 ? <p>{sourceDescription(dataset)}</p> :
      <><p className="section__note">Each card names one source the lab was asked to read. The counts are the files and characters recorded for that source. The remaining fields help you find the version or file used again.</p><ol className="dataset-origins">{sources.map((source, i) =>
        <li key={i}>
          <h3>{source.label}</h3>
          <p className="section__note">{labels[source.type] ?? source.type} · {formatCount(source.files)} {source.files === 1 ? "file" : "files"} · {formatCount(source.chars)} characters</p>
          <SourceFacts source={source} />
        </li>)}</ol></>}
  </section>;
}
