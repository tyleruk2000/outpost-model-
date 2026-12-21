import { queryOptions, useQuery } from "@tanstack/react-query";
import { useId } from "react";
import { Link } from "react-router";
import { api } from "../../api/client";
import { ExplainPanel } from "../../components/ExplainPanel";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import "./one-format.css";

type Row = { text: string | null; text_cut: boolean; source: number; doc: string; doc_index: number; position: number; chars: number };
export type OneFormatAnswer = {
  columns: { name: string; type: string }[];
  same_columns: boolean;
  datasets: { id: string; name: string; private: boolean; file: string; rows: number; bytes: number | null;
    sources: { index: number; type: string; label: string; row: Row | null }[] }[];
};

export const oneFormatQuery = queryOptions({
  queryKey: ["datasets", "one-format"],
  queryFn: ({ signal }) => api.get<OneFormatAnswer>("/api/datasets/one-format", { signal }),
});

/** What each source type is, in plain words, for the "came from" column. */
const SOURCE_WORDS: Record<string, string> = {
  text: "pasted text", sample: "the built-in sample", upload: "an uploaded file", folder: "a folder on this computer",
  url: "a web address", site: "website pages", public: "a public text", hub: "a Hugging Face dataset",
  outpost: "Outpost's data folder", outpost_mcp: "a running Outpost", export: "an exported dataset", zim: "a ZIM archive",
};

/** What each saved column holds (records.py). */
const COLUMN_WORDS: Record<string, string> = {
  text: "the passage itself",
  source: "which of the dataset's sources it came from, counting from 0",
  doc: "the file, page or Hub split it came from",
  doc_index: "that document's place among the documents in this file's split, from 0 (each row of a Hub split read row by row counts as one)",
  position: "where the passage starts in that document, in characters, from 0",
  chars: "how many characters the passage has",
};

/** The most of a row's text shown in the side-by-side table; the dataset link opens the rest. */
const SHOWN_CHARS = 120;

const STEPS: [string, string][] = [
  ["Source", "Where the text is now: a file, a page, a Hub dataset, your notes."],
  ["Reader", "Turns that format into plain text: HTML without its markup, one column of a table, a PDF's text layer."],
  ["Cleaning", "The steps you chose, if any, such as removing repeated passages."],
  ["Row", "One passage in six fixed columns, whatever the source was."],
  ["Parquet file", "Rows saved together, training and validation in separate files."],
  ["Token file", "The text as numbered tokens, made once per tokeniser."],
  ["Training batch", "Windows of those numbers, read many times while the model learns."],
];

/** Datasets → One format: why every source is converted into the same row before training,
 * shown with one real saved row from each source of the person's own datasets. */
export function OneFormat() {
  const answer = useQuery(oneFormatQuery);
  const flowId = useId();
  let content;
  if (answer.isPending) content = <Loading label="Reading saved rows" />;
  else if (answer.isError) content = <ErrorState error={answer.error} retry={() => void answer.refetch()} />;
  else if (!answer.data.datasets.length) content = <Empty title="No saved rows yet"
    hint="This lesson reads one row from each source of your own datasets. Make a dataset first: the built-in sample needs nothing downloaded."
    action={<Link className="button" to="/datasets">Back to datasets</Link>} />;
  else content = <Rows answer={answer.data} />;
  return <Page title="One format for every source" lede="Every source, from a pasted note to a Hugging Face dataset, becomes the same kind of row before training.">
    <p><Link to="/datasets">Back to datasets</Link></p>
    <section className="panel one-format__idea" aria-labelledby={flowId}>
      <h2 id={flowId}>The idea</h2>
      <p>A web page, a book, a table and your notes all look different on disk. Before training, the lab turns each one
        into plain text, and then into rows with the same six columns. After the reader, one piece of code cleans, splits,
        saves, tokenises and loads all of them, and nothing downstream needs to know where a passage came from: the row says so itself. A fixed list of
        columns and their types is called a <GlossaryTerm term="Schema">schema</GlossaryTerm>.</p>
      <ol className="one-format__flow" aria-label="From a source to a training batch">
        {STEPS.map(([name, what], index) => <li key={name} className={index === 3 ? "one-format__step one-format__step--row" : "one-format__step"}>
          <strong>{name}</strong><span>{what}</span></li>)}
      </ol>
    </section>
    {content}
    <section className="panel one-format__practice" aria-labelledby={`${flowId}-practice`}>
      <h2 id={`${flowId}-practice`}>How real pipelines do it, and where the lab is smaller</h2>
      <p>The Hugging Face <code>datasets</code> library can stream a dataset larger than the free disk space, from Parquet or
        JSON lines files, and from Parquet it can load only the columns it asks for (Hugging Face, “Stream”, huggingface.co/docs/datasets/stream).
        Apache describes Parquet as “an open source, column-oriented data file format designed for efficient data storage and
        retrieval” (parquet.apache.org/docs/overview). The RefinedWeb paper (Penedo and others, 2023, arXiv 2306.01116)
        reports that “properly filtered and deduplicated web data alone can lead to powerful models” and released 600 billion
        tokens of it: filtering and removing duplicates at that size is done over text already gathered into one form.</p>
      <p>The lab works on one computer, on gigabytes at most, with one process reading. PyTorch&apos;s <code>DataLoader</code> can
        instead start several worker processes (<code>num_workers</code>), each loading batches in advance
        (<code>prefetch_factor</code>, “Number of batches loaded in advance by each worker”, docs.pytorch.org/docs/stable/data.html),
        so storage is read while the processor computes. The lab does neither. A training split of 16 MiB or less is read
        into memory before the first step; a larger one is memory-mapped, so its batches are read from the drive inside the
        training loop, and a slow drive then shows up as time spent preparing batches. See{" "}
        <Link to="/train/experiments">Local disk against the NAS</Link> to measure that on your own folders.</p>
    </section>
    <ExplainPanel topic="data_formats" />
    <ExplainPanel topic="parquet" />
  </Page>;
}

function Rows({ answer }: { answer: OneFormatAnswer }) {
  const first = answer.datasets.flatMap(dataset => dataset.sources.filter(source => source.row).map(source => ({ dataset, source })));
  const example = first.find(item => item.source.row?.text) ?? first[0];
  const kinds = new Set(first.map(item => item.source.type));
  return <>
    <section className="panel" aria-labelledby="one-format-columns">
      <h2 id="one-format-columns">The six columns, read from your files</h2>
      <p>These are the columns of {answer.datasets[0]?.name}&apos;s training file, as Parquet stores them.{" "}
        {answer.same_columns ? `All ${answer.datasets.length} datasets shown have exactly these columns and types.`
          : "Not every dataset shown has the same columns: one was made by an older version of the lab."}</p>
      <TableScroll label="Columns of a saved row">
        <table className="data-table"><caption>Columns of a saved row</caption>
          <thead><tr><th scope="col">Column</th><th scope="col">Type</th><th scope="col">What it holds</th></tr></thead>
          <tbody>{answer.columns.map(column => <tr key={column.name}><th scope="row"><code>{column.name}</code></th>
            <td><code>{column.type}</code></td><td>{COLUMN_WORDS[column.name] ?? "Not described by the lab."}</td></tr>)}</tbody>
        </table>
      </TableScroll>
    </section>
    {example?.source.row && <section className="panel" aria-labelledby="one-format-example">
      <h2 id="one-format-example">Worked example: one row</h2>
      <p>From <strong>{example.dataset.name}</strong>, source {example.source.index} ({SOURCE_WORDS[example.source.type] ?? example.source.type},{" "}
        <span className="one-format__mono">{example.source.label}</span>). Its first saved training row starts at character{" "}
        {example.source.row.position.toLocaleString("en-GB")} of document {example.source.row.doc_index}{" "}
        (<span className="one-format__mono">{example.source.row.doc}</span>) and is {example.source.row.chars.toLocaleString("en-GB")} characters long.
        This is the training file, so it holds the first nine tenths of each document; the last tenth is in the validation file.
        A Hub split whose rows are documents is the exception: its training file holds whole rows, and its last rows are in the validation file.</p>
      {example.source.row.text && <blockquote className="one-format__text">{example.source.row.text}{example.source.row.text_cut ? "…" : ""}</blockquote>}
    </section>}
    <section className="panel" aria-labelledby="one-format-rows">
      <h2 id="one-format-rows">One row from each source</h2>
      <p>{first.length.toLocaleString("en-GB")} {first.length === 1 ? "row" : "rows"} from {kinds.size} {kinds.size === 1 ? "kind" : "kinds"} of source, each the first row its source gave in the
        dataset&apos;s training file. The columns are the same for every one. Only the values differ. Long passages are cut
        here after {SHOWN_CHARS} characters; open a dataset to read the rest.</p>
      <TableScroll label="One saved row per source">
        <table className="data-table one-format__rows"><caption>One saved row per source</caption>
          <thead><tr><th scope="col">Dataset</th><th scope="col">Came from</th><th scope="col">text</th><th scope="col" className="data-table__num">source</th>
            <th scope="col">doc</th><th scope="col" className="data-table__num">doc_index</th><th scope="col" className="data-table__num">position</th>
            <th scope="col" className="data-table__num">chars</th></tr></thead>
          <tbody>{first.map(({ dataset, source }) => { const row = source.row!; return <tr key={`${dataset.id}-${source.index}`}>
            <th scope="row"><Link to={`/datasets/${dataset.id}`}>{dataset.name}</Link></th>
            <td>{SOURCE_WORDS[source.type] ?? source.type}</td>
            <td className="one-format__cell">{row.text === null ? "Hidden: this dataset is marked private." : row.text.length > SHOWN_CHARS ? `${row.text.slice(0, SHOWN_CHARS)}…` : `${row.text}${row.text_cut ? "…" : ""}`}</td>
            <td className="data-table__num">{row.source}</td><td className="one-format__mono">{row.doc}</td>
            <td className="data-table__num">{row.doc_index}</td><td className="data-table__num">{row.position.toLocaleString("en-GB")}</td>
            <td className="data-table__num">{row.chars.toLocaleString("en-GB")}</td></tr>; })}</tbody>
        </table>
      </TableScroll>
      {answer.datasets.some(dataset => dataset.sources.some(source => !source.row)) &&
        <p className="section__note">A source with no row here gave no training text in the rows read (for example, a very short document is all validation).</p>}
    </section>
  </>;
}
