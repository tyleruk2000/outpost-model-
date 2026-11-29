import { type ReactNode, useMemo, useState } from "react";
import type { DatasetInfo, DatasetFile, DatasetStats, Histogram as HistogramData } from "../../api/types";
import { BarList } from "../../components/BarList";
import { formatCount } from "../../components/format";
import { Histogram } from "../../components/Histogram";
import { LineChart } from "../../components/LineChart";
import { TableScroll } from "../../components/TableScroll";
import { exactText } from "../../components/TokenStrip";
import { DatasetSearch } from "./DatasetSearch";
import { heldBack } from "./queries";
import "./stats.css";

const percent = new Intl.NumberFormat("en-GB", { style: "percent", maximumFractionDigits: 2 });

/** File sizes use the same equal-width buckets as the recorded line lengths. */
function fileLengths(files: DatasetFile[]): HistogramData | null {
  if (!files.length) return null;
  let min = Infinity, max = -Infinity;
  for (const { chars } of files) {
    min = Math.min(min, chars);
    max = Math.max(max, chars);
  }
  if (min === max) return { min, max, counts: [files.length] };
  const bins = Math.min(16, max - min + 1);
  const counts = Array<number>(bins).fill(0);
  for (const { chars } of files) {
    const bin = Math.min(bins - 1, Math.floor((chars - min) * bins / (max - min)));
    counts[bin] = (counts[bin] ?? 0) + 1;
  }
  return { min, max, counts };
}

function Rows<T>({ title, headings, items, cells, empty }: {
  title: string; headings: string[]; items: T[]; cells: (item: T, i: number) => ReactNode[]; empty: string;
}) {
  const [offset, setOffset] = useState(0);
  const first = offset >= items.length ? 0 : offset;
  const last = Math.min(first + 50, items.length);
  return <section className="section">
    <h3 className="section__title">{title}</h3>
    {items.length ? <TableScroll label={title}>
      <table className="data-table" aria-label={title}>
        <thead><tr>{headings.map(heading => <th scope="col" key={heading}>{heading}</th>)}</tr></thead>
        <tbody>{items.slice(first, last).map((item, i) =>
          <tr key={first + i}>{cells(item, first + i).map((cell, column) =>
            <td key={headings[column]} className={column === 0 ? "data-table__path" : undefined}>{cell}</td>)}</tr>)}</tbody>
      </table>
    </TableScroll> : <p className="section__note">{empty}</p>}
    {items.length > 50 ? <div className="dataset-stats__pager">
      <button type="button" className="button" disabled={!first} onClick={() => setOffset(first - 50)}>Previous</button>
      <span role="status">{formatCount(first + 1)}–{formatCount(last)} of {formatCount(items.length)}</span>
      <button type="button" className="button" disabled={last === items.length} onClick={() => setOffset(last)}>Next</button>
    </div> : null}
  </section>;
}

function Frequencies({ stats }: { stats: DatasetStats }) {
  const ranks = stats.word_ranks ?? stats.top_words.map(([, count], i) => [i + 1, count] as const);
  return <>
    {stats.words_approximate ? <p className="note">The lab ran out of room to count every distinct word. The word counts and ranks below use the words it kept. {stats.word_fragments === false ? "Their counts are lower bounds." : null}</p> : null}
    <section className="section"><h3 className="section__title">Word frequency against rank</h3>
      {ranks.length ? <>
        <p className="section__note">In this Zipf plot, rank one is the most frequent word. Both axes are logarithmic, so equal distances show equal ratios.
          {" "}{stats.word_ranks ? `The curve shows ${formatCount(ranks.length)} measured ranks, ending at rank ${formatCount(ranks.at(-1)![0])}.` :
            `Only the first ${formatCount(ranks.length)} ranks were recorded.`}</p>
        <LineChart series={[{ name: "Occurrences", points: ranks.map(([x, y]) => ({ x, y })), dots: true }]}
          xLabel="Rank" yLabel="Occurrences" logX logY />
      </> : <p className="section__note">There are no counted words to plot.</p>}
    </section>
    <div className="explain-pair">
      {([["Commonest words", stats.top_words], ["Commonest characters", stats.top_chars]] as const).map(([title, entries]) => (
        <section className="section" key={title}><h3 className="section__title">{title}</h3>
          <BarList label={title} items={entries.map(([label, value]) => ({
            key: label, label: <span className="dataset-stats__word">{title === "Commonest characters" ? exactText(label) : label}</span>, value,
          }))} format={formatCount} empty="No counts were recorded." />
        </section>
      ))}
    </div>
  </>;
}

function count(value: number) {
  return <span className="num">{formatCount(value)}</span>;
}

export function Stats({ dataset }: { dataset: DatasetInfo }) {
  const { stats, files, skipped, sources = [] } = dataset;
  const fileSize = useMemo(() => fileLengths(files), [files]);
  const recordedChars = stats?.chars ?? (files.length || (dataset.train_chars === 0 && dataset.val_chars === 0)
    ? files.reduce((sum, file) => sum + file.chars, 0) : null);
  const shares = new Map(stats?.by_source?.map(row => [row.source, row.share]));
  // Historic conversions and imports can preserve split rows whose original
  // file boundaries cannot be recovered. Check the totals before using the rule.
  const joins = Math.max(0, files.length - 1) * 2;
  const expectedVal = files.reduce((sum, file) => sum + heldBack(file.chars), joins);
  const expectedTrain = files.reduce((sum, file) => sum + file.chars - heldBack(file.chars), joins);
  const rule = dataset.split_rule;
  const usesFinalTenth = rule?.unit === "document" && rule.validation_fraction === 0.1 && !rule.stored_split_rows;
  const showFileSplits = usesFinalTenth && !dataset.converted &&
    expectedVal === dataset.val_chars && expectedTrain === dataset.train_chars;
  return <div className="dataset-stats">
    <section className="section">
      <h2 className="section__title">Text statistics</h2>
      <dl className="facts">
        <div><dt>Characters</dt><dd className="num">{recordedChars === null ? "Not recorded" : formatCount(recordedChars)}</dd></div>
        {stats && ([["Words", stats.words], ["Lines", stats.lines], ["Distinct characters", stats.distinct_chars]] as const)
          .map(([name, value]) => <div key={name}><dt>{name}</dt><dd className="num">{formatCount(value)}</dd></div>)}
      </dl>
      <p className="section__note">{stats
        ? "Counts cover the cleaned files before they were split. A word is a run of letters, digits or underscores and can include an apostrophe. The word count ignores case."
        : "Word, line and distinct character counts were not recorded for this dataset."}</p>
    </section>
    {stats && stats.word_fragments === undefined ? <p className="section__note">This older dataset did not record whether long words were counted in pieces.</p> : null}
    {stats?.word_fragments ? <p className="note">The lab cut a long run of characters when it reached its reading limit. The word total, word counts and ranks may include fragments of the same word.</p> : null}
    <DatasetSearch key={dataset.id} id={dataset.id} />
    <Rows title="Sources" items={sources} headings={["Source", "Files", "Characters", "Share of text"]}
      empty="Individual source counts were not recorded for this dataset."
      cells={(source, i) => [source.label, count(source.files), count(source.chars),
        shares.has(i) ? percent.format(shares.get(i)!) : "Not recorded"]} />
    <Rows title="Formats" items={stats?.by_format ?? []} headings={["Format", "Characters", "Share of text"]}
      empty="Format shares were not recorded for this dataset."
      cells={row => [row.format, count(row.chars), percent.format(row.share)]} />
    {stats ? <Frequencies stats={stats} /> : null}
    <section className="section">
      <h3 className="section__title">Line and file lengths</h3>
      <p className="section__note">Length is measured in characters. Each bar counts lengths within its range. Line lengths exclude the newline character.</p>
      <div className="explain-pair">
        <div><h4>Line lengths</h4>{stats?.line_lengths ? <Histogram label="Line lengths in characters" histogram={stats.line_lengths} />
          : <p className="section__note">Line lengths were not recorded for this dataset.</p>}</div>
        <div><h4>File lengths</h4>{fileSize ? <Histogram label="File lengths in characters" histogram={fileSize} colour={2} />
          : <p className="section__note">There are no file lengths to show.</p>}</div>
      </div>
    </section>
    <Rows title="Files" items={files} headings={["File", "Source", "Format", "Characters", ...(showFileSplits ? ["Training", "Held back"] : [])]}
      empty="No files were recorded."
      cells={file => [file.path, file.source_chars && Object.keys(file.source_chars).length > 1 ? "Multiple sources" :
        sources[file.source ?? -1]?.label ?? dataset.source_dir ?? "Not recorded", file.format ?? "Not recorded", count(file.chars),
        ...(showFileSplits ? [count(file.chars - heldBack(file.chars)), count(heldBack(file.chars))] : [])]} />
    <p className="section__note">A small training set gives a model fewer examples of each word and phrase. It can learn repeated spelling and punctuation patterns, and may reproduce a passage word for word.</p>
    <Rows title="Skipped files" items={skipped} headings={["File", "Reason", "Source"]} empty="No files were skipped."
      cells={file => [file.path, file.reason, sources[file.source ?? -1]?.label ?? dataset.source_dir ?? "Not recorded"]} />
  </div>;
}
