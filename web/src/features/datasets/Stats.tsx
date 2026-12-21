import { type ReactNode, useId, useMemo, useState } from "react";
import type { DatasetInfo, DatasetFile, DatasetStats, Histogram as HistogramData } from "../../api/types";
import { BarList } from "../../components/BarList";
import { formatCount } from "../../components/format";
import { Histogram } from "../../components/Histogram";
import { LineChart } from "../../components/LineChart";
import { TableScroll } from "../../components/TableScroll";
import { exactText } from "../../components/TokenStrip";
import { VisualReading } from "../../components/VisualReading";
import { DatasetSearch } from "./DatasetSearch";
import { heldBack } from "./queries";
import { CountsToTokeniser } from "./StatsTokenisers";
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

function Rows<T>({ title, description, headings, items, cells, empty }: {
  title: string; description: string; headings: string[]; items: T[]; cells: (item: T, i: number) => ReactNode[]; empty: string;
}) {
  const [offset, setOffset] = useState(0);
  const descriptionId = useId();
  const first = offset >= items.length ? 0 : offset;
  const last = Math.min(first + 50, items.length);
  return <section className="section">
    <h3 className="section__title">{title}</h3>
    {items.length ? <><p id={descriptionId} className="section__note">{description}</p><TableScroll label={title}>
      <table className="data-table" aria-label={title} aria-describedby={descriptionId}>
        <thead><tr>{headings.map(heading => <th scope="col" key={heading}>{heading}</th>)}</tr></thead>
        <tbody>{items.slice(first, last).map((item, i) =>
          <tr key={first + i}>{cells(item, first + i).map((cell, column) =>
            <td key={headings[column]} className={column === 0 ? "data-table__path" : undefined}>{cell}</td>)}</tr>)}</tbody>
      </table>
    </TableScroll></> : <p className="section__note">{empty}</p>}
    {items.length > 50 ? <div className="dataset-stats__pager">
      <button type="button" className="button" data-no-explain="paging" disabled={!first} onClick={() => setOffset(first - 50)}>Previous</button>
      <span role="status">{formatCount(first + 1)}–{formatCount(last)} of {formatCount(items.length)}</span>
      <button type="button" className="button" data-no-explain="paging" disabled={last === items.length} onClick={() => setOffset(last)}>Next</button>
    </div> : null}
  </section>;
}

function CommonPieces({ stats, words }: { stats: DatasetStats; words: boolean }) {
  const title = words ? "Commonest words" : "Commonest characters";
  const titleId = useId();
  const entries = words ? stats.top_words : stats.top_chars;
  const approximate = words && (stats.words_approximate || stats.word_fragments !== false);
  const unit = words ? "word forms" : "characters";
  const population = words ? stats.words : stats.chars;
  const highest = Math.max(0, ...entries.map(([, value]) => value));
  const leading = entries.filter(([, value]) => value === highest);
  const names = leading.slice(0, 3).map(([text]) => text === " " ? "Space" : exactText(text)).join(", ");
  const count = formatCount(highest);
  const reading = approximate ? count : `${count} of the ${formatCount(population)} counted ${words ? "words" : "characters"}`;
  const notice = leading.length > 1 ? `${names}${leading.length > 3 ? ` and ${formatCount(leading.length - 3)} more` : ""} tie for the largest displayed count, at ${reading} each.`
    : `${names} has the largest displayed count, at ${reading}.`;
  return <section className="section" aria-labelledby={titleId}>
    <h3 id={titleId} className="section__title">{title}</h3>
    {entries.length > 0 && <VisualReading
      what={`${formatCount(entries.length)} ${unit} with the highest recorded counts in the cleaned files before splitting.`}
      how="A bar counts occurrences of its label. Full width is the largest displayed count, and each number gives the count directly."
      why={words ? "See which words repeat in the prepared text before choosing what to train on." : "See which letters, spaces or punctuation the prepared text uses repeatedly."}
      notice={notice}
      source={words ? "The dataset’s saved counts combine upper and lower case. The counts include letters, digits and underscores, and can include internal apostrophes." : "The dataset’s saved character counts include spaces, punctuation and line breaks. The labels quote the characters and use escape sequences for some invisible characters."}
      limits={approximate ? "The recorded word counts can be incomplete or include fragments, so these bars give no exact share of all words." : "The table of counts shows the commonest entries. It does not locate occurrences or count the tokeniser’s tokens."} />}
    <BarList label={title} items={entries.map(([label, value]) => ({
      key: label, label: <span className="dataset-stats__word">{words ? label : exactText(label)}</span>, value,
    }))} format={formatCount} empty="No counts were recorded." />
  </section>;
}

function Frequencies({ stats }: { stats: DatasetStats }) {
  const rankTitle = useId();
  const ranks = stats.word_ranks ?? stats.top_words.map(([, count], i) => [i + 1, count] as const);
  const first = ranks[0];
  const last = ranks.at(-1);
  return <>
    {stats.words_approximate ? <p className="note">The lab ran out of room to count every distinct word. The word counts and ranks below use the words it kept. {stats.word_fragments === false ? "Their counts are lower bounds." : null}</p> : null}
    <section className="section" aria-labelledby={rankTitle}><h3 id={rankTitle} className="section__title">Word frequency against rank</h3>
      {first && last ? <>
        <VisualReading
          what="The word counts in the cleaned files, ordered from most to least frequent."
          how="Across is the position in that order, called rank. Up is the number of occurrences. Each dot is a recorded rank. Equal distances on either axis show equal ratios. Ranks between dots can be absent."
          why="Compare how often the commonest and less common words appear in the same prepared text."
          notice={`${formatCount(ranks.length)} ${stats.word_ranks ? "recorded ranks" : "ranks from the saved common-word list"}, ending at rank ${formatCount(last[0])}. The first measured count is ${formatCount(first[1])}, and the last is ${formatCount(last[1])}.`}
          source="The saved dataset ranks use counts before the training and validation split. When they are unavailable, the chart uses the saved common-word list."
          limits="The line joins recorded dots and gives no individual counts between them. The chart does not measure model knowledge." />
        <LineChart series={[{ name: "Occurrences", points: ranks.map(([x, y]) => ({ x, y })), dots: true }]}
          xLabel="Rank" yLabel="Occurrences" logX logY />
      </> : <p className="section__note">There are no counted words to plot.</p>}
    </section>
    <div className="explain-pair">
      <CommonPieces stats={stats} words />
      <CommonPieces stats={stats} words={false} />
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
  // A Hub split read row by row holds back whole rows, not each file's final tenth.
  const usesFinalTenth = rule?.unit === "document" && rule.validation_fraction === 0.1 && !rule.stored_split_rows && !rule.hub_unit;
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
    <Rows title="Sources" description="Each row names a source recorded during preparation. The share is that source’s portion of the prepared character count. These rows help trace the text back to its origins." items={sources} headings={["Source", "Files", "Characters", "Share of text"]}
      empty="Individual source counts were not recorded for this dataset."
      cells={(source, i) => [source.label, count(source.files), count(source.chars),
        shares.has(i) ? percent.format(shares.get(i)!) : "Not recorded"]} />
    <Rows title="Formats" description="Each row counts prepared characters by source file format. The share uses the whole prepared text count, so a small file type can still contribute a large share." items={stats?.by_format ?? []} headings={["Format", "Characters", "Share of text"]}
      empty="Format shares were not recorded for this dataset."
      cells={row => [row.format, count(row.chars), percent.format(row.share)]} />
    {stats ? <Frequencies stats={stats} /> : null}
    {stats ? <CountsToTokeniser dataset={dataset} stats={stats} /> : null}
    <section className="section">
      <h3 className="section__title">Line and file lengths</h3>
      <p className="section__note">These charts group cleaned text by length before splitting. Across is the length in characters. A taller bar means more lines or files in that range, scaled separately in each chart. Line lengths exclude the newline character. Use the ranges to see whether the preparation kept mostly short or long text.</p>
      <div className="explain-pair">
        <div><h4>Line lengths</h4>{stats?.line_lengths ? <Histogram label="Line lengths in characters" histogram={stats.line_lengths} />
          : <p className="section__note">Line lengths were not recorded for this dataset.</p>}</div>
        <div><h4>File lengths</h4>{fileSize ? <Histogram label="File lengths in characters" histogram={fileSize} colour={2} />
          : <p className="section__note">There are no file lengths to show.</p>}</div>
      </div>
    </section>
    <Rows title="Files" description={showFileSplits ? "Each row gives the prepared text length and its training and held-back portions for that file. Separators added between files are counted separately in the saved splits." : "Each row gives one prepared file and its character count. Per-file split counts require a verified split rule and totals."} items={files} headings={["File", "Source", "Format", "Characters", ...(showFileSplits ? ["Training", "Held back"] : [])]}
      empty="No files were recorded."
      cells={file => [file.path, file.source_chars && Object.keys(file.source_chars).length > 1 ? "Multiple sources" :
        sources[file.source ?? -1]?.label ?? dataset.source_dir ?? "Not recorded", file.format ?? "Not recorded", count(file.chars),
        ...(showFileSplits ? [count(file.chars - heldBack(file.chars)), count(heldBack(file.chars))] : [])]} />
    <p className="section__note">A small training set gives a model fewer examples of each word and phrase. It can learn repeated spelling and punctuation patterns, and may reproduce a passage word for word.</p>
    <Rows title="Skipped files" description="These files supplied no text to this dataset. The recorded reason helps explain why you cannot find their text in either split." items={skipped} headings={["File", "Reason", "Source"]} empty="No files were skipped."
      cells={file => [file.path, file.reason, sources[file.source ?? -1]?.label ?? dataset.source_dir ?? "Not recorded"]} />
  </div>;
}
