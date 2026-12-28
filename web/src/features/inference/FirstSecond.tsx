/**
 * Section 2, the first token and the second: from one record of `cache_lab.first_and_second`,
 * at each prompt length the positions each step computed, the first and second step's forward
 * times both ways (median and range of the kept repetitions, warm-ups left out), the worked-out
 * multiply-adds, the verdict on the second step by the lesson's rule, and the straight line
 * through the uncached first step's medians. The table under the charts is their twin.
 */
import { formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { LineChart } from "../../components/LineChart";
import { TableScroll } from "../../components/TableScroll";
import { VisualReading } from "../../components/VisualReading";
import type { FirstSecondResult, InferenceRecord } from "./inferenceApi";
import { timedSeries, tooFew, type Timed, wholeTokens } from "./timeSeries";
import { compareWords, keptOnly, ms, spreadWords } from "./timings";

const formatY = (value: number) => ms(value).replace(" ms", "");

/**
 * The straight line through the uncached first step's medians, in words. On a busy machine
 * the medians can fall as the prompt grows; then the line's slope or its value at 0 is not a
 * cost, and the page says so instead of printing a negative time.
 */
export function fitWords(fit: { fixed: number; per_position: number }): string {
  const line = "Worked out from the measured points: a straight line through the uncached first step’s medians";
  if (fit.per_position <= 0) return `${line} does not rise with the prompt length on this run (its slope is ${ms(fit.per_position)} a position), so no cost per position can be read from these times: the other work on the computer moved them more than the prompt did.`;
  if (fit.fixed <= 0) return `${line} gives ${ms(fit.per_position)} for each more position; its value at no positions, ${ms(fit.fixed)}, is not a time, so no fixed cost of a step can be read from these times.`;
  return `${line} gives ${ms(fit.fixed)} a step whatever its length (the fixed cost of a step on this machine: Python and the many small operations of a forward pass) and ${ms(fit.per_position)} for each more position.`;
}

export function FirstSecond({ record }: { record: InferenceRecord<FirstSecondResult> }) {
  const { result } = record;
  const kept = keptOnly(result.rows);
  const at = (length: number, cache: boolean, step: number): Timed => ({
    x: length, values: kept.filter(row => row.length === length && row.cache === cache).map(row => row.forward_ms[step]!),
  });
  const lengths = result.lengths;
  const row = (length: number, cache: boolean) => result.rows.find(entry => entry.length === length && entry.cache === cache);
  const first = [...timedSeries("With the cache", lengths.map(length => at(length, true, 0)), 1),
    ...timedSeries("Without the cache", lengths.map(length => at(length, false, 0)), 2)];
  const second = [...timedSeries("With the cache", lengths.map(length => at(length, true, 1)), 1),
    ...timedSeries("Without the cache", lengths.map(length => at(length, false, 1)), 2)];
  const few = tooFew(lengths.map(length => at(length, true, 0)));
  const fit = result.summary.fit;
  const longest = result.summary.by_length.at(-1);
  return <div className="inside-part">
    <p>At each prompt length the model wrote two tokens <GlossaryTerm term="Greedy">greedily</GlossaryTerm>, with the <GlossaryTerm term="Key-value cache">key-value cache</GlossaryTerm> and without it, the two ways taking turns. The first step is the <GlossaryTerm term="Prefill">prefill</GlossaryTerm>: it computes every prompt position either way. The second is a <GlossaryTerm term="Decode step">decode step</GlossaryTerm>: with the cache it computes one position; without it, every position again and one more.</p>
    {few && <p role="note">This record kept fewer than 3 repetitions at each length, so each repetition is drawn as a dot, with no range and no comparison.</p>}
    <div className="inside-charts">
      <div className="inside-part">
        <h3>The first step’s forward time against the prompt length</h3>
        <LineChart series={first} xLabel="Prompt length (tokens)" yLabel="Milliseconds" formatX={wholeTokens} formatY={formatY} />
      </div>
      <div className="inside-part">
        <h3>The second step’s forward time against the prompt length</h3>
        <LineChart series={second} xLabel="Prompt length (tokens)" yLabel="Milliseconds" formatX={wholeTokens} formatY={formatY} />
      </div>
    </div>
    <VisualReading what="Each step’s forward time, from just before the model call to the last position’s scores on the processor, at each prompt length."
      how={few ? "Each dot is one kept repetition." : "The solid line joins the medians; the two faint dashed lines of the same colour are the fastest and slowest kept repetition, so the gap between them is the range."}
      why="With the cache the second step should barely grow with the prompt; without it both steps grow."
      source={`This record’s ${formatCount(kept.length)} kept runs; the warm-ups are in the record and left out here.`}
      limits="Times on a shared computer include other work; read a difference only where the ranges do not overlap." />
    <ul>
      {result.summary.by_length.map(entry => <li key={entry.length}>At {entry.length} tokens, the second step: {compareWords(entry.second_cached, entry.second_uncached, entry.second_step, { slowerName: "without the cache it", fasterName: "with it" })}.</li>)}
    </ul>
    {fit && few && <p>No straight line is fitted: with fewer than 3 kept repetitions at each length a median is one or two runs, too few to read a fixed cost or a cost per position from.</p>}
    {fit && !few && <p>{fitWords(fit)}{longest?.second_cached && fit.per_position > 0 && fit.fixed > 0 ? ` The cached second step at ${longest.length} tokens took ${spreadWords(longest.second_cached)}, beside the line’s ${ms(fit.fixed + fit.per_position)} for one position.` : ""}</p>}
    <TableScroll label="Section 2 by prompt length">
      <table className="data-table teaching-table">
        <caption>Positions computed, multiply-adds worked out from the shapes, and forward times at each prompt length (median, and the range of the kept repetitions)</caption>
        <thead><tr><th scope="col">Prompt length</th><th scope="col">Way</th><th scope="col">Positions computed, first and second step</th><th scope="col">Multiply-adds, worked out, first and second step</th><th scope="col">First step</th><th scope="col">Second step</th></tr></thead>
        <tbody>{result.summary.by_length.flatMap(entry => ([true, false] as const).map(cache => {
          const measured = row(entry.length, cache);
          return <tr key={`${entry.length}-${cache}`}>
            <th scope="row">{entry.length}</th>
            <td>{cache ? "With the cache" : "Without the cache"}</td>
            <td className="inside-num">{measured?.positions.join(" and ") ?? "—"}</td>
            <td className="inside-num">{measured?.multiply_adds.map(formatCount).join(" and ") ?? "—"}</td>
            <td className="inside-num">{spreadWords(cache ? entry.first_cached : entry.first_uncached)}</td>
            <td className="inside-num">{spreadWords(cache ? entry.second_cached : entry.second_uncached)}</td>
          </tr>;
        }))}</tbody>
      </table>
    </TableScroll>
  </div>;
}
