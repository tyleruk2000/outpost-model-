/**
 * Section 6, several prompts at once: from one record of `batched.batching`, for each batch
 * size, total tokens a second together and one after another (median and range of the kept
 * repetitions, compared by the lesson's rule), each reply's time to its first token at the
 * largest size, the wait between tokens together, the padding's shares, whether each reply
 * alone drew the same tokens as in the batch (the gap beside the largest score), and the
 * batch's path through `batched.py` as a process flow. The tables are the charts' twins.
 */
import { useState } from "react";
import { BarList } from "../../components/BarList";
import { Explained } from "../../components/ControlHelp";
import { formatCount, formatNumber, formatPercent } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { LineChart } from "../../components/LineChart";
import { ProcessFlow } from "../../components/processFlow/ProcessFlow";
import type { FlowNode } from "../../components/processFlow/types";
import { TableScroll } from "../../components/TableScroll";
import { VisualReading } from "../../components/VisualReading";
import { plannedBatch, recordedBatch } from "./batchFlow";
import type { BatchingResult, BatchSize, InferenceRecord } from "./inferenceApi";
import { timedSeries, tooFew, type Timed, wholeTokens } from "./timeSeries";
import { compareWords, gap, keptOnly, median, MIN_TO_COMPARE, ms, perSecond, spreadOf, spreadWords } from "./timings";

const formatMs = (value: number) => ms(value).replace(" ms", "");
const share = (value: number) => formatPercent(value, { digits: 1 });
/** Tokens a second: the lowest kept repetition is the slowest one. */
const RATE = { low: "lowest", high: "highest" };

/** Whether each reply alone drew the batch's tokens, and the gap beside the largest score, in words. Never "identical". */
export function batchSameWords(same: BatchSize["same"], size: number): string {
  const tokens = same.tokens_equal ? `Every reply written alone drew the same greedy token as in the batch at every step.`
    : `A reply written alone first drew a different token from the batch at step ${same.parted_at}.`;
  const { worst_gap: worst } = same;
  return `Batch of ${size}: ${tokens} The largest gap between a reply’s scores in the batch and alone, for the same token at the same step, was ${gap(worst.gap)}, at step ${worst.step}, where the largest score was ${formatNumber(worst.largest_logit, { digits: 3 })}.`;
}

/**
 * The lesson's rule on the two ways' measured time for one batch size, in words, naming first the
 * way that took longer. A batch of 1 has nothing to batch, but its two ways run different code
 * (the lesson's batched forward pass against the model's own), so it is compared like the rest.
 */
export function batchCompareWords(entry: BatchSize): string {
  const together = "writing them together", alone = "writing the replies one after another";
  const { ratio } = entry.comparison;
  const words = ratio !== null && ratio < 1
    ? compareWords(entry.alone.total_ms, entry.together.total_ms, { ...entry.comparison, ratio: 1 / ratio }, { slowerName: together, fasterName: "writing them one after another" })
    : compareWords(entry.together.total_ms, entry.alone.total_ms, entry.comparison, { slowerName: alone, fasterName: together });
  return entry.batch_size === 1
    ? `one prompt, so nothing is batched or padded, but the two ways run different code (the lesson’s batched forward pass, and the model’s own with the cache): ${words}`
    : words;
}

export function Batching({ record }: { record: InferenceRecord<BatchingResult> }) {
  const { result } = record;
  const sizes = result.summary.by_batch_size.map(entry => entry.batch_size);
  const largest = Math.max(...sizes);
  const [asked, setAsked] = useState<number | null>(null);
  const drawnSize = asked !== null && sizes.includes(asked) ? asked : largest;
  const kept = keptOnly(result.repetitions);
  const at = (size: number) => kept.filter(rep => rep.batch_size === size);
  const throughput = (way: "together" | "alone"): Timed[] => sizes.map(size => ({ x: size, values: at(size).map(rep => rep[way].tokens_per_second) }));
  const few = tooFew(throughput("together"));
  const firstToken = (way: "together" | "alone"): Timed[] => Array.from({ length: largest }, (_, reply) => ({ x: reply + 1, values: at(largest).map(rep => rep[way].first_token_ms[reply]!) }));
  const waits: Timed[] = sizes.map(size => ({ x: size, values: at(size).filter(rep => rep.together.step_wait_ms.length).map(rep => median(rep.together.step_wait_ms)) }));
  const drawn = recordedBatch(result, drawnSize, `Section 6’s record: the batch of ${drawnSize}`);
  const entryDrawn = result.summary.by_batch_size.find(entry => entry.batch_size === drawnSize)!;
  const { settings } = result;
  const detail = (node: FlowNode) => drawn?.details[node.id] ? <p>{drawn.details[node.id]}</p> : null;
  const repetitions = at(largest).length;
  return <div className="inside-part">
    <p>For each batch size the model wrote greedy replies to that many prompts, {settings.uneven_prompts ? `of lengths spread from a quarter of ${settings.prompt_length} tokens to all of it` : `each ${settings.prompt_length} tokens`}, with replies of {settings.uneven_replies ? `lengths spread from a quarter of ${settings.reply_length} tokens to all of it` : `${settings.reply_length} tokens each`}: together, as one <GlossaryTerm term="Static batching">static batch</GlossaryTerm> through the lesson’s own batched forward pass, and one after another, each alone with the <GlossaryTerm term="Key-value cache">key-value cache</GlossaryTerm>. The alone runs are fed the batch’s tokens, so the two compare the scores for the same text at every step.</p>
    {settings.uneven_replies && <p className="inside-caption">Lab GPTs write no end token, so the lesson ends each reply after its own number of tokens: it stands in for a model that writes one. The batch keeps computing a finished reply’s row until the longest ends.</p>}
    {few && <p role="note">This record kept fewer than {MIN_TO_COMPARE} repetitions of each batch size, so each repetition is drawn as a dot, with no range and no comparison.</p>}

    <h3>The batch’s path through the code</h3>
    <p>What the lab’s batched forward pass does that the model’s own cannot: rows of different lengths are padded on the left, each real token keeps the position it would have alone, and a <GlossaryTerm term="Padding">pad</GlossaryTerm> key is hidden from every query, so each reply reads exactly the keys it would read alone.</p>
    <Explained id="inference.batch.drawn">{control => <label className="inside-stepper">Batch drawn<select {...control} value={drawnSize} onChange={event => setAsked(Number(event.target.value))}>
      {sizes.map(size => <option key={size} value={size}>{size === 1 ? "1 prompt" : `${size} prompts`}</option>)}
    </select></label>}</Explained>
    <div className="inside-frame">
      <ProcessFlow label={`One batch of ${drawnSize} through batched.py, step by step`} record={drawn?.record ?? plannedBatch()} detail={detail} />
    </div>

    <div className="inside-charts">
      <div className="inside-part">
        <h3>Tokens a second, in total, against the batch size</h3>
        <LineChart series={[...timedSeries("Together", throughput("together"), 1, RATE), ...timedSeries("One after another", throughput("alone"), 2, RATE)]}
          xLabel="Prompts in the batch" yLabel="Tokens a second" formatX={wholeTokens} formatY={value => formatNumber(value, { significant: 3 })} />
      </div>
      <div className="inside-part">
        <h3>Milliseconds each person waits between tokens, together</h3>
        <LineChart series={timedSeries("Together, the median decode step", waits, 1)}
          xLabel="Prompts in the batch" yLabel="Milliseconds" formatX={wholeTokens} formatY={formatMs}
          emptyText="No decode steps: each reply is one token long." />
      </div>
    </div>
    <VisualReading what="Left: the tokens the replies keep over the measured time (each step’s forward pass and pick, summed), together and one after another. Right: the wait between two tokens of a reply in the batch, each repetition’s median over its decode steps."
      how={few ? "Each dot is one kept repetition." : "The solid line joins the medians; the faint dashed lines of the same colour are the lowest and highest kept repetition."}
      why="Together, one call serves every row, so the machine can write more tokens a second in total; each call is larger, so each person may wait longer between tokens."
      source={`This record’s ${formatCount(kept.length)} kept repetitions; the warm-ups are in the record and left out here.`}
      limits="Times on a shared computer include other work; read a difference only where the ranges do not overlap. The tokens counted are those the replies keep, not the row-steps computed after a reply ended." />
    <ul>
      {result.summary.by_batch_size.map(entry => <li key={entry.batch_size}>Batch of {entry.batch_size}: {batchCompareWords(entry)}.</li>)}
    </ul>

    <div className="inside-part">
      <h3>Each reply’s time to its first token, batch of {largest}</h3>
      <LineChart series={[...timedSeries("Together", firstToken("together"), 1), ...timedSeries("One after another", firstToken("alone"), 2)]}
        xLabel="Reply" yLabel="Milliseconds" formatX={wholeTokens} formatY={formatMs} />
    </div>
    <VisualReading what={`For each of the ${largest} replies, the measured time from the start until its first token.`}
      how={repetitions < MIN_TO_COMPARE ? "Each dot is one kept repetition." : "The solid line joins the medians; the faint dashed lines are the fastest and slowest kept repetition."}
      why="One after another, each reply waits for the ones before it; together every reply gets its first token from the one prefill."
      source="The kept repetitions of the largest batch."
      limits="Counted from the first forward call; the time a request would wait to join a batch is not part of this." />

    <h3>The padding, batch of {drawnSize}</h3>
    <BarList label={`Work no reply reads, batch of ${drawnSize}`} format={share} max={1} items={[
      { key: "prefill", label: "Pad positions in the prefill", value: entryDrawn.padding.prefill.share },
      { key: "decode", label: "Pad keys in the decode steps", value: entryDrawn.padding.decode.share },
      { key: "endings", label: "Row-steps after a reply ended", value: entryDrawn.padding.endings.share },
    ]} />
    <p className="inside-caption">Worked out from the lengths by the server: pad positions over all prompt positions, pad keys over every key the decode steps’ queries could see, and row-steps computed after their reply had ended over all row-steps. The batch drawn above chooses which size these are for.</p>

    <h3>Are together and alone the same?</h3>
    <ul>{result.summary.by_batch_size.map(entry => <li key={entry.batch_size}>{batchSameWords(entry.same, entry.batch_size)}</li>)}</ul>
    <p role="note">{record.meanings.same ?? ""} {record.meanings.tokens_equal ?? ""}</p>
    <p className="inside-caption">The lab writes static batches: every reply starts together and the batch runs until the longest ends. <GlossaryTerm term="Continuous batching">Continuous batching</GlossaryTerm>, where a new request joins as a finished one leaves, is not built here.</p>

    <TableScroll label="Section 6 by batch size">
      <table className="data-table teaching-table">
        <caption>Each batch size: the lengths, tokens a second both ways and the wait between tokens (median, and the range of the kept repetitions), the padding’s shares and the largest gap between the scores</caption>
        <thead><tr><th scope="col">Prompts</th><th scope="col">Prompt lengths</th><th scope="col">Reply lengths</th><th scope="col">Together</th><th scope="col">One after another</th><th scope="col">Wait between tokens, together</th><th scope="col">Pad positions, pad keys, row-steps after the end</th><th scope="col">Largest gap</th></tr></thead>
        <tbody>{result.summary.by_batch_size.map(entry => <tr key={entry.batch_size}>
          <th scope="row">{entry.batch_size}</th>
          <td className="inside-num">{entry.prompt_lengths.join(", ")}</td>
          <td className="inside-num">{entry.reply_lengths.join(", ")}</td>
          <td className="inside-num">{spreadOf(entry.together.tokens_per_second, perSecond)}</td>
          <td className="inside-num">{spreadOf(entry.alone.tokens_per_second, perSecond)}</td>
          <td className="inside-num">{spreadWords(entry.together.step_wait_ms)}</td>
          <td className="inside-num">{share(entry.padding.prefill.share)}, {share(entry.padding.decode.share)}, {share(entry.padding.endings.share)}</td>
          <td className="inside-num">{gap(entry.same.worst_gap.gap)}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
    <TableScroll label={`Section 6, first token per reply, batch of ${largest}`}>
      <table className="data-table teaching-table">
        <caption>Each reply of the batch of {largest}: its time to the first token, together and one after another (median, and the range of the kept repetitions)</caption>
        <thead><tr><th scope="col">Reply</th><th scope="col">Together</th><th scope="col">One after another</th></tr></thead>
        <tbody>{firstToken("together").map((point, index) => {
          const alone = firstToken("alone")[index]!;
          const words = (values: number[]) => spreadWords(values.length ? { median: median(values), min: Math.min(...values), max: Math.max(...values), count: values.length } : null);
          return <tr key={point.x}><th scope="row">{point.x}</th><td className="inside-num">{words(point.values)}</td><td className="inside-num">{words(alone.values)}</td></tr>;
        })}</tbody>
      </table>
    </TableScroll>
  </div>;
}
