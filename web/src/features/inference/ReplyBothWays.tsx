/**
 * Sections 3 and 4, from one record of `cache_lab.reply_both_ways`: every step of one reply's
 * forward time both ways against its position (median and range of the kept repetitions), the
 * two totals by the lesson's rule, whether the two ways computed the same numbers (the gap
 * beside the largest score, the tokens, where they parted), and what the cache held.
 */
import { Link } from "react-router";
import { BarList } from "../../components/BarList";
import { formatBytes, formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { LineChart } from "../../components/LineChart";
import { TableScroll } from "../../components/TableScroll";
import { VisualReading } from "../../components/VisualReading";
import type { InferenceRecord, ReplyResult } from "./inferenceApi";
import { timedSeries, tooFew, wholeTokens } from "./timeSeries";
import { bytesWords, compareWords, gap, keptOnly, overlapVerdict, sameWords, spread, spreadWords, stepTimes } from "./timings";

const formatY = (value: number) => (value < 1 ? value.toFixed(3) : value < 10 ? value.toFixed(2) : value.toFixed(1));

export function ReplyBothWays({ record, tokenText }: { record: InferenceRecord<ReplyResult>; tokenText: (id: number) => string }) {
  const { result } = record;
  const P = result.prompt.length;
  const cached = stepTimes(result.repetitions, true), uncached = stepTimes(result.repetitions, false);
  const points = (times: number[][]) => times.map((values, index) => ({ x: P + index, values }));
  const series = [...timedSeries("Without the cache", points(uncached), 2), ...timedSeries("With the cache", points(cached), 1)];
  const few = tooFew(points(cached));
  const kept = keptOnly(result.repetitions);
  const totals = (cache: boolean) => kept.filter(rep => rep.cache === cache).map(rep => rep.total_ms);
  const totalCached = spread(totals(true)), totalUncached = spread(totals(false));
  const totalVerdict = totalCached && totalUncached ? overlapVerdict(totals(true), totals(false)) : null;
  const first = kept.find(rep => rep.cache);
  const reply = first ? first.steps.map(step => tokenText(step.token)).join("") : "";
  const { settings } = result;
  const drawn = settings.temperature === 0 ? "greedily" : `at temperature ${settings.temperature}${settings.top_k ? `, top-k ${settings.top_k}` : ""}, seed ${settings.seed}`;
  return <div className="inside-part">
    <p>One reply of {settings.max_new_tokens} tokens after a prompt of {P}, drawn {drawn}, written with the cache and without it, the two ways taking turns. The uncached run is fed the cached run’s tokens, so at every step the two compare the scores for the same text.</p>
    <p>The reply, with the cache: <q className="inside-quote">{reply}</q> (␣ marks a space and ↵ a new line, as on the tokeniser screens)</p>
    {few && <p role="note">This record kept fewer than 3 repetitions, so each repetition is drawn as a dot, with no range and no comparison.</p>}
    <div className="inside-part">
      <h3>Each step’s forward time against the tokens it reads</h3>
      <LineChart series={series} xLabel="Tokens the step reads (prompt and reply so far)" yLabel="Milliseconds" formatX={wholeTokens} formatY={formatY} />
    </div>
    <VisualReading what="Each step’s forward time, from just before the model call to the last position’s scores on the processor, against how many tokens the step reads: the prompt and the reply so far."
      how={few ? "Each dot is one kept repetition." : "The solid line joins the medians; the faint dashed lines of the same colour are the fastest and slowest kept repetition."}
      why="Without the cache a step recomputes every position before it, so it should grow with the length; with the cache it computes one."
      source={`This record’s ${formatCount(kept.length)} kept replies; the warm-ups are in the record and left out here.`}
      limits="Times on a shared computer include other work; read a difference only where the ranges do not overlap." />
    <p>The whole reply, every step’s forward pass and pick: with the cache {spreadWords(totalCached)}; without it {spreadWords(totalUncached)}. {totalVerdict ? `By the lesson’s rule, ${compareWords(totalCached, totalUncached, totalVerdict, { slowerName: "without the cache it", fasterName: "with it" })}.` : ""}</p>
    <h3>Are the two ways the same?</h3>
    <p role="note">{sameWords(result.same, { a: "the cached", b: "the uncached run" })} {record.meanings.same ?? ""}</p>
    <p className="inside-caption">The quick version, one run each way with no repetitions: <Link to={`/explore?run=${encodeURIComponent(record.run.run_id)}&step=${record.run.step}`}>Explore’s step through, with its cache race and Run past the context</Link>.</p>
    <TableScroll label="Section 3 by step">
      <table className="data-table teaching-table">
        <caption>Each step: how many tokens it reads, the positions computed each way, the forward times (median, and the range of the kept repetitions) and the gap between the two ways’ scores</caption>
        <thead><tr><th scope="col">Step</th><th scope="col">Tokens read</th><th scope="col">Token picked</th><th scope="col">Positions computed, without and with the cache</th><th scope="col">Without the cache</th><th scope="col">With the cache</th><th scope="col">Largest gap between the scores</th></tr></thead>
        <tbody>{(first?.steps ?? []).map((step, index) => {
          const other = kept.find(rep => !rep.cache)?.steps[index];
          return <tr key={index}>
            <th scope="row">{index}</th>
            <td className="inside-num">{P + index}</td>
            <td className="inside-quote">“{tokenText(step.token)}”</td>
            <td className="inside-num">{other?.computed_positions ?? "—"} and {step.computed_positions}</td>
            <td className="inside-num">{spreadWords(spread(uncached[index] ?? []))}</td>
            <td className="inside-num">{spreadWords(spread(cached[index] ?? []))}</td>
            <td className="inside-num">{gap(result.same.gap_by_step[index] ?? 0)}</td>
          </tr>;
        })}</tbody>
      </table>
    </TableScroll>
  </div>;
}

/** Section 4: what the cache of the last cached repetition held, per layer and in total, against the formula and the weights. */
export function CacheHolds({ record }: { record: InferenceRecord<ReplyResult> }) {
  const { cache } = record.result;
  const { architecture } = record.run;
  const P = record.result.prompt.length;
  const last = keptOnly(record.result.repetitions).filter(rep => rep.cache).at(-1);
  const points = (last?.steps ?? []).map((step, index) => ({ x: P + index, y: step.cache_bytes }));
  const equal = cache.bytes_per_token_measured === cache.bytes_per_token_formula;
  return <div className="inside-part">
    <p>After the reply the cache held {formatCount(cache.positions)} positions: one key <GlossaryTerm term="Tensor">tensor</GlossaryTerm> and one value tensor in each of the {architecture.n_layer} layers.</p>
    <TableScroll label="What the cache held, per layer">
      <table className="data-table teaching-table">
        <caption>The cache after the last cached repetition, per layer: shapes are (batch, heads, positions, head width)</caption>
        <thead><tr><th scope="col">Layer</th><th scope="col">Keys</th><th scope="col">Values</th><th scope="col">Number type</th><th scope="col">Bytes</th></tr></thead>
        <tbody>
          {cache.layers.map(layer => <tr key={layer.layer}>
            <th scope="row">{layer.layer}</th>
            <td className="inside-num">({layer.key_shape.join(", ")})</td>
            <td className="inside-num">({layer.value_shape.join(", ")})</td>
            <td>{layer.dtype}</td>
            <td className="inside-num">{formatCount(layer.bytes)}</td>
          </tr>)}
          <tr><th scope="row">All layers</th><td colSpan={3} /><td className="inside-num">{formatCount(cache.bytes)}</td></tr>
        </tbody>
      </table>
    </TableScroll>
    <p>Bytes per token, measured from the tensors: <strong>{formatCount(cache.bytes_per_token_measured)}</strong>. Worked out from the shapes as 2 (a key and a value) × {architecture.n_layer} layers × {architecture.n_embd} wide × 4 bytes of <GlossaryTerm term="FP32">float32</GlossaryTerm>, as the Train screen’s memory estimate does: <strong>{formatCount(cache.bytes_per_token_formula)}</strong>.{equal ? " The two are equal." : " The two differ: the record holds both."}</p>
    <div className="inside-part">
      <h3>Bytes the cache held after each step</h3>
      <LineChart series={[{ name: "Bytes held, measured", points, dots: true }]} xLabel="Positions held" formatX={wholeTokens} yLabel="Bytes" formatY={formatCount}
        references={[{ y: cache.full_context_bytes, label: "Full context" }]} />
    </div>
    <VisualReading what="The cache’s bytes after each step of the cached reply, counted from its tensors."
      how={`Each dot is one step; the dashed line, “Full context”, is what the cache would hold at the model’s ${formatCount(architecture.block_size)} positions, ${formatCount(cache.full_context_bytes)} bytes, worked out from the bytes per token. The weights are not on this chart: the bars below put the cache beside them.`}
      why="The cache grows by the same number of bytes for every position it holds."
      source="The last cached repetition of this record."
      limits="These are the tensors’ own bytes; the memory PyTorch reserves around them is not counted." />
    <h3>The cache beside the model’s weights</h3>
    <p className="inside-caption">In bytes. The cache after this reply ({formatCount(cache.positions)} positions) is measured from its tensors and the weights from the model’s parameters; the cache at the full context and 16 of them are worked out from the bytes per token.</p>
    <BarList label="The cache’s bytes beside the weights’ bytes" format={formatCount} items={[
      { key: "held", label: "This reply’s cache", value: cache.bytes },
      { key: "full", label: "Full context", value: cache.full_context_bytes },
      { key: "batch", label: "16 at full context", value: 16 * cache.full_context_bytes },
      { key: "weights", label: "Weights", value: cache.weights_bytes },
    ]} />
    <p>At the full context of {formatCount(architecture.block_size)} positions the cache would hold {bytesWords(cache.full_context_bytes)}, beside {bytesWords(cache.weights_bytes)} of weights. A <GlossaryTerm term="Batch">batch</GlossaryTerm> of 16 replies keeps 16 caches: {formatBytes(16 * cache.full_context_bytes)} at the full context (worked out). The weights are kept once however many replies are written; each reply keeps its own cache, which grows with its length. The cache is memory spent to save recomputing.</p>
  </div>;
}
