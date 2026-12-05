import { VisualReading } from "../../components/VisualReading";
import { useState } from "react";
import type { ChatMeasurement } from "../../api/types";
import { LineChart } from "../../components/LineChart";
import { formatBytes, formatCount } from "../../components/format";
import { TableScroll } from "../../components/TableScroll";
import "./RecordedChatEvidence.css";

const amount = (value: number | null, format: (value: number) => string) => value === null ? "Unavailable" : format(value);
const milliseconds = (value: number) => `${value.toLocaleString("en-GB", { maximumFractionDigits: 3 })} ms`;
const pageSize = 20;
const bytesPerMegabyte = 1_000_000;
const chartMegabytes = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 3 });

function MemoryChart({ rows, baseline, overflow }: {
  rows: NonNullable<ChatMeasurement["samples"]>; baseline: number | null; overflow: boolean;
}) {
  const points = rows.map(row => ({ x: row.elapsed_ms, y: row.rss_bytes / bytesPerMegabyte })).sort((a, b) => a.x - b.x);
  if (points[0]?.x === points.at(-1)?.x) return <p>One retained sample time is available in the table.</p>;
  const references = baseline === null ? [] : [{ y: baseline / bytesPerMegabyte, label: "Baseline RSS" }];
  return <div className="chat-measurements__rss">
    <h4>Memory over the reply</h4>
    <VisualReading
      what="Snapshots of how much physical memory the lab server process held while producing this reply. RSS includes weights, temporary calculations and other work in that process."
      how="Across is elapsed wall time in milliseconds. Up is memory in decimal megabytes. Dots are retained samples; joining lines connect readings but do not measure what happened between them."
      why="Compare the baseline with observed readings to investigate the resources inference used. Training is a different operation: this reply does not update weights."
      notice={`${rows.length} retained samples span ${milliseconds(points[0]!.x)} to ${milliseconds(points.at(-1)!.x)}.${overflow ? " Later readings have a separate aggregate summary; they are not reconstructed as dots." : ""}`}
      source="The native reply measurement sampled the whole lab server process. The table below contains the same elapsed times and memory values in bytes."
      limits="A brief memory spike can occur between samples. Concurrent activity can contribute; this is not an exact allocation solely to the reply, nor a GPU memory measurement."
    />
    <LineChart series={[{ name: "Retained sample", points, dots: true }]} references={references} xLabel="Elapsed wall time (ms)"
      yLabel="Server process RSS (MB)" formatY={value => chartMegabytes.format(value)} />
    <p>The line connects sampled readings from the whole server process. The vertical scale follows their range.
      {overflow && " Later readings are shown in the separate summary."}</p>
  </div>;
}

function Samples({ rows }: { rows: NonNullable<ChatMeasurement["samples"]> }) {
  const [page, setPage] = useState(0);
  const offset = page * pageSize;
  return <details>
    <summary>Read the retained RSS samples</summary>
    <TableScroll label="Retained RSS samples">
      <table className="data-table">
        <caption>Resident memory samples from the lab server process</caption>
        <thead><tr><th scope="col">Elapsed wall time</th><th scope="col">Bytes of RSS</th></tr></thead>
        <tbody>{rows.slice(offset, offset + pageSize).map((row, index) => <tr key={`${row.elapsed_ms}:${offset + index}`}>
          <td>{milliseconds(row.elapsed_ms)}</td><td>{formatCount(row.rss_bytes)}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
    {rows.length > pageSize && <div className="recorded-chat__actions">
      <button type="button" className="button button--small" data-no-explain="paging" disabled={page === 0} onClick={() => setPage(page - 1)}>Previous samples</button>
      <span aria-live="polite">{offset + 1}–{Math.min(offset + pageSize, rows.length)} of {rows.length}</span>
      <button type="button" className="button button--small" data-no-explain="paging" disabled={offset + pageSize >= rows.length}
        onClick={() => setPage(page + 1)}>Next samples</button>
    </div>}
  </details>;
}

export function InferenceMeasurements({ value, running = false, imported = false }: {
  value: ChatMeasurement | undefined; running?: boolean; imported?: boolean;
}) {
  return <details className="chat-measurements">
    <summary>Native inference measurements</summary>
    {!value ? <p>Measurements are unavailable for this reply. Turn them on before sending a new reply to record them.</p> : <>
      {imported && <p>These measurements came from the imported file.</p>}
      {!value.complete && <p>{running ? "Readings so far." : "Final measurements are unavailable. These are the last readings received."}</p>}
      {value.samples?.length ? <MemoryChart rows={value.samples} baseline={value.baseline_rss_bytes} overflow={!!value.overflow} /> : null}
      <TableScroll label="Inference wall time, process CPU time and memory">
        <table className="data-table">
          <caption>Native CPU reply</caption>
          <thead><tr><th scope="col">Reading</th><th scope="col">Value</th></tr></thead>
          <tbody>
            <tr><th scope="row">Saved model</th><td>{value.model_load === "cached" ? "Reused saved weights already in memory"
              : value.model_load === "loaded" ? "Loaded saved weights" : "Unavailable"}</td></tr>
            <tr><th scope="row">Open model or get cached weights</th><td>{amount(value.model_load_ms, milliseconds)}</td></tr>
            <tr><th scope="row">Prepare input tokens</th><td>{amount(value.token_preparation_ms, milliseconds)}</td></tr>
            <tr><th scope="row">Generate first token</th><td>{amount(value.first_token_wall_ms, milliseconds)}</td></tr>
            <tr><th scope="row">Start of measurement to first token</th><td>{amount(value.time_to_first_token_ms, milliseconds)}</td></tr>
            <tr><th scope="row">Generate later tokens</th><td>{value.complete && value.generated_tokens === 1 ? "No later tokens" : amount(value.later_tokens_wall_ms, milliseconds)}</td></tr>
            <tr><th scope="row">Elapsed reply work</th><td>{milliseconds(value.reply_work_wall_ms)}</td></tr>
            <tr><th scope="row">Lab process CPU time</th><td>{milliseconds(value.process_cpu_ms)}</td></tr>
            <tr><th scope="row">Baseline RSS</th><td>{amount(value.baseline_rss_bytes, formatBytes)}</td></tr>
            <tr><th scope="row">Highest sampled RSS</th><td>{amount(value.peak_sampled_rss_bytes, formatBytes)}</td></tr>
            <tr><th scope="row">Prompt and generated tokens</th><td>{formatCount(value.prompt_tokens)} prompt · {formatCount(value.generated_tokens)} generated</td></tr>
          </tbody>
        </table>
      </TableScroll>
      <p>Wall time follows the server clock during this reply. First-token generation starts after token preparation. Later generation can include waits between streamed pieces. Sending the final event and the browser’s own work are outside this interval.</p>
      <p>RSS is memory held in RAM by the lab process. Saved weights, temporary calculations, cached positions and other work can all use that RAM. CPU time and memory cover the whole server process. A separate worker process has its own readings.</p>
      <p>{value.overlap.native_chat ? "Another native Chat request did overlap." : "No other native Chat request was observed during this reply."}
        {" "}{value.overlap.training ? "The lab reported an active training run during measurement." : "No active training run was observed."}
        {" "}{value.overlap.knowledge ? "Knowledge-base work was also observed." : "No Knowledge-base work was observed."} Other process activity may contribute.</p>
      <p>{formatCount(value.rss_samples_taken)} RSS readings, at least {value.minimum_sample_interval_ms} ms apart. A short-lived peak can fall between samples. Native Chat uses the CPU, so GPU readings do not apply. Ollama reports its own separate counters in the Knowledge-base lab.</p>
      {value.overflow && <p>After the first 600 samples, {formatCount(value.overflow.count)} further readings are summarised.
        {" "}From {milliseconds(value.overflow.from_ms)} to {milliseconds(value.overflow.through_ms)}, RSS ranged
        from {formatBytes(value.overflow.min_rss_bytes)} to {formatBytes(value.overflow.max_rss_bytes)}.</p>}
      {value.samples?.length ? <Samples rows={value.samples} /> : <p>Individual RSS samples are unavailable for this record.</p>}
    </>}
  </details>;
}
