/** Explain the bounded observations saved by one dataset preparation attempt. */
import { Link } from "react-router";
import type { DatasetBuildReport, DatasetInfo } from "../../api/types";
import { formatBytes, formatCount, formatDate, formatReading } from "../../components/format";
import { LearningFlow } from "../../components/LearningFlow";
import { LineChart } from "../../components/LineChart";
import { TableScroll } from "../../components/TableScroll";
import { datasetIsReady } from "../../api/datasetQueries";
import "./build-report.css";

// The exact samples keep six significant figures (their table says so); every other reading three.
const numbers = new Intl.NumberFormat("en-GB", { maximumSignificantDigits: 6 });
const seconds = (ms: number | null, exact = false) => ms === null ? "Unavailable" : `${(exact ? numbers.format : formatReading)(ms / 1000)} s`;
const memory = (bytes: number | null, exact = false) => bytes === null ? "Unavailable" : `${(exact ? numbers.format : formatReading)(bytes / 1024 ** 2)} MiB`;
const stageNames = { sources: "Collect sources", read: "Extract, clean and split", spark: "Split with Spark", publish: "Save records" };
const stageMeaning = {
  sources: "Locate or prepare the selected sources so the reader can open them.",
  read: "Read usable text, apply the selected cleaning rules and prepare the saved splits.",
  spark: "Use the optional local Spark processor to split the prepared documents.",
  publish: "Flush the prepared files and publish the ready dataset.",
};

function Measurements({ report }: { report: DatasetBuildReport }) {
  const rows = [
    ["Elapsed time", seconds(report.wall_ms), "Time on the clock. It includes waiting as well as computation."],
    ["Observed processor time", seconds(report.cpu_ms), "CPU time recorded for this build’s coordination thread and observed workers. Parallel work can exceed elapsed time."],
    ["Peak sampled worker memory", memory(report.peak_sampled_rss_bytes), "Largest recorded sum of resident worker memory at one observation. Short peaks between observations can be missed."],
    ["Saved record files", report.output ? formatCount(report.output.record_files) : "Unavailable", "Prepared files available to the data viewer and tokenisers."],
    ["Saved record bytes", report.output ? formatBytes(report.output.record_bytes) : "Unavailable", "Size of those prepared files on disk; excludes the original uploads, metadata and temporary work."],
    ["GPU use", report.gpu === "not_used" ? "Not used by this processor" : "Unavailable", report.gpu === "not_used" ? "Native text preparation runs on CPU. Training a model is a separate action." : "This report does not measure accelerator use by the selected processor."],
  ];
  return <TableScroll label="What this build used"><table className="data-table build-report__table">
    <caption>What this build used</caption>
    <thead><tr><th scope="col">Quantity</th><th scope="col">Recorded value</th><th scope="col">What it tells you</th></tr></thead>
    <tbody>{rows.map(([label, value, why]) => <tr key={label}><th scope="row">{label}</th><td>{value}</td><td>{why}</td></tr>)}</tbody>
  </table></TableScroll>;
}

function ResourcePlots({ report }: { report: DatasetBuildReport }) {
  const cpu = report.samples.flatMap(row => row.cpu_percent === null ? [] : [{ x: row.elapsed_ms / 1000, y: row.cpu_percent }]);
  const ram = report.samples.flatMap(row => row.rss_bytes === null ? [] : [{ x: row.elapsed_ms / 1000, y: row.rss_bytes / 1024 ** 2 }]);
  return <section aria-label="Resource observations over time">
    <h3>When the work happened</h3>
    <p>Each dot is a recorded observation. The spaces between dots contain no measurements.
      Missing readings are not zero. Use the arrow keys on a chart to read a recorded value.</p>
    <div className="build-report__plots">
      <div>{cpu.length > 1 ? <LineChart series={[{ name: "Observed CPU", points: cpu, dots: true, connect: false }]}
        xLabel="Seconds since build start" yLabel="CPU (%)" formatY={value => `${formatReading(value)}%`} /> :
        <p>{cpu[0] ? `One CPU observation at ${formatReading(cpu[0].x)} s: ${formatReading(cpu[0].y)}%.` : "No CPU samples were recorded."}</p>}
        <p>100% means one logical CPU fully occupied over the sampling interval; multiple workers can exceed 100%. This is not the percentage of the whole computer.</p></div>
      <div>{ram.length > 1 ? <LineChart series={[{ name: "Observed worker memory", points: ram, dots: true, colour: 2, connect: false }]}
        xLabel="Seconds since build start" yLabel="Resident memory (MiB)" formatY={value => `${formatReading(value)} MiB`} /> :
        <p>{ram[0] ? `One memory observation at ${formatReading(ram[0].x)} s: ${formatReading(ram[0].y)} MiB.` : "No worker memory samples were recorded."}</p>}
        <p>Resident memory means pages currently held in RAM. Workers hold Python, libraries and temporary text, so a small source file can need much more working memory than its saved size.
          One MiB is 1,048,576 bytes. Adding workers can count shared pages more than once, so this is not exclusive physical RAM.</p></div>
    </div>
  </section>;
}

export function BuildReport({ dataset }: { dataset: DatasetInfo }) {
  const report = dataset.build_report;
  return <section className="section build-report" aria-labelledby="dataset-build-report">
    <h2 className="section__title" id="dataset-build-report">Build report</h2>
    <p>Making a dataset prepares examples; it does not train a model. This report connects that preparation to time, working memory and saved files.</p>
    {!report ? <p role="status">No build measurements were recorded for this dataset. Older builds and attempts that stop before measurement begins have no report. The lab cannot recreate their past CPU or memory use.</p> : <>
      <p><strong>{report.outcome === "ready" ? "Preparation complete" : report.outcome === "building" ? "Preparation in progress" : report.outcome === "cancelled" ? "Preparation cancelled" : report.outcome === "interrupted" ? "Preparation interrupted" : "Preparation failed"}</strong>
        {" · "}{report.processor === "spark" ? "Spark" : "Python"}{" · "}Started {formatDate(report.started_at)}</p>
      {report.outcome === "interrupted" && <p>{report.wall_ms === null
        ? "The lab stopped before a completed report was saved. The end time and measurements after the last observation are unknown."
        : "Preparation stopped before the dataset was ready. The stop time is recorded; resource readings end at the last observation."}</p>}
      <p>Last observation: {seconds(report.observed_ms)} after this attempt began. This is the latest saved attempt, not a total across retries.</p>
      {/* The drawing ends with saved records, so it is shown only for a build that saved them or is still running. */}
      {(report.outcome === "ready" || report.outcome === "building") && <LearningFlow label="Why preparing text uses resources" steps={[
        { label: "Read and prepare", visual: "text", detail: "Sources become usable text; the chosen rules decide what to keep.", why: "Reading, decoding and comparing text take processor time. Waiting for a disk or source also takes elapsed time." },
        { label: "Hold working data", visual: "pieces", detail: "Readers hold text pieces and intermediate results in memory while processing them.", why: "The processor needs those values to do its work. Reading in pieces avoids requiring every source in memory at once." },
        { label: "Save the result", visual: "save", detail: "Prepared training and validation records are written to disk.", why: "The viewer and tokeniser can reuse them later, after the preparation workers have stopped." },
      ]} />}
      <Measurements report={report} />
      <p className="section__note">CPU coverage: {report.coverage.cpu}. Memory coverage: {report.coverage.memory}.
        {" "}The memory reading does not include the shared server’s memory. CPU covers the build’s coordination thread and observed worker processes;
        request checks and other server work are outside this scope.</p>
      {report.coverage.cpu === "partial" && <p>Some CPU evidence is missing. The totals contain only the work observed; they may omit work from helpers or from the interval after the last reading.</p>}
      {report.coverage.memory === "partial" && <p>Memory observations are incomplete for some workers. The recorded maximum is a sampled observation, not a guarantee of the build’s true peak.</p>}
      {report.outcome === "ready" && <p className="section__note">Ready measurements are captured after writing the prepared files, before final publication and cleanup.</p>}
      {report.coverage.download_worker_excluded && <p>This source uses the downloads service. Work done by its separate workers is outside this report’s CPU and memory scope.</p>}
      {report.coverage.descendants_may_be_unobserved && <p>Some helper processes may have started and exited between observations. Their complete resource use is not known.</p>}
      <ResourcePlots report={report} />
      <TableScroll label="Recorded preparation stages"><table className="data-table build-report__table">
        <caption>Recorded preparation stages</caption>
        <thead><tr><th scope="col">Stage</th><th scope="col">Started after</th><th scope="col">Ended after</th><th scope="col">What happened</th></tr></thead>
        <tbody>{report.stages.length ? report.stages.map((stage, index) => <tr key={index}><th scope="row">{
          report.processor === "spark" && stage.stage === "read" ? "Extract and clean" : stageNames[stage.stage]}</th>
          <td>{seconds(stage.start_ms)}</td><td>{stage.end_ms === null ? "No end recorded" : seconds(stage.end_ms)}</td><td>{
            report.processor === "spark" && stage.stage === "read" ? "Read and clean documents before the Spark split." :
            stage.stage === "spark" ? "Split documents with Spark, then turn its output into the lab’s prepared records." : stageMeaning[stage.stage]}</td></tr>) :
          <tr><td colSpan={4}>No stage boundaries were recorded.</td></tr>}</tbody>
      </table></TableScroll>
      {report.outcome === "ready" && <p>Saved text: {formatCount(dataset.train_chars)} training characters and {formatCount(dataset.val_chars)} validation characters.
        {" "}{formatCount(dataset.files.length)} readable files recorded; {formatCount(dataset.skipped.length)} skipped.
        {dataset.cleaning?.passages_in !== undefined && dataset.cleaning.passages_out !== undefined &&
          ` Cleaning recorded ${formatCount(dataset.cleaning.passages_in)} input ${dataset.cleaning.passages_in === 1 ? "passage" : "passages"} and ${formatCount(dataset.cleaning.passages_out)} output ${dataset.cleaning.passages_out === 1 ? "passage" : "passages"}.`}</p>}
      <details><summary>Exact recorded samples</summary>
        <p>Ordinary samples are at least {report.minimum_sample_interval_ms} ms apart. Extra observations at worker and stage boundaries may be closer.
          {" "}{report.samples_dropped} earlier observations omitted by the bounded recorder.
          Values below are saved observations, not a reconstructed history. Displayed numbers are rounded to six significant digits; the JSON keeps their saved precision.</p>
        <TableScroll label="Recorded resource samples"><table className="data-table">
          <caption>Recorded resource samples</caption>
          <thead><tr><th scope="col">Elapsed</th><th scope="col">CPU</th><th scope="col">Worker memory</th><th scope="col">Processes with memory readings</th></tr></thead>
          <tbody>{report.samples.length ? report.samples.map((row, index) => <tr key={index}><th scope="row">{seconds(row.elapsed_ms, true)}</th>
            <td>{row.cpu_percent === null ? "Unavailable" : `${numbers.format(row.cpu_percent)}%`}</td>
            <td>{memory(row.rss_bytes, true)}</td><td>{row.process_count}</td></tr>) :
            <tr><td colSpan={4}>No resource samples were recorded.</td></tr>}</tbody>
        </table></TableScroll>
        <p>Coordination thread CPU: {seconds(report.orchestration_cpu_ms)}. Observed child CPU: {seconds(report.child_cpu_ms)}.
          {" "}{report.coverage.children_observed} of {report.coverage.children_started} started child processes observed;
          {" "}{report.coverage.children_completed} supplied terminal measurements; {report.coverage.descendants_observed} additional descendants observed.</p>
        <p>Attempt: <code>{report.attempt_id}</code>. End time: {report.ended_at ? formatDate(report.ended_at) : "Not recorded"}.</p>
        <details><summary>Saved report JSON</summary><pre className="preview" tabIndex={0}>{JSON.stringify(report, null, 2)}</pre></details>
      </details>
    </>}
    {datasetIsReady(dataset) ? <Link to={`/datasets/${encodeURIComponent(dataset.id)}?view=pipeline`}>See how preparation fits the training pipeline</Link> :
      <Link to="/guides/data-pipeline">Read how dataset preparation works</Link>}
  </section>;
}
