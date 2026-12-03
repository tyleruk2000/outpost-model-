import { useQuery } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { api } from "../../api/client";
import type { DatasetInfo } from "../../api/types";
import { RunTrainingByHand } from "../../components/RunTrainingByHand";
import { ExplainPanel } from "../../components/ExplainPanel";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { formatBytes, formatCount } from "../../components/format";
import { PipelineCleaning } from "./PipelineCleaning";
import { PipelineConversion } from "./PipelineConversion";
import { DatasetSplitNote } from "./DatasetSplitNote";
import { PipelineRecords } from "./PipelineRecords";
import { PipelineProcessor } from "./PipelineProcessor";
import { PipelineResources } from "./PipelineResources";
import { PipelineShards } from "./PipelineShards";
import type { PipelineEvidence } from "./pipelineTypes";
import "./pipeline.css";

const titles = { sources: "Source documents", cleaning: "Cleaning funnel", records: "Records on disk", shards: "Token shards", loader: "Drawing a batch" };
function Stage({ stage, dataset }: { stage: PipelineEvidence["stages"][number]; dataset: DatasetInfo }) {
  let body: ReactNode;
  switch (stage.stage) {
    case "sources":
      body = <>
        <p>Documents kept <span className="num">{formatCount(stage.documents)}</span> · Skipped <span className="num">{formatCount(stage.skipped)}</span></p>
        {stage.sources.length ? <>
          <p className="section__note">The character counts describe the prepared text before it was split.</p>
          <ul>{stage.sources.map((source, index) => (
            <li key={index}>Source <span className="num">{formatCount(index + 1)}</span> · <span>{source.label}</span>
              {" · "}Files <span className="num">{formatCount(source.files)}</span> · Characters <span className="num">{formatCount(source.chars)}</span></li>
          ))}</ul>
        </> : <p>No source list was recorded.</p>}
      </>;
      break;
    case "cleaning":
      body = <PipelineCleaning stage={stage} />;
      break;
    case "records":
      body = <>
        {stage.format === "parquet" ? <PipelineRecords dataset={dataset} stage={stage} /> : <>
          <p>The plain text files hold <span className="num">{formatCount(dataset.train_chars)}</span> training characters
            and <span className="num">{formatCount(dataset.val_chars)}</span> validation characters.</p>
          <DatasetSplitNote dataset={dataset} />
          <ul>{stage.files.map((file) => <li key={file.path}><code>{file.path}</code> · <span className="num">{formatBytes(file.bytes)}</span></li>)}</ul>
          <p>Start of the training text</p>
          {stage.example ? <pre className="preview" tabIndex={0}>{stage.example}</pre> : <p>The training text is empty.</p>}
        </>}
        <PipelineConversion dataset={dataset} {...(stage.format === "text" ? { legacy: stage } : {})} />
      </>;
      break;
    case "shards":
      body = <PipelineShards stage={stage} />;
      break;
    case "loader":
      body = <>
        <p>The loader reads a split into memory up to <span className="num">{formatCount(stage.map_above_bytes)} bytes</span>. Above that size, it maps the files and reads windows as needed.</p>
        <p>Sampling modes available for a run</p>
        <ul>{stage.modes.map((mode) => <li key={mode}><code>{mode}</code>
          {mode === "random" ? " · Draw a window at a random start position." : mode === "epochs" ? " · Shuffle non-overlapping input windows for each pass." : ""}</li>)}</ul>
      </>;
      break;
  }
  return <li className="pipeline__stage"><h3>{titles[stage.stage]}</h3>{body}</li>;
}

export function Pipeline({ dataset }: { dataset: DatasetInfo }) {
  const query = useQuery({
    queryKey: ["datasets", dataset.id, "pipeline"],
    queryFn: ({ signal }) => api.get<PipelineEvidence>(`/api/datasets/${encodeURIComponent(dataset.id)}/pipeline`, { signal }),
  });
  return (
    <section className="section pipeline" aria-label="Dataset pipeline">
      <h2 className="section__title">From source to training batch</h2>
      <PipelineProcessor dataset={dataset} />
      {query.isPending ? <Loading label="Loading pipeline" /> :
        query.isError ? <ErrorState error={query.error} retry={() => void query.refetch()} /> :
        <>
          <PipelineStages data={query.data} dataset={dataset} />
          <RunTrainingByHand stage="data" />
        </>}
    </section>
  );
}

function PipelineStages({ data, dataset }: { data: PipelineEvidence; dataset: DatasetInfo }) {
  if (!data.stages.length) return <Empty title="No pipeline stages recorded" />;
  return <>
    <dl className="pipeline__facts">
      <div><dt>Format version</dt><dd className="num">{data.format_version}</dd></div>
      <div><dt>Dataset folder</dt><dd><code>{data.data_folder}</code></dd></div>
      <div><dt>Dataset fingerprint</dt><dd>{data.fingerprint ? <code>{data.fingerprint}</code> : "Not recorded"}</dd></div>
    </dl>
    <ol className="pipeline__stages">{data.stages.map((stage) => <Stage key={stage.stage} stage={stage} dataset={dataset} />)}</ol>
    <details><summary>How records, shards and versions work</summary>
      <ExplainPanel topic="data_pipeline" /><ExplainPanel topic="shards" /><ExplainPanel topic="data_versioning" />
    </details>
    <PipelineResources />
  </>;
}
