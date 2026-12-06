import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import type { QueryState } from "@tanstack/react-query";
import { useId } from "react";
import { Link } from "react-router";
import { api } from "../../api/client";
import type { DatasetProcessor as Processor, DatasetProcessors, NewDataset } from "../../api/types";
import { formatCount } from "../../components/format";
import "./processor.css";

export const datasetProcessorsQuery = {
  queryKey: ["datasets", "processors"] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<DatasetProcessors>("/api/datasets/processors", { signal }),
  networkMode: "always",
  retry: false,
  retryOnMount: false,
  refetchOnReconnect: false,
  refetchOnWindowFocus: false,
} as const;

type ProcessorCheck = Pick<QueryState<DatasetProcessors>, "data" | "status" | "fetchStatus">;
type DatasetSources = Pick<NewDataset, "sources" | "source_dir">;

export function sparkSetupIssue(check?: ProcessorCheck): string | null {
  if (!check || check.status === "pending" || check.fetchStatus === "fetching") return "Checking for local Spark…";
  if (check.status === "error" || !check.data?.spark) return "Could not check for local Spark.";
  if (check.data.spark.available) return null;
  if (check.data.spark.reason === "platform_unsupported") return "Spark is unavailable on this lab computer. Choose Python to continue.";
  return "Spark is unavailable. Ask the lab host to set up Spark and Java 21 using the guide, or choose Python.";
}

export function sparkSourceIssue(spark: DatasetProcessors["spark"] | undefined, { sources, source_dir }: DatasetSources): string | null {
  if (spark && (source_dir || sources?.some(source => !spark.source_types.includes(source.type)))) {
    return "Spark only accepts the built-in sample, pasted text and supported uploads. Remove the other sources or choose Python.";
  }
  return null;
}

interface DatasetProcessorProps {
  processor: Processor;
  onChange: (processor: Processor) => void;
  limits?: DatasetProcessors["spark"]["limits"];
  issue: string | null;
  issueId: string;
  recheck?: { run: () => void; pending: boolean };
}

const mib = 1024 * 1024;

export function DatasetProcessor({ processor, onChange, limits, issue, issueId, recheck }: DatasetProcessorProps) {
  const id = useId();
  const help = useExplained("datasets.new.processor");
  return <fieldset className="field dataset-processor">
    <legend className="field__label">Split processor</legend>
    <ControlHelp {...help.help} />
    <p>After the lab reads and cleans the text, the processor divides each document into training text and validation text for later checks.</p>
    <label className="choice">
      <input type="radio" name="processor" value="python" data-explain="datasets.new.processor" checked={processor === "python"}
        onChange={() => onChange("python")} aria-describedby={`${help.control["aria-describedby"]} ${id}-python`} />
      Python (default)
    </label>
    <p className="field__help dataset-processor__help" id={id + "-python"}>Use the lab’s usual split with any supported source.</p>
    <label className="choice">
      <input type="radio" name="processor" value="spark" data-explain="datasets.new.processor" checked={processor === "spark"}
        disabled={issue !== null && processor !== "spark"} onChange={() => onChange("spark")}
        aria-describedby={`${help.control["aria-describedby"]} ${id}-spark ${issueId}`} />
      Apache Spark (local)
    </label>
    <p className="field__help dataset-processor__help" id={id + "-spark"}>Try the split in a real table-processing engine
      on the lab computer. Starting Java adds time to this small exercise. Tokenising and training happen later.</p>
    <p className="field__help">Use the built-in sample, pasted text or supported uploads.
      {limits && <> Up to {formatCount(limits.documents)} retained documents, {limits.document_utf8_bytes / mib} MiB per
        document and {limits.total_utf8_bytes / mib} MiB total of cleaned UTF-8 text.</>}</p>
    <p className={issue && processor === "spark" ? "note" : "field__help"} role="status" id={issueId}>
      {issue ?? "The lab found the local Spark files. Making a dataset checks that Spark runs."}
    </p>
    {recheck && <Explained action="datasets.new.recheck_spark">
      {control => <button {...control} className="button button--small" type="button" aria-disabled={recheck.pending}
        onClick={recheck.run}>Check Spark setup again</button>}
    </Explained>}
    <p className="field__help"><Link to="/guides/spark-processing">Spark setup and terminal guide</Link> has
      the separate installation steps, encoded file limits and a hands-on exercise.</p>
  </fieldset>;
}
