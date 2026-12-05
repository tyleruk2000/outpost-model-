import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useId, useRef, useState } from "react";
import { api } from "../../api/client";
import { useLiveEvents } from "../../api/events";
import type { DatasetInfo } from "../../api/types";
import { Explained } from "../../components/ControlHelp";
import { ErrorState } from "../../components/StateViews";
import { formatCount } from "../../components/format";
import type { TextStage } from "./pipelineTypes";

export function PipelineConversion({ dataset, legacy }: { dataset: DatasetInfo; legacy?: TextStage }) {
  const client = useQueryClient();
  const [confirm, setConfirm] = useState(false);
  const [progress, setProgress] = useState<{ done: number; total: number | null } | null>(null);
  const remove = useRef<HTMLButtonElement>(null);
  const keep = useRef<HTMLButtonElement>(null);
  const confirmationId = useId();
  const path = "/api/datasets/" + encodeURIComponent(dataset.id);
  const queryKey = ["datasets", dataset.id];
  const refresh = () => client.invalidateQueries({ queryKey });
  useLiveEvents((event) => {
    if (!("dataset_id" in event) || event.dataset_id !== dataset.id) return;
    if (event.type === "dataset.progress" && event.stage === "convert") setProgress(event);
    if (event.type === "dataset.converted" || event.type === "dataset.conversion_failed") {
      setProgress(null);
      void refresh();
    }
  }, { onResync: () => { setProgress(null); void refresh(); } });
  const change = useMutation({
    mutationFn: (action: "convert" | "remove") => action === "remove"
      ? api.delete<DatasetInfo>(path + "/old-files")
      : api.post<DatasetInfo & { converting: boolean }>(path + "/convert"),
    onSuccess: async (result) => {
      if (!("converting" in result && result.converting)) client.setQueryData(queryKey, result);
      setConfirm(false);
      await Promise.all([
        refresh(),
        client.invalidateQueries({ queryKey: ["datasets"], exact: true }),
      ]);
    },
  });
  useEffect(() => { if (confirm) keep.current?.focus(); }, [confirm]);
  function dismiss() {
    setConfirm(false);
    change.reset();
    remove.current?.focus();
  }
  const conversion = legacy?.conversion;
  const converted = dataset.converted;
  return (
    <>
      {legacy?.convertible ? (
        <>
          <p>Conversion writes Parquet records beside these text files and checks that they give back the same split texts.</p>
          {conversion?.state === "converting" ? (
            <p role="status">Conversion in progress{progress ? ` · ${formatCount(progress.done)}${progress.total !== null ? " of " + formatCount(progress.total) : ""} documents across both splits` : "…"}</p>
          ) : (
            <>
              {conversion?.state === "failed" ? <div role="alert"><p>{conversion.error.message}</p><p>{conversion.error.hint}</p></div> : null}
              <Explained action="datasets.pipeline.convert">
                {control => <button {...control} className="button" type="button" disabled={change.isPending} onClick={() => { setProgress(null); change.mutate("convert"); }}>
                  Convert to Parquet
                </button>}
              </Explained>
            </>
          )}
        </>
      ) : null}
      {!legacy && converted ? (
        converted.old_files_kept && !(change.isSuccess && change.variables === "remove") ? (
          <>
            <p>Conversion kept <code>{converted.old_files.join(", ")}</code>.</p>
            <Explained action="datasets.pipeline.remove_old">
              {control => <button {...control} ref={remove} className="button" type="button" disabled={change.isPending} aria-expanded={confirm}
                onClick={() => { change.reset(); setConfirm(true); }}>Remove old text files</button>}
            </Explained>
            {confirm ? (
              <div role="group" aria-labelledby={confirmationId} className="pipeline__sample" onKeyDown={(event) => {
                if (event.key === "Escape" && !change.isPending) { event.preventDefault(); dismiss(); }
              }}>
                <h4 id={confirmationId}>Remove the original text files?</h4>
                <p>The lab checks the Parquet files against the manifest before permanently deleting <code>{converted.old_files.join(", ")}</code>.</p>
                <div className="pipeline__actions">
                  <button ref={keep} type="button" className="button" data-no-explain="disclosure" disabled={change.isPending} onClick={dismiss}>Keep text files</button>
                  <Explained action="datasets.pipeline.confirm_removal">
                    {control => <button {...control} type="button" className="button" disabled={change.isPending} onClick={() => change.mutate("remove")}>Confirm removal</button>}
                  </Explained>
                </div>
              </div>
            ) : null}
          </>
        ) : <p role="status">The old text files have been removed.</p>
      ) : null}
      {change.isPending ? <p role="status">{change.variables === "remove" ? "Checking records and removing files…" : "Starting conversion…"}</p> : null}
      {change.isError ? <ErrorState error={change.error} /> : null}
    </>
  );
}
