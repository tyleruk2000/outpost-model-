import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { Link, useNavigate } from "react-router";
import { api, ApiError } from "../../api/client";
import { useLiveEvents } from "../../api/events";
import type { DatasetInfo, DatasetWorkEvent } from "../../api/types";
import { formatCount } from "../../components/format";
import { Explained } from "../../components/ControlHelp";
import { ErrorState } from "../../components/StateViews";
import { datasetQuery, datasetsQuery } from "./queries";

type Progress = Extract<DatasetWorkEvent, { type: "dataset.progress" }>;
const progressUnits: Record<string, string> = {
  download: "bytes", decode: "rows", rows: "rows", read: "files", pages: "pages", documents: "documents",
};

export function BuildProgress({ id }: { id: string }) {
  const [progress, setProgress] = useState<Progress | null>(null);
  useLiveEvents((event) => {
    if (event.type === "dataset.progress" && event.dataset_id === id && event.stage !== "convert") setProgress(event);
  }, { onResync: () => setProgress(null) });
  return <section className="section" aria-labelledby="build-title">
    <h2 className="section__title" id="build-title">Building the dataset</h2>
    {progress?.stage === "spark" ? <p>{progress.label ?? "Preparing text with local Spark."}</p> : progress ? <p>
      {progress.label && <>{progress.label} · </>}{formatCount(progress.done)}
      {progress.total != null && <> of {formatCount(progress.total)}</>} {progressUnits[progress.stage] ?? progress.stage}
    </p> : <p>Waiting for the next progress update.</p>}
    <Link to="/downloads">Downloads and tasks</Link>
  </section>;
}

export function DatasetActions({ dataset }: { dataset: DatasetInfo }) {
  const client = useQueryClient();
  const navigate = useNavigate();
  const [confirming, setConfirming] = useState(false);
  const keep = useRef<HTMLButtonElement>(null);
  const remove = useRef<HTMLButtonElement>(null);
  useEffect(() => { if (confirming) keep.current?.focus(); }, [confirming]);
  const change = useMutation({
    // Retrying a failed build can fetch its sources. Only do so when the person asks.
    networkMode: "always",
    retry: false,
    mutationFn: async (action: "cancel" | "retry" | "delete") => {
      const path = `/api/datasets/${encodeURIComponent(dataset.id)}`;
      if (action === "delete") {
        await api.delete(path);
        return null;
      }
      return api.post<DatasetInfo>(`${path}/${action}`);
    },
    onSuccess: (updated) => {
      if (updated) {
        const key = datasetQuery(dataset.id).queryKey;
        client.setQueryData(key, updated);
        // A short retry can finish and publish its last event before the POST response arrives.
        if (updated.status === "building") void client.invalidateQueries({ queryKey: key, exact: true });
      } else {
        client.removeQueries({ queryKey: datasetQuery(dataset.id).queryKey });
        void client.invalidateQueries({ queryKey: ["storage"] });
      }
      client.setQueryData<DatasetInfo[]>(datasetsQuery.queryKey, (list) =>
        list?.flatMap((item) => item.id !== dataset.id ? [item] : updated ? [updated] : []));
      void client.invalidateQueries({ queryKey: datasetsQuery.queryKey, exact: true });
    },
  });
  function keepDataset() {
    setConfirming(false);
    change.reset();
    requestAnimationFrame(() => remove.current?.focus());
  }
  return <div className="dataset-controls">
    {dataset.status === "building" ?
      <Explained action="datasets.build.cancel">
        {control => <button {...control} className="button" type="button" disabled={change.isPending} onClick={() => change.mutate("cancel")}>Cancel build</button>}
      </Explained>
      : <>
        {dataset.status === "failed" &&
          <Explained action="datasets.build.retry">
            {control => <button {...control} className="button" type="button" disabled={change.isPending} onClick={() => change.mutate("retry")}>Retry build</button>}
          </Explained>}
        {confirming ? <div className="dataset-confirm" role="group" aria-label="Confirm deletion" onKeyDown={(event) => {
          if (event.key === "Escape" && !change.isPending) { event.preventDefault(); keepDataset(); }
        }}>
          <p>Delete {dataset.name}? The lab removes its saved text, token files and downloads belonging to this dataset, including files on other drives. You keep your original source files in the folders you chose. This cannot be undone.</p>
          <button className="button" type="button" data-no-explain="disclosure" disabled={change.isPending} ref={keep} onClick={keepDataset}>Keep dataset</button>
          <Explained action="datasets.build.confirm_delete">
            {control => <button {...control} className="button" type="button" disabled={change.isPending} onClick={() => change.mutate("delete", {
              // This callback belongs to the detail that asked. It detaches when the person leaves.
              onSuccess: () => navigate("/datasets", { replace: true }),
            })}>Confirm deletion</button>}
          </Explained>
        </div> : <Explained action="datasets.build.delete">
          {control => <button {...control} ref={remove} className="button" type="button" disabled={change.isPending} onClick={() => {
            change.reset();
            setConfirming(true);
          }}>Delete dataset</button>}
        </Explained>}
      </>}
    {change.isError && <ErrorState error={change.error} />}
    {change.error instanceof ApiError && change.error.code === "upload_not_found" && <p>
      Retrying cannot restore a missing temporary file. Keep this build record for reference and
      start a new dataset with the original files. <Link to="/datasets?new=upload">Re-import source files</Link>
    </p>}
  </div>;
}
