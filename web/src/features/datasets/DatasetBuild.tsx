import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { Link, useNavigate } from "react-router";
import { api, ApiError } from "../../api/client";
import { useLiveEvents } from "../../api/events";
import type { DatasetInfo, DatasetWorkEvent } from "../../api/types";
import { formatCount } from "../../components/format";
import { ConfirmDeletion, serverDeletion } from "../../components/ConfirmDeletion";
import { Explained } from "../../components/ControlHelp";
import { ErrorState } from "../../components/StateViews";
import { datasetQuery, datasetsQuery } from "../../api/datasetQueries";

type Progress = Extract<DatasetWorkEvent, { type: "dataset.progress" }>;
/** Each stage's unit and what is being done to it (server: `builds.py` `progress_for` and its stages). */
const progressUnits: Record<string, { unit: string; done: string }> = {
  download: { unit: "bytes", done: "downloaded" }, decode: { unit: "rows", done: "decoded" }, rows: { unit: "rows", done: "read" },
  read: { unit: "files", done: "read" }, pages: { unit: "pages", done: "read" }, documents: { unit: "documents", done: "read" },
};

export function BuildProgress({ id }: { id: string }) {
  const [progress, setProgress] = useState<Progress | null>(null);
  useLiveEvents((event) => {
    if (event.type === "dataset.progress" && event.dataset_id === id && event.stage !== "convert") setProgress(event);
  }, { onResync: () => setProgress(null) });
  // A stage not listed here is named as the server names it, with no verb guessed for it.
  const { unit, done } = progress ? progressUnits[progress.stage] ?? { unit: progress.stage, done: "" } : { unit: "", done: "" };
  const barName = `${unit.charAt(0).toUpperCase()}${unit.slice(1)} ${done}`.trim();
  return <section className="section" aria-labelledby="build-title">
    <h2 className="section__title" id="build-title">Building the dataset</h2>
    <p>The lab is reading the sources into training and validation text. The build carries on if you leave this page; when it is ready and its source can still be reached, this page offers Make a tokeniser from it.</p>
    {progress?.stage === "spark" ? <p>{progress.label ?? "Preparing text with local Spark."}</p> : progress ? <p className="progress dataset-build__progress">
      {progress.total != null && progress.total > 0 && <span className="progress__bar" role="progressbar" aria-label={barName}
        aria-valuemin={0} aria-valuemax={progress.total} aria-valuenow={progress.done}>
        <span className="progress__fill" style={{ inlineSize: `${Math.min(100, (progress.done / progress.total) * 100)}%` }} />
      </span>}
      <span className="progress__text">
        {progress.label && <>{progress.label} · </>}{formatCount(progress.done)}
        {progress.total != null && <> of {formatCount(progress.total)}</>} {unit}{done && ` ${done}`}
      </span>
    </p> : <p>Waiting for the next progress update.</p>}
    <Link to="/downloads">Downloads and tasks</Link>
  </section>;
}

export function DatasetActions({ dataset }: { dataset: DatasetInfo }) {
  const client = useQueryClient();
  const navigate = useNavigate();
  // A deletion that finishes after the person has left this page does not take them back.
  const mounted = useRef(true);
  useEffect(() => { mounted.current = true; return () => { mounted.current = false; }; }, []);
  const deletion = serverDeletion("dataset", dataset.id);
  const forget = () => {
    client.removeQueries({ queryKey: datasetQuery(dataset.id).queryKey });
    void client.invalidateQueries({ queryKey: ["storage"] });
    client.setQueryData<DatasetInfo[]>(datasetsQuery.queryKey, (list) => list?.filter((item) => item.id !== dataset.id));
    void client.invalidateQueries({ queryKey: datasetsQuery.queryKey, exact: true });
  };
  const change = useMutation({
    // Retrying a failed build can fetch its sources. Only do so when the person asks.
    networkMode: "always",
    retry: false,
    mutationFn: async (action: "cancel" | "retry") => {
      const path = `/api/datasets/${encodeURIComponent(dataset.id)}`;
      return api.post<DatasetInfo>(`${path}/${action}`);
    },
    onSuccess: (updated) => {
      const key = datasetQuery(dataset.id).queryKey;
      client.setQueryData(key, updated);
      // A short retry can finish and publish its last event before the POST response arrives.
      if (updated.status === "building") void client.invalidateQueries({ queryKey: key, exact: true });
      client.setQueryData<DatasetInfo[]>(datasetsQuery.queryKey, (list) =>
        list?.map((item) => item.id !== dataset.id ? item : updated));
      void client.invalidateQueries({ queryKey: datasetsQuery.queryKey, exact: true });
    },
  });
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
        <ConfirmDeletion title={`Delete ${dataset.name}?`} load={deletion.load}
          confirm={async preview => { const result = await deletion.confirm(preview); forget(); return result; }}
          describe={() => <p>The lab removes its saved text, token files and downloads belonging to this dataset, including files on other drives. You keep your original source files in the folders you chose.</p>}
          opener={(open, disabled) => <Explained action="datasets.build.delete">
            {control => <button {...control} className="button" type="button" disabled={disabled || change.isPending} onClick={() => { change.reset(); open(); }}>Delete dataset</button>}
          </Explained>}
          deleteButton={(remove, disabled, pending) => <Explained action="datasets.build.confirm_delete">
            {control => <button {...control} className="button" type="button" disabled={disabled} onClick={remove}>{pending ? "Deleting…" : "Confirm deletion"}</button>}
          </Explained>}
          onDeleted={() => { if (mounted.current) void navigate("/datasets", { replace: true }); }} />
      </>}
    {change.isError && <ErrorState error={change.error} />}
    {change.error instanceof ApiError && change.error.code === "upload_not_found" && <p>
      Retrying cannot restore a missing temporary file. Keep this build record for reference and
      start a new dataset with the original files. <Link to="/datasets?new=upload">Re-import source files</Link>
    </p>}
  </div>;
}
