import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { api, ApiError } from "../../api/client";
import { Explained } from "../../components/ControlHelp";
import { ErrorState } from "../../components/StateViews";
import { serviceError, type Job } from "./api";
import { formatCount } from "../../components/format";
import { focusIsLost } from "../../components/focusKeeper";

/** Read/cancel the same admitted job, even if a status request fails or is slow. */
export function useJob<Result>() {
  const [status, setStatus] = useState<Job<Result>>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>();
  const [jobId, setJobId] = useState("");
  const [retryPoll, setRetryPoll] = useState(false);
  const work = useRef<AbortController | null>(null);
  const version = useRef(0);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  useEffect(() => () => {
    work.current?.abort();
    clearTimeout(timer.current);
  }, []);

  async function read(id: string, cancel: boolean) {
    const controller = work.current;
    if (!controller || controller.signal.aborted) return;
    clearTimeout(timer.current);
    const ticket = ++version.current;
    const current = () => !controller.signal.aborted && ticket === version.current;
    setRetryPoll(false);
    setError(undefined);
    const url = "/api/ngram/jobs/" + encodeURIComponent(id);
    try {
      const response = cancel
        ? await api.post<Job<Result>>(url + "/cancel", {}, { signal: controller.signal })
        : await api.get<Job<Result>>(url, { signal: controller.signal });
      if (!current()) return;
      setStatus(response);
      if (response.state === "running") timer.current = setTimeout(() => void read(id, false), 350);
      else {
        setBusy(false);
        setJobId("");
        if (response.error) setError(serviceError(response.error));
      }
    } catch (cause) {
      if (!current()) return;
      setError(cause);
      if (cause instanceof ApiError && cause.status === 404 && cause.code === "ngram_job_not_found") {
        setJobId(""); setStatus(undefined); setBusy(false);
      } else setRetryPoll(true);
    }
  }

  async function start(url: string, body: unknown) {
    if (busy) return;
    const controller = new AbortController();
    work.current?.abort();
    work.current = controller;
    setBusy(true);
    setStatus(undefined);
    setError(undefined);
    setRetryPoll(false);
    try {
      const { job_id } = await api.post<{ job_id: string }>(url, body, { signal: controller.signal });
      if (controller.signal.aborted) return;
      setJobId(job_id);
      await read(job_id, false);
    } catch (cause) {
      if (!controller.signal.aborted) { setBusy(false); setError(cause); }
    }
  }
  return { start, busy, status, error, jobId, cancel: () => void read(jobId, true), retry: retryPoll ? () => void read(jobId, false) : undefined };
}

const stages: Record<string, string> = {
  checking: "Checking source text", encoding_train: "Encoding training text", encoding_val: "Encoding validation text",
  verifying: "Verifying inputs", counting: "Counting training tokens", saving: "Saving the model",
  opening_train: "Opening training IDs", opening_val: "Opening validation IDs", opening_reference: "Opening the saved GPT step",
  scoring: "Scoring held-back predictions", opening_model: "Opening the count table",
};

export function JobProgress<R>({ job, action, retry }: { job: ReturnType<typeof useJob<R>>; action: "fit" | "scoring"; retry?: () => void }) {
  const s = job.status;
  const notice = useRef<HTMLDivElement>(null);
  const cancelHeldFocus = useRef(false);
  useLayoutEffect(() => {
    if (!job.busy && cancelHeldFocus.current && focusIsLost()) notice.current?.focus();
    if (!job.busy) cancelHeldFocus.current = false;
  }, [job.busy]);
  return <>
    <div role="status" ref={notice} tabIndex={-1}>{job.busy && !s && "Waiting for the lab…"}
      {s && <>{stages[s.stage] ?? s.stage.replaceAll("_", " ")} · {s.state} · {s.elapsed_seconds.toFixed(2)} s
        {s.total > 0 && <> · {formatCount(s.done)} of {formatCount(s.total)} <progress value={s.done} max={s.total} aria-label={stages[s.stage] ?? s.stage} /></>}
        {s.contexts !== undefined && <> · {formatCount(s.contexts)} histories · {s.pairs !== undefined && formatCount(s.pairs)} distinct pairs</>}
      </>}
    </div>
    {job.busy && (action === "fit"
      ? <Explained action="ngram.job.cancel_fit">{control => <button {...control} className="button" disabled={!job.jobId} onFocus={() => { cancelHeldFocus.current = true; }} onBlur={e => { if (e.relatedTarget) cancelHeldFocus.current = false; }} onClick={job.cancel}>Cancel fit</button>}</Explained>
      : <Explained action="ngram.job.cancel_scoring">{control => <button {...control} className="button" disabled={!job.jobId} onFocus={() => { cancelHeldFocus.current = true; }} onBlur={e => { if (e.relatedTarget) cancelHeldFocus.current = false; }} onClick={job.cancel}>Cancel scoring</button>}</Explained>)}
    {job.error != null && <ErrorState error={job.error} retry={job.retry ?? retry} />}
  </>;
}
