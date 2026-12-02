import { useLayoutEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { ErrorState, Loading } from "../../../components/StateViews";
import { activeJob, evidenceQuery, knowledgePath, resultCollection, workQuery } from "../api";
import type { Collection, EvidenceMap, JobStatus } from "../types";

export type Action = { signal: AbortSignal; track: (job: JobStatus) => void };

export function useLessonAction() {
  const running = useRef<AbortController | null>(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState<unknown>();
  const [job, track] = useState<JobStatus>();
  useLayoutEffect(() => () => running.current?.abort(), []);
  async function run(label: string, fn: (action: Action) => Promise<void>) {
    if (running.current) return;
    const controller = new AbortController();
    running.current = controller;
    setBusy(label); setError(undefined); track(undefined);
    try {
      await fn({ signal: controller.signal, track });
    } catch (cause) {
      if (!controller.signal.aborted) setError(cause);
    } finally {
      if (!controller.signal.aborted) setBusy("");
      running.current = null;
    }
  }
  return { busy, error, job, run };
}

export function ActionStatus({ action }: { action: ReturnType<typeof useLessonAction> }) {
  return <>
    {action.busy && <Loading label={action.busy} />}
    {action.job && <p><Link to={knowledgePath("work", action.job.id)}>Open saved work status</Link> · {action.job.state}</p>}
    {!!action.error && <ErrorState error={action.error} />}
  </>;
}

export function pause(signal: AbortSignal) {
  signal.throwIfAborted();
  return new Promise<void>((resolve, reject) => {
    function stop() { window.clearTimeout(timer); reject(signal.reason); }
    const timer = window.setTimeout(() => { signal.removeEventListener("abort", stop); resolve(); }, 600);
    signal.addEventListener("abort", stop, { once: true });
  });
}

export async function finished<K extends Collection>(initial: JobStatus, collection: K, action: Action) {
  const { signal, track } = action;
  let job = initial;
  while (true) {
    signal.throwIfAborted();
    if (job.id !== initial.id || resultCollection[job.kind] !== collection) throw new Error("The job identity changed.");
    track(job);
    if (!activeJob(job)) break;
    await pause(signal);
    job = await workQuery(job.id).queryFn({ signal });
  }
  if (!job.result_id || (job.state !== "complete" && collection !== "comparisons")) {
    throw new Error(job.error?.message ?? `Work ended as ${job.state}.`);
  }
  const item: EvidenceMap[K] = await evidenceQuery(collection, job.result_id).queryFn({ signal });
  signal.throwIfAborted();
  if (item.id !== job.result_id) throw new Error("The completed job points to a different saved result.");
  return { item, finishedAt: job.finished_at };
}
