import { useEffect, useRef, useState } from "react";
import { api, ApiError } from "../../api/client";
import type { ErrorInfo, RunInfo } from "../../api/types";
import { formatCount } from "../../components/format";

/** What `/api/model-tree/limits` reports: the ranks offered and the learning-rate bounds. */
export interface TreeLimits {
  ranks: number[]; default_rank: number; min_learning_rate: number; max_learning_rate: number; merge_tolerance: number;
}
export const treeLimitsQuery = {
  queryKey: ["modelTree", "limits"] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<TreeLimits>("/api/model-tree/limits", { signal }),
};

export type NodeId = "base" | "fine_tune" | "adapter" | "merged" | "average" | "int8" | "int4";
/** The Hub's names for how a model relates to its base: `base_model_relation`. */
export type NodeKind = "base" | "finetune" | "adapter" | "merge" | "quantized";

export interface TreeNode {
  id: NodeId; kind: NodeKind; parents: NodeId[]; label: string; how: string;
  /** Numbers training changed or learned (0 for a node made by arithmetic alone). */
  learned: number;
  /** Numbers that differ from the base (from the merged model for a quantised copy). */
  changed: number;
  parameters: number; file_bytes: number; held_back_loss: number; files: string[];
}
export interface QuantRow { values: number[]; codes: number[]; scale: number; zero: number }
export interface Tree {
  version: 1; id: string; made_at: string; fine_tune_run: string; private: boolean;
  native_fine_tuning: { source: { run_id: string; step: number; revision: string; format: string } };
  dataset: string | null;
  architecture: { n_layer: number; n_head: number; n_embd: number; block_size: number; vocab_size: number };
  weight_bytes: number; parameters: number;
  recipe: {
    steps: number; batch_size: number; seed: number; fine_tune_learning_rate: number; adapter_learning_rate: number;
    rank: number; alpha: number; adapted_layers: string[]; evaluation_batches: number;
  };
  nodes: TreeNode[];
  adapter_losses: number[];
  merge_check: { max_logit_difference: number; tolerance: number; positions: number; within: boolean };
  layer: {
    name: string; shape: [number, number]; shown: [number, number]; a_shape: [number, number]; b_shape: [number, number];
    full_change: number[][]; adapter_change: number[][]; full_singular_values: number[]; adapter_singular_values: number[];
  };
  row: { layer: string; row: number; original: number[]; int8: QuantRow; int4: QuantRow };
  timings: { adapter_training: number };
  seconds: number;
}
export interface TreeSummary { id: string; made_at: string; fine_tune_run: string; private: boolean; dataset: string | null; rank: number }

export const treesQuery = {
  queryKey: ["modelTree", "trees"] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<TreeSummary[]>("/api/model-tree/trees", { signal }),
};
export function treeQuery(id: string, confirmPrivate: boolean) {
  return {
    queryKey: ["modelTree", "tree", id, confirmPrivate] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      api.get<Tree>(`/api/model-tree/trees/${encodeURIComponent(id)}${confirmPrivate ? "?confirm_private=true" : ""}`, { signal }),
  };
}

/** A finished native fine-tune: a run whose step 0 is its parent and which has a later save. */
export function canGrow(run: RunInfo): boolean {
  return run.kind === "gpt" && run.config.native_fine_tuning != null && run.status === "finished"
    && run.checkpoints.includes(0) && ((run.steps_available ?? []).at(-1) ?? 0) > 0;
}

export interface TreeJob {
  state: "running" | "failed" | "cancelled" | "completed"; stage: string; done: number; total: number;
  elapsed_seconds: number; error?: ErrorInfo; tree_id?: string;
}

/** Start growing a tree, follow it every 350 ms, and stop it on request. */
export function useTreeJob(onDone: (treeId: string) => void) {
  const [status, setStatus] = useState<TreeJob>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>();
  const [jobId, setJobId] = useState("");
  const work = useRef<AbortController | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const done = useRef(onDone);
  done.current = onDone;
  useEffect(() => () => { work.current?.abort(); clearTimeout(timer.current); }, []);

  async function read(id: string, cancel: boolean) {
    const controller = work.current;
    if (!controller || controller.signal.aborted) return;
    clearTimeout(timer.current);
    const url = "/api/model-tree/jobs/" + encodeURIComponent(id);
    try {
      const response = cancel
        ? await api.post<TreeJob>(url + "/cancel", {}, { signal: controller.signal })
        : await api.get<TreeJob>(url, { signal: controller.signal });
      if (controller.signal.aborted) return;
      setStatus(response);
      if (response.state === "running") timer.current = setTimeout(() => void read(id, false), 350);
      else {
        setBusy(false); setJobId("");
        if (response.error) setError(new ApiError({ ...response.error, status: 409 }));
        if (response.tree_id) done.current(response.tree_id);
      }
    } catch (cause) {
      if (controller.signal.aborted) return;
      setBusy(false); setJobId(""); setError(cause);
    }
  }

  async function start(body: unknown) {
    if (busy) return;
    const controller = new AbortController();
    work.current?.abort();
    work.current = controller;
    setBusy(true); setStatus(undefined); setError(undefined);
    try {
      const { job_id } = await api.post<{ job_id: string }>("/api/model-tree/grow", body, { signal: controller.signal });
      if (controller.signal.aborted) return;
      setJobId(job_id);
      await read(job_id, false);
    } catch (cause) {
      if (!controller.signal.aborted) { setBusy(false); setError(cause); }
    }
  }
  return { start, busy, status, error, jobId, cancel: () => void read(jobId, true) };
}

/** Bytes in the unit a person reads most easily: B, KiB or MiB. */
export function bytes(value: number): string {
  if (value < 1024) return `${formatCount(value)} B`;
  if (value < 1024 ** 2) return `${(value / 1024).toFixed(1)} KiB`;
  return `${(value / 1024 ** 2).toFixed(2)} MiB`;
}
/** A number to `digits` significant figures, without trailing zeros. */
export function figure(value: number, digits = 4): string {
  if (!Number.isFinite(value)) return String(value);
  return Number(value.toPrecision(digits)).toString();
}
