import { useEffect, useRef, useState } from "react";
import { api, ApiError } from "../../api/client";
import type { ErrorInfo } from "../../api/types";

/** What `/api/classic/limits` reports: the bounds beside each control. */
export interface Limits {
  max_train_rows: number; held_rows: number; max_rounds: number; max_boost_depth: number; learning_rate: number;
  max_tree_depth: number; max_k: number; curve_max_k: number; max_cluster_rows: number; min_timing_runs: number;
}
export const limitsQuery = {
  queryKey: ["classic", "limits"] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<Limits>("/api/classic/limits", { signal }),
};

/** Log loss, accuracy and the confusion counts on the held-back rows. */
export interface Held {
  log_loss: number; accuracy: number; true_yes: number; false_yes: number; true_no: number; false_no: number;
}
export interface TreeNode {
  index: number; depth: number; rows: number; positives: number; value: number;
  feature: number | null; threshold: number | null; left: number | null; right: number | null; gain: number;
}
export interface HeldRow {
  position: number; previous_piece: string; piece_before_that: string | null; next_piece: string;
  features: number[]; target: 0 | 1;
}
export interface FitResult {
  model_id: string; dataset_id: string; dataset_name: string | null; tokeniser_type: string; vocab_size: number;
  reference: { run_id: string; step: number } | null;
  features: { name: string; label: string }[];
  word_start_ids: number;
  table: {
    train_tokens: number; val_tokens: number; train_rows: number; train_capped: boolean; max_train_rows: number;
    held_rows: number; train_yes: number; held_yes: number;
    preview: (Omit<HeldRow, "target"> & { target: 0 | 1 })[];
  };
  held_rows: HeldRow[];
  baseline: Held & { share: number; log_odds: number };
  logistic: {
    mean: number[]; scale: number[]; weights: number[]; bias: number; losses: number[]; fit_seconds: number;
    train_log_loss: number; held: Held; held_scores: number[]; stored_numbers: number;
  };
  trees: { depth: number; nodes: TreeNode[]; fit_seconds: number; train_log_loss: number; held: Held; stored_numbers: number }[];
  boosting: {
    rounds: number; depth: number; learning_rate: number; base_score: number; trees: TreeNode[][];
    train_losses: number[]; held_losses: number[]; fit_seconds: number; held: Held; held_scores: number[]; stored_numbers: number;
  };
  compare: {
    ngram: { order: number; history: number; held: Held; held_yes: number[]; fit_seconds: number | null; stored_numbers: number };
    gpt: { run_id: string; step: number; history: number; held: Held; held_yes: number[]; stored_numbers: number } | null;
  };
}
export interface Clustered {
  curve: { k: number; inertia: number }[]; k: number; inertia: number; iterations: number;
  clusters: { index: number; size: number; pieces: { id: number; text: string; distance: number }[] }[];
  points: { id: number; text: string; x: number; y: number; cluster: number }[];
  centres: { x: number; y: number }[]; projection_share: number; initial_ids: number[];
}
export interface ClusterResult {
  run_id: string; step: number; rows: number; width: number; trained: Clustered; untrained: Clustered | null;
  untrained_missing: string | null;
}
export interface TimingRun {
  run_id: string; created_at: string; steps_timed: number; parameters: number; tokens_per_batch: number;
  device: string; ms_per_step: number; held_back?: boolean; predicted_ms?: number;
}
export interface Timings {
  runs: TimingRun[]; skipped: { run_id: string; reason: string }[]; device: string | null; min_runs: number;
  fit: { bias: number; weights: number[]; fit_runs: number; held_runs: number; held_mean_absolute_ms: number; held_mean_only_ms: number } | null;
  fit_refused?: string;
}
export const timingsQuery = {
  queryKey: ["classic", "timings"] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<Timings>("/api/classic/timings", { signal }),
};

export interface Job<Result> {
  state: "running" | "failed" | "cancelled" | "completed"; stage: string; done: number; total: number;
  elapsed_seconds: number; error?: ErrorInfo; result?: Result;
}

/** Start one Classic models job, follow it every 350 ms, and stop it on request. */
export function useClassicJob<Result>() {
  const [status, setStatus] = useState<Job<Result>>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>();
  const [jobId, setJobId] = useState("");
  const work = useRef<AbortController | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  useEffect(() => () => { work.current?.abort(); clearTimeout(timer.current); }, []);

  async function read(id: string, cancel: boolean) {
    const controller = work.current;
    if (!controller || controller.signal.aborted) return;
    clearTimeout(timer.current);
    const url = "/api/classic/jobs/" + encodeURIComponent(id);
    try {
      const response = cancel
        ? await api.post<Job<Result>>(url + "/cancel", {}, { signal: controller.signal })
        : await api.get<Job<Result>>(url, { signal: controller.signal });
      if (controller.signal.aborted) return;
      setStatus(response);
      if (response.state === "running") timer.current = setTimeout(() => void read(id, false), 350);
      else {
        setBusy(false); setJobId("");
        if (response.error) setError(new ApiError({ ...response.error, status: 409 }));
      }
    } catch (cause) {
      if (controller.signal.aborted) return;
      setBusy(false); setJobId(""); setError(cause);
    }
  }

  async function start(url: string, body: unknown) {
    if (busy) return;
    const controller = new AbortController();
    work.current?.abort();
    work.current = controller;
    setBusy(true); setStatus(undefined); setError(undefined);
    try {
      const { job_id } = await api.post<{ job_id: string }>(url, body, { signal: controller.signal });
      if (controller.signal.aborted) return;
      setJobId(job_id);
      await read(job_id, false);
    } catch (cause) {
      if (!controller.signal.aborted) { setBusy(false); setError(cause); }
    }
  }
  return { start, busy, status, error, jobId, cancel: () => void read(jobId, true) };
}

/** A number to `digits` significant figures, without trailing zeros. */
export function figure(value: number, digits = 4): string {
  if (!Number.isFinite(value)) return String(value);
  return Number(value.toPrecision(digits)).toString();
}
/** A share as a percentage with one decimal place. */
export const percent = (value: number) => (100 * value).toFixed(1) + "%";
/** A duration measured in seconds, in milliseconds below one second. */
export const duration = (seconds: number) => seconds < 1 ? `${figure(seconds * 1000, 3)} ms` : `${seconds.toFixed(2)} s`;
/** A piece's text as it can be read: spaces and new lines made visible. */
export const visible = (text: string | null) => text === null ? "(none)" : text.replaceAll(" ", "␣").replaceAll("\n", "↵").replaceAll("\t", "⇥") || "(empty)";

/** 1 / (1 + e^(−score)). */
export const sigmoid = (score: number) => 1 / (1 + Math.exp(-score));

/** The leaf a row lands in, and the boxes it passes on the way, root first. */
export function treePath(nodes: TreeNode[], features: number[]): number[] {
  const path = [0];
  let node = nodes[0];
  while (node && node.feature !== null) {
    node = nodes[features[node.feature]! <= node.threshold! ? node.left! : node.right!]!;
    path.push(node.index);
  }
  return path;
}
