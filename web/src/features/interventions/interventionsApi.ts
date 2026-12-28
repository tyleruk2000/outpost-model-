/**
 * The "Swap one activation" lesson's requests (`server/modellab/interventions/routes.py`) and
 * the shapes of their replies, as the server's own code writes them (`job.py`, `jobs.py`,
 * `records.py`; `interventionsFixture.json` is made through those routes).
 *
 * Opening the screen reads the overview and the saved maps only. A check, a search and a
 * map each read one exact saved step through the microscope's one saved-state slot, and
 * only when a button is pressed.
 */
import { useEffect, useRef, useState } from "react";
import { api, ApiError } from "../../api/client";
import type { SavedArchitecture } from "../microscope";

const BASE = "/api/interventions";

export interface Limits {
  min_positions: number;
  max_positions: number;
  told_apart: number;
  many_changes: number;
  max_runs: number;
  max_multiply_adds: number;
  max_archive_bytes: number;
  deadline_seconds: number;
  /** "Average over 50 pairs" has a time limit of its own. */
  average_deadline_seconds: number;
  average_pairs: number;
  check_deadline_seconds: number;
  ready_seconds: number;
  differs: number;
  does_not_matter: number;
  max_reverse_cells: number;
  max_prompt_characters: number;
}

export interface Kept {
  maps: number;
  bytes: number;
  max_maps: number;
  max_bytes: number;
  max_map_bytes: number;
}

export interface Overview {
  limits: Limits;
  kept: Kept;
  /** A map's worker or a check holds the saved-state slot now. */
  busy: boolean;
}

export interface Source {
  run_id: string;
  step: number;
  revision: string;
  format: string;
}

export interface PromptTokens {
  ids: number[];
  pieces: string[];
}

export type CheckName = "same_length" | "within_limit" | "something_changed" | "one_fact" | "two_answers"
  | "clean_right" | "told_apart" | "corrupted_prefers" | "unknown_token";

export interface Check {
  name: CheckName | string;
  outcome: "passed" | "failed" | "caution" | "not_run" | string;
  message: string;
  numbers: Record<string, unknown>;
  explanation: string | null;
}

export interface Plan {
  runs: number;
  multiply_adds: number;
  max_runs: number;
  max_multiply_adds: number;
  /** Whether a linear probe is trained beside this map (a written-shape pair on a copying-task run); absent before the lab drew one. */
  probe?: boolean;
  /** Scaled from the last map this lab drew; null before any. */
  estimate?: { seconds: number; from_seconds: number; from_multiply_adds: number; threads: number; load_now: number } | null;
}

/** The pair checks' reply (`POST /check`), and the start of every map's result. */
export interface CheckReply {
  source: Source;
  architecture: SavedArchitecture;
  tokeniser: { type: string; sha256: string };
  prompts: { clean: PromptTokens; corrupted?: PromptTokens; changed?: number[] };
  usable: boolean;
  checks: Check[];
  answers?: { ids: number[]; pieces: string[]; chosen_by_model: boolean[] };
  margins?: { clean: number; corrupted: number; gap: number };
  top?: string[];
  plan?: Plan;
}

export interface SuggestReply {
  source: Source;
  prompts: { clean: PromptTokens };
  checks: Check[];
  suggestion?: {
    tried: number;
    changed_top: number;
    largest_gap: number | null;
    best: { text: string; ids: number[]; position: number; answers: PromptTokens; gap: number } | null;
    candidates: number;
    threshold: number;
    seconds: number;
    threads: number;
  };
}

/** One map: `rows` × `columns` patched runs, each with its raw margin, its restored share and whether it flipped. */
export interface PatchTable {
  kind: "resid" | "outputs" | "heads";
  rows: string[];
  columns: string[];
  margins: number[][];
  restored: number[][];
  flips: boolean[][];
}

export interface HeadByPosition {
  layer: number;
  head: number;
  margins: number[];
  restored: number[];
  flips: boolean[];
}

export interface ReverseCell {
  layer: number;
  position: number;
  margin: number;
  /** (margin of the clean run with the corrupted vector − clean margin) ÷ gap. */
  moved: number;
  restored: number;
  both_under: boolean;
}

export interface Ablation {
  layer: number;
  head: number;
  zero: number;
  mean: number;
}

export interface MapResult extends CheckReply {
  maps: { resid: PatchTable; outputs: PatchTable; heads: PatchTable; head_by_position: HeadByPosition[] };
  readings: {
    resid_difference: (number | null)[][];
    head_difference: (number | null)[][];
    /** Section 6's third map: the probe at every residual site, for a written-shape pair on a copying-task run; absent in maps saved before it was drawn. */
    probe?: ProbeResult | null;
    /** Why there is no probe: the run was not trained on the copying text, its tokeniser does not read one letter a token, or the pair is of another shape. */
    probe_reason?: ProbeReason | null;
  };
  reverse: ReverseCell[];
  ablations: Ablation[];
  conditions: {
    threads: number;
    load_before: number | null;
    load_after: number | null;
    seconds: number;
    /** The probe's share of `seconds`, when one was trained beside the map. */
    probe_seconds?: number;
    torch: string;
    training_running?: { at_start: boolean | null; at_end: boolean | null };
  };
}

/** A run trained on the lab's copying text, as the server reads it from the run's own record. */
export interface CopyingRun {
  form: "fixed" | "varying";
  seed: number;
  lines: number;
  dataset_id: string | null;
  suggested_steps: number;
  suggested_learning_rate: number;
  /** What the run itself was trained with, from its own record. */
  trained_with: { steps: number | null; learning_rate: number | null; seed: number | null };
  tries: CopyingTries;
  stuck_loss: number;
}

/** The lab's own tries of the copying task through Train (`copying.TRIES`): runs that learnt to copy of runs tried. */
export interface CopyingTries {
  suggested: { learnt: number; runs: number };
  default_learning_rate: { learning_rate: number; learnt: number; runs: number } | null;
}

export interface WrittenPairText {
  clean: string;
  corrupted: string;
  clean_answer: string;
  corrupted_answer: string;
  seed: number;
  changed: number;
}

/** `GET /copying?run_id=…`: whether the run was trained on the copying text, and the pair the lab writes. */
export interface CopyingReply {
  copying: CopyingRun | null;
  pair: WrittenPairText;
  pairs: number;
  min_usable: number;
}

/** `POST /copying-dataset`: the dataset and character tokeniser made (or found again). */
export interface CopyingDataset {
  form: "fixed" | "varying";
  seed: number;
  lines: number;
  bytes: number;
  title: string;
  dataset_id: string;
  tokeniser_id: string;
  vocab_size: number;
  made: boolean;
  steps: number;
  learning_rate: number;
  tries: CopyingTries;
  stuck_loss: number;
}

/** One averaged map: each cell's mean, 10th and 90th percentile over the usable written pairs; null under the minimum. */
export interface AveragedTable {
  kind: "resid" | "heads";
  rows: string[];
  columns: string[];
  mean: number[][] | null;
  p10: number[][] | null;
  p90: number[][] | null;
}

export interface WrittenPairResult {
  clean: string;
  corrupted: string;
  answers: string[];
  usable: boolean;
  failed: string[];
  gap: number | null;
}

export type ProbeReason = "not_copying" | "tokeniser" | "other_shape";

export interface ProbeResult {
  accuracy: number[][];
  control: number[][];
  chance: number;
  label_position: number;
  train: { pairs: number; seed: number };
  test: { pairs: number; seed: number };
  steps: number;
  learning_rate: number;
  probe_seed: number;
  control_kind: string;
  seconds: number;
  position_labels: string[];
  rows: string[];
}

/** "Average over 50 pairs" (`POST /average`): the job's result. */
export interface AverageResult {
  source: Source;
  architecture: SavedArchitecture;
  tokeniser: { type: string; sha256: string };
  copying: CopyingRun;
  average: {
    seed: number;
    pairs: number;
    usable: number;
    min_usable: number;
    written: WrittenPairResult[];
    position_labels: string[];
    resid: AveragedTable;
    heads: AveragedTable;
  };
  probe: ProbeResult;
  conditions: MapResult["conditions"];
}

export interface SavedSummary {
  id: string;
  made_at: string;
  private: boolean;
  run_id: string;
  step: number;
  format: string;
  positions: number;
  gap: number;
  disk_bytes: number;
}

export interface SavedMap extends MapResult {
  id: string;
  made_at: string;
  private: boolean;
}

export type JobState = "running" | "stopping" | "ready" | "saved" | "stopped" | "failed" | "timed_out";

export interface JobStatus {
  ticket: string;
  state: JobState;
  stage: string;
  done: number;
  total: number | null;
  elapsed_seconds: number;
  deadline_seconds: number;
  holds_saved_state_slot: boolean;
  /** Finished jobs: how long the lab still holds this job, in seconds. */
  kept_seconds?: number;
  load_at_end?: number;
  cores?: number | null;
  error?: { code: string; message: string; hint: string | null };
  /** Ready or saved: the map, a refused pair's checks (with no `maps`), or an average over written pairs. */
  result?: MapResult | CheckReply | AverageResult;
  record?: SavedSummary;
}

/** The saved step, its revision checked, and the person's privacy answer. */
export interface Pinned {
  run_id: string;
  step: number;
  expected_revision: string;
  confirm_private: boolean;
}

export interface PairInput {
  clean: string;
  corrupted: string;
  clean_answer: string;
  corrupted_answer: string;
}

export const overviewQuery = {
  queryKey: ["interventions", "overview"] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<Overview>(`${BASE}/overview`, { signal }),
};

export const recordsQuery = {
  queryKey: ["interventions", "records"] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<{ maps: SavedSummary[]; kept: Kept }>(`${BASE}/records`, { signal }),
};

export function recordQuery(id: string, confirmPrivate: boolean) {
  return {
    queryKey: ["interventions", "record", id, confirmPrivate] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) =>
      api.get<SavedMap>(`${BASE}/records/${encodeURIComponent(id)}${confirmPrivate ? "?confirm_private=true" : ""}`, { signal }),
  };
}

/** The address of a saved map's JSON, as the server keeps it. */
export function recordPath(id: string, confirmPrivate: boolean): string {
  return `${BASE}/records/${encodeURIComponent(id)}${confirmPrivate ? "?confirm_private=true" : ""}`;
}

/** The request body: empty answers are left out, so the server takes each prompt's top token. */
function pairBody(pinned: Pinned, pair: PairInput) {
  return {
    ...pinned, clean: pair.clean, corrupted: pair.corrupted,
    ...(pair.clean_answer !== "" ? { clean_answer: pair.clean_answer } : {}),
    ...(pair.corrupted_answer !== "" ? { corrupted_answer: pair.corrupted_answer } : {}),
  };
}

export function checkPair(pinned: Pinned, pair: PairInput, signal?: AbortSignal): Promise<CheckReply> {
  return api.post<CheckReply>(`${BASE}/check`, pairBody(pinned, pair), { signal });
}

export function suggestCorrupted(pinned: Pinned, clean: string, signal?: AbortSignal): Promise<SuggestReply> {
  return api.post<SuggestReply>(`${BASE}/suggest`, { ...pinned, clean }, { signal });
}

export function hasMaps(result: JobStatus["result"]): result is MapResult {
  return !!result && "maps" in result;
}

export function hasAverage(result: JobStatus["result"]): result is AverageResult {
  return !!result && "average" in result;
}

export function copyingQuery(runId: string) {
  return {
    queryKey: ["interventions", "copying", runId] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) => api.get<CopyingReply>(`${BASE}/copying?run_id=${encodeURIComponent(runId)}`, { signal }),
  };
}

export function makeCopyingDataset(form: CopyingRun["form"], seed: number): Promise<CopyingDataset> {
  return api.post<CopyingDataset>(`${BASE}/copying-dataset`, { form, seed });
}

/** Train's form, filled in from the address (`TrainForm.tsx` reads every field it names). */
export function trainAddress(made: Pick<CopyingDataset, "dataset_id" | "tokeniser_id" | "steps" | "learning_rate" | "seed">): string {
  const params = new URLSearchParams({ dataset_id: made.dataset_id, tokeniser_id: made.tokeniser_id, steps: String(made.steps),
    learning_rate: String(made.learning_rate), seed: String(made.seed) });
  return `/train?${params.toString()}`;
}

const FINISHED: ReadonlySet<JobState> = new Set(["ready", "saved", "stopped", "failed", "timed_out"]);
export const isFinished = (state: JobState) => FINISHED.has(state);

/** How often a running map's status is read. */
export const POLL_MS = 400;

/**
 * One map job: start it, read its status until it ends, stop it, save it. The ticket is a
 * capability held only in this hook's memory; a reload loses it, as a restart of the lab does.
 */
export function useMapJob() {
  const [status, setStatus] = useState<JobStatus>();
  const [error, setError] = useState<unknown>();
  const [starting, setStarting] = useState(false);
  const [saving, setSaving] = useState(false);
  const work = useRef<AbortController | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const ticket = useRef<string>("");
  useEffect(() => () => { work.current?.abort(); clearTimeout(timer.current); }, []);

  async function read(path: "status" | "cancel") {
    const controller = work.current;
    if (!controller || controller.signal.aborted || !ticket.current) return;
    clearTimeout(timer.current);
    try {
      const next = await api.post<JobStatus>(`${BASE}/${path}`, { ticket: ticket.current }, { signal: controller.signal });
      if (controller.signal.aborted) return;
      setStatus(next);
      if (!isFinished(next.state)) timer.current = setTimeout(() => void read("status"), POLL_MS);
    } catch (cause) {
      if (controller.signal.aborted) return;
      setError(cause);
      // A restart of the lab forgets the job: the server's words say so; nothing is still running here.
      if (cause instanceof ApiError && cause.code === "intervention_job_not_found") { ticket.current = ""; setStatus(undefined); }
    }
  }

  /** Draw the maps of one pair (`POST /start`). */
  const start = (pinned: Pinned, pair: PairInput) => begin("start", pairBody(pinned, pair));
  /** Average over the lab's written pairs on a copying-task run, and train the probe (`POST /average`). */
  const startAverage = (pinned: Pinned) => begin("average", pinned);

  async function begin(path: "start" | "average", body: object) {
    if (starting || (status && !isFinished(status.state))) return;
    work.current?.abort();
    clearTimeout(timer.current);
    const controller = new AbortController();
    work.current = controller;
    setStarting(true); setStatus(undefined); setError(undefined); ticket.current = "";
    try {
      const first = await api.post<JobStatus>(`${BASE}/${path}`, body, { signal: controller.signal });
      if (controller.signal.aborted) return;
      ticket.current = first.ticket;
      setStatus(first);
      if (!isFinished(first.state)) timer.current = setTimeout(() => void read("status"), POLL_MS);
    } catch (cause) {
      if (!controller.signal.aborted) setError(cause);
    } finally {
      if (work.current === controller) setStarting(false);
    }
  }

  async function save() {
    if (saving || !ticket.current) return;
    setSaving(true); setError(undefined);
    try {
      await api.post(`${BASE}/save`, { ticket: ticket.current });
      await read("status");
    } catch (cause) {
      setError(cause);
      // A map past its hold is forgotten: say so in the server's words, and keep no stale result.
      if (cause instanceof ApiError && cause.code === "intervention_job_not_found") setStatus(undefined);
    } finally {
      setSaving(false);
    }
  }

  function reset() {
    work.current?.abort();
    clearTimeout(timer.current);
    ticket.current = "";
    setStatus(undefined); setError(undefined); setStarting(false);
  }

  const running = starting || (!!status && !isFinished(status.state));
  return {
    status, error, starting, saving, running, start, startAverage, stop: () => void read("cancel"), save, reset,
    /** Read the status again after a failed read. */
    retry: () => { setError(undefined); void read("status"); },
  };
}
