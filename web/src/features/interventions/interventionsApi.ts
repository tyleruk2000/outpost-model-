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
  readings: { resid_difference: (number | null)[][]; head_difference: (number | null)[][] };
  reverse: ReverseCell[];
  ablations: Ablation[];
  conditions: {
    threads: number;
    load_before: number | null;
    load_after: number | null;
    seconds: number;
    torch: string;
    training_running?: { at_start: boolean | null; at_end: boolean | null };
  };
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
  /** Ready or saved: the map, or a refused pair's checks (with no `maps`). */
  result?: MapResult | CheckReply;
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

  async function start(pinned: Pinned, pair: PairInput) {
    if (starting || (status && !isFinished(status.state))) return;
    work.current?.abort();
    clearTimeout(timer.current);
    const controller = new AbortController();
    work.current = controller;
    setStarting(true); setStatus(undefined); setError(undefined); ticket.current = "";
    try {
      const first = await api.post<JobStatus>(`${BASE}/start`, pairBody(pinned, pair), { signal: controller.signal });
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
    status, error, starting, saving, running, start, stop: () => void read("cancel"), save, reset,
    /** Read the status again after a failed read. */
    retry: () => { setError(undefined); void read("status"); },
  };
}
