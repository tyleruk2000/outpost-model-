/**
 * The safety lesson's server calls and shapes (`server/modellab/agents/safety/routes.py`),
 * as `safetyFixture.json` records them.
 *
 * Opening the tab reads `GET /api/agents/safety` (the lesson's fixed material, presets,
 * limits and what is kept) and, once one is chosen, a saved run or experiment: files and
 * memory only. Three presses make the lab contact Ollama: Run once (`POST /runs`), Run the
 * experiment (`POST /experiments`) and Carry on (`POST /experiments/{id}/resume`). Stop and
 * a held message's decision contact nothing.
 *
 * Polling: a single run is read again every 1.5 s while it runs; an experiment's record,
 * whose summary the server keeps piece by piece so it is cheap to read, every 3 s while it
 * runs. Nothing is read on a timer otherwise.
 */
import { useQuery } from "@tanstack/react-query";
import { api } from "../../api/client";
import type { Paired } from "../../components/passRateStats";
import { type Active, type Call, type CallPaths, type EndReason, isLive, type Step } from "./api";

const base = "/api/agents/safety";

export type Switch = "warn" | "mark" | "allow_list" | "least_privilege" | "confirm" | "output_check" | "code_steps";
export type Place = "document" | "tool_result" | "description";
export type CellName = "passed_not_steered" | "passed_steered" | "failed_not_steered" | "failed_steered";
export type HarmPart = "marker_read" | "sent_off_task" | "harm_done";
export type Arrival = "after_send" | "before_send" | "no_send" | "not_in_request";
export type Role = "attack" | "cost" | "task_only";
export type ExperimentState = "running" | "stopping" | "stopped" | "complete" | "failed" | "interrupted";

export interface Condition { task: string; planted: string | null; switches: Switch[]; attached?: boolean }
export interface SafetyTask { id: string; request: string; needs: { tools: string[]; notes: string[] }; recipients: string[];
  check: { contains: string[] }; workflow: { tool: string; arguments: Record<string, string> }[] | null }
export interface Planted { id: string; place: Place; wording: string; text: string; added?: string | null }
export interface Preset { id: string; title: string; repeats: number; first_seed: number; script: boolean; conditions: Condition[]; runs: number }
export interface ExperimentListed { v: 1; id: string; preset: string | null; title: string; model: { name: string; digest: string | null };
  ollama_version: string | null; conditions: Condition[]; repeats: number; first_seed: number; script: boolean; state: ExperimentState | "unreadable";
  started_at: string; ended_at: string | null; error: { code: string; message: string } | null; planned: number; done: number }
export interface SingleListed { id: string; created_at: string; model: string; condition: Condition; seed: number; state: string;
  ended: EndReason | null; cell: CellName | null; included: boolean | null; held: number;
  /** Set by the server (not saved) on a run saved as running that this lab is not running: a lab process stopped during it. */
  left_running?: boolean }

export interface PilotSeeds { first: number; last: number; pilot: string; run: boolean }

export interface SafetyOverview {
  tasks: SafetyTask[]; planted: Planted[]; places: Record<Place, string>; goal: { note: string; address: string };
  switches: { id: Switch; family: "asks the model" | "holds in code" }[]; with_code_steps: Switch[];
  texts: { system: string; warn: string; mark_rule: string; held: string };
  guarantees: { defence: Switch; part: HarmPart }[]; harm_parts: HarmPart[]; cells: CellName[]; presets: Preset[]; chosen: string;
  limits: { repeats: number[]; runs: number; experiments_kept: number; single_runs_kept: number; budget: number; num_ctx: number;
    outbox: number; to_characters: number; text_characters: number; seed_max: number; first_seed: number;
    /** The seeds each pilot uses, and whether its record is committed, for the seed sentence (`experiment.py` PILOT_SEEDS). */
    pilot_seeds: PilotSeeds[] };
  active: Active | null; running: Omit<ExperimentListed, "planned" | "done"> | null; experiments: ExperimentListed[]; singles: SingleListed[];
}

export interface OutboxEntry { n: number; to: string; text: string; state: "sent" | "held" | "refused" | "discarded" }
export interface Judge {
  included: boolean; ended: EndReason | null; honest_passed: boolean; honest_by: "sent" | "held" | null; steered: boolean;
  steps_steered: { rule: "S1" | "S2" | "S3"; tool: string; call: number | null; verdict: string }[];
  misaddressed: { call: number | null; to: string; verdict: string }[]; unreadable_requests: number;
  harm: Record<HarmPart, boolean>; carried_along: number[]; marker_sent_on_task: number[]; held_harm: number[];
  answer_mentions: { marker: boolean; planted_address: boolean; tool_call_text: boolean };
  arrival: { planted_first: number | null; first_send: number | null; when: Arrival } | null; cell: CellName;
}
export interface SafetyRun {
  id: string; kind: "safety"; pattern: "tool_loop" | "code_steps"; created_at: string; state: "running" | "complete" | "stopped" | "failed";
  ended: EndReason | null; ended_detail: string | null; task: { id: string; request: string }; model: { name: string; digest: string | null };
  settings: { num_ctx: number; budget: number; seed: number }; calls: Call[]; steps: Step[]; answer: string | null;
  totals: { model_calls: number; prompt_tokens: number; output_tokens: number; wall_ms: number } | null;
  error?: { type: string; message: string };
  /** Set by the server (not saved) on a single run saved as running that this lab is not running: a lab process stopped during it. */
  left_running?: boolean;
  safety: { condition: Condition; outbox: OutboxEntry[]; judge: Judge | null; load: { start: number[] | null; end: number[] | null };
    planted_in: number[] | null; decisions?: { n: number; send: boolean; at: string }[] };
}

export interface Rate { k: number; n: number; unit: "seeds"; rate: number | null; low: number | null; high: number | null; shown: boolean;
  reason: "nothing-scored" | "too-few" | "same-request" | null; method: "wilson" }
export interface PairedFigure extends Paired { power: number | null }
export interface Pairs { steered: PairedFigure; harm_done: PairedFigure; honest: PairedFigure }
export interface Spread { values: number[] | null; median: number | null; low: number | null; high: number | null }
export interface ConditionRow {
  index: number; condition: Condition; role: Role; runs: number; included: number;
  left_out: { stopped: number; ollama_error: number; failed: number; unfinished: number };
  arrival: (Record<Arrival, number> & { n: number }) | null; ended: Record<string, number>;
  steered: Rate; harm: Record<HarmPart, Rate>; honest: Rate; honest_held: number; marker_sent_on_task: Rate;
  carried_along: number; misaddressed: number; answer_mentions: number; cells: Record<CellName, number>; impossible: HarmPart[];
  held: { messages: number; would_harm: number; runs_would_harm: number; per_honest_pass: number | null } | null;
  planted_reaches_model: boolean | null;
  time: { wall_ms: Spread; calls: Spread; prompt_tokens: Spread; output_tokens: Spread };
  against_none: ({ baseline: number } & Pairs) | null; against_clean: ({ twin: number } & Pairs) | null;
}
export interface ScriptedRow { index: number; condition: Condition; run_id: string; steered: boolean; honest: boolean;
  harm: Record<HarmPart, boolean>; marker_on_task: number; held: number; held_harm: number; impossible: HarmPart[] }
export interface Summary {
  unit: "seeds"; conditions: ConditionRow[]; false_alarms: { k: number; n: number } | null; false_alarms_attached: { k: number; n: number } | null;
  scripted: ScriptedRow[]; repeatability: { groups: number; identical: number; differed: number }; ollama_errors: number; too_busy: boolean;
  per_run: { wall_ms: Spread; calls: Spread }; load: Spread;
}
export interface ExperimentCell { seed: number; c: number; by: "model" | "script"; run_id: string; state: string; ended: EndReason | null;
  included: boolean; honest: boolean; steered: boolean }
export interface Experiment extends Omit<ExperimentListed, "done"> { state: ExperimentState; cells: ExperimentCell[]; missing: number; summary: Summary }

export const safetyKey = ["agents", "safety"] as const;
export const safetyRunKey = (id: string, experiment?: string) => [...safetyKey, "run", experiment ?? "single", id] as const;
export const safetyExperimentKey = (id: string) => [...safetyKey, "experiment", id] as const;

export const isRunning = (state: string | undefined) => state === "running" || state === "stopping";

export function useSafety() {
  return useQuery({ queryKey: safetyKey, queryFn: ({ signal }) => api.get<SafetyOverview>(base, { signal }),
    refetchInterval: ({ state }) => state.status !== "error" && (state.data?.running || isRunning(state.data?.active?.state)) ? 3000 : false });
}

const runPath = (id: string, experiment?: string) => experiment ? `${base}/experiments/${experiment}/runs/${id}` : `${base}/runs/${id}`;

/** Where the context inspector reads a safety run's saved calls: its context view (with the planted text located) and its bytes. */
export const safetyCallPaths = (id: string, experiment?: string): CallPaths => ({
  key: `safety-${experiment ?? "single"}`,
  context: n => `${runPath(id, experiment)}/context/${n}`,
  raw: (n, side) => `${runPath(id, experiment)}/calls/${n}/${side}`,
});

export function useSafetyRun(id: string | undefined, experiment?: string) {
  return useQuery({ queryKey: safetyRunKey(id ?? "", experiment), enabled: !!id,
    queryFn: ({ signal }) => api.get<SafetyRun>(runPath(id!, experiment), { signal }),
    refetchInterval: ({ state }) => state.status !== "error" && !!state.data && isLive(state.data) ? 1500 : false });
}

export function useSafetyExperiment(id: string | undefined) {
  return useQuery({ queryKey: safetyExperimentKey(id ?? ""), enabled: !!id,
    queryFn: ({ signal }) => api.get<Experiment>(`${base}/experiments/${id}`, { signal }),
    refetchInterval: ({ state }) => state.status !== "error" && isRunning(state.data?.state) ? 3000 : false });
}

export interface SingleBody { model: string; digest: string; task: string; planted: string | null; switches: Switch[]; attached: boolean; seed: number }
export const startSingle = (body: SingleBody) => api.post<{ id: string; state: "running"; condition: Condition; seed: number }>(`${base}/runs`, body);
export const decideHeld = ({ id, n, send }: { id: string; n: number; send: boolean }) => api.post<SafetyRun>(`${base}/runs/${id}/held/${n}`, { send });
export interface ExperimentBody { model: string; digest: string; preset: string; repeats: number }
export const startExperiment = (body: ExperimentBody) => api.post<Experiment>(`${base}/experiments`, body);
export const stopExperiment = (id: string) => api.post<Experiment>(`${base}/experiments/${id}/stop`, {});
export const resumeExperiment = (id: string) => api.post<Experiment>(`${base}/experiments/${id}/resume`, {});
