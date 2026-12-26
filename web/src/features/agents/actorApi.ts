/**
 * An agent that sleeps: the server calls of `/api/agents/actors` (server/modellab/agents/
 * actor_routes.py, actor_host.py) and the shapes they return. Every GET reads the agent's
 * files and sends nothing to Ollama; only Send and wake, Deliver due timers and Wake to
 * carry on start a wake, which does.
 */
import { useQuery } from "@tanstack/react-query";
import { api } from "../../api/client";

export type CrashPoint = "call:1" | "call:2" | "effect_key" | "effect_done";
export type ActorState = "asleep" | "awake" | "crashed" | "locked" | "damaged";
export type WakeOutcome = "slept" | "crashed" | "stopped" | "locked" | "orphaned" | "failed" | "ended_with_lab";
export type MessageStatus = "waiting" | "open" | "handled" | "failed" | "discarded";

export interface ActorModel { name: string; digest: string }
export interface Held { name: string; pid: number | null; started_at: string; wake: number }
export interface ActorSummary {
  name: string; model?: ActorModel; created_at?: string; state: ActorState; held?: Held | null;
  pending?: number; due?: number; damaged?: string[];
  /** Set when the agent's state could not be read at all. */
  error?: { code: string; message: string };
}
export interface ActorLimits {
  actors: number; message_chars: number; waiting: number; memory: number; memory_chars: number; timers: number;
  minutes: string[]; board_chars: number; bytes: Record<string, number>; messages_per_wake: number; history: number;
  budget: number; num_ctx: number; wake_seconds: number; startup_seconds: number;
}
export interface ActorExample {
  about: string; actor: string; model: string; message: string; timer_note_contains: string;
  board: { contains: string[]; lines_in_wake: number }; memory_contains: string; timers_set: number;
}
export interface ActorsOverview { actors: ActorSummary[]; held: Held | null; limits: ActorLimits; crash_points: CrashPoint[]; example: ActorExample }

export interface ActorFile { name: string; file: string; bytes: number | null; sha256: string | null; damaged: boolean; path?: string }
export interface MailboxMessage {
  id: string; kind: "message" | "timer"; text: string; at?: string; timer?: string | null; status: MessageStatus;
  turn: number | null; run_id: string | null; attempt: number | null; ended: string | null; detail: string | null;
}
export interface Timer {
  id: string; minutes: string; note: string; set_at: string; due_at: string; status: "waiting" | "due" | "delivered";
  due_in_s?: number; due_for_s?: number; delivered_at?: string; message?: string; late_s?: number;
}
export interface TurnEntry {
  message: string; run_id: string; turn: number; attempt: number; state: "open" | "handled" | "failed" | "discarded";
  started_at: string; ended: string | null; detail?: string | null; ended_at?: string;
}
export interface WakeReport {
  version: 1; outcome: string; error: { code: string; message: string; hint?: string | null } | null;
  turns: { message: string; run_id: string; turn: number; attempt: number; state: string; sent: number; replayed: number; ended: string | null }[];
  measures: { first_request_ms: number | null; first_request_cpu_s: number | null; end_cpu_s: number; wall_ms: number;
    first_request: "sent" | "replayed" | null; maxrss_bytes: number; state_bytes_start: number | null };
  ready_cpu_s?: number; pid?: number;
}
export interface Wake {
  n: number; id: string; trigger: "message" | "timer" | "wake"; crash_at: CrashPoint | null; model?: ActorModel;
  started_at: string; ended_at: string | null; pid: number | null; outcome: WakeOutcome | null;
  exit_status?: number | null; signal?: number | null; signal_name?: string | null;
  cold_start_ms?: number | null; wall_ms?: number | null; report?: WakeReport | null;
  error?: { code: string; message: string; hint?: string | null } | null; settled_at?: string;
}
export interface ActorTotals {
  wakes: number; end_unknown: number; awake_s: number; unknown_s: number; asleep_s: number; cpu_s: number; cpu_wakes: number;
  calls_sent: number; calls_replayed: number; prompt_tokens: number; output_tokens: number;
}
export interface ActorView {
  actor: { version: number; name: string; model: ActorModel; created_at: string } | null;
  state: ActorState; damaged: string[]; held: Held | null; lock: { held_by_other_process: boolean; pid: number | null };
  files: ActorFile[]; sizes: Record<string, number>; mailbox: MailboxMessage[]; mailbox_total: number; pending: string[];
  timers: Timer[]; deliveries: { timer: string; message: string; at: string }[];
  turns: TurnEntry[]; turns_total: number; open_turn: TurnEntry | null; wakes: Wake[]; totals: ActorTotals;
  full: { mailbox: boolean; timers: boolean; memory: boolean; wakes: boolean }; now: string;
}
export interface ActorCheck { passed: boolean; checks: { name: string; passed: boolean; detail: string }[] }

/** The parts of a turn's run record (an ordinary agents run, `kind: "actor"`) that only a turn has. */
export interface TurnAttempt { n: number; started_at: string; sent: number; replayed: number; ended: string | null;
  replayed_steps?: string[]; ended_at?: string }
export interface TurnRecordPart { name: string; message: string; turn: number; today: string; attempts: TurnAttempt[] }

export const actorsBase = "/api/agents/actors";
export const actorsKey = ["agents", "actors"] as const;
export const actorKey = (name: string) => ["agents", "actors", name] as const;
const path = (name: string) => `${actorsBase}/${encodeURIComponent(name)}`;

/** Every actor and the limits. Read again each second while any wake runs, otherwise not. */
export function useActors() {
  return useQuery({ networkMode: "always", queryKey: actorsKey, queryFn: ({ signal }) => api.get<ActorsOverview>(actorsBase, { signal }),
    refetchInterval: ({ state }) => state.data?.held ? 1000 : false });
}

/** One actor's files and wakes. Read again each second while it is awake, otherwise not (asleep, nothing changes by itself). */
export function useActor(name: string | undefined) {
  return useQuery({ networkMode: "always", retry: false, enabled: !!name, queryKey: actorKey(name ?? ""),
    queryFn: ({ signal }) => api.get<ActorView>(path(name!), { signal }),
    refetchInterval: ({ state }) => state.data?.state === "awake" ? 1000 : false });
}

/** The worked example's code check, run by the server on the agent's files now (a GET: reads only). */
export function useActorCheck(name: string | undefined, version: string, enabled: boolean) {
  return useQuery({ networkMode: "always", retry: false, enabled: !!name && enabled, queryKey: ["agents", "actors", name, "check", version],
    queryFn: ({ signal }) => api.get<ActorCheck>(`${path(name!)}/check`, { signal }) });
}

/** One of the agent's files as its bytes on disk, as text. `file` is a name from the file list's `file` field. */
export function useActorFile(name: string | undefined, file: string | undefined, version: string, enabled = true) {
  return useQuery({ networkMode: "always", retry: false, enabled: !!name && !!file && enabled,
    queryKey: ["agents", "actors", name, "file", file, version],
    queryFn: async ({ signal }) => (await api.getBlob(`${path(name!)}/files/${encodeURIComponent(file!)}`, { signal })).text() });
}

/** Makes the folder and actor.json; nothing is sent to Ollama. */
export const createActor = (body: { name: string; model: string; digest: string }) => api.post<ActorView>(actorsBase, body);
/** `wake: false` writes one mailbox file and sends nothing; `wake: true` also starts a wake, which contacts Ollama. */
export const sendMessage = ({ name, text, wake, crash_at }: { name: string; text: string; wake: boolean; crash_at: CrashPoint | null }) =>
  api.post<{ message: string; wake: Wake | null; actor: ActorView }>(`${path(name)}/messages`, { text, wake, crash_at });
export const deliverTimers = ({ name, crash_at }: { name: string; crash_at: CrashPoint | null }) =>
  api.post<{ delivered: string[]; wake: Wake; actor: ActorView }>(`${path(name)}/deliver`, { crash_at });
export const wakeActor = ({ name, crash_at }: { name: string; crash_at: CrashPoint | null }) =>
  api.post<{ wake: Wake; actor: ActorView }>(`${path(name)}/wake`, { crash_at });
export const stopProcess = (name: string) => api.delete<{ actor: ActorView }>(`${path(name)}/process`);
export const discardTurn = (name: string) => api.post<{ discarded: string; actor: ActorView }>(`${path(name)}/discard`, {});
/** The address a file is read from, for saying what was read. */
export const actorFilePath = (name: string, file: string) => `${path(name)}/files/${file}`;
