/**
 * The control lab's own routes for its machines (server: `server/modellab/fleet/
 * controller_routes.py`). Listing reads files only; a check asks the machine once,
 * because the person pressed Check; adding sends one signed `hello`.
 *
 * The fleet key is sent once, in the body of the add, and never given back. It is not
 * kept anywhere here: not in a query or mutation cache (the add is a plain call, not a
 * `useMutation`, whose cache would hold its variables), not in storage, not in a URL,
 * and never in an error (the server never repeats it).
 */

import { api } from "../../api/client";

/** What a machine said about itself in its last `hello` (`machines._reported`). Read from
 * a machine: every field is checked for its type where it is shown. */
export interface MachineReport {
  name?: unknown;
  operating_system?: unknown;
  torch_version?: unknown;
  container?: unknown;
  devices?: unknown;
  memory_bytes?: unknown;
  free_disk_bytes?: unknown;
  max_dataset_bytes?: unknown;
  queue_room?: unknown;
  kinds?: unknown;
}

/** A machine's `status` at its last check (`machines.status_dict`), with when it was heard. */
export interface MachineStatus {
  time?: unknown;
  free_disk_bytes?: unknown;
  memory_bytes?: unknown;
  devices?: unknown;
  queued?: unknown;
  active?: unknown;
  heard_at?: unknown;
}

/** One stored machine (`machines.view`). Never holds its key. */
export interface MachineView {
  machine: string;
  name: string;
  address: string | null;
  short_key_id: string | null;
  protocol: number | null;
  lab_version: string | null;
  added_at: number | null;
  last_heard_at: number | null;
  last_checked_at: number | null;
  /** "reachable", or the code of the last check's refusal. */
  last_state: string | null;
  last_status: MachineStatus | null;
  reported: MachineReport | null;
  identity_changed: { answered: string; at: number | null } | null;
  damaged: boolean;
}

/** What one check found (`controller_routes.check_machine`). */
export interface CheckResult {
  machine: MachineView;
  /** "reachable", or a fleet error code. */
  state: string;
  /** The refusal: its code, the lab's message and hint, and its checked fields. */
  detail: Record<string, unknown> | null;
  status: MachineStatus | null;
  checked_at: number;
}

export interface AddMachineBody {
  name: string;
  address: string;
  key: string;
}

export const machinesQuery = {
  queryKey: ["fleet", "machines"] as const,
  queryFn: ({ signal }: { signal?: AbortSignal }) => fetchMachines(signal),
};

/** The stored machines. No machine is contacted. */
export function fetchMachines(signal?: AbortSignal): Promise<MachineView[]> {
  return api.get<MachineView[]>("/api/fleet/machines", { signal });
}

/** Ask one machine now (`hello`, then `status`). Only from a press of Check. */
export function checkMachine(machine: string): Promise<CheckResult> {
  return api.get<CheckResult>(`/api/fleet/machines/${encodeURIComponent(machine)}/check`);
}

/** Add a machine: exactly `{name, address, key}`, as the server reads it. */
export function addMachine(body: AddMachineBody): Promise<MachineView> {
  return api.post<MachineView>("/api/fleet/machines", { name: body.name, address: body.address, key: body.key });
}

// ---------------------------------------------------------------- sending a run (T9 routes)

/** One thing that would leave this computer (`send.preview`'s `leaving`). Written by this
 * lab from its own records; names were cleaned there and are cleaned again where shown. */
export interface LeavingItem {
  what: "dataset" | "tokeniser" | "settings";
  name?: unknown;
  bytes?: unknown;
  passages?: unknown;
  sources?: unknown;
  sources_total?: unknown;
  documents?: unknown;
  document_names?: unknown;
  kind?: unknown;
  vocab_size?: unknown;
  private?: unknown;
}

export type SendState = "preview" | "confirmed" | "done" | "refused" | "abandoned";
export type SendStep = "announce" | "upload" | "preparing" | "tokeniser" | "run" | "done" | "refused";

/** A send as this lab keeps it (`send.view`). Never holds a key or a path. */
export interface SendView {
  request_id: string;
  machine: string | null;
  machine_name: unknown;
  run: string | null;
  state: SendState | null;
  step: SendStep | null;
  waiting: boolean;
  needs: { dataset: boolean; tokeniser: boolean } | null;
  leaving: LeavingItem[] | null;
  settings: Record<string, unknown> | null;
  not_sent: unknown;
  run_name: unknown;
  controller_name: unknown;
  device: string | null;
  /** The devices the machine reported in its hello (checked by `schemas.py`). */
  devices: unknown;
  address: unknown;
  address_kind: unknown;
  plain_http: unknown;
  lab_versions: { here?: unknown; there?: unknown } | null;
  private_needed: boolean;
  confirm_private: boolean;
  created_at: number | null;
  expires_at: number | null;
  confirmed_at: number | null;
  updated_at: number | null;
  /** Why the preview refused before anything left (`fleet_data_too_large`, with `bytes` and `limit`). */
  refusal: Record<string, unknown> | null;
  /** What stopped the last step (kept, the page may try again) or ended the send. */
  error: Record<string, unknown> | null;
  left_on_machine: string[];
  /** How many times the data was sent again because the machine lost it. */
  resends: number;
  /** The run's creation was sent; its answer may have been lost. */
  create_tried: boolean;
  remote_run: { machine: string; run_id: string } | null;
  /** Only on a preview's answer: what the confirmation must return. */
  confirmation?: string | null;
  abandoned_at_step?: string | null;
}

export interface ConfirmSendBody {
  request_id: string;
  confirmation: string;
  device: string;
  send_data: boolean;
  confirm_private: boolean;
}

export const sendsQuery = {
  queryKey: ["fleet", "sends"] as const,
  queryFn: ({ signal }: { signal?: AbortSignal }) => api.get<SendView[]>("/api/fleet/sends", { signal }),
};

/** What sending run `run` to `machine` would send. Asks the machine `hello` and `have`;
 * nothing of the run or its data leaves. Only from a press of See what would be sent. */
export function previewSend(machine: string, run: string): Promise<SendView> {
  return api.post<SendView>(`/api/fleet/machines/${encodeURIComponent(machine)}/send-preview`, { run });
}

/** The person's confirmation of a preview. The server makes no exchange. */
export function confirmSend(body: ConfirmSendBody): Promise<SendView> {
  return api.post<SendView>("/api/fleet/sends", {
    request_id: body.request_id, confirmation: body.confirmation, device: body.device,
    send_data: body.send_data, confirm_private: body.confirm_private,
  });
}

/** Take the send at most one exchange further. */
export function advanceSend(requestId: string): Promise<SendView> {
  return api.post<SendView>(`/api/fleet/sends/${encodeURIComponent(requestId)}/advance`, {});
}

/** End a send that is not done; its export here is removed. No exchange. */
export function abandonSend(requestId: string): Promise<SendView> {
  return api.post<SendView>(`/api/fleet/sends/${encodeURIComponent(requestId)}/abandon`, {});
}

// ---------------------------------------------------------------- runs sent to machines

/** A run sent to a machine, as this lab keeps its copy (`remote_runs.view`). Everything
 * but `machine`, `run_id`, `from_run` and this lab's own times is what the machine
 * reported: checked by `schemas.py` for its type, shown as reported. */
export interface RemoteRunView {
  machine: string;
  machine_name: unknown;
  machine_removed: boolean;
  run_id: string;
  from_run: unknown;
  sent_at: unknown;
  private: boolean;
  settings: unknown;
  data: unknown;
  status: unknown;
  step: unknown;
  total_steps: unknown;
  error: unknown;
  losses: unknown;
  summary: unknown;
  environment: unknown;
  trained_on: unknown;
  lab_version: unknown;
  device: unknown;
  heard_at: unknown;
  checked_at: unknown;
  last_state: unknown;
  last_error: unknown;
  deleted_on_machine_at: unknown;
  not_yours_at: unknown;
  stop_asked_at: unknown;
  stop_error: unknown;
  settled: boolean;
  copy: { metrics_rows?: unknown; hardware_rows?: unknown; bytes?: unknown; full?: unknown; diverged_at?: unknown; refetches?: unknown } | null;
}

/** One row of the copy, with when this lab fetched it. */
export interface CopiedRow {
  fetched_at: unknown;
  row: unknown;
}

export interface CopyPage {
  run: RemoteRunView;
  rows: CopiedRow[];
  hardware: CopiedRow[];
  next: { metrics: number; hardware: number };
  more: { metrics: boolean; hardware: boolean };
  damaged: boolean;
}

/** The answer to one follow: the rows this request added to the copy. */
export interface ProgressAnswer {
  run: RemoteRunView;
  rows: unknown[];
  hardware: unknown[];
  more: { metrics?: unknown; hardware?: unknown };
  error: Record<string, unknown> | null;
  diverged: boolean;
}

export interface StopAnswer {
  run: RemoteRunView;
  error: Record<string, unknown> | null;
  outcome: string | null;
}

const remotePath = (machine: string, run: string) => `/api/fleet/runs/${encodeURIComponent(machine)}/${encodeURIComponent(run)}`;

export const remoteRunsQuery = {
  queryKey: ["fleet", "runs"] as const,
  queryFn: ({ signal }: { signal?: AbortSignal }) => api.get<RemoteRunView[]>("/api/fleet/runs", { signal }),
};

export function remoteRunQuery(machine: string, run: string) {
  return {
    queryKey: ["fleet", "runs", machine, run] as const,
    queryFn: ({ signal }: { signal?: AbortSignal }) => api.get<RemoteRunView>(remotePath(machine, run), { signal }),
  };
}

/** Rows of the copy as kept here; no machine is contacted. */
export function fetchCopy(machine: string, run: string, after: number, hardwareAfter: number, signal?: AbortSignal): Promise<CopyPage> {
  return api.get<CopyPage>(`${remotePath(machine, run)}/copy?after=${after}&hardware_after=${hardwareAfter}`, { signal });
}

/** Ask the machine once for the run's report and one page of each kind of row. */
export function followRemoteRun(machine: string, run: string): Promise<ProgressAnswer> {
  return api.get<ProgressAnswer>(`${remotePath(machine, run)}/progress`);
}

/** Ask the machine to stop the run, as its own Stop does. */
export function stopRemoteRun(machine: string, run: string): Promise<StopAnswer> {
  return api.post<StopAnswer>(`${remotePath(machine, run)}/stop`, {});
}

/** The address of a copy's page in this lab. */
export function remoteRunPath(machine: string, run: string): string {
  return `/machines/${encodeURIComponent(machine)}/runs/${encodeURIComponent(run)}`;
}
