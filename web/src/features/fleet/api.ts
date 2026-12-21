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
