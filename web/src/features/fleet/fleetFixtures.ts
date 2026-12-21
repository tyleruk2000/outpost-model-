/** Machines as the server lists them, for the Machines screen's tests. */

import type { CheckResult, MachineView } from "./api";

export const MACHINE = "a1".repeat(16);
export const OTHER = "b2".repeat(16);
/** The fake machine's hostile names (server/tests/fleet_fake_peer.py SCRIPT and BIDI). */
export const SCRIPT = "<img src=x onerror=alert(1)>";
export const BIDI = "Desk‮pot\nname​";

/** 21 December 2026, 10:00:00 UTC, in seconds. */
export const HEARD = 1_797_847_200;

export function machineView(over: Partial<MachineView> = {}): MachineView {
  return {
    machine: MACHINE,
    name: "Desk",
    address: "http://192.168.1.20:8321",
    short_key_id: "1a2b3c4d5e6f",
    protocol: 1,
    lab_version: "0.1.0",
    added_at: HEARD - 600,
    last_heard_at: HEARD,
    last_checked_at: HEARD,
    last_state: "reachable",
    last_status: {
      time: HEARD, free_disk_bytes: 52_000_000_000, memory_bytes: 16_000_000_000, devices: ["cpu", "cuda"], queued: 2,
      active: { kind: "gpt", status: "running", step: 120, total_steps: 400, device: "cuda", sent_by_you: false, run_id: null },
      heard_at: HEARD,
    },
    reported: {
      name: "desk-linux", operating_system: "Linux 6.8", torch_version: "2.5.1", container: false, devices: ["cpu", "cuda"],
      memory_bytes: 16_000_000_000, free_disk_bytes: 52_000_000_000, max_dataset_bytes: 50_000_000, queue_room: 8, kinds: ["gpt"],
    },
    identity_changed: null,
    damaged: false,
    ...over,
  };
}

export function checked(state: string, detail: Record<string, unknown> | null, over: Partial<MachineView> = {}): CheckResult {
  const machine = machineView({ last_state: state, last_checked_at: HEARD + 60, ...over });
  return { machine, state, detail, status: state === "reachable" ? machine.last_status : null, checked_at: HEARD + 60 };
}

/** The system answer, with the lab version the cards compare against. */
export const SYSTEM = { device: "cpu", devices: ["cpu"], torch_version: "2", data_dir: "/Users/me/lab data", threads: 2, version: "0.1.0" };
