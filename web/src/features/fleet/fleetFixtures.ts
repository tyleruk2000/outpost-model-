/** Machines as the server lists them, for the Machines screen's tests. */

import type { CheckResult, MachineView, RemoteRunView, SendView } from "./api";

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

export const REQUEST = "c3".repeat(16);
export const CONFIRMATION = "d4".repeat(32);
export const LOCAL_RUN = "0123456789ab";
export const REMOTE_RUN = "fedcba987654";

/** A send's view as the server gives it; the preview of a run whose data the machine lacks. */
export function sendView(over: Partial<SendView> = {}): SendView {
  return {
    request_id: REQUEST, machine: MACHINE, machine_name: "Desk", run: LOCAL_RUN, state: "preview", step: null, waiting: false,
    needs: { dataset: true, tokeniser: true },
    leaving: [
      { what: "dataset", name: "Sample", bytes: 123_456, passages: 240, sources: ["sample text"], sources_total: 1, documents: 3,
        document_names: ["a.txt", "b.txt", "c.txt"], private: false },
      { what: "tokeniser", name: "char tokeniser", kind: "char", vocab_size: 65, bytes: 2_048, private: false },
      { what: "settings", name: `Run ${LOCAL_RUN}`, bytes: 512, private: false },
    ],
    settings: { n_layer: 2, n_head: 2, n_embd: 32, steps: 40, sample_prompt: "Once upon a time", device: "auto" },
    not_sent: ["dataset_id", "tokeniser_id", "trained_on"],
    run_name: `Run ${LOCAL_RUN}`, controller_name: "Model lab", device: null, devices: ["cpu", "mps"],
    address: "http://192.168.1.20:8321", address_kind: "private",
    plain_http: "The machine API signs every message, so nobody without the key can change or forge it, but it does not encrypt.",
    lab_versions: { here: "0.1.0", there: "0.1.0" }, private_needed: false, confirm_private: false,
    created_at: HEARD, expires_at: HEARD + 600, confirmed_at: null, updated_at: HEARD, refusal: null, error: null,
    left_on_machine: [], resends: 0, create_tried: false, remote_run: null, confirmation: CONFIRMATION,
    ...over,
  };
}

/** A copy of a run sent to `MACHINE`, as `remote_runs.view` gives it. */
export function remoteView(over: Partial<RemoteRunView> = {}): RemoteRunView {
  return {
    machine: MACHINE, machine_name: "Desk", machine_removed: false, run_id: REMOTE_RUN, from_run: LOCAL_RUN, sent_at: HEARD - 120,
    private: false, settings: { n_layer: 2, steps: 40, sample_prompt: "Once upon a time", device: "auto" },
    data: { train: "1".repeat(64), validation: "2".repeat(64), tokeniser: "3".repeat(64) },
    status: "running", step: 12, total_steps: 40, error: null, losses: { train_loss: 3.5, val_loss: 3.6 },
    summary: null,
    environment: { version: 1, lab_version: "0.1.0", fleet_protocol: 1, torch_version: "2.5.1", python_version: "3.13.1",
      operating_system: "Linux 6.8", machine: "x86_64", devices: ["cpu", "cuda"], threads: 4, recorded_at: "2026-12-21T10:00:00Z", when: "admitted" },
    trained_on: null, lab_version: "0.1.0", device: "cpu", heard_at: HEARD, checked_at: HEARD, last_state: "reachable", last_error: null,
    deleted_on_machine_at: null, not_yours_at: null, stop_asked_at: null, stop_error: null, settled: false,
    copy: { metrics_rows: 2, hardware_rows: 0, bytes: 400, full: false, diverged_at: null, refetches: 0 },
    ...over,
  };
}

export const stepRow = (step: number, over: Record<string, unknown> = {}) => ({
  type: "run.step", run_id: REMOTE_RUN, step, loss: 4 - step / 100, lr: 0.001, grad_norm: 1, tokens_per_s: 800, ...over,
});

/** The system answer, with the lab version the cards compare against. */
export const SYSTEM = { device: "cpu", devices: ["cpu"], torch_version: "2", data_dir: "/Users/me/lab data", threads: 2, version: "0.1.0" };
