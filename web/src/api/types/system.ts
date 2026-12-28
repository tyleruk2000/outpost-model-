// ---------------------------------------------------------------- system

export type Device = "mps" | "cuda" | "cpu";

/** `GET /api/system`: `app.py`. */
export interface SystemInfo {
  network: boolean;
  saved_source_protection?: boolean;
  access_token_required?: boolean;
  /** True when this request came from outside loopback with the sign-in cookie. */
  signed_in_with_cookie?: boolean;
  machine: string;
  roots: string[];
  version: string;
  cpu_count: number | null;
  /** `platform.system()`: "Darwin" on macOS, "Linux" in the Docker image (lab-9bu). */
  operating_system?: string;
  /** True when `compose.yaml` marked the lab as running in a container (`MODELLAB_CONTAINER=1`). */
  container?: boolean;
  memory_bytes: number;
  free_disk_bytes: number;
  activity: {
    active_run: string | null;
    queued: number;
    tasks?: number;
    downloads?: number;
    inspections?: { debugger: number; projections: number; token_frequencies: number; interventions?: number; prompt: number; minilm?: number };
    busy?: boolean;
    unsettled_chat_jobs?: boolean;
  };
  device: Device;
  devices: Device[];
  torch_version: string;
  data_dir: string;
  /** CPU threads PyTorch may use: `MODELLAB_THREADS`, or half the CPUs. */
  threads: number;
}
