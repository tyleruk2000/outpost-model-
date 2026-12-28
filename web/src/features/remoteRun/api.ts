/**
 * What `GET /api/remote-run/adapters` reports (`server/modellab/remote_run/routes.py`):
 * each kind of adapter the lab trains and the person's saved ones, checked against the
 * dated record of Cloudflare's rules for adapters on Workers AI. Local only.
 */
import { api } from "../../api/client";
import { guideHref } from "../../content/guideSlugs";

/** The lesson's guide, linked from the path, the saved Mistral runs and each saved Qwen step's export. */
export const GUIDE = guideHref("docs/run-an-adapter-elsewhere.md");

export type Outcome = "pass" | "fail" | "not_stated" | "not_worked_out";
export type Verdict = "cannot_run" | "can_export";

export interface Check {
  id: "base" | "model_type" | "rank" | "size" | "number_type";
  label: string; value: string; outcome: Outcome; rule: string; detail: string; facts: string[];
}
export interface Assessment {
  verdict: Verdict;
  reason: "wrong_base" | "model_type_not_allowed" | "rank_too_large" | "file_too_large" | null;
  checks: Check[];
}
export interface AdapterKind {
  id: string; name: string; made_in: string; link: string | null;
  base: string; rank: number[]; target_modules: string[]; number_type: string; assessment: Assessment;
}
export interface SavedAdapter { id: string; steps: number[]; rank: number | null; link: string; assessment: Assessment }
/** One store's saved adapters: at most the server's bound are listed; `left_out` counts the rest (null when the store could not be read). */
export interface SavedSource {
  id: string; name: string; made_in: string; link: string; error: string | null; adapters: SavedAdapter[];
  total: number | null; left_out: number | null;
}

export interface Fact { id: string; topic: string; page: string; quote: string }
export interface RulesPage {
  address: string; title: string; date_modified: string | null;
  /** The saved copy the quotations were checked against; the copy itself is not in the repository. */
  saved_copy: { file: string; sha256: string; bytes: number };
}
export interface AcceptedBase {
  model_id: string; name: string; facts: string[]; lora_input: boolean;
  upstream: string | null; upstream_revision: string | null; model_type: string | null;
}
export interface Rules {
  version: 1; provider: string; read: string; due: string; overdue: boolean; how_read: string; saved_copies: string;
  pages: Record<string, RulesPage>; facts: Fact[]; accepted_bases: AcceptedBase[];
  catalogue_survey: { address: string; pages_read: number; rule: string; pages_with_lora_row: string[]; note: string };
  not_checked: { id: string; what: string; why: string }[];
}
export interface RemoteRunAdapters {
  answer: string; can_any_run: boolean;
  lab_kinds: AdapterKind[]; smallest_path: AdapterKind; saved: SavedSource[]; rules: Rules;
}

/** One check an export made, before or after writing (`server/modellab/remote_run/export.py`). */
export interface ExportCheck {
  id: string; label: string; value: string; outcome: Outcome | "not_checked"; rule: string; facts: string[]; detail: string;
}
export interface RoundTrip {
  holds: boolean; method?: string; inputs?: number; seed?: number; layers_compared?: number;
  largest_difference?: number; largest_bound?: number; largest_change?: number; tolerance?: string; not_shown?: string;
  not_run?: string;
}
/** An export's report, as `export.json` holds it. */
export interface ExportReport {
  version: 1; id: string; created_at: string;
  source: { kind: string; name?: string; id: string; step: number | null; sha256: string };
  base: { name: string; repository: string; model_id: string; model_type: string };
  rules: { read: string; version: number };
  format: { number_type: string; naming: string; unverified: string; metadata: Record<string, string> };
  folder: string;
  files: { name: string; bytes: number; sha256: string }[];
  config: Record<string, unknown>;
  tensors: { name: string; dtype: string; shape: number[] }[];
  checks_before: ExportCheck[]; checks_after: ExportCheck[]; round_trip: RoundTrip;
  whole_model_round_trip: { run: boolean; why: string };
  sent_anywhere: false;
  /** Only in the exports list: the commands for an upload by hand (`remote_run/by_hand.py`). */
  by_hand?: ByHand;
}
/** `GET /api/remote-run/exports`. */
export interface RemoteRunExports {
  exports: ExportReport[];
  usage: { count: number; bytes: number; max_count: number; max_bytes: number };
  format: { file_names: string[]; number_type: string; naming: string; unverified: string; folder: string };
  writing: boolean;
}

/** Cloudflare's own example commands with this export's model, fine-tune name and files put in; the lab runs none. */
export interface ByHand {
  finetune_name: string; model_id: string; notes: string[];
  /** What the upload costs and needs: ids of the record's quotations. */
  facts: string[];
  groups: { tool: "cf" | "wrangler" | "curl"; title: string; facts: string[]; commands: { does: string; text: string; facts: string[] }[] }[];
}

export const remoteRunExportsQuery = {
  queryKey: ["remoteRun", "exports"] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<RemoteRunExports>("/api/remote-run/exports", { signal }),
};

export function startExport(body: { source: string; id: string; step: number | null }) {
  return api.post<ExportReport>("/api/remote-run/exports", body);
}

/** `GET /api/remote-run/exports/{id}`: the report and whether its files still have their recorded SHA-256. */
export interface ExportReadBack extends ExportReport { intact: boolean; changed: string[]; extra: string[] }

export const exportReadBackQuery = (id: string) => ({
  queryKey: ["remoteRun", "exports", id] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<ExportReadBack>(`/api/remote-run/exports/${id}`, { signal }),
});

// ---------------------------------------------------------------- phase 3: plan, deploy, compare, delete

/** One part of a request in a plan, with the quotations it rests on or why it is not verified. */
export interface PlanField {
  name: string; value: string | number | boolean; facts: string[]; not_verified: string | null; why: string;
}
export interface PlanRequest {
  n: number; purpose: string; method: string; host: string; path: string; address: string;
  headers: PlanField[];
  body: { kind: "json" | "multipart" | "none"; bytes: number; text?: string | null; fields: PlanField[];
    file?: { name: string; bytes: number; sha256: string }; framing_bytes?: number };
  reply_used: PlanField[]; facts: string[]; not_verified: string[];
}
/** `server/modellab/remote_run/plan.py`: every request an action would send, made before anything is sent. */
export interface DeployPlan {
  version: 1; kind: "deploy"; export_id: string; model_id: string; finetune_name: string; account: string;
  account_shown: boolean; host: string; requests: PlanRequest[]; total_bytes: number;
  files: { name: string; bytes: number; sha256: string }[];
  creates: { text: string; limit: { value: number; facts: string[] }; used: { value: null; not_verified: string; why: string } };
  no_edit: { facts: string[] }; not_sent: string[]; client_headers: ClientHeader[]; sha256: string;
}
export interface RunPlan {
  version: 1; kind: "run"; model_id: string; finetune_name: string; account: string; prompt_sha256: string; host: string;
  requests: PlanRequest[]; total_bytes: number; rate_limit: { facts: string[] }; client_headers: ClientHeader[]; sha256: string;
}
export interface DeletePlan {
  version: 1; kind: "delete"; finetune_name: string; account: string; host: string; requests: PlanRequest[];
  total_bytes: number; command: string; command_facts: string[]; client_headers: ClientHeader[]; sha256: string;
}
export type AnyPlan = DeployPlan | RunPlan | DeletePlan;
/** The headers the client adds to every request besides each request's own (`plan.CLIENT_HEADERS`). */
export interface ClientHeader { name: string; value: string; why: string }

export interface DeployStep {
  n: number; purpose: string; method: string; path: string; status: number | null; milliseconds: number | null;
  outcome: "not sent" | "sending" | "done" | "failed";
}
export interface SendFailure { kind: string; message: string; request: number | null; status: number | null; may_have_arrived: boolean }
export type DeployState = "sending" | "deployed" | "failed" | "stopped" | "interrupted" | "deleted" | "not_found";
/** A deploy record as the lab keeps it: no token, the account ID and the fine-tune's id only as SHA-256. */
export interface DeployRecord {
  version: 1; id: string; export_id: string; plan_sha256: string; model_id: string; account_sha256: string;
  finetune_name: string; finetune_id_sha256: string | null; finetune_id_last4: string | null; state: DeployState;
  created_at: string; finished_at: string | null; deleted_at: string | null; created_on_account: boolean | "unknown";
  failure: SendFailure | null; total_bytes: number; requests: DeployStep[]; live: boolean; delete_plan: DeletePlan;
  /** True when the lab's stand-in answered instead of Cloudflare (the browser tests' lab only). */
  stand_in: boolean;
}
export interface RemoteRunDeploys {
  deploys: DeployRecord[]; sending: boolean; max_deploys: number;
  /** True when this lab answers Cloudflare's requests with its stand-in: nothing leaves the machine. */
  stand_in: boolean;
  limits: { per_request_seconds: number; per_action_seconds: number; max_reply_bytes: number; connect_seconds: number; wait_seconds: number };
}
export interface HereRun { n: number; milliseconds: number; first_token_milliseconds: number; text: string; reply_tokens: number }
export interface HereResult {
  side: "here"; model: string; export_id: string; adapter: { layers: number; width: number; value_outputs: number; scale: number; rank: number };
  prompt_sha256: string; prompt_tokens: number; tokens: string; settings: { max_tokens: number; decoding: string };
  load_milliseconds: number; runs: HereRun[]; median_milliseconds: number; sent_anywhere: false; base_model: string;
}
export interface ThereRun {
  n: number; status: number; milliseconds: number; text: string | null;
  usage: { prompt_tokens?: number; completion_tokens?: number; total_tokens?: number } | null;
}
export interface ThereResult { side: "there"; plan: RunPlan; runs: ThereRun[]; sent_bytes: number }
export interface RemoteRunEvidence { recorded: null; recorded_why: string; example: { label: string; plan: DeployPlan }; stand_in: boolean }

export const remoteRunDeploysQuery = {
  queryKey: ["remoteRun", "deploys"] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<RemoteRunDeploys>("/api/remote-run/deploys", { signal }),
};
export const deployQuery = (id: string) => ({
  queryKey: ["remoteRun", "deploys", id] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<DeployRecord>(`/api/remote-run/deploys/${id}`, { signal }),
});
export const remoteRunEvidenceQuery = {
  queryKey: ["remoteRun", "evidence"] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<RemoteRunEvidence>("/api/remote-run/evidence", { signal }),
};

export const showPlan = (exportId: string, accountId: string) =>
  api.post<DeployPlan>(`/api/remote-run/exports/${exportId}/plan`, { account_id: accountId });
export const startDeploy = (exportId: string, planSha256: string, apiToken: string) =>
  api.post<DeployRecord>(`/api/remote-run/exports/${exportId}/deploy`, { plan_sha256: planSha256, api_token: apiToken });
export const stopDeploy = (id: string) => api.post<{ stopping: true; note: string }>(`/api/remote-run/deploys/${id}/stop`, {});
export const forgetDeploy = (id: string) =>
  api.post<{ forgotten: string; finetune_name: string; still_on_account: boolean }>(`/api/remote-run/deploys/${id}/forget`, {});
export const deleteDeploy = (id: string, accountId: string, apiToken: string) =>
  api.post<{ record: DeployRecord; requests: DeployStep[]; outcome: "deleted" | "not_found" }>(
    `/api/remote-run/deploys/${id}/delete`, { account_id: accountId, api_token: apiToken });
export const comparePlan = (deployId: string, prompt: string) =>
  api.post<RunPlan>("/api/remote-run/compare/plan", { deploy_id: deployId, prompt });
export const runHere = (exportId: string, prompt: string) =>
  api.post<HereResult>("/api/remote-run/compare", { export_id: exportId, prompt, side: "here" });
export const runThere = (exportId: string, deployId: string, prompt: string, accountId: string, apiToken: string) =>
  api.post<ThereResult>("/api/remote-run/compare", {
    export_id: exportId, prompt, side: "there", deploy_id: deployId, account_id: accountId, api_token: apiToken });

/** What `GET /api/remote-run/mistral` reports (`remote_run/mistral_assets.py`, `mistral_runs.py`): the pinned download's plan, what is on disk, its progress, the saved runs and the commands. Local. */
export interface MistralFile { name: string; bytes: number; sha256: string; url: string }
export interface MistralRun {
  id: string; started_at: string | null; steps: number[]; device: string | null; load_seconds: number | null; seconds: number | null;
  losses: (number | null)[]; update_seconds: (number | null)[];
  held_back_loss_before: number | null; held_back_loss_after: number | null;
}
export interface RemoteRunMistral {
  model: string; revision: string; licence: string; source: string; host: string; files: MistralFile[];
  total_bytes: number; needed_bytes: number; free_bytes: number; free_after_bytes: number; keep_free_bytes: number; room: boolean;
  folder: string; not_downloaded: string; sends: string;
  files_state: "absent" | "ready" | "changed";
  progress: { state: "idle" | "downloading" | "verifying" | "failed"; downloads: string[]; error: string | null };
  runs: { runs: MistralRun[]; total: number; unreadable: number };
  commands: { probe: string; train: string; runner: string;
    recipe: { version: string; updates: number; save_steps: number[]; dtype: string; device: string; adapter: { r: number; lora_alpha: number; target_modules: string[] } } };
}
export const remoteRunMistralQuery = {
  queryKey: ["remoteRun", "mistral"] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<RemoteRunMistral>("/api/remote-run/mistral", { signal }),
};
export const startMistralDownload = () => api.post<{ downloads: string[] }>("/api/remote-run/mistral/download", { acknowledge: true });

/**
 * What `GET /api/remote-run/journey` reports (`server/modellab/remote_run/journey.py`): the
 * path from training here to running there as the server's own list of steps, each with what
 * this lab's records hold about it. Local.
 */
export type JourneyRecord = "done" | "not_done" | "changed" | "test_adapter_only" | "stand_in_only" | "not_recorded";
export interface JourneyStep {
  id: "download" | "train" | "export" | "check" | "upload" | "run";
  label: string; kind: "model" | "code" | "check"; where: "this_computer" | "cloudflare";
  does: string; record: JourneyRecord; note: string;
  /** Mistral runs, exports of a Mistral run, or deploys to Cloudflare, where the step counts something. */
  count?: number;
  /** Exports of the test adapter, or deploys the stand-in answered, counted apart. */
  other?: number;
}
export interface RemoteRunJourney { source: string; steps: JourneyStep[]; edges: { from: string; to: string; label: string }[] }
export const remoteRunJourneyQuery = {
  queryKey: ["remoteRun", "journey"] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<RemoteRunJourney>("/api/remote-run/journey", { signal }),
};

export const remoteRunAdaptersQuery = {
  queryKey: ["remoteRun", "adapters"] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<RemoteRunAdapters>("/api/remote-run/adapters", { signal }),
};

/** "26 December 2026" from "2026-12-26", without the browser's time zone moving the day. */
export function longDate(iso: string): string {
  const [year = 0, month = 1, day = 1] = iso.split("-").map(Number);
  return new Date(Date.UTC(year, month - 1, day)).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
}
