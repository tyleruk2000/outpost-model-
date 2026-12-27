/**
 * What `GET /api/remote-run/adapters` reports (`server/modellab/remote_run/routes.py`):
 * each kind of adapter the lab trains and the person's saved ones, checked against the
 * dated record of Cloudflare's rules for adapters on Workers AI. Local only.
 */
import { api } from "../../api/client";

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
}
/** `GET /api/remote-run/exports`. */
export interface RemoteRunExports {
  exports: ExportReport[];
  usage: { count: number; bytes: number; max_count: number; max_bytes: number };
  format: { file_names: string[]; number_type: string; naming: string; unverified: string; folder: string };
  writing: boolean;
}

export const remoteRunExportsQuery = {
  queryKey: ["remoteRun", "exports"] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<RemoteRunExports>("/api/remote-run/exports", { signal }),
};

export function startExport(body: { source: string; id: string; step: number | null }) {
  return api.post<ExportReport>("/api/remote-run/exports", body);
}

export const remoteRunAdaptersQuery = {
  queryKey: ["remoteRun", "adapters"] as const,
  queryFn: ({ signal }: { signal: AbortSignal }) => api.get<RemoteRunAdapters>("/api/remote-run/adapters", { signal }),
};

/** "26 December 2026" from "2026-12-26", without the browser's time zone moving the day. */
export function longDate(iso: string): string {
  const [year = 0, month = 1, day = 1] = iso.split("-").map(Number);
  return new Date(Date.UTC(year, month - 1, day)).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
}
