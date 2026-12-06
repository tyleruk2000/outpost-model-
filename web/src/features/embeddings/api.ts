import { api, ApiError } from "../../api/client";
import type { ErrorInfo } from "../../api/types";

export const SPLITS = ["train", "validation", "final"] as const;
export type Split = typeof SPLITS[number];
export type ChunkBytes = 512 | 768 | 1024 | 1536;
export type SourceKind = "authored" | "local" | "outpost_docs";
export type EvidenceKind = "authored_teaching" | "weak_heading" | "reviewed" | "independent_human";
export type Grade = 0 | 1 | 2 | 3;
export type Coverage = "complete" | "partial" | "unknown";
export type AnswerStatus = "known_answer" | "declared_no_answer" | "undetermined";

export interface Counts {
  families: number;
  sources: number;
  passages: number;
  queries: number;
  judgements: number;
  eligible_training_queries: number;
}

export interface Summary {
  bundle_id: string;
  corpus_id: string;
  label: string;
  private: boolean;
  source_kind: SourceKind;
  counts: Counts;
}

export interface Source {
  id: string;
  family_id: string;
  split: Split;
  path: string;
  revision: string | null;
  licence: string | null;
  byte_sha256: string;
  bytes: number;
  passages: number;
  git_blob_oid: string | null;
}

export interface Detail extends Summary {
  origin: { namespace: string; revision: string | null; licence_notice: string | null };
  extraction: { version: 1; max_chunk_bytes: ChunkBytes; overlap_bytes: 0 };
  selection_policy: {
    version: string;
    review_version: string | null;
    weak_signal: string | null;
    exclusions: { reason: string; count: number }[];
  };
  splits: Record<Split, Counts>;
  families: { id: string; split: Split }[];
  sources: Source[];
  coverage: Record<Coverage, number>;
  answer_statuses: Record<AnswerStatus, number>;
  judgement_provenance: Partial<Record<EvidenceKind, number>>;
  near_matches: { type: "near_match"; family_a: string; family_b: string; reason: string }[];
  overlap_check: string;
}

export interface PassageRow {
  id: string;
  source_id: string;
  source_path: string;
  family_id: string;
  split: Split;
  heading_path: string[];
  preview: string;
  exact_keys: string[];
}

export interface PassageDetail extends PassageRow {
  text: string;
  text_sha256: string;
  ranges: [number, number][];
  excerpt: { byte_start: number; byte_end: number; text: string };
  source_revision: string | null;
  source_licence: string | null;
  source_byte_sha256: string;
  extraction_version: 1;
}

export interface Preview extends Omit<Detail, "bundle_id"> {
  samples: PassageDetail[];
  comparison: null | {
    previous_bundle_id: string;
    retained_passages: number;
    new_passages: number;
    removed_passages: number;
    invalidated_judgements: number;
  };
}

export type Selection = { max_chunk_bytes: ChunkBytes; previous_bundle_id?: string } &
  ({ kind: "local"; root: string } | { kind: "outpost_docs" });

export interface QuestionRow {
  id: string;
  version: number;
  corpus_id: string;
  family_id: string;
  split: Split;
  text: string;
  inventory: "all" | "split";
  inventory_sha256: string;
  coverage: Coverage;
  answer_status: AnswerStatus;
  use: "train_example" | "evaluation";
  inventory_count: number;
  judged_count: number;
}

export interface Evidence {
  kind: EvidenceKind;
  label: string;
  note: string | null;
}

export interface QuestionDetail extends QuestionRow {
  answer_source: Evidence | null;
  judgements: { type: "judgement"; query_id: string; query_version: number; passage_id: string; grade: Grade; source: Evidence }[];
  inventory_passage_ids: string[];
  inventory_passages: PassageRow[];
  eligible_positive_ids: string[];
  eligible_negative_ids: string[];
}

interface Page<T> { items: T[]; next_after: string | null }
interface Catalogue extends Page<Summary> { unavailable: { bundle_id: string; error: ErrorInfo }[] }
export interface Lookup { bundle_id: string; mode: "exact_id"; matches: PassageRow[] }

const base = "/api/embeddings/bundles";
const route = (id: string) => `${base}/${encodeURIComponent(id)}`;
const itemPath = (bundle: string, collection: string, item: string) =>
  `${route(bundle)}/${collection}/${encodeURIComponent(item)}`;
function pagePath(path: string, filters: Record<string, string | null>) {
  const params = new URLSearchParams();
  for (const [name, value] of Object.entries(filters)) {
    if (value) params.set(name, value);
  }
  return params.size ? `${path}?${params}` : path;
}

export interface DraftQuestion { id: string; text: string; family_id: string; grades: Record<string, Grade> }
export interface GradingDraft { version: 1; questions: DraftQuestion[] }
export type ReadinessStatus = "ready" | "needs_answer" | "needs_unrelated" | "held_back" | "not_training";
export interface GradingCheck {
  readiness: {
    questions: { id: string; status: ReadinessStatus; positive_ids: string[]; negative_ids: string[]; zero_not_usable_ids: string[] }[];
    trainer: { training_questions: number; ready_questions: number; positives: number; negatives: number; pairs: number };
  };
  summary: {
    splits: Record<Split, Record<"0" | "1" | "2" | "3" | "ungraded" | "questions", number>>;
    without_positive: string[];
  };
  changes: {
    added: { id: string; text: string; added: string[]; changed: string[]; removed: string[] }[];
    changed: { id: string; text: string; added: string[]; changed: string[]; removed: string[]; version_from: number; version_to: number }[];
    unchanged: number;
  };
  id_map: Record<string, string>;
  problem: ErrorInfo | null;
  saved_at: string | null;
  /** The draft revision on the server; 0 when there is no draft. A stale revision is refused. */
  revision: number;
}
export interface GradingPassage extends PassageRow { text: string }
export interface GradingWorkspace extends Summary, GradingCheck {
  families: { id: string; split: Split }[];
  passages: GradingPassage[];
  saved_questions: { id: string; version: number; inventory: "all" | "split"; use: "train_example" | "evaluation"; split: Split }[];
  saved_grade_sources: Record<string, EvidenceKind>;
  draft: GradingDraft;
  has_draft: boolean;
}
export interface GradingSaved extends GradingCheck { saved: Summary; previous_bundle_id: string }

/** The query the passage and grading reads add once the person agreed to see private text. */
const PRIVATE_CONFIRMED = "?confirm_private=true";
/** The server's refusal of a private corpus's full text without that agreement. */
export const PRIVATE_REFUSAL = "embedding_private_confirmation";
export const IMPORT_MAX_BYTES = 8 * 1024 * 1024;
export const catalogueKey = ["embedding-catalogue"] as const;
export const volatileReads = { gcTime: 0, retry: false, refetchOnWindowFocus: false };
export const corpusApi = {
  list: (after: string | null, signal: AbortSignal) => api.get<Catalogue>(pagePath(base, { after }), { signal }),
  detail: (id: string, signal: AbortSignal) => api.get<Detail>(route(id), { signal }),
  passages: (id: string, split: Split | "", source: string, after: string | null, signal: AbortSignal) =>
    api.get<Page<PassageRow>>(pagePath(`${route(id)}/passages`, { split, source_id: source, after, limit: "8" }), { signal }),
  // A private corpus's full text needs the person's confirmation; the server refuses it otherwise.
  passage: (id: string, passageId: string, confirmPrivate: boolean, signal: AbortSignal) =>
    api.get<PassageDetail>(itemPath(id, "passages", passageId) + (confirmPrivate ? PRIVATE_CONFIRMED : ""), { signal }),
  questions: (id: string, split: Split | "", after: string | null, signal: AbortSignal) =>
    api.get<Page<QuestionRow>>(pagePath(`${route(id)}/queries`, { split, after, limit: "12" }), { signal }),
  question: (id: string, questionId: string, signal: AbortSignal) =>
    api.get<QuestionDetail>(itemPath(id, "queries", questionId), { signal }),
  exact: (id: string, text: string, signal: AbortSignal) =>
    api.post<Lookup>(`${route(id)}/exact-lookup`, { text }, { signal }),
  authored: () => api.post<Summary>(`${base}/authored`),
  preview: (selection: Selection, signal: AbortSignal) => api.post<Preview>(`${base}/preview`, selection, { signal }),
  save: (selection: Selection, expected_corpus_id: string) =>
    api.post<Summary>(`${base}/prepare`, { ...selection, expected_corpus_id }),
  import: (file: File, signal: AbortSignal) => api.postJsonLines<Summary>(`${base}/import-jsonl`, file, { signal }),
  grading: (id: string, confirmPrivate: boolean, signal: AbortSignal) =>
    api.get<GradingWorkspace>(`${route(id)}/grading${confirmPrivate ? PRIVATE_CONFIRMED : ""}`, { signal }),
  saveDraft: (id: string, draft: GradingDraft, revision: number, signal?: AbortSignal) =>
    api.put<GradingCheck>(`${route(id)}/grading/draft`, { draft, revision }, signal ? { signal } : {}),
  discardDraft: (id: string, revision: number) =>
    api.delete<{ discarded: true }>(`${route(id)}/grading/draft?revision=${revision}`),
  saveVersion: (id: string, draft: GradingDraft) => api.post<GradingSaved>(`${route(id)}/grading/save`, { draft }),
  export: (id: string, confirm_private: boolean, signal: AbortSignal) =>
    api.postJsonLinesAttachment(`${route(id)}/export`, { confirm_private }, { signal }),
};

export function downloadAttachment(blob: Blob, disposition: string | null) {
  // The lab emits a quoted ASCII basename. Treat other forms as unexpected.
  const filename = /^attachment; filename="([\w.-]+\.jsonl)"$/i.exec(disposition ?? "")?.[1];
  if (!filename) {
    throw new ApiError({ status: 200, code: "embedding_export_filename",
      message: "The export did not include a JSONL attachment name.", hint: "Try the export again." });
  }
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  try {
    link.click();
  } finally {
    window.setTimeout(() => URL.revokeObjectURL(url), 0);
  }
}
