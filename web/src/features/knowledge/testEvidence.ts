export const ids = { snapshot: "a".repeat(32), search: "b".repeat(32), comparison: "c".repeat(32),
  chunk: "d".repeat(32), record: "e".repeat(32), work: "f".repeat(32) };
export const digest = "0".repeat(64);
export const datasetId = "a".repeat(12);
const text = "Falcon 🪶 uses three servers.";
const question = "How many servers?";
const metrics = { characters: Array.from(text).length, utf8_bytes: 30, digest };
const evidence = { digest, schema_version: 1 };
const time = "2026-12-01T09:00:00Z";
export const snapshot = { ...evidence, id: ids.snapshot, private: false, recipe: { size: 600, overlap: 80 },
  dataset: { id: datasetId, name: "Falcon notes", fingerprint: digest, metadata_sha256: digest, format_version: 2,
    sources: [{ kind: "upload", label: "notes.txt", archive_name: null, archive_path: null, portable_import: true }],
    splits: [{ split: "train", text_sha256: digest, ...metrics, separator_characters: 0 }] },
  records: [{ id: ids.record, split: "train", origin: "prepared_document", document_index: 0,
    source_index: 0, document_start: 0, document: "notes.txt", text, ...metrics }],
  chunks: [{ id: ids.chunk, record_id: ids.record, split: "train", start: 0, end: metrics.characters,
    text, boundary: "record_end", ...metrics }],
  totals: { records: 1, chunks: 1, ...metrics, separator_characters: 0, empty_records: 0 },
  lexical: { chunk_count: 1, average_chunk_length: 4, normalisation_version: "v1", k1: 1.2, b: 0.75 },
};
export const search = { ...evidence, id: ids.search, private: false, snapshot_id: ids.snapshot, snapshot_digest: digest,
  question, retrieval: { kind: "bm25", normalisation_version: "v1", k1: 1.2, b: 0.75, average_chunk_length: 4 },
  top_k: 3, candidate_count: 1, candidates: [{ chunk_id: ids.chunk, rank: 1, score: 0.5, reason: null, dense: null,
    bm25: { chunk_length: 4, length_correction: 1.2, term_counts: [[0, 1]], term_scores: [0.5] } }],
  selected_chunk_ids: [ids.chunk], query_terms: [{ term: "servers", query_count: 1, document_frequency: 1, idf: 0.5 }],
  encoded_query: null, no_match_reason: null, elapsed_ms: 0.4,
};
export const model = { kind: "native", run_id: "a".repeat(12), step: 0, expected_revision: digest };
export const preview = { ...evidence, model, identity: { revision: digest }, question,
  provider_preview_digest: null,
  generation: { max_new_tokens: 1, temperature: 0, seed: 0, top_k: null, num_ctx: 4096 },
  mode: "with_without", private: true, weights_change: false, snapshot_id: ids.snapshot, snapshot_digest: digest,
  search_id: ids.search, search_digest: digest, selected_chunk_ids: [ids.chunk], source_map: [{ id: ids.chunk, text }],
  privacy_reason: "Saved questions and generated replies may contain private information.",
  arms: [{ name: "with_passages", text, messages: [], ids: [1], decoded_input: text,
    pieces: [{ id: 1, text, byte_start: 0, byte_end: 30, kind: "text" }],
    segments: [{ kind: "passage", start: 0, end: metrics.characters, chunk_id: ids.chunk }],
    included_chunk_ids: [ids.chunk], omitted_chunks: [], context: { capacity: 512, input_tokens: 1, output_budget: 1,
      effective_first_tokens: 1, omitted_input_tokens: 0, unknown_tokens: 0, strict_through_output: true,
      window_policy: "require_fit", tokenisation: "exact_saved_tokeniser" },
    first_window_chunk_ids: [ids.chunk], passage_windows: [{ chunk_id: ids.chunk, token_start: 0, token_end: 1, first_window: "full" }],
  }],
};
export const comparison = { ...evidence, id: ids.comparison, private: true, state: "complete",
  snapshot_id: ids.snapshot, search_id: ids.search, created_at: time, preview, error: null,
  arms: [{ name: "with_passages", state: "complete", output: "Three servers [1].", output_ids: [1], events: [], done_reason: "length",
    markers: { valid: [{ marker: 1, chunk_id: ids.chunk }], unknown: [], meaning: "Marker resolves to a supplied passage." },
    metrics: { wall_ms: 12, process_cpu_ms: 8, output_tokens: 1, device: "cpu", cpu_scope: "process" },
    identity_verified_after: true }],
};
export const catalogue = { snapshots: { items: [], next: null }, searches: { items: [], next: null }, comparisons: { items: [], next: null },
  limits: { chunk_size_min: 32, chunk_size_max: 2000, top_k_max: 10, question_characters: 2048, records: 128, chunks: 512, source_bytes: 524288 } };
export function job(kind: string, state: string, result_id: string | null) {
  return { id: kind === "prepare" ? "8".repeat(32) : kind === "search" ? "9".repeat(32) : ids.work, kind, state, stage: "generating_answers", result_id, error: null, done: null, total: null, started_at: time, finished_at: time };
}
