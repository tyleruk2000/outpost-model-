/** GET /api/datasets/{id}/pipeline, assembled by datasets/pipeline.py. */
import type { DatasetInfo, DatasetSourceSummary, ErrorInfo } from "../../api/types";

export interface SourcesStage {
  stage: "sources";
  documents: number;
  skipped: number;
  sources: DatasetSourceSummary[];
}
export interface CleaningStage {
  stage: "cleaning";
  passages_in: number | null;
  passages_out: number | null;
  steps: {
    name: string;
    label: string;
    options: Record<string, string | number>;
    passages_in: number;
    passages_out: number;
    chars_in: number;
    chars_out: number;
    changed: number;
    dropped: number;
    examples: ({ before: string; after: string } | { removed: string })[];
  }[];
}
export interface ParquetStage {
  stage: "records";
  format: "parquet";
  files: { path: string; split: string; rows: number; bytes: number; sha256: string }[];
  splits: Record<string, { rows: number; chars: number; text_sha256: string }>;
  bytes: number;
  split_rule: DatasetInfo["split_rule"];
  fingerprint: string;
  examples: Record<string, {
    file: string;
    row: { text: string; doc: string; doc_index: number; source: number; position: number; chars: number } | null;
  }>;
}
export interface TextStage {
  stage: "records";
  format: "text";
  files: { path: string; bytes: number }[];
  example: string;
  convertible: boolean;
  conversion: { state: "converting" } | { state: "failed"; error: ErrorInfo } | null;
}
export interface ShardsStage {
  stage: "shards";
  encodings: {
    tokeniser_id: string;
    location_id?: string;
    location_name?: string;
    connected?: boolean;
    dtype: "uint16" | "uint32";
    splits: Record<string, { tokens: number; shards: number; bytes: number }>;
    example?: { file: string; bytes: string[]; ids: number[]; texts: string[] | null };
  }[];
}
interface LoaderStage {
  stage: "loader";
  modes: string[];
  map_above_bytes: number;
}
export interface PipelineEvidence {
  dataset_id: string;
  format_version: number;
  fingerprint: string | null;
  data_folder: string;
  stages: (SourcesStage | CleaningStage | ParquetStage | TextStage | ShardsStage | LoaderStage)[];
}
