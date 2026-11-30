import { api } from "../../api/client";
import type { Merge, Token } from "../../api/types";

export interface PairCount {
  left: number;
  right: number;
  count: number;
}

export interface LessonChunk {
  ids: number[];
  occurrences: number;
}

/** The trainer's groups in source order, with half-open code-point and UTF-8 byte ranges. */
export interface SourceOccurrence {
  group_index: number;
  char_start: number;
  char_end: number;
  byte_start: number;
  byte_end: number;
}

export interface TrainingRound {
  chunks: LessonChunk[];
  pairs: PairCount[];
  replacements: number;
}

export interface Comparison {
  char: { tokens: Token[]; decoded: string; unknown: number[] };
  bpe: { tokens: Token[]; decoded: string; rules: number[][] };
}

export interface TokeniserLessonResult {
  rounds: TrainingRound[];
  final_chunks: LessonChunk[];
  source_occurrences: SourceOccurrence[];
  merges: Merge[];
  outcome: "merge_limit" | "no_repeated_pair";
  vocabulary: { char: Token[]; bpe: Token[] };
  encoding: Comparison | null;
}

export const lessonTextLimit = 120;

export function runTokeniserLesson(input: { corpus: string; text?: string }) {
  return api.post<TokeniserLessonResult>("/api/tokenisers/lesson", input);
}
