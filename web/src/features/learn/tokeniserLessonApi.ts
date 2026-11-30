import { api } from "../../api/client";
import type { Merge, Token } from "../../api/types";

export interface PairCount {
  left: number;
  right: number;
  count: number;
}

export interface TrainingRound {
  chunks: { ids: number[]; occurrences: number }[];
  pairs: PairCount[];
  replacements: number;
}

export interface Comparison {
  char: { tokens: Token[]; decoded: string; unknown: number[] };
  bpe: { tokens: Token[]; decoded: string; rules: number[][] };
}

export interface TokeniserLessonResult {
  rounds: TrainingRound[];
  merges: Merge[];
  outcome: "merge_limit" | "no_repeated_pair";
  vocabulary: { char: Token[]; bpe: Token[] };
  encoding: Comparison | null;
}

export const lessonTextLimit = 120;

export function runTokeniserLesson(input: { corpus: string; text?: string }) {
  return api.post<TokeniserLessonResult>("/api/tokenisers/lesson", input);
}
