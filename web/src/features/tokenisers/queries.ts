/**
 * Tokeniser queries. Every key starts with "tokenisers", so the `tokeniser.ready` and
 * `tokeniser.failed` events refresh them all (see `api/events.ts`).
 */

import { api } from "../../api/client";
import type { EncodeResult, Merge, NewTokeniser, Token, TokeniserInfo } from "../../api/types";

type Signal = { signal: AbortSignal };

/** A tokeniser a control lab sent to this lab, named by that control lab, as a dataset's is. */
export function tokeniserReceivedFrom(received: NonNullable<TokeniserInfo["received_from"]>): string {
  return `Received from ${received.controller_name || "a control lab"}`;
}

/** Every tokeniser, newest first. */
export const tokenisersQuery = {
  queryKey: ["tokenisers"] as const,
  queryFn: ({ signal }: Signal) => api.get<TokeniserInfo[]>("/api/tokenisers", { signal }),
};

function path(id: string): string {
  return `/api/tokenisers/${encodeURIComponent(id)}`;
}

export function tokeniserQuery(id: string) {
  return {
    queryKey: ["tokenisers", id] as const,
    queryFn: ({ signal }: Signal) => api.get<TokeniserInfo>(path(id), { signal }),
  };
}

/** Every token in id order. A ready tokeniser never changes, so neither does this. */
export function vocabQuery(id: string) {
  return {
    queryKey: ["tokenisers", id, "vocab"] as const,
    queryFn: ({ signal }: Signal) => api.get<Token[]>(`${path(id)}/vocab`, { signal }),
    staleTime: Infinity,
  };
}

/** A byte-pair tokeniser's merges in learned order. */
export function mergesQuery(id: string) {
  return {
    queryKey: ["tokenisers", id, "merges"] as const,
    queryFn: ({ signal }: Signal) => api.get<Merge[]>(`${path(id)}/merges`, { signal }),
    staleTime: Infinity,
  };
}

/** What `/encode` answered, with the text it was asked about. */
export interface Encoded extends EncodeResult {
  text: string;
}

export function encodeQuery(id: string, text: string) {
  return {
    queryKey: ["tokenisers", id, "encode", text] as const,
    queryFn: async ({ signal }: Signal): Promise<Encoded> => ({
      text,
      ...(await api.post<EncodeResult>(`${path(id)}/encode`, { text }, { signal })),
    }),
    staleTime: Infinity,
  };
}

export function createTokeniser(body: NewTokeniser): Promise<TokeniserInfo> {
  return api.post<TokeniserInfo>("/api/tokenisers", body);
}

/** The server's limits on a byte-pair vocabulary (`tokenisers/bpe.py`). */
export const BPE_VOCAB = { min: 257, max: 8192, default: 1024 };
export const WORD_VOCAB = { min: 2, max: 8192, default: 1024 };

export const TYPE_LABELS: Record<string, string> = { char: "Character", word: "Whole-word", bpe: "Byte-pair" };

export function typeLabel(type: string): string {
  return TYPE_LABELS[type] ?? type;
}

const revisionOptions = { staleTime: Infinity, gcTime: 0, refetchOnWindowFocus: false } as const;

interface FittingScope {
  split: "train";
  coverage: "full_split" | "capped_prefix";
  code_points: number;
  utf8_bytes: number;
  code_point_cap: number | null;
  last_complete_piece_end?: number;
  used_lookahead?: boolean;
}

export type FittingCheck =
  | { status: "legacy" }
  | { status: "unavailable"; reason: string; scope: FittingScope | null }
  | { status: "changed"; scope: FittingScope }
  | { status: "verified"; scope: FittingScope; origins:
    { status: "verified"; source_count: number; document_count: number } | { status: "unavailable" | "changed" } };

export function checkFittingInput(id: string, revision: string, confirmed: boolean, signal: AbortSignal) {
  return api.post<FittingCheck>(`${path(id)}/fitting-input/verify`,
    { expected_revision: revision, confirm_private: confirmed }, { signal });
}

export function originVocabQuery(id: string, read: number) {
  return {
    queryKey: ["tokenisers", id, "origin", "vocab", read] as const,
    queryFn: ({ signal }: Signal) => api.get<{ revision: string; tokens: Token[] }>(
      `${path(id)}/vocab?with_revision=true`, { signal }),
    ...revisionOptions,
  };
}

export function originMergesQuery(id: string, read: number) {
  return {
    queryKey: ["tokenisers", id, "origin", "merges", read] as const,
    queryFn: ({ signal }: Signal) => api.get<{ revision: string; merges: Merge[] }>(
      `${path(id)}/merges?with_revision=true`, { signal }),
    ...revisionOptions,
  };
}

export interface RevisionEncoded extends Encoded {
  revision: string;
}

export function originEncodeQuery(id: string, text: string, channel: string, read: number) {
  return {
    queryKey: ["tokenisers", id, "origin", "encode", channel, read, text] as const,
    queryFn: async ({ signal }: Signal): Promise<RevisionEncoded> => ({
      text,
      ...(await api.post<EncodeResult & { revision: string }>(
        `${path(id)}/encode?with_revision=true`, { text }, { signal })),
    }),
    ...revisionOptions,
    retry: false,
  };
}

export interface ExactOccurrence {
  document: string;
  position: number;
  before: string;
  match: string;
  after: string;
  source_index?: number | null;
  doc_index?: number | null;
}

export interface ExactOccurrencePart {
  matches: ExactOccurrence[];
  count: number;
  position_unit: "byte" | "character";
  exact_next: string | null;
}

export function originOccurrenceQuery(datasetId: string, query: string, channel: string, cursor: string | null) {
  return {
    queryKey: ["datasets", datasetId, "origin", "search", channel, cursor] as const,
    queryFn: ({ signal }: Signal) => api.post<ExactOccurrencePart>(
      `/api/datasets/${encodeURIComponent(datasetId)}/search`,
      { query, split: "train", match_case: true, ...(cursor === null ? {} : { exact_cursor: cursor }) },
      { signal },
    ),
    ...revisionOptions,
    retry: false,
  };
}
