/**
 * Tokeniser queries. Every key starts with "tokenisers", so the `tokeniser.ready` and
 * `tokeniser.failed` events refresh them all (see `api/events.ts`).
 */

import { api } from "../../api/client";
import type { EncodeResult, Merge, NewTokeniser, Token, TokeniserInfo } from "../../api/types";

type Signal = { signal: AbortSignal };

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

/** A byte-pair tokeniser's merges in learned order; none for a character tokeniser. */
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

export const TYPE_LABELS: Record<string, string> = { char: "Character", bpe: "Byte-pair" };

export function typeLabel(type: string): string {
  return TYPE_LABELS[type] ?? type;
}
