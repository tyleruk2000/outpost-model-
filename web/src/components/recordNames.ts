/**
 * Names for saved records, so a person sees "Review hen story · byte-pair tokeniser"
 * rather than a bare hex id. Datasets have names; tokenisers and runs do not, so they
 * are named by what they were made from: a tokeniser by its method and the dataset it
 * was fitted on, a run by its dataset (as recorded in `trained_on`, or as listed now)
 * and its tokeniser's method. The short id stays at the end, so two alike records can
 * still be told apart.
 */

import { useQuery } from "@tanstack/react-query";
import type { RunInfo, TokeniserInfo } from "../api/types";
import { datasetsQuery } from "../features/datasets/queries";
import { trainedOnName } from "../features/runs/queries";
import { tokenisersQuery, typeLabel } from "../features/tokenisers/queries";

export interface RecordNames {
  /** The dataset's name, or null when the lab does not list it (yet). */
  dataset: (id: unknown) => string | null;
  tokeniser: (id: unknown) => TokeniserInfo | undefined;
}

/** Names nothing: every record falls back to its short id. */
export const noNames: RecordNames = { dataset: () => null, tokeniser: () => undefined };

/** The first six characters of an id, as the rest of the lab shows it. */
export const shortId = (id: string) => id.slice(0, 6);
const short = shortId;

/** Lookups from the dataset and tokeniser lists. Until they arrive, or if they fail, names fall back to ids. */
export function useRecordNames(): RecordNames {
  const datasets = useQuery(datasetsQuery);
  const tokenisers = useQuery(tokenisersQuery);
  return {
    dataset: (id) => (typeof id === "string" && datasets.data?.find((one) => one.id === id)?.name) || null,
    tokeniser: (id) => (typeof id === "string" ? tokenisers.data?.find((one) => one.id === id) : undefined),
  };
}

/** "Byte-pair · Review hen story", with " · 300 entries" when `size` is asked for. */
export function tokeniserName(tokeniser: Pick<TokeniserInfo, "type" | "vocab_size" | "dataset_id">, names: RecordNames, { size = false } = {}): string {
  const dataset = names.dataset(tokeniser.dataset_id) ?? `dataset ${short(tokeniser.dataset_id)}`;
  return `${typeLabel(tokeniser.type)} · ${dataset}${size ? ` · ${tokeniser.vocab_size.toLocaleString("en-GB")} entries` : ""}`;
}

/** "Review hen story · byte-pair tokeniser", or null for a run that names neither. */
export function runName(run: Pick<RunInfo, "config">, names: RecordNames): string | null {
  const dataset = trainedOnName(run.config) ?? names.dataset(run.config.dataset_id);
  const tokeniser = names.tokeniser(run.config.tokeniser_id);
  const method = tokeniser ? `${typeLabel(tokeniser.type).toLowerCase()} tokeniser` : null;
  return [dataset, method].filter(Boolean).join(" · ") || null;
}

/** A run picker's option: its name, then `details`, then the short id ("Run 3e7327" first when it has no name). */
export function runOptionLabel(run: Pick<RunInfo, "id" | "config">, names: RecordNames, details: readonly string[] = []): string {
  const name = runName(run, names);
  return (name ? [name, ...details, short(run.id)] : [`Run ${short(run.id)}`, ...details]).join(" · ");
}

/**
 * A tokeniser picker's option when the dataset is already chosen: its method, the
 * number of tokens in its vocabulary and its short id ("Byte-pair · 1,300 tokens · 3e7327").
 */
export function tokeniserOptionLabel(tokeniser: Pick<TokeniserInfo, "id" | "type" | "vocab_size">): string {
  const size = `${tokeniser.vocab_size.toLocaleString("en-GB")} ${tokeniser.vocab_size === 1 ? "token" : "tokens"}`;
  return [typeLabel(tokeniser.type), size, short(tokeniser.id)].join(" · ");
}
