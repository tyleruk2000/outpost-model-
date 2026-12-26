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
import { datasetsQuery } from "../api/datasetQueries";
import { trainedOnName } from "../api/runQueries";
import { tokenisersQuery, typeLabel } from "../api/tokeniserQueries";

export interface RecordNames {
  /** The dataset's name, or null when the lab does not list it (yet). */
  dataset: (id: unknown) => string | null;
  tokeniser: (id: unknown) => TokeniserInfo | undefined;
}

/** Names nothing: every record falls back to its short id. */
export const noNames: RecordNames = { dataset: () => null, tokeniser: () => undefined };

/**
 * How many characters of an id each kind of record shows, one length per kind, so the
 * same record reads the same on every screen. Each kind keeps the length most of its
 * screens, links and searches already used. The text shown is always the start of the
 * id, so it still finds the record in a list or a search.
 */
export const ID_LENGTHS = {
  /** A run in the runs store: a GPT, embedding model or fine-tuning run (the header's "Run 3e7327"). */
  run: 6,
  dataset: 6,
  tokeniser: 6,
  /** An n-gram count model. */
  countModel: 6,
  /** A record of the knowledge base: a snapshot, passage, search, comparison or attempt. */
  knowledge: 8,
  /** A run of the agents lab: a workflow, browser, team or pattern run. */
  agentRun: 8,
  /** A Thinking on and off run. */
  thinkingRun: 8,
  /** A SHA-256 checksum or a model digest; Ollama's own list shows twelve characters too. */
  digest: 12,
  /** A saved model's revision or a git commit. */
  revision: 12,
  /** Another machine of the lab's fleet. */
  machine: 12,
} as const;

export type IdKind = keyof typeof ID_LENGTHS;

/** The start of an id, as long as its kind is shown everywhere: `shortId("3e7327cbc2c4", "run")` is "3e7327". */
export const shortId = (id: string, kind: IdKind) => id.slice(0, ID_LENGTHS[kind]);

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
  const dataset = names.dataset(tokeniser.dataset_id) ?? `dataset ${shortId(tokeniser.dataset_id, "dataset")}`;
  return `${typeLabel(tokeniser.type)} · ${dataset}${size ? ` · ${tokeniser.vocab_size.toLocaleString("en-GB")} entries` : ""}`;
}

/** "Review hen story · byte-pair tokeniser", or null for a run that names neither. */
export function runName(run: Pick<RunInfo, "config">, names: RecordNames): string | null {
  const dataset = trainedOnName(run.config) ?? names.dataset(run.config.dataset_id);
  const tokeniser = names.tokeniser(run.config.tokeniser_id);
  const method = tokeniser ? `${typeLabel(tokeniser.type).toLowerCase()} tokeniser` : null;
  return [dataset, method].filter(Boolean).join(" · ") || null;
}

/**
 * A run as a person reads it wherever it is named on its own (Compare runs, the storage
 * space picture), as its picker names it: "Review hen story · byte-pair tokeniser · 3e7327",
 * or "Run 3e7327" when it has no name. A run of a guided experiment adds its part in it
 * ("· variant ·"), since the two runs of one experiment usually share a name. `unnamed`
 * replaces the word "Run" before an unnamed run's id ("Embedding run 3e7327"), for a
 * screen that names a run's kind; `idOnly` names every run as if unnamed, for a screen
 * that gives the name the runs share once (Compare runs).
 */
export function runLabel(
  run: Pick<RunInfo, "id" | "config" | "experiment">, names: RecordNames,
  { unnamed = "Run", idOnly = false }: { unnamed?: string; idOnly?: boolean } = {},
): string {
  const details = run.experiment ? [run.experiment.role] : [];
  if (idOnly || runName(run, names) === null) return [`${unnamed} ${shortId(run.id, "run")}`, ...details].join(" · ");
  return runOptionLabel(run, names, details);
}

/** A run picker's option: its name, then `details`, then the short id ("Run 3e7327" first when it has no name). */
export function runOptionLabel(run: Pick<RunInfo, "id" | "config">, names: RecordNames, details: readonly string[] = []): string {
  const name = runName(run, names);
  const id = shortId(run.id, "run");
  return (name ? [name, ...details, id] : [`Run ${id}`, ...details]).join(" · ");
}

/**
 * A tokeniser picker's option when the dataset is already chosen: its method, the
 * number of tokens in its vocabulary and its short id ("Byte-pair · 1,300 tokens · 3e7327").
 */
export function tokeniserOptionLabel(tokeniser: Pick<TokeniserInfo, "id" | "type" | "vocab_size">): string {
  const size = `${tokeniser.vocab_size.toLocaleString("en-GB")} ${tokeniser.vocab_size === 1 ? "token" : "tokens"}`;
  return [typeLabel(tokeniser.type), size, shortId(tokeniser.id, "tokeniser")].join(" · ");
}
