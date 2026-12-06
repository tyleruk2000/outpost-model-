/**
 * Preselection for a screen that asks for a saved dataset, tokeniser or model: the newest
 * of the items it may use, so a learner with one choice (or who just made one) is never
 * met by an empty picker. The person can still choose another.
 */

/** The item made last, by its `created_at` time (ISO 8601 strings sort in time order). */
export function newest<T extends { created_at: string }>(items: readonly T[]): T | undefined {
  let found: T | undefined;
  for (const item of items) if (!found || item.created_at > found.created_at) found = item;
  return found;
}

/**
 * The newest dataset that has a ready tokeniser fitted on it, with that dataset's newest
 * ready tokeniser; else the newest dataset alone; else nothing.
 */
export function newestDatasetAndTokeniser<
  D extends { id: string; created_at: string },
  K extends { dataset_id: string; status: string; created_at: string; id: string },
>(datasets: readonly D[], tokenisers: readonly K[]): { dataset_id?: string; tokeniser_id?: string } {
  const ready = tokenisers.filter(item => item.status === "ready");
  const paired = datasets.filter(dataset => ready.some(item => item.dataset_id === dataset.id));
  const dataset = newest(paired) ?? newest(datasets);
  if (!dataset) return {};
  const tokeniser = newest(ready.filter(item => item.dataset_id === dataset.id));
  return { dataset_id: dataset.id, ...(tokeniser ? { tokeniser_id: tokeniser.id } : {}) };
}
