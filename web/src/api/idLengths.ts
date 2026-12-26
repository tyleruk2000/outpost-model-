// How long a short id is for each kind of record. It lives in `api`, the lowest layer, so the
// run queries can use it without importing `components` (lab-ne4); `components/recordNames.ts`
// re-exports it for the screens.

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
