/**
 * One knowledge-base search as a process flow (lab-e5i phase 6), from its saved receipt: one
 * box for each step the search timed, in the order the server's code runs it, each with its
 * own measured time.
 *
 * The steps and their order are read in the code. The route opens the snapshot
 * (`knowledge/routes.py` `search`), then `retrieval.search_snapshot` runs one of three paths:
 * - word search (BM25): `rank_bm25` scores and ranks; nothing is encoded.
 * - the scratch encoder: the saved step is read (`model_load_ms`), then `dense.rank_dense`
 *   encodes the question, then the passages in batches of up to 32, then scores and ranks;
 *   the passage map is fitted after.
 * - MiniLM: a separate process (`minilm_worker._run`, one thread) reads and checks the
 *   tokeniser's files, prepares the input, checks the weights (both checks' times are added
 *   into `asset_verification_ms`), loads the model, encodes the question, then the passages;
 *   back in the lab, the scores and the map.
 * So the two encodings run **one after the other**, the question first, never together; they
 * meet at scoring, which needs both. The flow draws them in that order, with the question's
 * vector carried past the passages' box to the scoring (a long edge). The order is checked
 * against `searchFixture.json`, which the server's code writes
 * (`server/tests/test_knowledge_search_fixture.py`): the steps each kind of receipt timed,
 * the code's own progress reports, and the order `minilm_worker._run` times its parts.
 *
 * A receipt exists only for a search that finished, so every box is done; a search that
 * failed or was stopped saves none (its job's error is shown instead). A step the receipt
 * holds no time for shows "not recorded".
 */
import type { Figure, FlowEdge, FlowNode, FlowRecord, NodeKind } from "../../components/processFlow/types";
import type { SearchReceipt, SearchTimings } from "./types";

export type Step = keyof SearchTimings;
type Kind = SearchReceipt["retrieval"]["kind"];

/** The steps each kind of search runs, in the code's order. */
export const STEPS: Record<Kind, Step[]> = {
  bm25: ["source_load_ms", "scoring_ms"],
  scratch_encoder: ["source_load_ms", "model_load_ms", "encoding_question_ms", "encoding_passages_ms", "scoring_ms", "projection_ms"],
  base_minilm: ["source_load_ms", "asset_verification_ms", "encoder_input_ms", "model_load_ms", "encoding_question_ms",
    "encoding_passages_ms", "scoring_ms", "projection_ms"],
};

/** The names the receipt's timings table uses, so a step has one name in both. */
export const STEP_LABELS: Record<Step, string> = {
  source_load_ms: "Open verified snapshot", asset_verification_ms: "Verify MiniLM files",
  encoder_input_ms: "Prepare MiniLM input", model_load_ms: "Load encoder",
  encoding_question_ms: "Encode question", encoding_passages_ms: "Encode passages",
  scoring_ms: "Score and rank", projection_ms: "Fit passage map",
};

const KINDS: Record<Step, NodeKind> = {
  source_load_ms: "data", asset_verification_ms: "check", encoder_input_ms: "code", model_load_ms: "data",
  encoding_question_ms: "model", encoding_passages_ms: "model", scoring_ms: "code", projection_ms: "code",
};

const NO_MATCH: Record<NonNullable<SearchReceipt["no_match_reason"]>, string> = {
  empty_query: "None ranked: no usable content in the question",
  no_matching_terms: "None ranked: no passage holds a word of the question",
  invalid_query: "None ranked: no usable question vector",
  no_valid_chunks: "None ranked: no usable passage vector",
};
const NO_MAP: Record<NonNullable<NonNullable<SearchReceipt["projection"]>["unavailable_reason"]>, string> = {
  too_few_valid_passages: "No map: too few usable passages",
  zero_variance: "No map: the passage vectors are identical",
  rank_deficient: "No map: the vectors vary along fewer than two directions",
  numerical_failure: "No map: its coordinates could not be calculated",
};

/** What the flow reads of a receipt (the fixture holds receipts cut to these). */
export type SearchForFlow = Pick<SearchReceipt, "id" | "retrieval" | "candidate_count" | "elapsed_ms" | "no_match_reason" | "timings"> & {
  candidates: Pick<SearchReceipt["candidates"][number], "rank">[];
  projection?: Pick<NonNullable<SearchReceipt["projection"]>, "unavailable_reason" | "query_unavailable_reason"> | undefined;
};

const plural = (n: number, one: string, many = `${one}s`) => `${n.toLocaleString("en-GB")} ${n === 1 ? one : many}`;

function note(step: Step, search: SearchForFlow): string | undefined {
  const passages = search.candidate_count;
  const ranked = search.candidates.filter(c => c.rank !== null).length;
  const minilm = search.retrieval.kind === "base_minilm";
  if (step === "model_load_ms" && minilm) return undefined;
  switch (step) {
    case "asset_verification_ms": return "Tokeniser files, then the weights; both times added";
    case "encoder_input_ms": return `The question and ${plural(passages, "passage")} split into tokens`;
    case "model_load_ms": return "The saved step you pinned";
    case "encoding_passages_ms": return `${plural(passages, "passage")}, after the question`;
    case "scoring_ms": return search.no_match_reason ? NO_MATCH[search.no_match_reason] : `${plural(ranked, "passage")} ranked of ${passages.toLocaleString("en-GB")}`;
    case "projection_ms": {
      const p = search.projection;
      if (p?.unavailable_reason) return NO_MAP[p.unavailable_reason];
      return p?.query_unavailable_reason ? "The question has no place on it" : undefined;
    }
    default: return undefined;
  }
}

/** The steps `minilm_worker._run` runs, in its own process. */
const IN_WORKER = new Set<Step>(["asset_verification_ms", "encoder_input_ms", "model_load_ms", "encoding_question_ms", "encoding_passages_ms"]);

const time = (value: number | null | undefined): Figure => ({ label: "time", value: value ?? null, unit: "ms", basis: "measured" });

export function searchFlow(search: SearchForFlow): FlowRecord {
  const kind = search.retrieval.kind;
  const steps = STEPS[kind];
  const encodes = steps.includes("encoding_question_ms");
  const nodes: FlowNode[] = steps.map(step => {
    const stateNote = note(step, search);
    const tags = kind === "base_minilm" && IN_WORKER.has(step) ? ["in the MiniLM process"] : undefined;
    return { id: step, label: STEP_LABELS[step], kind: KINDS[step], state: "done", ...(stateNote ? { stateNote } : {}),
      ...(tags ? { tags } : {}), figures: [time(search.timings?.[step])] };
  });
  const edges: FlowEdge[] = [];
  for (let i = 1; i < steps.length; i++) {
    const from = steps[i - 1]!, to = steps[i]!;
    // Of the two arrows into the scoring only the question's is labelled, so the drawing shows
    // its label (a box gets one); the passages' count is on their own box.
    const label = from === "encoding_question_ms" ? "then, one after the other" : undefined;
    edges.push({ from, to, taken: true, ...(label ? { label } : {}) });
  }
  // The question's vector waits past the passages' encoding and meets them at the scoring.
  if (encodes) edges.push({ from: "encoding_question_ms", to: "scoring_ms", taken: true, label: "the question's vector" });
  // The snapshot is opened before the search's own clock starts, so it is outside the total.
  const inside = steps.filter(step => step !== "source_load_ms").map(step => search.timings?.[step]);
  const added = inside.every(v => v != null) ? Math.round(inside.reduce<number>((a, v) => a + v!, 0) * 10) / 10 : null;
  const where = kind === "base_minilm" ? "server/modellab/knowledge/retrieval.py and minilm_worker.py" : "server/modellab/knowledge/retrieval.py";
  return {
    mode: "recorded",
    source: `Search ${search.id}, from its saved receipt; the steps as ${where} runs them`,
    nodes, edges,
    total: [{ label: "search, from the opened snapshot to the receipt", value: search.elapsed_ms, unit: "ms", basis: "measured" },
      ...(added == null ? [] : [{ label: "its steps' times added up", value: added, unit: "ms", basis: "worked_out" } satisfies Figure])],
    note: kind === "base_minilm"
      ? "The rest is work no step times, such as starting the separate MiniLM process and reading back what it sends"
      : "The rest is work between the steps that no step times",
  };
}
