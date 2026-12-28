/**
 * The knowledge search's flow against searchFixture.json, whose receipts the lab's own server
 * code made through the search route (server/tests/test_knowledge_search_fixture.py, with its
 * drift test), and against the MiniLM timings of a real search recorded in the practice
 * example (server/modellab/knowledge/practice/example.json).
 */
import { describe, expect, it } from "vitest";
import { layoutFlow } from "../../components/processFlow/layout";
import { prepare } from "../../components/processFlow/prepare";
import type { FlowRecord } from "../../components/processFlow/types";
import example from "../../../../server/modellab/knowledge/practice/example.json";
import fixture from "./searchFixture.json";
import { searchFlow, STEPS, STEP_LABELS, type SearchForFlow, type Step } from "./searchFlow";
import type { SearchTimings } from "./types";

const receipts = fixture.receipts as unknown as Record<string, SearchForFlow>;
const ids = (flow: FlowRecord) => flow.nodes.map(n => n.id);
const node = (flow: FlowRecord, id: string) => flow.nodes.find(n => n.id === id)!;
const timed = (timings: Partial<SearchTimings> | undefined) => Object.entries(timings ?? {}).filter(([, v]) => v != null).map(([k]) => k).sort();

/** A MiniLM search recorded on the owner's Mac (the practice example: no snapshot load is timed there). */
const minilmTimings = (example.observations[0]!.search as unknown as { original: { branches: { minilm: { timings: Partial<SearchTimings> } } } }).original.branches.minilm.timings;
const minilm: SearchForFlow = {
  id: "practice-minilm", retrieval: { kind: "base_minilm" } as SearchForFlow["retrieval"], candidate_count: 6, elapsed_ms: 260,
  no_match_reason: null, candidates: [{ rank: 1 }, { rank: 2 }, { rank: 3 }, { rank: 4 }, { rank: 5 }, { rank: 6 }],
  timings: minilmTimings as SearchTimings, projection: { unavailable_reason: null, query_unavailable_reason: null },
};

describe("searchFlow", () => {
  it("draws, for each kind of search, exactly the steps its receipt timed, in the code's order", () => {
    for (const [name, receipt] of Object.entries(receipts)) {
      const flow = searchFlow(receipt);
      expect(prepare([{ title: "", record: flow }]).ok, name).toBe(true);
      expect([...ids(flow)].sort(), name).toEqual(timed(receipt.timings));
      expect(flow.nodes.every(n => n.state === "done"), name).toBe(true);
    }
    // The practice example's MiniLM search timed every MiniLM step but the snapshot's load.
    expect(STEPS.base_minilm.filter(s => s !== "source_load_ms").sort()).toEqual(timed(minilmTimings));
  });

  it("MiniLM's order is the order its worker times its parts, as the server reads it from the code", () => {
    // The worker times the files' check in two parts, before and after preparing the input.
    const once = fixture.minilm_order.filter((key, i) => fixture.minilm_order.indexOf(key) === i);
    expect(STEPS.base_minilm.filter(s => once.includes(s))).toEqual(once);
    expect(fixture.minilm_order.filter(k => k === "asset_verification_ms")).toHaveLength(2);
  });

  it("the encodings run one after the other, the question first: the code's progress reports say so", () => {
    const stages = fixture.progress.map(line => line.split(" ")[0]);
    expect(stages.indexOf("encoding_question")).toBeLessThan(stages.indexOf("encoding_chunks"));
    const flow = searchFlow(receipts.encoder!);
    expect(ids(flow)).toEqual(STEPS.scratch_encoder);
    // One after the other: the passages' box is below the question's, never beside it.
    const { layers } = layoutFlow(flow.nodes, flow.edges);
    expect(layers.every(layer => layer.filter(id => !id.startsWith("pass:")).length <= 1)).toBe(true);
    expect(flow.edges.find(e => e.from === "encoding_question_ms" && e.to === "encoding_passages_ms")!.label).toBe("then, one after the other");
    // Both meet at the scoring: the question's vector passes the passages' box.
    expect(flow.edges.filter(e => e.to === "scoring_ms").map(e => [e.from, e.label])).toEqual([
      ["encoding_passages_ms", undefined], ["encoding_question_ms", "the question's vector"]]);
    expect(node(flow, "encoding_passages_ms").stateNote).toBe("4 passages, after the question");
  });

  it("one figure a box: the step's own measured time from the receipt; the search's time as the total", () => {
    const receipt = receipts.encoder!;
    const flow = searchFlow(receipt);
    for (const step of STEPS.scratch_encoder) {
      expect(node(flow, step).figures).toEqual([{ label: "time", value: receipt.timings![step], unit: "ms", basis: "measured" }]);
      expect(node(flow, step).label).toBe(STEP_LABELS[step]);
    }
    // The total, and the steps inside it added up (the snapshot is opened before the search's clock starts).
    const t = receipt.timings!;
    const added = Math.round(((t.model_load_ms ?? 0) + (t.encoding_question_ms ?? 0) + (t.encoding_passages_ms ?? 0) + (t.scoring_ms ?? 0) + (t.projection_ms ?? 0)) * 10) / 10;
    expect(flow.total).toEqual([{ label: "search, from the opened snapshot to the receipt", value: receipt.elapsed_ms, unit: "ms", basis: "measured" },
      { label: "its steps' times added up", value: added, unit: "ms", basis: "worked_out" }]);
    expect(added).toBeLessThanOrEqual(receipt.elapsed_ms);
    expect(flow.note).toBe("The rest is work between the steps that no step times");
    expect(flow.mode).toBe("recorded");
    expect(flow.source).toContain(receipt.id);
  });

  it("word search encodes nothing: open the snapshot, then score and rank", () => {
    const flow = searchFlow(receipts.words!);
    expect(ids(flow)).toEqual(["source_load_ms", "scoring_ms"]);
    expect(node(flow, "scoring_ms").stateNote).toBe("2 of 4 passages ranked");
    expect(node(searchFlow(receipts.words_no_match!), "scoring_ms").stateNote).toBe("None ranked: no passage holds a word of the question");
  });

  it("a blank question: scored with nothing ranked, and no place for the question on the map", () => {
    const flow = searchFlow(receipts.encoder_blank!);
    expect(node(flow, "scoring_ms").stateNote).toBe("None ranked: no usable content in the question");
    expect(node(flow, "projection_ms").stateNote).toBe("The question has no place on it");
  });

  it("MiniLM: the worker's steps say they ran in its own process; the files' check says its two parts were added", () => {
    const flow = searchFlow(minilm);
    expect(ids(flow)).toEqual(STEPS.base_minilm);
    expect(node(flow, "source_load_ms").figures![0]!.value).toBeNull();
    for (const step of ["asset_verification_ms", "encoder_input_ms", "model_load_ms", "encoding_question_ms", "encoding_passages_ms"] as Step[])
      expect(node(flow, step).tags).toEqual(["in the MiniLM process"]);
    expect(node(flow, "scoring_ms").tags).toBeUndefined();
    expect(node(flow, "asset_verification_ms").stateNote).toBe("Tokeniser files, then the weights; both times added");
    expect(flow.source).toContain("minilm_worker.py");
  });

  it("an older receipt without timings draws its kind's steps, each 'not recorded'", () => {
    const { timings: _, ...old } = receipts.encoder!;
    const flow = searchFlow(old);
    expect(ids(flow)).toEqual(STEPS.scratch_encoder);
    expect(flow.nodes.every(n => n.figures![0]!.value === null)).toBe(true);
  });
});
