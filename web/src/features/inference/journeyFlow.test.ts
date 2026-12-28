import { describe, expect, it } from "vitest";
import { prepare } from "../../components/processFlow/prepare";
import { LIMITS } from "../../components/processFlow/types";
import fixture from "./inferenceFixture.json";
import type { InferenceRecord, ReplyResult, SetupRun } from "./inferenceApi";
import { FOLD_AFTER, journeyBoxes, LANE_TITLES, plannedJourney, recordedJourney } from "./journeyFlow";
import { median } from "./timings";

// Section 3's record, made by the server's own code on a tiny GPT trained in the tests.
expect(fixture.real_model).toBe(false);
const record = fixture.records["3"] as unknown as InferenceRecord<ReplyResult>;
const { architecture } = record.run;
const P = record.result.prompt.length;
const text = (id: number) => `t${id}`;
const SOURCE = "Section 3's record";
const kept = (cache: boolean) => record.result.repetitions.filter(rep => !rep.warmup && rep.cache === cache);

describe("the boxes of one forward call", () => {
  it("follow GPT.forward's order in server/modellab/model/gpt.py: embeddings, each block, the head, then the pick", () => {
    expect(journeyBoxes(architecture).map(box => box.id)).toEqual(["embed", "block-0", "block-1", "head", "pick"]);
  });

  it("fold more than eight blocks into one box that says how many times it ran, so a deep model stays drawable", () => {
    const deep = journeyBoxes({ ...architecture, n_layer: 12 });
    expect(deep.map(box => box.id)).toEqual(["embed", "blocks", "head", "pick"]);
    expect(journeyBoxes({ ...architecture, n_layer: FOLD_AFTER }).length).toBe(FOLD_AFTER + 3);
    expect(journeyBoxes({ ...architecture, n_layer: FOLD_AFTER }).length).toBeLessThanOrEqual(LIMITS.nodes);
  });

  it("names the MLP only for a model that has one", () => {
    expect(journeyBoxes({ ...architecture, use_mlp: false })[1]!.label).toBe("Block 0: attention");
  });
});

describe("one step of the record, both ways", () => {
  it("at a decode step: the uncached lane computes every position again, the cached one the new one, and both attend to every key", () => {
    const journey = recordedJourney(record.result, architecture, 3, text, SOURCE)!;
    expect(journey.lanes.map(lane => [lane.title, lane.record.mode])).toEqual([[LANE_TITLES[0], "recorded"], [LANE_TITLES[1], "recorded"]]);
    const [without, withCache] = journey.lanes.map(lane => lane.record.nodes);
    const uncachedRow = kept(false)[0]!.steps[3]!, cachedRow = kept(true)[0]!.steps[3]!;
    expect(uncachedRow.computed_positions).toBe(P + 3);
    expect(without!.find(node => node.id === "embed")!.figures![0]).toEqual({ label: "positions computed", value: P + 3, unit: "count", basis: "measured" });
    expect(withCache!.find(node => node.id === "embed")!.figures![0]!.value).toBe(cachedRow.computed_positions);
    expect(cachedRow.computed_positions).toBe(1);
    for (const nodes of [without!, withCache!]) {
      expect(nodes.find(node => node.id === "block-1")!.figures![1]).toEqual({ label: "keys the newest position attends to", value: P + 3, unit: "count", basis: "worked_out" });
    }
    expect(withCache!.find(node => node.id === "block-0")!.tags).toEqual(["reads stored keys"]);
    expect(without!.find(node => node.id === "block-0")!.tags).toEqual(["recomputes earlier positions"]);
    expect(without!.find(node => node.id === "head")!.figures![0]!.value).toBe(P + 3);
    expect(withCache!.find(node => node.id === "pick")!.figures![0]).toMatchObject({ text: `“t${cachedRow.drawn}”`, unit: "tokens" });
    expect(journey.details[1]!["block-0"]).toContain(`(now (1, ${architecture.n_head}, ${P + 3}, ${architecture.n_embd / architecture.n_head}))`);
    expect(journey.summary).toContain(`without the cache the model computes ${P + 3} positions again; with it, 1, reading ${P + 2} stored keys`);
  });

  it("puts the step's median forward time under each drawing, never on a box", () => {
    const journey = recordedJourney(record.result, architecture, 2, text, SOURCE)!;
    const total = journey.lanes[1]!.record.total!;
    expect(total[0]).toMatchObject({ value: median(kept(true).map(rep => rep.steps[2]!.forward_ms)), unit: "ms", basis: "measured" });
    expect(total[1]).toMatchObject({ value: kept(true)[0]!.steps[2]!.multiply_adds, basis: "worked_out" });
    expect(journey.lanes.flatMap(lane => lane.record.nodes).flatMap(node => node.figures ?? []).some(figure => figure.unit === "ms")).toBe(false);
  });

  it("at the first step, the prefill: both ways send every prompt position and say they do the same work", () => {
    const journey = recordedJourney(record.result, architecture, 0, text, SOURCE)!;
    expect(journey.lanes.map(lane => lane.record.nodes[0]!.figures![0]!.value)).toEqual([P, P]);
    expect(journey.lanes[1]!.record.nodes[1]!.tags).toBeUndefined();
    expect(journey.summary).toMatch(/^Step 0, the first new token: both ways send all \d+ prompt positions/);
  });

  it("lays out both lanes with boxes that share ids, so the component lines them up, and refuses no record", () => {
    const journey = recordedJourney(record.result, architecture, 1, text, SOURCE)!;
    const prepared = prepare(journey.lanes, []);
    expect(prepared.ok).toBe(true);
    expect(journey.lanes[0]!.record.nodes.map(node => node.id)).toEqual(journey.lanes[1]!.record.nodes.map(node => node.id));
    expect(recordedJourney(record.result, architecture, 99, text, SOURCE)).toBeNull();
  });

  it("before any record: the plan, from the run's shape, nothing started and no figures", () => {
    const run = fixture.setup.runs[0] as SetupRun;
    const journey = plannedJourney(run)!;
    expect(journey.lanes.every(lane => lane.record.mode === "plan" && lane.record.nodes.every(node => node.state === "not_started" && !node.figures))).toBe(true);
    expect(journey.lanes[0]!.record.source).toContain("server/modellab/model/gpt.py");
    expect(plannedJourney({ ...run, n_layer: null })).toBeNull();
  });
});
