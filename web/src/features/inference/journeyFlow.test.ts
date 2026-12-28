import { describe, expect, it } from "vitest";
import { prepare } from "../../components/processFlow/prepare";
import { LIMITS } from "../../components/processFlow/types";
import fixture from "./inferenceFixture.json";
import type { InferenceRecord, ReplyResult, SetupRun } from "./inferenceApi";
import { FOLD_AFTER, journeyBoxes, LANE_TITLES, plannedJourney, recordedJourney } from "./journeyFlow";
import { median, ms } from "./timings";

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
    // One measured figure a box; the keys attended to are worked out, so they are in the detail.
    for (const nodes of [without!, withCache!]) for (const node of nodes) expect(node.figures!.length).toBe(1);
    for (const lane of [0, 1]) expect(journey.details[lane]!["block-1"]).toContain(`${P + 3} keys for the newest`);
    // Only the cached lane reads the cache, and it reuses every position before the new one.
    expect(without!.some(node => node.id === "cache")).toBe(false);
    expect(withCache![0]).toMatchObject({ id: "cache", figures: [{ label: "positions reused", value: P + 2, unit: "count", basis: "measured" }] });
    expect(cachedRow.reused_positions).toBe(P + 2);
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
    const middle = median(kept(true).map(rep => rep.steps[2]!.forward_ms));
    expect(total[0]).toMatchObject({ value: middle, text: ms(middle), unit: "ms", basis: "measured" });
    // One kept repetition has no median to speak of: its time is said as that one repetition's.
    expect(total[0]!.label).toBe(kept(true).length === 1 ? "forward pass, its one kept repetition" : `forward pass, median of ${kept(true).length} kept repetitions`);
    expect(total[1]).toMatchObject({ value: kept(true)[0]!.steps[2]!.multiply_adds, basis: "worked_out" });
    expect(journey.lanes.flatMap(lane => lane.record.nodes).flatMap(node => node.figures ?? []).some(figure => figure.unit === "ms")).toBe(false);
  });

  it("at the first step, the prefill: both ways send every prompt position and say they do the same work", () => {
    const journey = recordedJourney(record.result, architecture, 0, text, SOURCE)!;
    const embed = (lane: number) => journey.lanes[lane]!.record.nodes.find(node => node.id === "embed")!;
    expect([embed(0).figures![0]!.value, embed(1).figures![0]!.value]).toEqual([P, P]);
    expect(journey.lanes[1]!.record.nodes[0]!.figures![0]!.value).toBe(0);
    expect(journey.lanes[1]!.record.nodes.find(node => node.id === "block-0")!.tags).toBeUndefined();
    expect(journey.summary).toMatch(/^Step 0, the first new token: both ways send all \d+ prompt positions/);
  });

  it("lays out both lanes with boxes that share ids, so the component lines them up, the uncached lane a row lower", () => {
    const journey = recordedJourney(record.result, architecture, 1, text, SOURCE)!;
    const prepared = prepare(journey.lanes, []);
    expect(prepared.ok).toBe(true);
    expect(journey.lanes[0]!.record.nodes.map(node => node.id)).toEqual(journey.lanes[1]!.record.nodes.slice(1).map(node => node.id));
    if (prepared.ok) expect(prepared.lanes.map(lane => lane.shift)).toEqual([1, 0]);
    expect(recordedJourney(record.result, architecture, 99, text, SOURCE)).toBeNull();
  });

  it("before any record: the plan, from the run's shape, nothing started and no figures", () => {
    const run = fixture.setup.runs[0] as SetupRun;
    const journey = plannedJourney(run)!;
    expect(journey.lanes.every(lane => lane.record.mode === "plan" && lane.record.nodes.every(node => node.state === "not_started" && !node.figures))).toBe(true);
    expect(journey.lanes[0]!.record.source).toContain("server/modellab/model/gpt.py");
    expect(journey.lanes[1]!.record.nodes[0]!.id).toBe("cache");
    expect(plannedJourney({ ...run, n_layer: null })).toBeNull();
  });
});
