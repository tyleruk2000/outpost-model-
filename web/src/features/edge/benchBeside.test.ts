import { expect, it } from "vitest";
import type { Bench } from "./edgeApi";
import fixture from "./edgeFixture.json";
import { recorded, type EdgeEvidence } from "./recordedEvidence";
import { benchLoad, recordedFor, sameShape, sameWay, shareOfF32, stageRows, timesComparable, warmRangesOverlap } from "./benchBeside";

// The person's bench is the server-made fixture (two small trained runs, cut repetitions);
// the recorded one is the committed evidence from the owner's Mac. Neither is changed here.
const bench = fixture.bench as unknown as Bench;
const entry = recordedFor(bench, recorded)!;

/**
 * A recomputed time is a sum of five measured values then a median, added here in another
 * order than `edgeMath.fromNothing`: four additions, each off by at most half an ulp of the
 * running sum, so the two can differ by at most 4 × 2^-53 of the sum. The bound below is
 * twice that.
 */
const within = (a: number, b: number) => expect(Math.abs(a - b)).toBeLessThanOrEqual(8 * 2 ** -53 * Math.max(Math.abs(a), Math.abs(b)));

function medianOf(values: number[]): number {
  const sorted = [...values].sort((x, y) => x - y);
  const middle = sorted.length >> 1;
  return sorted.length % 2 ? sorted[middle]! : (sorted[middle - 1]! + sorted[middle]!) / 2;
}

it("sets the person's bench beside the recorded bench timed on the same device", () => {
  expect(entry.device).toBe(bench.settings.device);
  const mps = { ...bench, settings: { ...bench.settings, device: "mps" } } as Bench;
  expect(recordedFor(mps, recorded)!.device).toBe("mps");
  expect(recordedFor(bench, { ...recorded, benches: [] } as EdgeEvidence)).toBeNull();
});

it("says each way the two benches were measured differently, and what that changes", () => {
  const checks = Object.fromEntries(sameWay(bench, entry).map(check => [check.id, check]));
  // The fixture's runs are a smaller shape with cut repetitions; device and threads match.
  expect(checks.shape!.same).toBe(false);
  expect(checks.shape!.differs).toMatch(/^Another shape has other parameters/);
  // One layer or one head reads in the singular (state review, 28 December 2026).
  const one = { ...bench, runs: [{ ...bench.runs[0]!, architecture: { ...bench.runs[0]!.architecture, n_layer: 1, n_head: 1 } }] } as Bench;
  expect(Object.fromEntries(sameWay(one, entry).map(check => [check.id, check])).shape!.yours).toMatch(/^1 layer, 1 head, /);
  expect(checks.repetitions!.yours).toBe(`${bench.settings.repetitions}, ${bench.settings.warm_replies}`);
  expect(checks.repetitions!.same).toBe(false);
  expect(checks.device!.same).toBe(true);
  expect(checks.device!.differs).toBe("");
  expect(sameShape(bench, entry)).toBe(false);
  expect(timesComparable(bench, entry)).toBe(true);
  const threads = { ...bench, settings: { ...bench.settings, threads: 4 } } as Bench;
  expect(timesComparable(threads, entry)).toBe(false);
  // The recorded bench beside itself: every setting the same.
  expect(sameWay(entry.bench, entry).every(check => check.same)).toBe(true);
});

it("works out every stage's figure from each bench's raw rows", () => {
  const rows = Object.fromEntries(stageRows(bench, entry).map(row => [row.id, row]));
  for (const [side, b] of [["yours", bench], ["recorded", entry.bench]] as const) {
    const value = (id: string) => { const figure = rows[id]![side]; return "value" in figure ? figure.value : null; };
    expect(value("parameters")).toBe(b.runs[0]!.parameters);
    for (const variant of b.variants) {
      expect(value(`file-${variant.id}`)).toBe(variant.available ? variant.file_bytes ?? null : null);
    }
    const f32 = b.variants.find(v => v.id === "f32")!.timing!.repetitions!;
    within(value("from-nothing")!, medianOf(f32.map(r => r.first_token_ms + r.model_built_ms + r.bytes_received_ms + r.new_process_ms + r.file_read_ms)));
    expect(value("loaded")).toBe(medianOf(f32.map(r => r.loaded_process_ms.value)));
    expect(value("warm-f32")).toBe(medianOf(f32.flatMap(r => r.warm.map(w => w.first_token_ms))));
    const quality = b.quality[b.runs[0]!.run_id] as { variants: Record<string, { held_back_loss?: number; top_token_agreement?: number }> };
    expect(value("loss-f32")).toBe(quality.variants.f32!.held_back_loss);
    expect(value("agree-int4-storage")).toBe(quality.variants["int4-storage"]!.top_token_agreement);
  }
});

it("says why a figure is missing rather than leaving a gap", () => {
  const untimed = structuredClone(bench);
  untimed.variants = untimed.variants.map(v => v.id === "f32" ? { ...v, timing: { device: "cpu", unavailable: "the process was stopped" } } : v);
  untimed.quality = { [untimed.runs[0]!.run_id]: { unavailable: "the run’s dataset is gone" } };
  const rows = Object.fromEntries(stageRows(untimed, entry).map(row => [row.id, row]));
  expect(rows["from-nothing"]!.yours).toEqual({ none: "Not timed: the process was stopped" });
  expect(rows["loss-f32"]!.yours).toEqual({ none: "Not measured: the run’s dataset is gone" });
  expect("value" in rows["from-nothing"]!.recorded).toBe(true);
});

it("reads off sizes, the load and whether two variants' warm times overlap", () => {
  const f32 = bench.variants.find(v => v.id === "f32")!.file_bytes!;
  const eight = bench.variants.find(v => v.id === "int8-storage")!.file_bytes!;
  expect(shareOfF32(bench, "int8-storage")).toBe(eight / f32);
  const load = benchLoad(entry.bench)!;
  expect(load.low).toBeLessThanOrEqual(entry.bench.conditions.load_before![0]!);
  expect(load.high).toBeGreaterThanOrEqual(entry.bench.conditions.load_after![0]!);
  const warm = (id: string) => bench.variants.find(v => v.id === id)!.timing!.repetitions!.flatMap(r => r.warm.map(w => w.first_token_ms));
  const [a, b] = [warm("f32"), warm("int8-storage")];
  expect(warmRangesOverlap(bench, "f32", "int8-storage")).toBe(Math.max(...a) >= Math.min(...b) && Math.max(...b) >= Math.min(...a));
});
