import { describe, expect, it } from "vitest";
import fixture from "./edgeFixture.json";
import type { Bench } from "./edgeApi";
import { dominantRung, fromNothing, ladder, median, ms, msSpread, parseRoundTrip, speed, spread, withRoundTrip } from "./edgeMath";

const bench = fixture.bench as unknown as Bench;
const f32 = bench.variants.find(variant => variant.id === "f32")!;
const repetitions = f32.timing!.repetitions!;

describe("medians and ranges worked out from the raw rows", () => {
  it("takes the middle value, or the mean of the two middle values", () => {
    expect(median([])).toBeNull();
    expect(median([3, 1, 2])).toBe(2);
    expect(median([4, 1, 3, 2])).toBe(2.5);
    expect(spread([5, 1, 3])).toEqual({ median: 3, min: 1, max: 5, count: 3 });
  });

  it("says how many values a median is of, and that one value is no median", () => {
    expect(msSpread({ median: 15.5, min: 14.9, max: 16.1, count: 2 })).toBe("15.5 ms (14.9 to 16.1, 2 values)");
    expect(msSpread({ median: 15.5, min: 15.5, max: 15.5, count: 1 })).toBe("15.5 ms (one value)");
    expect(msSpread({ median: 1234.4, min: 1234.4, max: 1234.4, count: 1 }, "tokens a second")).toBe("1,234 tokens a second (one value)");
  });

  it("recomputes every rung of the saved ladder from its repetitions", () => {
    const rungs = Object.fromEntries(ladder(repetitions).map(rung => [rung.id, rung.spread]));
    const mid = (values: number[]) => { const s = [...values].sort((a, b) => a - b); return s.length % 2 ? s[(s.length - 1) / 2]! : (s[s.length / 2 - 1]! + s[s.length / 2]!) / 2; };
    expect(rungs.new_process!.median).toBe(mid(repetitions.map(r => r.new_process_ms)));
    expect(rungs.file_read!.median).toBe(mid(repetitions.map(r => r.file_read_ms)));
    expect(rungs.first_load!.median).toBe(mid(repetitions.map(r => r.model_built_ms + r.first_token_ms)));
    // The loaded process is the server's sum of two measurements: the file read and the rebuild with its first token.
    for (const r of repetitions) expect(r.loaded_process_ms.value).toBeCloseTo(r.file_read_ms + r.rebuild_and_first_token_ms, 9);
    expect(rungs.loaded_process!.median).toBe(mid(repetitions.map(r => r.loaded_process_ms.value)));
    expect(rungs.warm!.count).toBe(bench.settings.repetitions * bench.settings.warm_replies);
    expect(rungs.warm!.median).toBe(mid(repetitions.flatMap(r => r.warm.map(w => w.first_token_ms))));
  });

  it("names the rung a start from nothing paid most for, never the warm one or the sum", () => {
    const top = dominantRung(ladder(repetitions))!;
    expect(["file_read", "new_process", "bytes_received", "first_load"]).toContain(top.id);
    for (const rung of ladder(repetitions).filter(r => ["file_read", "new_process", "bytes_received", "first_load"].includes(r.id))) {
      expect(top.spread.median).toBeGreaterThanOrEqual(rung.spread.median);
    }
  });

  it("works out a variant's speed row from its repetitions", () => {
    const row = speed(f32);
    expect(row.fromNothing!.median).toBe(median(repetitions.map(fromNothing)));
    expect(row.peakResident!.median).toBe(median(repetitions.map(r => r.memory.max_rss.bytes)));
    expect(row.laterTokensPerSecond!.count).toBe(bench.settings.repetitions * bench.settings.warm_replies);
    const untimed = { ...f32, timing: { device: "cpu" as const, unavailable: "Not timed." } };
    expect(speed(untimed).warmFirstToken).toBeNull();
  });
});

describe("the round trip the person types", () => {
  it("adds it to the measured time, and adds nothing without a usable figure", () => {
    expect(withRoundTrip(40, 1.5)).toBe(41.5);
    expect(withRoundTrip(null, 1.5)).toBeNull();
    expect(withRoundTrip(40, null)).toBeNull();
    expect(parseRoundTrip(" 40 ")).toBe(40);
    expect(parseRoundTrip("")).toBeNull();
    expect(parseRoundTrip("-1")).toBeNull();
    expect(parseRoundTrip("far")).toBeNull();
  });

  it("writes milliseconds to three significant figures", () => {
    expect(ms(2007.7)).toBe("2,008 ms");
    expect(ms(14.919)).toBe("14.9 ms");
    expect(ms(0.49133)).toBe("0.491 ms");
  });
});

// State review, 28 December 2026: a one-layer GPT is "1 layer" in the run picker.
it("names a run's shape in the picker with one layer in the singular", async () => {
  const { runChoiceLabel } = await import("./BenchForm");
  const { noNames } = await import("../../components/recordNames");
  const row = { run_id: "abcdefabcdef", status: "finished", steps: [20], last_step: 20, private: false, dataset_id: null, tokeniser_id: null,
    n_layer: 1, n_head: 2, n_embd: 32, block_size: 16, vocab_size: 35, f32_bytes: 57_600 };
  expect(runChoiceLabel(row, noNames)).toContain("1 layer × 32 wide, context 16");
  expect(runChoiceLabel({ ...row, n_layer: 4 }, noNames)).toContain("4 layers × 32 wide");
});
