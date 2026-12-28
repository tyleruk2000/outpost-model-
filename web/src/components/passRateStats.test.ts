import { describe, expect, it } from "vitest";
import known from "./passRateKnownValues.json";
import { MIN_N, rate, wilson, Z95 } from "./passRateStats";

describe("wilson", () => {
  it("gives the design's known values, to four decimals", () => {
    expect(known.wilson.length).toBeGreaterThan(5);
    for (const { k, n, low, high } of known.wilson) {
      const found = wilson(k, n);
      expect(Math.abs(found.low - low), `${k} of ${n}, low`).toBeLessThanOrEqual(known.tolerance);
      expect(Math.abs(found.high - high), `${k} of ${n}, high`).toBeLessThanOrEqual(known.tolerance);
    }
  });

  it("uses the same constants as the server", () => {
    expect(Z95).toBe(known.z95);
    expect(MIN_N).toBe(known.min_n);
  });

  it("clamps to 0 and 1 exactly at the ends, so rounding never gives a value outside them", () => {
    for (const n of [1, 2, 3, 5, 7, 20, 40, 199, 200, 1000]) {
      expect(wilson(0, n).low).toBe(0);
      expect(wilson(n, n).high).toBe(1);
      for (let k = 0; k <= n; k++) {
        const { low, high } = wilson(k, n);
        expect(low).toBeGreaterThanOrEqual(0);
        expect(high).toBeLessThanOrEqual(1);
        expect(low).toBeLessThanOrEqual(k / n);
        expect(high).toBeGreaterThanOrEqual(k / n);
      }
    }
  });

  it("is symmetric: k of n mirrors n − k of n", () => {
    for (const [k, n] of [[1, 5], [3, 5], [7, 40]] as const) {
      const one = wilson(k, n);
      const other = wilson(n - k, n);
      expect(one.low).toBeCloseTo(1 - other.high, 12);
      expect(one.high).toBeCloseTo(1 - other.low, 12);
    }
  });

  it("refuses counts that are not a pass rate", () => {
    expect(() => wilson(0, 0)).toThrow(RangeError);
    expect(() => wilson(6, 5)).toThrow(RangeError);
    expect(() => wilson(-1, 5)).toThrow(RangeError);
    expect(() => wilson(1.5, 5)).toThrow(RangeError);
    expect(() => wilson(1, Number.NaN)).toThrow(RangeError);
  });
});

describe("rate", () => {
  it("follows the shared rule on the known cases", () => {
    for (const row of known.rate) {
      const found = rate(row.k, row.n, row.unit as "cases" | "seeds" | "same-request");
      const name = `${row.k} of ${row.n} ${row.unit}`;
      expect(found.k, name).toBe(row.k);
      expect(found.n, name).toBe(row.n);
      expect(found.unit, name).toBe(row.unit);
      expect(found.rate, name).toBe(row.rate);
      expect(found.shown, name).toBe(row.shown);
      expect(found.reason, name).toBe(row.reason);
      if (row.shown) {
        // The server's interval for this row, to its stated tolerance, and this side's own wilson exactly.
        expect(row.low, name).not.toBeNull();
        expect(Math.abs((found.low as number) - (row.low as number)), `${name}, low`).toBeLessThanOrEqual(known.tolerance);
        expect(Math.abs((found.high as number) - (row.high as number)), `${name}, high`).toBeLessThanOrEqual(known.tolerance);
        expect(found.low, name).toEqual(wilson(row.k, row.n).low);
        expect(found.high, name).toEqual(wilson(row.k, row.n).high);
      } else {
        expect(row.low, name).toBeNull();
        expect(row.high, name).toBeNull();
        expect(found.low, name).toBeNull();
        expect(found.high, name).toBeNull();
      }
    }
  });

  it("shows an interval from MIN_N units and never below", () => {
    for (let n = 1; n < MIN_N; n++) expect(rate(0, n, "cases")).toMatchObject({ shown: false, reason: "too-few", low: null, high: null });
    expect(rate(0, MIN_N, "cases")).toMatchObject({ shown: true, reason: null, low: 0 });
  });

  it("never shows an interval for the same request repeated, however many repeats", () => {
    for (const n of [1, 5, 40, 1000]) expect(rate(1, n, "same-request")).toMatchObject({ shown: false, reason: "same-request", low: null, high: null, rate: 1 / n });
  });

  it("refuses counts that are not a pass rate", () => {
    expect(() => rate(3, 2, "cases")).toThrow(RangeError);
    expect(() => rate(-1, 0, "cases")).toThrow(RangeError);
    expect(() => rate(1, 2.5, "seeds")).toThrow(RangeError);
  });
});
