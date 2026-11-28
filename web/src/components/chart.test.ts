import { describe, expect, it } from "vitest";
import { downsample, logTicks, nearestIndex, niceTicks } from "./chart";

describe("niceTicks", () => {
  it("picks round steps that cover the range", () => {
    expect(niceTicks(0, 500, 5)).toEqual([0, 100, 200, 300, 400, 500]);
    expect(niceTicks(1.23, 4.56, 5)).toEqual([1.5, 2, 2.5, 3, 3.5, 4, 4.5]);
  });

  it("gives one tick when the range is a single value", () => {
    expect(niceTicks(2, 2, 5)).toEqual([2]);
  });

  it("avoids floating-point noise in tick values", () => {
    expect(niceTicks(0, 0.003, 3)).toEqual([0, 0.001, 0.002, 0.003]);
  });
});

describe("logTicks", () => {
  it("uses powers of ten across several decades", () => {
    expect(logTicks(0.05, 120)).toEqual([0.1, 1, 10, 100]);
  });

  it("falls back to round values inside one decade", () => {
    expect(logTicks(1.2, 4.6)).toEqual([1.5, 2, 2.5, 3, 3.5, 4, 4.5]);
  });
});

describe("downsample", () => {
  const points = Array.from({ length: 5000 }, (_, i) => ({ x: i + 1, y: i === 2500 ? 100 : Math.sin(i) }));

  it("keeps short series as they are", () => {
    const few = points.slice(0, 10);
    expect(downsample(few, 100)).toBe(few);
  });

  it("thins a long series to about the number of buckets, keeping its ends and its spikes", () => {
    const thinned = downsample(points, 300);
    expect(thinned.length).toBeLessThanOrEqual(602);
    expect(thinned[0]).toEqual(points[0]);
    expect(thinned.at(-1)).toEqual(points.at(-1));
    expect(thinned.some((point) => point.y === 100)).toBe(true);
    for (let i = 1; i < thinned.length; i++) expect((thinned[i] as { x: number }).x).toBeGreaterThan((thinned[i - 1] as { x: number }).x);
  });
});

describe("nearestIndex", () => {
  const xs = [{ x: 1 }, { x: 5 }, { x: 10 }];
  it("finds the point closest to x", () => {
    expect(nearestIndex(xs, 0)).toBe(0);
    expect(nearestIndex(xs, 4)).toBe(1);
    expect(nearestIndex(xs, 8)).toBe(2);
    expect(nearestIndex(xs, 99)).toBe(2);
  });

  it("is -1 for no points", () => {
    expect(nearestIndex([], 3)).toBe(-1);
  });
});
