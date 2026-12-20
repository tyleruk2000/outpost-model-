import { describe, expect, it } from "vitest";
import { formatBytes, formatLearningRate, formatReading, windowStart } from "./format";

describe("formatBytes", () => {
  it("writes gigabytes to one decimal", () => {
    expect(formatBytes(1_234_000_000)).toBe("1.2 GB");
    expect(formatBytes(16e9)).toBe("16.0 GB");
  });

  it("writes whole megabytes from 10 MB", () => {
    expect(formatBytes(512_400_000)).toBe("512 MB");
    expect(formatBytes(10_000_000)).toBe("10 MB");
  });

  it("writes one decimal under 10 MB, so small runs are told apart", () => {
    expect(formatBytes(2_648_064)).toBe("2.6 MB");
    expect(formatBytes(1_000_000)).toBe("1.0 MB");
    expect(formatBytes(9_949_999)).toBe("9.9 MB");
  });

  it("writes kilobytes under 1 MB, and bytes under 1 kB", () => {
    expect(formatBytes(431_000)).toBe("431 kB");
    expect(formatBytes(999_400)).toBe("999 kB");
    expect(formatBytes(4_200)).toBe("4.2 kB");
    expect(formatBytes(512)).toBe("512 bytes");
    expect(formatBytes(1)).toBe("1 byte");
    expect(formatBytes(0)).toBe("0 bytes");
  });

  it("does not round up into a unit it then fails to use", () => {
    // 999,999 bytes is 1,000 kB to the nearest kilobyte: written as 1.0 MB instead.
    expect(formatBytes(999_999)).toBe("1.0 MB");
    expect(formatBytes(9_999_999)).toBe("10 MB");
  });
});

describe("formatLearningRate", () => {
  it("writes a learning rate as a plain decimal, never with an exponent, to three significant figures", () => {
    expect(formatLearningRate(6e-5)).toBe("0.00006");
    expect(formatLearningRate(3e-4)).toBe("0.0003");
    expect(formatLearningRate(6.6667e-4)).toBe("0.000667");
    expect(formatLearningRate(0.003)).toBe("0.003");
    expect(formatLearningRate(1e-7)).toBe("0.0000001");
    expect(formatLearningRate(0)).toBe("0");
  });

  it("keeps every recorded digit when asked for the exact value, still without an exponent", () => {
    expect(formatLearningRate(2.9999999e-4, { exact: true })).toBe("0.00029999999");
    expect(formatLearningRate(1.25e-7, { exact: true })).toBe("0.000000125");
    expect(formatLearningRate(0.003, { exact: true })).toBe("0.003");
    expect(formatLearningRate(0, { exact: true })).toBe("0");
  });

  it("keeps every recorded digit at any size, and reads a number given as text the same way", () => {
    // toFixed stops at 100 places; the smallest numbers need more and must not print as 0.
    expect(formatLearningRate(5e-324, { exact: true })).toBe(`0.${"0".repeat(323)}5`);
    expect(formatLearningRate(1.5e-101, { exact: true })).toBe(`0.${"0".repeat(100)}15`);
    expect(formatLearningRate(-2.5e-7, { exact: true })).toBe("-0.00000025");
    expect(formatLearningRate(0.30000000000000004, { exact: true })).toBe("0.30000000000000004");
    expect(formatLearningRate(1e21, { exact: true })).toBe("1000000000000000000000");
    expect(formatLearningRate("5e-05" as unknown as number, { exact: true })).toBe("0.00005");
    expect(formatLearningRate("5e-05" as unknown as number)).toBe("0.00005");
  });
});

describe("no number or time written in the browser's own locale (lab-hhq.11)", () => {
  it("finds no toLocaleString, toLocaleTimeString or toLocaleDateString call without a locale in web/src", async () => {
    const { readdirSync, readFileSync, statSync } = await import("node:fs");
    const { join } = await import("node:path");
    const root = join(__dirname, "..");
    const found: string[] = [];
    const walk = (dir: string) => {
      for (const name of readdirSync(dir)) {
        const path = join(dir, name);
        if (statSync(path).isDirectory()) walk(path);
        else if (/\.tsx?$/.test(name) && !/\.test\.tsx?$/.test(name)) {
          readFileSync(path, "utf8").split("\n").forEach((line, index) => {
            if (/\.toLocale(?:Date|Time)?String\(\)/.test(line)) found.push(`${path.slice(root.length + 1)}:${index + 1}`);
          });
        }
      }
    };
    walk(root);
    expect(found).toEqual([]);
  });
});

describe("windowStart", () => {
  it("says where a training window starts in words, counting the tokens of the training split before it", () => {
    expect(windowStart(0)).toBe("this window starts at the first token of the training split");
    expect(windowStart(1)).toBe("this window starts 1 token into the training split");
    expect(windowStart(505)).toBe("this window starts 505 tokens into the training split");
    expect(windowStart(1_234_567)).toBe("this window starts 1,234,567 tokens into the training split");
  });

  it("says when the start was not recorded", () => {
    expect(windowStart(null)).toBe("where this window starts was not recorded");
    expect(windowStart(undefined)).toBe("where this window starts was not recorded");
  });
});

describe("formatReading", () => {
  it("writes a measured reading to three significant figures, never dropping a whole digit", () => {
    expect(formatReading(0.238953)).toBe("0.239");
    expect(formatReading(52.0781)).toBe("52.1");
    expect(formatReading(2)).toBe("2");
    expect(formatReading(1234.56)).toBe("1,234.6");
    expect(formatReading(0.0004567)).toBe("0.000457");
  });
});
