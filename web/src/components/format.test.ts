import { describe, expect, it } from "vitest";
import { formatBytes } from "./format";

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
