import { describe, expect, it } from "vitest";
import { formatLoss } from "../../api/runQueries";

describe("formatLoss", () => {
  it("gives a loss to three decimal places", () => {
    expect(formatLoss(2.3141)).toBe("2.314");
    expect(formatLoss(0)).toBe("0.000");
    expect(formatLoss(123_456.7)).toBe("123,456.700");
  });

  it("writes a loss of a million or more in powers of ten, so it cannot widen the page", () => {
    // A machine may report any finite number (1e300 passes its checks); written out in
    // full it was 400 characters without a space and widened a copy's page at 390 px.
    expect(formatLoss(1e300)).toBe("1.000e+300");
    expect(formatLoss(-2.5e6)).toBe("-2.500e+6");
    expect(formatLoss(1_000_000)).toBe("1.000e+6");
    // Infinity keeps its sign, as the experiment page's calibration check shows it.
    expect(formatLoss(Infinity)).toBe("∞");
  });
});
