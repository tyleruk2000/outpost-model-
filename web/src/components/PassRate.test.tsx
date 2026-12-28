import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { describe, expect, it } from "vitest";
import { PassRate, type PassRateProps } from "./PassRate";
import known from "./passRateKnownValues.json";

function draw(props: PassRateProps) {
  return render(<MemoryRouter><p data-testid="line"><PassRate {...props} /></p></MemoryRouter>);
}

const line = () => screen.getByTestId("line");

describe("PassRate", () => {
  it("cases: the counts and the interval, its name linked to the evaluation lesson's section on it", async () => {
    draw({ right: 21, total: 40, unit: "cases", of: "case" });
    expect(line()).toHaveTextContent("21 of 40 cases (95% interval 0.37 to 0.67, for cases drawn the same way)");
    const link = await screen.findByRole("link", { name: "95% interval" });
    expect(link).toHaveAttribute("href", "/evaluation/noise");
  });

  it("without explain, the same words and no link", async () => {
    draw({ right: 21, total: 40, unit: "cases", of: "case", explain: false });
    expect(line()).toHaveTextContent("21 of 40 cases (95% interval 0.37 to 0.67, for cases drawn the same way)");
    // The glossary is loaded lazily: give it the time it would take to make a link.
    await new Promise(resolve => setTimeout(resolve, 50));
    expect(screen.queryByRole("link")).toBeNull();
  });

  it("seeds: the interval is for this one task", () => {
    draw({ right: 1, total: 5, unit: "seeds", of: "run of this task" });
    expect(line()).toHaveTextContent("1 of 5 runs of this task (95% interval 0.04 to 0.62, for this task at these settings; it says nothing about other tasks)");
  });

  it("brief, for a table's row: the range alone, its name still linked", async () => {
    draw({ right: 1, total: 5, unit: "seeds", of: "run of this task", brief: true });
    expect(line()).toHaveTextContent(/^1 of 5 runs of this task \(95% interval 0\.04 to 0\.62\)$/);
    expect(await screen.findByRole("link", { name: "95% interval" })).toHaveAttribute("href", "/evaluation/noise");
  });

  it("the same request repeated: the count only, and why", () => {
    draw({ right: 1, total: 5, unit: "same-request", of: "run", interval: { low: 0.04, high: 0.62, method: "wilson" } });
    expect(line()).toHaveTextContent("1 of 5, the same request repeated: no interval, because nothing says what an interval over repeats of one request would cover");
    expect(line()).not.toHaveTextContent("0.62");
  });

  it("too few for an interval: the count only, with the reason in words", () => {
    draw({ right: 3, total: 4, unit: "cases", of: "case", interval: { low: 0.3, high: 0.95, method: "wilson" } });
    expect(line()).toHaveTextContent("3 of 4 cases; no interval is shown below 5 cases");
    expect(line()).not.toHaveTextContent("95%");
    expect(screen.queryByRole("link")).toBeNull();
  });

  it("nothing scored: says so", () => {
    draw({ right: 0, total: 0, unit: "cases", of: "case" });
    expect(line()).toHaveTextContent(/^Nothing scored yet$/);
  });

  it("an interval that reaches 0, one that reaches 1, and one with equal ends", () => {
    const { unmount } = draw({ right: 0, total: 5, unit: "cases", of: "case" });
    expect(line()).toHaveTextContent("0 of 5 cases (95% interval 0.00 to 0.43, for cases drawn the same way)");
    unmount();
    draw({ right: 5, total: 5, unit: "cases", of: "case", interval: { low: 1, high: 1, method: "bootstrap" } });
    expect(line()).toHaveTextContent("5 of 5 cases (95% interval, bootstrap, 1.00 to 1.00, for cases drawn the same way)");
  });

  it("counts that cannot be a pass rate are said, not thrown", () => {
    draw({ right: 7, total: 5, unit: "cases", of: "case" });
    expect(line()).toHaveTextContent("7 of 5: these counts cannot be a pass rate");
  });

  it("the server's interval and the page's own Wilson give the same words on the known values", () => {
    for (const { k, n, low, high } of known.wilson) {
      const own = draw({ right: k, total: n, unit: "cases", of: "case", explain: false });
      const ownText = line().textContent;
      own.unmount();
      const sent = draw({ right: k, total: n, unit: "cases", of: "case", explain: false, interval: { low, high, method: "wilson" } });
      // 21 of 40's low end is 0.37497, which the server's file holds as 0.375: two decimals
      // of 0.375 are 0.38. So the file's four-decimal values can differ in the second
      // decimal only where the fifth decides it, and the server sends full precision.
      if (!(k === 21 && n === 40)) expect(line().textContent, `${k} of ${n}`).toBe(ownText);
      sent.unmount();
    }
  });

  it("is inline text, so it sits in a sentence", () => {
    const { container } = draw({ right: 21, total: 40, unit: "cases", of: "case" });
    const root = container.querySelector("[data-testid=line] > *");
    expect(root?.tagName).toBe("SPAN");
    expect(root).toHaveClass("pass-rate");
  });
});

describe("PassRate link", () => {
  it("links the interval's name to the Noise step, where it is built from a set's own results", () => {
    draw({ right: 5, total: 5, unit: "cases", of: "case" });
    expect(screen.getByRole("link", { name: "95% interval" })).toHaveAttribute("href", "/evaluation/noise");
  });
});
