import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { IntervalChart, type IntervalChartProps, type IntervalRow, pairedRow, rateRow } from "./IntervalChart";
import known from "./passRateKnownValues.json";
import type { Paired, PairedVerdict } from "./passRateStats";
import { pairedWords } from "./passRateWords";

const rows: IntervalRow[] = [
  // 21 of 40: Wilson 0.37497 to 0.67065, and a second method's bar.
  { id: "template", label: "template", value: 0.525, low: 0.37497, high: 0.67065, right: 21, total: 40, second: { low: 0.375, high: 0.675, label: "Bootstrap" } },
  // 0 of 5: the interval reaches 0.
  { id: "none", label: "steps", value: 0, low: 0, high: 0.43448, right: 0, total: 5 },
  // 5 of 5: Wilson reaches 1, and the bootstrap's ends are equal.
  { id: "all", label: "example-line", value: 1, low: 0.56552, high: 1, right: 5, total: 5, second: { low: 1, high: 1, label: "Bootstrap" } },
  // 3 of 4: too few, so no interval, with the reason.
  { id: "few", label: "leaky", value: 0.75, low: null, high: null, right: 3, total: 4, note: "No interval: fewer than 5 cases." },
];

function draw(props: Partial<IntervalChartProps> = {}) {
  return render(<IntervalChart rows={rows} domain="rate" caption="Pass rate of each prompt" valueLabel="Pass rate" source="The saved replies of run 3" {...props} />);
}

const table = () => screen.getByRole("table", { name: /as a table/ });

describe("IntervalChart, pass rates", () => {
  it("draws a row per setting with its value, interval and counts written out", () => {
    draw();
    const list = screen.getByRole("list", { name: "Pass rate of each prompt" });
    const items = within(list).getAllByRole("listitem");
    expect(items).toHaveLength(4);
    expect(items[0]).toHaveTextContent("template");
    expect(items[0]).toHaveTextContent("0.53 (0.37 to 0.67)");
    expect(items[0]).toHaveTextContent("Bootstrap 0.38 to 0.68");
    expect(items[0]).toHaveTextContent("21 of 40");
    expect(screen.getByText("Pass rate of each prompt", { selector: "figcaption" })).toBeInTheDocument();
    expect(screen.getByText(/The saved replies of run 3/)).toBeInTheDocument();
  });

  it("names every mark in the legend in words, not by colour alone", () => {
    draw();
    const legend = screen.getByRole("list", { name: "Key" });
    expect(legend).toHaveTextContent("Dot: pass rate");
    expect(legend).toHaveTextContent("Thick bar: 95% interval");
    expect(legend).toHaveTextContent("Thin outlined bar: Bootstrap");
    expect(legend).not.toHaveTextContent("Line at 0");
  });

  it("places the marks on a 0 to 1 axis, reaching each end where the interval does", () => {
    const { container } = draw();
    const tracks = container.querySelectorAll(".interval-chart__track");
    const bar = (index: number) => tracks[index]!.querySelector<HTMLElement>(".interval-chart__bar")!;
    const point = (index: number) => tracks[index]!.querySelector<HTMLElement>(".interval-chart__point")!;
    expect(bar(0).style.insetInlineStart).toBe("37.5%");
    expect(bar(0).style.inlineSize).toBe("29.6%");
    expect(point(0).style.insetInlineStart).toBe("52.5%");
    expect(bar(1).style.insetInlineStart).toBe("0%");
    expect(bar(2).style.insetInlineStart).toBe("56.6%");
    expect(bar(2).style.inlineSize).toBe("43.4%");
    expect(screen.getAllByText(/^(0|0\.5|1)$/).map(tick => tick.textContent)).toEqual(["0", "0.5", "1"]);
  });

  it("draws equal ends as a mark of its own, and writes both ends", () => {
    const { container } = draw();
    const second = container.querySelectorAll(".interval-chart__track")[2]!.querySelector<HTMLElement>(".interval-chart__bar--second")!;
    expect(second).toHaveClass("interval-chart__bar--equal");
    expect(second.style.insetInlineStart).toBe("100%");
    expect(screen.getAllByRole("listitem")[2]).toHaveTextContent("Bootstrap 1.00 to 1.00");
  });

  it("a row without an interval: the point only, \"no interval\" in words, and its reason", () => {
    const { container } = draw();
    const item = screen.getAllByRole("listitem")[3]!;
    expect(item).toHaveTextContent("0.75, no interval");
    expect(item).toHaveTextContent("No interval: fewer than 5 cases.");
    expect(container.querySelectorAll(".interval-chart__track")[3]!.querySelector(".interval-chart__bar")).toBeNull();
    expect(container.querySelectorAll(".interval-chart__track")[3]!.querySelector(".interval-chart__point")).not.toBeNull();
  });

  it("has a table twin that carries every value", () => {
    draw();
    expect(screen.getByRole("region", { name: "Pass rate of each prompt, as a table" })).toBeInTheDocument();
    const twin = table();
    expect(twin).toHaveClass("data-table");
    const headers = within(twin).getAllByRole("columnheader").map(cell => cell.textContent);
    expect(headers).toEqual(["Row", "Pass rate", "95% interval", "Second interval", "Counts", "Note"]);
    const body = within(twin).getAllByRole("row").slice(1).map(row => [...row.querySelectorAll("th, td")].map(cell => cell.textContent));
    expect(body).toEqual([
      ["template", "0.53", "0.37 to 0.67", "Bootstrap: 0.38 to 0.68", "21 of 40", ""],
      ["steps", "0.00", "0.00 to 0.43", "", "0 of 5", ""],
      ["example-line", "1.00", "0.57 to 1.00", "Bootstrap: 1.00 to 1.00", "5 of 5", ""],
      ["leaky", "0.75", "No interval", "", "3 of 4", "No interval: fewer than 5 cases."],
    ]);
  });

  it("leaves out the table's columns no row uses", () => {
    draw({ rows: [{ id: "a", label: "A", value: 0.5, low: 0.3, high: 0.7 }] });
    expect(within(table()).getAllByRole("columnheader").map(cell => cell.textContent)).toEqual(["Row", "Pass rate", "95% interval"]);
  });
});

describe("IntervalChart, a difference", () => {
  // The MCP tab's 5 of 5 against 0 of 5 over the same seeds: only A 5, only B 0, n 5.
  // Exact p 0.0625, Bonett and Price 0.196 to 1: the interval excludes zero and the
  // test does not, so the verdict is the edge.
  const edge = pairedWords("edge", { a: "Code mode", b: "Tool calls", unit: "seeds", of: "run of this task" });
  const difference: IntervalRow[] = [
    { id: "edge", label: "Code mode against tool calls", value: 1, low: 0.1958, high: 1, right: 5, total: 5, note: edge },
    { id: "zero", label: "Two prompts", value: 0.1, low: -0.0154, high: 0.2059, note: "On these cases this comparison cannot tell A and B apart." },
  ];

  it("draws on −1 to 1 with a marked zero, and writes signed values", () => {
    const { container } = draw({ rows: difference, domain: "difference", valueLabel: "Difference in pass rate", caption: "Paired differences" });
    expect(screen.getAllByText(/^(−1|0|\+1)$/).map(tick => tick.textContent)).toEqual(["−1", "0", "+1"]);
    expect(container.querySelectorAll(".interval-chart__zero")).toHaveLength(2);
    expect(screen.getByRole("list", { name: "Key" })).toHaveTextContent("Line at 0: no difference");
    const items = screen.getAllByRole("listitem").filter(item => item.closest(".interval-chart__rows"));
    expect(items[0]).toHaveTextContent("+1.00 (+0.20 to +1.00)");
    expect(items[1]).toHaveTextContent("+0.10 (−0.02 to +0.21)");
    const bar = container.querySelectorAll(".interval-chart__track")[1]!.querySelector<HTMLElement>(".interval-chart__bar")!;
    expect(bar.style.insetInlineStart).toBe("49.2%");
  });

  it("shows the edge wording where the interval and the exact test disagree", () => {
    draw({ rows: difference, domain: "difference", valueLabel: "Difference in pass rate", caption: "Paired differences" });
    expect(screen.getAllByRole("listitem")[0]).toHaveTextContent("The interval and the exact test disagree: this is the edge of what these runs of this task can show.");
    expect(within(table()).getAllByRole("row")[1]).toHaveTextContent("The interval and the exact test disagree");
  });

  it("keeps a value outside the domain on the axis", () => {
    const { container } = draw({ rows: [{ id: "x", label: "X", value: 1.4, low: 1.2, high: 1.6 }] });
    const track = container.querySelector(".interval-chart__track")!;
    expect(track.querySelector<HTMLElement>(".interval-chart__point")!.style.insetInlineStart).toBe("100%");
    expect(track.querySelector<HTMLElement>(".interval-chart__bar")!.style.inlineSize).toBe("0%");
  });
});

describe("IntervalChart, by keyboard", () => {
  it("is one tab stop whose arrow keys read each row aloud, with every value", async () => {
    draw();
    await userEvent.tab();
    const plot = screen.getByRole("group", { name: "Pass rate of each prompt: use the arrow keys to read each row" });
    expect(plot).toHaveFocus();
    const readout = screen.getByTestId("interval-readout");
    expect(readout).toHaveAttribute("aria-live", "polite");
    expect(readout).toHaveTextContent("template: pass rate 0.53; 95% interval 0.37 to 0.67; Bootstrap 0.38 to 0.68; 21 of 40.");
    await userEvent.keyboard("{ArrowDown}");
    expect(readout).toHaveTextContent("steps: pass rate 0.00; 95% interval 0.00 to 0.43; 0 of 5.");
    await userEvent.keyboard("{End}");
    expect(readout).toHaveTextContent("leaky: pass rate 0.75; no interval; 3 of 4. No interval: fewer than 5 cases.");
    await userEvent.keyboard("{ArrowDown}");
    expect(readout).toHaveTextContent(/^leaky/);
    await userEvent.keyboard("{Home}");
    expect(readout).toHaveTextContent(/^template/);
    await userEvent.keyboard("{ArrowUp}");
    expect(readout).toHaveTextContent(/^template/);
    expect(screen.getAllByRole("listitem").filter(item => item.getAttribute("data-current") === "true")).toHaveLength(1);
    fireEvent.blur(plot);
    expect(readout.textContent).toBe("");
  });
});

describe("IntervalChart, states and sizes", () => {
  it("says when there is nothing to draw, with no table", () => {
    draw({ rows: [] });
    expect(screen.getByText("Nothing to draw yet.")).toBeInTheDocument();
    expect(screen.queryByRole("table")).toBeNull();
    expect(screen.queryByRole("group")).toBeNull();
  });

  it("keeps a very long label whole, and lets it wrap", () => {
    const label = "A prompt with a very long name that goes on and on: Solve the problem step by step, one short line per step, then end with the answer line";
    draw({ rows: [{ id: "long", label, value: 0.5, low: 0.3, high: 0.7 }] });
    const shown = screen.getAllByText(label);
    expect(shown.some(element => element.classList.contains("interval-chart__label"))).toBe(true);
    expect(within(table()).getByRole("rowheader")).toHaveTextContent(label);
  });

  it("draws many rows, each in the chart and the table", async () => {
    const many: IntervalRow[] = Array.from({ length: 60 }, (_, index) => ({ id: `r${index}`, label: `Setting ${index + 1}`, value: index / 59, low: Math.max(0, index / 59 - 0.1), high: Math.min(1, index / 59 + 0.1) }));
    draw({ rows: many });
    expect(screen.getAllByRole("listitem").filter(item => item.closest(".interval-chart__rows"))).toHaveLength(60);
    expect(within(table()).getAllByRole("row")).toHaveLength(61);
    await userEvent.tab();
    await userEvent.keyboard("{End}");
    expect(screen.getByTestId("interval-readout")).toHaveTextContent(/^Setting 60: pass rate 1\.00/);
  });
});

describe("rateRow", () => {
  it("applies the shared rule to counts: the interval from 5 units, the reason below", () => {
    expect(rateRow({ id: "a", label: "A", right: 21, total: 40, unit: "cases", of: "case" })).toMatchObject({ value: 0.525, right: 21, total: 40 });
    const shown = rateRow({ id: "a", label: "A", right: 21, total: 40, unit: "cases", of: "case" })!;
    expect(shown.low).toBeCloseTo(0.37497, 4);
    expect(shown.high).toBeCloseTo(0.67065, 4);
    expect(rateRow({ id: "b", label: "B", right: 3, total: 4, unit: "cases", of: "case" })).toMatchObject({ value: 0.75, low: null, high: null, note: "No interval: fewer than 5 cases." });
    expect(rateRow({ id: "c", label: "C", right: 1, total: 5, unit: "same-request", of: "run" })).toMatchObject({ low: null, high: null, note: expect.stringContaining("the same request repeated") });
  });

  it("uses the server's interval when one is sent, unless the rule says none", () => {
    expect(rateRow({ id: "a", label: "A", right: 5, total: 5, unit: "cases", of: "case", interval: { low: 0.5655, high: 1, method: "wilson" } })).toMatchObject({ low: 0.5655, high: 1 });
    expect(rateRow({ id: "b", label: "B", right: 2, total: 4, unit: "cases", of: "case", interval: { low: 0.1, high: 0.9, method: "wilson" } })).toMatchObject({ low: null, high: null });
  });

  it("returns null for nothing scored, so no row is drawn for it", () => {
    expect(rateRow({ id: "a", label: "A", right: 0, total: 0, unit: "cases", of: "case" })).toBeNull();
  });
});

describe("pairedRow", () => {
  const names = { a: "steps", b: "template", unit: "cases" as const, of: "case" };
  /** A known table from the server's file, as the server's `paired` would send it. */
  const sent = (row: (typeof known.paired)[number]): Paired => ({
    n: row.n, both_right: row.n - row.only_a - row.only_b, only_a: row.only_a, only_b: row.only_b, both_wrong: 0,
    difference: row.difference, low: row.low, high: row.high, p_exact: row.p_exact, shown: true,
    verdict: row.verdict as PairedVerdict, method: "bonett-price",
  });

  it("draws the server's difference and interval, with the disagreements and the verdict's sentence", () => {
    for (const row of known.paired) {
      const drawn = pairedRow({ id: "d", label: "steps against template", paired: sent(row), names })!;
      expect(drawn).toMatchObject({ value: row.difference, low: row.low, high: row.high });
      expect(drawn.note).toContain(`Of ${row.n} cases, steps alone was right on ${row.only_a} and template alone on ${row.only_b}.`);
      expect(drawn.note).toContain(pairedWords(row.verdict as PairedVerdict, names));
    }
  });

  it("draws no bar when the rule allows no interval, and no row when nothing was scored", () => {
    const few: Paired = { n: 3, both_right: 1, only_a: 2, only_b: 0, both_wrong: 0, difference: 2 / 3, low: null, high: null, p_exact: null, shown: false, verdict: "too-few", method: "bonett-price" };
    expect(pairedRow({ id: "f", label: "few", paired: few, names })).toMatchObject({ low: null, high: null, note: expect.stringContaining("No comparison: fewer than 5 cases.") });
    expect(pairedRow({ id: "e", label: "empty", paired: { ...few, n: 0, both_right: 0, only_a: 0, difference: null }, names })).toBeNull();
  });

  it("is drawn on the difference axis with its table twin", () => {
    const rowsDrawn = known.paired.map((row, i) => pairedRow({ id: `r${i}`, label: `table ${i}`, paired: sent(row), names })!);
    render(<IntervalChart rows={rowsDrawn} domain="difference" caption="Steps against template" valueLabel="Difference in pass rate" source="Known tables" />);
    expect(within(table()).getAllByRole("row")).toHaveLength(rowsDrawn.length + 1);
    expect(within(table()).getByText("+0.10")).toBeInTheDocument();
  });
});
