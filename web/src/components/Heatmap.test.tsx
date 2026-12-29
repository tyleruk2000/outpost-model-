import { act, fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { readFileSync } from "node:fs";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Heatmap, scaleSteps, stepOf } from "./Heatmap";

interface Painted {
  x: number;
  y: number;
  colour: string;
}

/** A 2-D context that records each cell painted and the colour it was painted in. */
function fakeCanvas(): Painted[] {
  const painted: Painted[] = [];
  const context = {
    fillStyle: "",
    clearRect: vi.fn(),
    fillRect(x: number, y: number) {
      painted.push({ x, y, colour: String(this.fillStyle) });
    },
  };
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(context as unknown as CanvasRenderingContext2D);
  return painted;
}

function canvasAt(width: number, height: number): HTMLCanvasElement {
  const canvas = document.querySelector("canvas") as HTMLCanvasElement;
  vi.spyOn(canvas, "getBoundingClientRect").mockReturnValue({ left: 0, top: 0, right: width, bottom: height, width, height, x: 0, y: 0, toJSON: () => ({}) });
  return canvas;
}

const values = [
  [0.1, 0.2, 0.3, 0.4],
  [0.5, 0.6, 0.7, 0.8],
  [0.9, 0.0, 0.05, 1.0],
];

describe("Heatmap", () => {
  beforeEach(() => {
    for (let step = 0; step <= 8; step++) document.documentElement.style.setProperty(`--heat-${step}`, `#00000${step}`);
    document.documentElement.style.setProperty("--diverge-neg-4", "#0000aa");
    document.documentElement.style.setProperty("--diverge-mid", "#777777");
    document.documentElement.style.setProperty("--diverge-pos-4", "#aa0000");
  });
  afterEach(() => {
    document.documentElement.removeAttribute("style");
    vi.restoreAllMocks();
  });

  it("paints one cell per value, rows by columns, in the heat-scale colours", () => {
    const painted = fakeCanvas();
    render(<Heatmap values={values} label="Attention" />);
    const canvas = document.querySelector("canvas") as HTMLCanvasElement;
    expect(canvas.width).toBe(4);
    expect(canvas.height).toBe(3);
    expect(painted).toHaveLength(12);
    // The largest value takes the top of the scale, the smallest the bottom.
    expect(painted.find((cell) => cell.x === 3 && cell.y === 2)?.colour).toBe("#000008");
    expect(painted.find((cell) => cell.x === 1 && cell.y === 2)?.colour).toBe("#000000");
  });

  it("uses the diverging scale for signed values, centred on zero", () => {
    const painted = fakeCanvas();
    render(<Heatmap values={[[-2, 0, 2]]} scale="diverging" label="Vector" />);
    expect(painted.map((cell) => cell.colour)).toEqual(["#0000aa", "#777777", "#aa0000"]);
  });

  it("can shorten the legend without changing exact cell values", () => {
    fakeCanvas();
    const value = 0.123456789;
    render(<Heatmap label="Attention" values={[[value]]} domain={[0, 1]} curve="sqrt"
      formatValue={String} formatLegendValue={number => `${Number((100 * number).toFixed(1))}%`} />);
    expect(screen.getByRole("img", { name: /Colour scale/ })).toHaveAccessibleName(/up to 1.6%.*up to 100%/);
    fireEvent.keyDown(screen.getByRole("group", { name: /Attention/ }), { key: "ArrowRight" });
    expect(screen.getByTestId("heatmap-readout")).toHaveTextContent(String(value));
  });

  it("can reserve the neutral diverging colour for exact zero", () => {
    const painted = fakeCanvas();
    document.documentElement.style.setProperty("--diverge-neg-1", "#ddddff");
    document.documentElement.style.setProperty("--diverge-pos-1", "#ffdddd");
    render(<Heatmap values={[[-1e-9, 0, 1e-9]]} domain={[-1, 1]} scale="diverging" onlyZeroNeutral label="Saved weights" />);
    expect(painted.map(cell => cell.colour)).toEqual(["#ddddff", "#777777", "#ffdddd"]);
  });

  it("reports the cell under the pointer, and that the pointer left", () => {
    fakeCanvas();
    const onHover = vi.fn();
    render(<Heatmap values={values} rowLabels={["a", "b", "c"]} colLabels={["w", "x", "y", "z"]} label="Attention" onHover={onHover} />);
    const canvas = canvasAt(400, 300);
    fireEvent.pointerMove(canvas, { clientX: 150, clientY: 250 });
    expect(onHover).toHaveBeenLastCalledWith({ row: 2, col: 1, value: 0 });
    expect(screen.getByTestId("heatmap-readout")).toHaveTextContent("c → x: 0");
    fireEvent.pointerLeave(canvas);
    expect(onHover).toHaveBeenLastCalledWith(null);
  });

  it("chooses a cell with a click, or with the arrow keys and Enter", async () => {
    fakeCanvas();
    const onSelect = vi.fn();
    render(<Heatmap values={values} label="Attention" onSelect={onSelect} />);
    const canvas = canvasAt(400, 300);
    const plot = screen.getByRole("group", { name: /Attention/ });
    act(() => plot.focus());
    await userEvent.keyboard("{ArrowDown}{ArrowRight}{Enter}");
    expect(onSelect).toHaveBeenLastCalledWith({ row: 1, col: 1, value: 0.6 });
    fireEvent.click(canvas, { clientX: 350, clientY: 50 });
    expect(onSelect).toHaveBeenLastCalledWith({ row: 0, col: 3, value: 0.4 });
  });

  it("names the strongest cells in words, and shows its scale", () => {
    fakeCanvas();
    render(<Heatmap values={values} rowLabels={["a", "b", "c"]} colLabels={["w", "x", "y", "z"]} label="Attention" />);
    expect(screen.getByText(/Strongest/)).toHaveTextContent("Strongest: c → z 1, c → w 0.9, b → z 0.8.");
    const legend = screen.getByRole("img", { name: /Colour scale/ });
    expect(legend).toHaveAccessibleName("Colour scale from 0 to 1");
  });

  it("keeps each drawn row label at least one label line tall, so labels never overlap at a large text size (lab-fr5)", () => {
    fakeCanvas();
    const { rerender } = render(<Heatmap values={values} label="Attention" rowLabels={["after embeddings", "after block 0", "after block 1"]} />);
    const plot = document.querySelector(".heatmap__plot") as HTMLElement;
    // The row count goes to the stylesheet, which makes the plot at least that many label lines tall.
    expect(plot.style.getPropertyValue("--heatmap-rows")).toBe("3");
    const css = readFileSync("src/components/Heatmap.css", "utf8").replace(/\s+/g, " ");
    expect(css).toContain(".heatmap__grid--labelled .heatmap__plot { min-block-size: calc(var(--heatmap-rows, 0) * var(--text-xs)); }");
    // The labels' column takes at most part of the width, so the map keeps room beside long labels.
    expect(css).toContain("grid-template-columns: fit-content(40%) minmax(0, 1fr);");
    rerender(<Heatmap values={values} label="Attention" rowLabels={["a", "b", "c"]} drawLabels={false} />);
    expect((document.querySelector(".heatmap__plot") as HTMLElement).style.getPropertyValue("--heatmap-rows")).toBe("");
  });

  it("draws every nth column label when the columns are narrower than a label's line, keeping the chosen one (lab-5os)", () => {
    fakeCanvas();
    let width = 160;
    vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockImplementation(function (this: HTMLElement) {
      return this.classList.contains("heatmap__col-labels") ? width : 0;
    });
    const computed = window.getComputedStyle.bind(window);
    vi.spyOn(window, "getComputedStyle").mockImplementation((element, pseudo) => {
      const style = computed(element, pseudo);
      return element.classList.contains("heatmap__col-labels") ? ({ ...style, fontSize: "24px" } as CSSStyleDeclaration) : style;
    });
    const grid = [Array.from({ length: 16 }, (_, index) => index / 16)];
    const labels = grid[0]!.map((_, index) => `p${index}`);
    const drawn = () => [...document.querySelectorAll(".heatmap__col-labels .heatmap__label")].map((item) => item.textContent).filter(Boolean);
    let resized = () => {};
    vi.stubGlobal("ResizeObserver", class {
      constructor(callback: () => void) { resized = callback; }
      observe() {}
      disconnect() {}
    });
    render(<Heatmap values={grid} label="Changed keys" colLabels={labels} selected={{ col: 7 }} />);
    // 10 px a column under labels 24 px a line: every third label, the chosen column's always, and
    // none within three columns of it. Every column keeps its place, so each label is under its own column.
    expect(drawn()).toEqual(["p0", "p3", "p7", "p12", "p15"]);
    expect(document.querySelectorAll(".heatmap__col-labels .heatmap__label")).toHaveLength(16);
    // Made wide enough for every label: all of them.
    width = 640;
    act(() => resized());
    expect(drawn()).toEqual(labels);
    vi.unstubAllGlobals();
  });

  it("marks the selected row", () => {
    fakeCanvas();
    render(<Heatmap values={values} label="Attention" selected={{ row: 1 }} />);
    expect(document.querySelector(".heatmap__mark--row")).toBeInTheDocument();
  });

  it("paints cells that cannot have a value as none, apart from every step", () => {
    const painted = fakeCanvas();
    document.documentElement.style.setProperty("--surface-sunken", "#eeeeee");
    render(<Heatmap values={[[1, 0], [0.5, 0.5]]} curve="sqrt" domain={[0, 1]} isNone={(row, col) => col > row} noneLabel="later token" label="Attention" />);
    expect(painted.find((cell) => cell.x === 1 && cell.y === 0)?.colour).toBe("#eeeeee");
    // A weight rounded to 0 that was allowed is still the smallest step, not none.
    expect(painted.find((cell) => cell.x === 0 && cell.y === 0)?.colour).toBe("#000008");
    expect(screen.getByRole("img", { name: /Colour scale, stretched to show small values: later token; up to/ })).toBeInTheDocument();
  });

  it("reads masked cells separately from numeric zeroes with the keyboard and pointer", async () => {
    fakeCanvas();
    render(
      <Heatmap values={[[1, 0], [0, 1]]} label="Attention" isNone={(row, col) => col > row} noneLabel="masked" />,
    );
    const plot = screen.getByRole("group", { name: /Attention/ });
    const readout = screen.getByTestId("heatmap-readout");
    act(() => plot.focus());
    await userEvent.keyboard("{ArrowRight}");
    expect(readout).toHaveTextContent("row 1 → column 2: masked");
    await userEvent.keyboard("{ArrowDown}{ArrowLeft}");
    expect(readout).toHaveTextContent("row 2 → column 1: 0");
    fireEvent.pointerMove(canvasAt(200, 200), { clientX: 150, clientY: 50 });
    expect(readout).toHaveTextContent("row 1 → column 2: masked");
  });

  it("leaves masked cells out of the chosen row's strongest-cell summary", () => {
    fakeCanvas();
    render(<Heatmap values={[[1, 0], [0.5, 0.5]]} label="Attention" isNone={(row, col) => col > row} strongestRow={0} />);
    expect(screen.getByText(/Strongest/)).toHaveTextContent(/^Strongest in row 1's row: row 1 → column 1 1\.$/);
  });

  it("names the strongest cells of one row when asked", () => {
    fakeCanvas();
    render(<Heatmap values={values} rowLabels={["a", "b", "c"]} colLabels={["w", "x", "y", "z"]} label="Attention" strongestRow={1} strongest={2} />);
    expect(screen.getByText(/Strongest/)).toHaveTextContent("Strongest in b's row: b → z 0.8, b → y 0.7.");
  });

  it("draws a symbol on each marked cell and says it in the readout, so a clamped value is not colour alone", async () => {
    const painted = fakeCanvas();
    render(<Heatmap values={[[1.4, 0.2], [-0.3, 1]]} scale="diverging" domain={[-1, 1]} label="Shares" rowLabels={["a", "b"]} colLabels={["x", "y"]}
      marks={[{ row: 0, col: 0, symbol: "▲", label: "above 1" }, { row: 0, col: 0, symbol: "✓", label: "flipped" }, { row: 1, col: 1, symbol: "✓", label: "flipped" }]} />);
    // The colour clamps 1.4 to the top step, as it does 1: only the symbol tells them apart.
    expect(painted.find((cell) => cell.x === 0 && cell.y === 0)?.colour).toBe(painted.find((cell) => cell.x === 1 && cell.y === 1)?.colour);
    const symbols = document.querySelectorAll(".heatmap__symbol");
    expect([...symbols].map((symbol) => [symbol.getAttribute("data-cell"), symbol.textContent])).toEqual([["0-0", "▲✓"], ["1-1", "✓"]]);
    expect(symbols[0]!.closest("[aria-hidden='true']")).not.toBeNull();
    act(() => screen.getByRole("group", { name: /Shares/ }).focus());
    await userEvent.keyboard("{ArrowRight}{ArrowLeft}");
    expect(screen.getByTestId("heatmap-readout")).toHaveTextContent("a → x: 1.4 (▲ above 1, ✓ flipped)");
    await userEvent.keyboard("{ArrowRight}");
    expect(screen.getByTestId("heatmap-readout")).toHaveTextContent(/^a → y: 0\.2$/);
  });

  it("can scale each row to its own largest value", () => {
    const painted = fakeCanvas();
    render(<Heatmap values={[[0.1, 0.05], [1, 0.5]]} domain={[0, 1]} rowScale label="Rows" />);
    // 0.1 is its row's largest, so it takes the top step, as 1 does in the row below.
    expect(painted.find((cell) => cell.x === 0 && cell.y === 0)?.colour).toBe("#000008");
    expect(painted.find((cell) => cell.x === 0 && cell.y === 1)?.colour).toBe("#000008");
  });
});

describe("stepOf", () => {
  it("cuts a linear domain into nine equal steps", () => {
    expect(stepOf(0, [0, 1])).toBe(0);
    expect(stepOf(0.11, [0, 1])).toBe(0);
    expect(stepOf(0.12, [0, 1])).toBe(1);
    expect(stepOf(1, [0, 1])).toBe(8);
    expect(stepOf(-2, [-2, 2])).toBe(0);
    expect(stepOf(0, [-2, 2])).toBe(4);
  });

  it("stretches small values with the square-root curve, keeping every value off step 0", () => {
    expect(stepOf(0, [0, 1], "sqrt")).toBe(1);
    expect(stepOf(0.01, [0, 1], "sqrt")).toBe(1);
    // A tenth spread evenly over ten tokens: visible, and above the smallest step.
    expect(stepOf(0.1, [0, 1], "sqrt")).toBe(3);
    expect(stepOf(0.25, [0, 1], "sqrt")).toBe(5);
    expect(stepOf(0.5, [0, 1], "sqrt")).toBe(6);
    expect(stepOf(1, [0, 1], "sqrt")).toBe(8);
    expect(stepOf(2, [0, 1], "sqrt")).toBe(8);
    // Scaled to a head's own largest weight of 0.2, 0.2 is the top step.
    expect(stepOf(0.2, [0, 0.2], "sqrt")).toBe(8);
  });

  it("gives the value each step runs up to", () => {
    const steps = scaleSteps([0, 1], "sqrt");
    expect(steps.map((entry) => entry.step)).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
    expect(steps.map((entry) => Math.round(entry.upTo * 1000) / 1000)).toEqual([0.016, 0.063, 0.141, 0.25, 0.391, 0.563, 0.766, 1]);
  });
});
