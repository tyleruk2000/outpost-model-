import { act, fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Heatmap } from "./Heatmap";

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

  it("marks the selected row", () => {
    fakeCanvas();
    render(<Heatmap values={values} label="Attention" selected={{ row: 1 }} />);
    expect(document.querySelector(".heatmap__mark--row")).toBeInTheDocument();
  });
});
