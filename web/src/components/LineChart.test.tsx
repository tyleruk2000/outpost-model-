import { act, fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { DENSE_DOT_RADIUS, DOT_RADIUS, dotRadius, LineChart } from "./LineChart";

const training = { name: "Training loss", points: [1, 2, 3, 4, 5].map((x) => ({ x, y: 4.6 - x * 0.3 })) };
const validation = { name: "Validation loss", points: [{ x: 2, y: 4.1 }, { x: 4, y: 3.6 }], dots: true };

describe("LineChart", () => {
  it("can show recorded points without suggesting values between observations", () => {
    const { container } = render(<LineChart series={[{ ...validation, connect: false }]} xLabel="Seconds" yLabel="CPU" />);
    expect(container.querySelectorAll("path.chart__line")).toHaveLength(0);
    expect(container.querySelectorAll("circle.chart__dot")).toHaveLength(2);
    expect(screen.getByRole("img")).toHaveAccessibleName(/CPU/);
  });
  it("marks a series' only point with a dot, since a line needs two", () => {
    const { container } = render(<LineChart series={[{ name: "Processor use", points: [{ x: 24, y: 1.6 }] }]} xLabel="Step" yLabel="CPU" />);
    expect(container.querySelectorAll("circle.chart__dot")).toHaveLength(1);
  });
  it("draws dots large enough to find among a few points", () => {
    const { container } = render(<LineChart series={[{ name: "Tokens", points: [{ x: 1, y: 2 }, { x: 2, y: 3 }], dots: true }]} xLabel="Batch" yLabel="Tokens" />);
    for (const dot of container.querySelectorAll("circle.chart__dot")) expect(Number(dot.getAttribute("r"))).toBeGreaterThanOrEqual(4);
  });
  it("keeps the small dot where a series' points are close, so a long curve does not smear", () => {
    // Review of lab-asr.3 phase 6: Train's measured batch loss draws a dot at each of hundreds of steps.
    expect(dotRadius(400, 900)).toBe(DENSE_DOT_RADIUS);
    expect(dotRadius(60, 300)).toBe(DENSE_DOT_RADIUS);
    expect(dotRadius(5, 300)).toBe(DOT_RADIUS);
    expect(dotRadius(1, 40)).toBe(DOT_RADIUS);
    const points = Array.from({ length: 300 }, (_, index) => ({ x: index, y: Math.sin(index) }));
    const { container } = render(<LineChart series={[{ name: "Loss", points, dots: true }]} xLabel="Step" yLabel="Loss" />);
    const dots = container.querySelectorAll("circle.chart__dot");
    expect(dots.length).toBeGreaterThan(0);
    for (const dot of dots) expect(Number(dot.getAttribute("r"))).toBe(DENSE_DOT_RADIUS);
  });
  it("draws two dots at the same step without a key clash", () => {
    // A run's last hardware sample can share its step with the one before it.
    const errors = vi.spyOn(console, "error").mockImplementation(() => undefined);
    const { container } = render(<LineChart series={[{ name: "Run folder", points: [{ x: 0, y: 1 }, { x: 24, y: 2 }, { x: 24, y: 3 }], dots: true }]}
      xLabel="Step" yLabel="MB" />);
    expect(container.querySelectorAll("circle.chart__dot")).toHaveLength(3);
    expect(errors).not.toHaveBeenCalled();
    errors.mockRestore();
  });
  it("draws one line per series", () => {
    const { container } = render(<LineChart series={[training, validation]} xLabel="Step" yLabel="Loss" />);
    const lines = container.querySelectorAll("path.chart__line");
    expect(lines).toHaveLength(2);
    expect(lines[0]).toHaveAttribute("data-series", "Training loss");
    expect(lines[1]).toHaveAttribute("data-series", "Validation loss");
  });

  it("colours series from the series scale, in order", () => {
    const { container } = render(<LineChart series={[training, validation]} xLabel="Step" yLabel="Loss" />);
    const lines = container.querySelectorAll("path.chart__line");
    expect(lines[0]?.getAttribute("style")).toContain("var(--series-1)");
    expect(lines[1]?.getAttribute("style")).toContain("var(--series-2)");
  });

  it("names the chart and says each series' latest value in words", () => {
    render(<LineChart series={[training, validation]} xLabel="Step" yLabel="Loss" />);
    expect(screen.getByRole("img", { name: "Loss against step" })).toBeInTheDocument();
    const legend = screen.getByRole("list", { name: "Latest values" });
    expect(legend).toHaveTextContent("Training loss 3.1 at step 5");
    expect(legend).toHaveTextContent("Validation loss 3.6 at step 4");
  });

  it("says a series with no points has none yet", () => {
    render(<LineChart series={[training, { name: "Validation loss", points: [] }]} xLabel="Step" yLabel="Loss" />);
    expect(screen.getByRole("list", { name: "Latest values" })).toHaveTextContent("Validation loss: none yet");
  });

  it("reads out the exact values at a step, moved with the arrow keys", async () => {
    const user = userEvent.setup();
    render(<LineChart series={[training, validation]} xLabel="Step" yLabel="Loss" />);
    const plot = screen.getByRole("group", { name: /loss against step/i });
    act(() => plot.focus());
    expect(screen.getByTestId("chart-readout")).toHaveTextContent("Step 5: Training loss 3.1, Validation loss 3.6 at step 4");
    await user.keyboard("{Home}");
    expect(screen.getByTestId("chart-readout")).toHaveTextContent("Step 1: Training loss 4.3, Validation loss 4.1 at step 2");
    await user.keyboard("{ArrowRight}");
    expect(screen.getByTestId("chart-readout")).toHaveTextContent("Step 2: Training loss 4, Validation loss 4.1");
  });

  it("starts a read-only chart at its selected step and still reads other points with the keyboard", async () => {
    const user = userEvent.setup();
    render(<LineChart series={[training]} xLabel="Step" yLabel="Loss" selectedX={2}
      selectedMarkers={[{ x: 2, label: "Selected step" }]} />);
    const plot = screen.getByRole("group", { name: /loss against step/i });
    act(() => plot.focus());
    const readout = screen.getByTestId("chart-readout");
    expect(readout).toHaveTextContent("Step 2: Selected step. Training loss 4");
    await user.keyboard("{ArrowRight}");
    expect(readout).toHaveTextContent("Step 3: Training loss 3.7");
    await user.keyboard("{ArrowRight}");
    expect(readout).toHaveTextContent("Step 4: Training loss 3.4");
    act(() => plot.blur());
    expect(readout).toHaveTextContent("Step 2: Selected step. Training loss 4");
  });

  it("follows the pointer", () => {
    const { container } = render(<LineChart series={[training]} xLabel="Step" yLabel="Loss" />);
    const overlay = container.querySelector(".chart__overlay") as SVGRectElement;
    fireEvent.pointerMove(overlay, { clientX: 0, clientY: 10 });
    expect(screen.getByTestId("chart-readout")).toHaveTextContent("Step 1: Training loss 4.3");
    fireEvent.pointerLeave(overlay);
    expect(screen.getByTestId("chart-readout")).toHaveTextContent("");
  });

  it("keeps the reading after a touch tap ends", () => {
    const { container } = render(<LineChart series={[training]} xLabel="Step" yLabel="Loss" />);
    const overlay = container.querySelector(".chart__overlay") as SVGRectElement;
    fireEvent.pointerDown(overlay, { clientX: 0, clientY: 10, pointerType: "touch" });
    fireEvent.pointerUp(overlay, { clientX: 0, clientY: 10, pointerType: "touch" });
    fireEvent.pointerLeave(overlay, { pointerType: "touch" });
    expect(screen.getByTestId("chart-readout")).toHaveTextContent("Step 1: Training loss 4.3");
  });

  it("draws markers and reference lines with their labels", () => {
    const { container } = render(
      <LineChart
        series={[training]}
        xLabel="Step"
        yLabel="Loss"
        markers={[{ x: 3, label: "Checkpoint" }]}
        references={[{ y: 4.56, label: "ln 96 = 4.56" }]}
      />,
    );
    expect(container.querySelectorAll(".chart__marker")).toHaveLength(1);
    expect(container.querySelector(".chart__reference")).toBeInTheDocument();
    expect(screen.getByText("ln 96 = 4.56")).toBeInTheDocument();
  });

  it("can write the reference labels beside the plot, clear of the data, moved apart where they would overlap", () => {
    const { container } = render(
      <LineChart
        series={[training]}
        xLabel="Step"
        yLabel="Loss"
        references={[
          { y: 4.56, label: "uniform" },
          { y: 4.55, label: "mean" },
        ]}
        referenceLabelsAside
      />,
    );
    expect(container.querySelectorAll(".chart__reference text")).toHaveLength(0);
    const aside = [...container.querySelectorAll(".chart__reference-aside")];
    expect(aside.map((label) => label.textContent)).toEqual(["uniform", "mean"]);
    const overlay = container.querySelector(".chart__overlay");
    const plotWidth = Number(overlay?.getAttribute("width"));
    for (const label of aside) expect(Number(label.getAttribute("x"))).toBeGreaterThan(plotWidth);
    const [a, b] = aside.map((label) => Number(label.getAttribute("y")));
    expect(Math.abs((a ?? 0) - (b ?? 0))).toBeGreaterThanOrEqual(12);
  });

  it("writes reference labels beside the plot by default, so they never cover a line", () => {
    const { container } = render(
      <LineChart series={[training]} xLabel="Step" yLabel="Loss" references={[{ y: 4.56, label: "ln 30 = 3.40" }]} />,
    );
    expect(container.querySelectorAll(".chart__reference text")).toHaveLength(0);
    const label = container.querySelector(".chart__reference-aside");
    expect(label).toHaveTextContent("ln 30 = 3.40");
    const plotWidth = Number(container.querySelector(".chart__overlay")?.getAttribute("width"));
    expect(Number(label?.getAttribute("x"))).toBeGreaterThan(plotWidth);
  });

  it("sizes the gutter to its longest label, and wraps a label too long for a narrow chart", () => {
    const short = render(<LineChart series={[training]} xLabel="Step" yLabel="Loss" references={[{ y: 4, label: "ln 30" }]} />);
    const shortPlot = Number(short.container.querySelector(".chart__overlay")?.getAttribute("width"));
    short.unmount();
    const long = render(<LineChart series={[training]} xLabel="Step" yLabel="Loss"
      references={[{ y: 4, label: "Configured clipping limit 1" }]} />);
    const longPlot = Number(long.container.querySelector(".chart__overlay")?.getAttribute("width"));
    // A longer label takes more room from the plot, measured from its characters.
    expect(longPlot).toBeLessThan(shortPlot);
    const width = Number(long.container.querySelector("svg.chart__svg")?.getAttribute("width"));
    // The gutter never takes more than about a fifth of the chart: a longer label wraps.
    expect(width - longPlot - 52 - 16).toBeLessThanOrEqual(Math.ceil(width / 4));
    const lines = [...long.container.querySelectorAll(".chart__reference-aside tspan")].map(line => line.textContent);
    expect(lines.length).toBeGreaterThan(1);
    expect(lines.length).toBeGreaterThan(1);
    expect(long.container.querySelector(".chart__reference-aside")?.textContent).toBe("Configured clipping limit 1");
  });

  it("writes marker labels above the plot, so a reference line at the top never runs through them", () => {
    const { container } = render(<LineChart series={[training]} xLabel="Step" yLabel="Loss"
      markers={[{ x: 2, label: "End of warm-up" }]} references={[{ y: 4.3, label: "Rate set" }]} />);
    const label = container.querySelector(".chart__marker text");
    expect(label).toHaveTextContent("End of warm-up");
    expect(Number(label?.getAttribute("y"))).toBeLessThan(0);
    const plot = container.querySelector("svg.chart__svg > g");
    const top = Number(/translate\([^,]+,([^)]+)\)/.exec(plot?.getAttribute("transform") ?? "")?.[1]);
    expect(top + Number(label?.getAttribute("y"))).toBeGreaterThan(0);
  });

  it("puts ticks at powers of ten on a log scale", () => {
    const wide = { name: "Learning rate", points: [{ x: 1, y: 0.0001 }, { x: 2, y: 0.1 }] };
    const { container } = render(<LineChart series={[wide]} xLabel="Step" yLabel="Learning rate" logY />);
    const ticks = [...container.querySelectorAll(".chart__tick--y text")].map((tick) => tick.textContent);
    expect(ticks).toEqual(["1e-4", "0.001", "0.01", "0.1"]);
  });

  it("draws a long series thinned, but reads out every point", async () => {
    const user = userEvent.setup();
    const long = { name: "Training loss", points: Array.from({ length: 5000 }, (_, i) => ({ x: i + 1, y: 5 - i / 2000 })) };
    const { container } = render(<LineChart series={[long]} xLabel="Step" yLabel="Loss" />);
    const d = container.querySelector("path.chart__line")?.getAttribute("d") ?? "";
    expect(d.split("L").length).toBeLessThan(1500);
    act(() => screen.getByRole("group", { name: /loss against step/i }).focus());
    await user.keyboard("{End}{ArrowLeft}");
    expect(screen.getByTestId("chart-readout")).toHaveTextContent("Step 4,999:");
  });

  it("dashes a series given a dash pattern, in its line and its legend swatch, so it is told apart without colour", () => {
    const { container } = render(<LineChart series={[training, { ...validation, dash: "6 3" }]} xLabel="Step" yLabel="Loss" />);
    const lines = container.querySelectorAll("path.chart__line");
    expect(lines[0]?.getAttribute("stroke-dasharray")).toBeNull();
    expect(lines[1]).toHaveAttribute("stroke-dasharray", "6 3");
    const swatches = container.querySelectorAll(".chart__legend .chart__swatch");
    expect(swatches[0]?.querySelector("line")).toBeNull();
    expect(swatches[1]?.querySelector("line")).toHaveAttribute("stroke-dasharray", "6 3");
  });
});

it("spaces powers of ten equally along a logarithmic rank axis and keeps the ranks in the readout", () => {
  const points = [1, 10, 100].map(x => ({ x, y: 100 / x }));
  const { container } = render(<LineChart series={[{ name: "Words", dots: true, points }]} xLabel="Rank" yLabel="Occurrences" logX logY />);
  const xs = Array.from(container.querySelectorAll(".chart__dot"), dot => Number(dot.getAttribute("cx")));
  expect(xs[1]! - xs[0]!).toBeCloseTo(xs[2]! - xs[1]!, 1);
  expect(container.querySelector(".chart__legend")).toHaveTextContent("1 at rank 100");
});

it("keeps selected saved steps keyboard-readable without moving nearby data", async () => {
  const user = userEvent.setup();
  const { container } = render(<LineChart xLabel="Step" yLabel="Loss" series={[validation]}
    selectedMarkers={[{ x: 0, label: "Saved step" }, { x: 3, label: "Compared save" }]} />);
  const plot = screen.getByRole("group", { name: /loss against step/i });
  act(() => plot.focus());
  await user.keyboard("{Home}");
  expect(screen.getByTestId("chart-readout")).toHaveTextContent("Step 0: Saved step. No measurement at this step. Nearby: Validation loss 4.1 at step 2");
  await user.keyboard("{ArrowRight}{ArrowRight}");
  expect(screen.getByTestId("chart-readout")).toHaveTextContent("Step 3: Compared save. No measurement at this step. Nearby: Validation loss 4.1 at step 2");
  expect(container.querySelectorAll(".chart__marker--selected")).toHaveLength(2);
});

it.each([false, true])("announces a measured zero at the selected step with log scale %s", async (logY) => {
  const user = userEvent.setup();
  const zero = { name: "Batch loss", points: [{ x: 2, y: 0 }, { x: 3, y: 1 }], dots: true };
  const { container } = render(<LineChart xLabel="Step" yLabel="Loss" series={[zero]} logY={logY}
    selectedMarkers={[{ x: 2, label: "Selected save" }]} />);
  act(() => screen.getByRole("group", { name: /loss against step/i }).focus());
  await user.keyboard("{Home}");
  const readout = screen.getByTestId("chart-readout");
  expect(readout).toHaveTextContent("Step 2: Selected save. Batch loss 0");
  expect(readout).not.toHaveTextContent("No measurement");
  if (logY) expect(readout).toHaveTextContent("cannot be plotted on a log scale");
  expect(container.querySelectorAll(".chart__dot")).toHaveLength(logY ? 1 : 2);
});
