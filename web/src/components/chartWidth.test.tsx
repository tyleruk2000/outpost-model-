/**
 * The charts whose width follows their container: LineChart, Histogram and the
 * vocabulary map. Without ResizeObserver (as in jsdom) each keeps its own fallback;
 * with one, it takes the measured width, rounded, and ignores a zero measurement.
 */
import { act, fireEvent, render, screen } from "@testing-library/react";
import { StrictMode } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { VocabScatter } from "../features/explore/VocabMap";
import { Histogram } from "./Histogram";
import { LineChart } from "./LineChart";

type Listener = (entries: { contentRect: { width: number } }[]) => void;

/** A ResizeObserver the test drives: `resize(width)` reports a new width to every observer. */
function installResizeObserver() {
  const observers: { listener: Listener; observed: Element[]; disconnected: boolean }[] = [];
  class FakeResizeObserver {
    private readonly entry: (typeof observers)[number];
    constructor(listener: Listener) {
      this.entry = { listener, observed: [], disconnected: false };
      observers.push(this.entry);
    }
    observe(element: Element) {
      this.entry.observed.push(element);
    }
    unobserve() {}
    disconnect() {
      this.entry.disconnected = true;
    }
  }
  vi.stubGlobal("ResizeObserver", FakeResizeObserver);
  return {
    observers,
    resize(width: number) {
      act(() => {
        for (const observer of observers) if (!observer.disconnected) observer.listener([{ contentRect: { width } }]);
      });
    },
  };
}

afterEach(() => {
  vi.unstubAllGlobals();
});

const series = [{ name: "Training loss", points: [1, 2, 3].map((x) => ({ x, y: 4 - x })) }];
const histogram = { min: 0, max: 1, counts: [1, 2, 1] };
const points = [0, 1, 2].map((id) => ({ id, text: `t${id}`, x: id, y: -id }));
const tokens = [{ id: 1, text: "t1" }];

const charts = [
  { name: "LineChart", fallback: 640, svg: "svg.chart__svg", draw: () => <LineChart series={series} xLabel="Step" yLabel="Loss" /> },
  { name: "Histogram", fallback: 280, svg: ".histogram__plot svg", draw: () => <Histogram histogram={histogram} label="Weights" /> },
  { name: "VocabScatter", fallback: 480, svg: "svg.vocab-map__svg", draw: () => <VocabScatter points={points} tokens={tokens} position={0} /> },
];

describe.each(charts)("$name width", ({ fallback, svg, draw }) => {
  it("keeps its fallback width without ResizeObserver", () => {
    vi.stubGlobal("ResizeObserver", undefined);
    const { container } = render(draw());
    expect(container.querySelector(svg)).toHaveAttribute("width", String(fallback));
  });

  it("takes its container's measured width, rounded, observing the element around the plot", () => {
    const fake = installResizeObserver();
    const { container } = render(draw());
    const element = container.querySelector(svg)!;
    expect(fake.observers).toHaveLength(1);
    expect(fake.observers[0]!.observed).toEqual([element.parentElement]);
    fake.resize(351.6);
    expect(element).toHaveAttribute("width", "352");
    fake.resize(0);
    expect(element).toHaveAttribute("width", "352");
    fake.resize(300.4);
    expect(element).toHaveAttribute("width", "300");
    // One observer for the chart's life, not a new one for each render.
    expect(fake.observers).toHaveLength(1);
  });

  it("follows its container under strict mode, which mounts its effects twice", () => {
    const fake = installResizeObserver();
    const { container } = render(<StrictMode>{draw()}</StrictMode>);
    expect(fake.observers.filter((observer) => !observer.disconnected)).toHaveLength(1);
    fake.resize(333.3);
    expect(container.querySelector(svg)).toHaveAttribute("width", "333");
  });

  it("stops observing when it goes", () => {
    const fake = installResizeObserver();
    const { unmount } = render(draw());
    unmount();
    expect(fake.observers[0]!.disconnected).toBe(true);
  });
});

// A chart that starts empty draws its frame only when data comes; the frame must still be observed.
const startsEmpty = [
  {
    name: "LineChart",
    svg: "svg.chart__svg",
    draw: (filled: boolean) => <LineChart series={filled ? series : [{ name: "Training loss", points: [] }]} xLabel="Step" yLabel="Loss" />,
  },
  {
    name: "VocabScatter",
    svg: "svg.vocab-map__svg",
    draw: (filled: boolean) => <VocabScatter points={filled ? points : []} tokens={tokens} position={0} />,
  },
];

describe.each(startsEmpty)("$name that starts empty", ({ svg, draw }) => {
  it("follows its container once its data comes", () => {
    const fake = installResizeObserver();
    const { container, rerender } = render(draw(false));
    expect(container.querySelector(svg)).toBeNull();
    rerender(draw(true));
    const element = container.querySelector(svg)!;
    expect(fake.observers.filter((observer) => !observer.disconnected).map((observer) => observer.observed)).toEqual([[element.parentElement]]);
    fake.resize(361.2);
    expect(element).toHaveAttribute("width", "361");
  });

  it("stops observing when its data goes", () => {
    const fake = installResizeObserver();
    const { rerender } = render(draw(true));
    rerender(draw(false));
    expect(fake.observers.every((observer) => observer.disconnected)).toBe(true);
  });
});

describe("VocabScatter", () => {
  it("names the map and its keys, and pans, zooms and returns by keyboard", () => {
    vi.stubGlobal("ResizeObserver", undefined);
    const { container } = render(<VocabScatter points={points} tokens={tokens} position={0} />);
    const map = screen.getByRole("group", { name: "Map of all 3 tokens: arrow keys pan, + and - zoom, 0 shows the whole map" });
    const view = () => container.querySelector("svg.vocab-map__svg > g")!.getAttribute("transform");
    expect(view()).toBe("translate(0.0,0.0) scale(1)");
    fireEvent.keyDown(map, { key: "ArrowLeft" });
    expect(view()).toBe("translate(40.0,0.0) scale(1)");
    fireEvent.keyDown(map, { key: "+" });
    expect(view()).toBe("translate(-60.0,-80.0) scale(1.5)");
    expect(screen.getByText("×1.5")).toBeInTheDocument();
    fireEvent.keyDown(map, { key: "0" });
    expect(view()).toBe("translate(0.0,0.0) scale(1)");
    expect(container.querySelector(".vocab-map__points")).toHaveAttribute("d", "M16.0,16.0h0M240.0,160.0h0M464.0,304.0h0");
    expect(container.querySelector(".vocab-map__mark--chosen")).toHaveAttribute("transform", "translate(240.0,160.0)");
  });
});
