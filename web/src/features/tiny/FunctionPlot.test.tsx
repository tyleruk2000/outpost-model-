import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { FunctionPlot } from "./FunctionPlot";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("FunctionPlot", () => {
  it("draws its marks and text with the chart classes, not literal colours or sizes (lab-veg)", () => {
    const { container } = render(<FunctionPlot kind="loss" input={0.25} output={-Math.log(0.25)} />);
    expect(screen.getByRole("img", { name: "Loss against the expected token’s probability" })).toBeInTheDocument();
    const svg = container.querySelector("svg")!;
    expect(svg.querySelector("circle")).toHaveClass("tiny-function__point");
    expect(svg.querySelector("polyline")).toHaveClass("tiny-function__line");
    for (const text of svg.querySelectorAll("text")) expect(text.closest(".tiny-function__tick, .tiny-function__label")).not.toBeNull();
    // Colour and type come from tiny.css: nothing in the drawing sets them itself.
    expect(svg.querySelectorAll("[fill], [stroke], [font-size], [style]")).toHaveLength(0);
  });

  it("draws at its frame's width, so its text stays at the tick size", () => {
    vi.stubGlobal("ResizeObserver", undefined);
    vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(500);
    const { container } = render(<FunctionPlot kind="gelu" input={1} output={0.84} />);
    const svg = container.querySelector("svg")!;
    expect(svg).toHaveAttribute("width", "500");
    expect(svg).not.toHaveAttribute("viewBox");
    // The x-axis runs to 20 px from the right edge, and the right tick ends there too.
    expect(svg.querySelector(".tiny-function__axis")).toHaveAttribute("d", "M 52 13 V 111 H 480");
    expect([...svg.querySelectorAll(".tiny-function__tick text")].at(-1)).toHaveAttribute("x", "479");
  });

  it("draws nothing for a probability outside (0, 1]", () => {
    const { container } = render(<FunctionPlot kind="loss" input={0} output={1} />);
    expect(container).toBeEmptyDOMElement();
  });
});
