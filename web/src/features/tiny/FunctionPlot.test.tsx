import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { FunctionPlot } from "./FunctionPlot";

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

  it("draws nothing for a probability outside (0, 1]", () => {
    const { container } = render(<FunctionPlot kind="loss" input={0} output={1} />);
    expect(container).toBeEmptyDOMElement();
  });
});
