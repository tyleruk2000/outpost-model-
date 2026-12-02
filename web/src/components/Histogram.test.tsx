import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { Histogram } from "./Histogram";

describe("Histogram", () => {
  const histogram = { min: -0.5, max: 0.5, counts: [1, 3, 10, 3, 1] };

  it("draws one bar per bucket", () => {
    const { container } = render(<Histogram histogram={histogram} label="Weights of blocks.0.attn.qkv.weight" />);
    expect(container.querySelectorAll("rect.histogram__bar")).toHaveLength(5);
    expect(screen.getByRole("img", { name: "Weights of blocks.0.attn.qkv.weight" })).toBeInTheDocument();
  });

  it("says in words what it shows", () => {
    render(<Histogram histogram={histogram} label="Weights" />);
    expect(screen.getByText("18 values from -0.5 to 0.5; the most, 10, between -0.1 and 0.1.")).toBeInTheDocument();
  });

  it("copes with every value being the same", () => {
    const { container } = render(<Histogram histogram={{ min: 0, max: 0, counts: [64, 0, 0] }} label="Bias" />);
    expect(container.querySelectorAll("rect.histogram__bar")).toHaveLength(3);
    expect(screen.getByText("All 64 values are 0.")).toBeInTheDocument();
  });

  it("reports both tallest ranges when their counts tie", () => {
    render(<Histogram histogram={{ min: 0, max: 9, counts: [5, 0, 5] }} label="Line lengths" />);
    expect(screen.getByText(/2 ranges tie at 5 values each.*0 to 3.*6 to 9/)).toBeVisible();
  });
});
