import { render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { FittingChart } from "./TokeniserLessonReplay";

const ticks = (name: string) => [...screen.getByRole("img", { name }).querySelectorAll(".lesson-origin-chart__tick")].map(tick => tick.textContent);

it("draws evenly spaced axis ticks and prints each value once", () => {
  render(<>
    <FittingChart values={[256, 257, 258, 259, 260, 261]} baseline={256} selected={0} name="Byte-pair vocabulary entries" onStep={vi.fn()} />
    <FittingChart values={[27, 22, 17, 14, 11, 9]} selected={0} name="Pieces in the practice text" onStep={vi.fn()} />
  </>);
  // Before: 256, 258, 260, 261 (uneven) and 0, 10, 20, 27 (27 again beside the point labelled 27).
  // 256 is printed once, above the first point on the axis.
  expect(ticks("Byte-pair vocabulary entries")).toEqual(["258", "260"]);
  expect(ticks("Pieces in the practice text")).toEqual(["0", "10", "20"]);
});
