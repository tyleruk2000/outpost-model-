/**
 * The function curve with its measured point, as the GELU check (learn) and the loss
 * worked from a prediction (follow) draw it. The markup is pinned whole: geometry,
 * ticks, labels and the text alternative.
 */
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { FunctionCurve } from "../features/learn/FunctionCurve";

function normalBelow(x: number) {
  return 0.5 * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)));
}

describe("FunctionCurve", () => {
  it("draws the GELU curve with a neuron's point", async () => {
    const gelu = (x: number) => x * normalBelow(x);
    const description = "The GELU curve from -3 to 3, with this neuron's point at input 0.8 and output 0.63.";
    const { container } = render(<FunctionCurve fn={gelu} domain={[-3, 3]} point={{ x: 0.8, y: 0.63 }} xLabel="Linear result (input to GELU)"
      yLabel="GELU output" xTicks={[-3, 0, 3]} yTicks={[0, 3]} description={description} />);
    expect(screen.getByRole("img", { name: description })).toBeInTheDocument();
    await expect(container.innerHTML).toMatchFileSnapshot("./__snapshots__/FunctionCurve.gelu.html");
  });

  it("draws the loss curve with a prediction's point and a chosen format", async () => {
    const description = "The loss curve, minus the natural log of the chance. This position's point is at chance 25% and loss 1.386 nats.";
    const { container } = render(<FunctionCurve fn={(p) => -Math.log(p)} domain={[0.01, 1]} point={{ x: 0.25, y: -Math.log(0.25) }}
      xLabel="Chance given to the right answer" yLabel="Loss (nats)" xTicks={[0, 0.5, 1]} yTicks={[5]} description={description}
      format={(value) => `${value}!`} />);
    expect(screen.getByRole("img", { name: description })).toBeInTheDocument();
    expect(screen.getByText("0.5!")).toBeInTheDocument();
    await expect(container.innerHTML).toMatchFileSnapshot("./__snapshots__/FunctionCurve.loss.html");
  });
});
