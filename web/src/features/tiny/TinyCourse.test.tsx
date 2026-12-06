import { screen } from "@testing-library/react";
import { expect, it } from "vitest";
import { renderWithApp } from "../../test/render";
import { TinyCourse } from "./TinyCourse";
import type { Trace } from "./types";

const trace: Trace = {
  step: 3, run_id: "lesson", revision: "after", source_revision: "before", weight_bytes: 64, optimiser_bytes: 128, activation_bytes: 64,
  inputs: [0, 1], targets: [1, 0], vocabulary: ["a", "b"], position_loss: [2.623674154281616, 0.6931471805599453],
  loss: 2.6448581218719482, after_loss: 1.2, lr: 0.0029985422529712845,
  parameters: { "tok_emb.weight": { shape: [2, 2], before: [-0.00581269571557641, 0.2, 0.3, 0.4], after: [-0.0066788820549845695, 0.2, 0.3, 0.4],
    gradient: [0.012345678901234, 0, 0, 0], gradient_clipped: [0.0098765432109876, 0, 0, 0], m_after: [0.00123456789, 0, 0, 0], v_after: [1.23456789e-7, 0, 0, 0] } },
  forward: { probabilities: { shape: [1, 2, 2], values: [0.9274593, 0.07254069, 0.5, 0.5] } },
  after_probabilities: { shape: [1, 2, 2], values: [0.9, 0.1, 0.5, 0.5] },
};
const noop = () => undefined;
const draw = (chapter: number) => renderWithApp(<TinyCourse trace={trace} position={0} selectPosition={noop} chapter={chapter} visit={noop} inspect={noop}
  explore={noop} selectNode={noop} column={0} setColumn={noop} selectNeuron={noop} keyPosition={0} setKeyPosition={noop} parameterName="tok_emb.weight" cell={0} />);

it("reads the loss lesson in rounded numbers that still match by hand", () => {
  draw(14);
  const lesson = screen.getByRole("region", { name: "Guided model lesson" });
  expect(lesson).toHaveTextContent("Taking −ln(0.07254) gives 2.624 nats.");
  expect(lesson).toHaveTextContent("Recorded position loss 2.624 nats. Mean over the 2 training positions: 2.645 nats.");
});

it("reads the update lesson's weight, gradients and moments in four significant figures", () => {
  draw(17);
  const lesson = screen.getByRole("region", { name: "Guided model lesson" });
  for (const [term, value] of [["Weight before", "-0.005813"], ["Gradient before clipping", "0.01235"], ["Gradient used by AdamW", "0.009877"],
    ["Observed weight change", "-0.0008662"], ["Weight after", "-0.006679"]] as const) {
    expect(screen.getByText(term).nextElementSibling).toHaveTextContent(value);
  }
  expect(lesson).toHaveTextContent("Learning rate 0.002999. First moment after 0.001235, second moment after 1.235e-7.");
  expect(lesson).toHaveTextContent("Rounded to four significant figures");
});
