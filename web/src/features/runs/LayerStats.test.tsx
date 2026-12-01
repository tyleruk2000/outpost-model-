import { fireEvent, render, screen, within } from "@testing-library/react";
import { expect, it } from "vitest";
import type { RunEvalRow } from "../../api/types";
import { LayerStats } from "./LayerStats";

function evaluation(step: number, gradient: number | null): RunEvalRow {
  const hist = { min: 0, max: 1, counts: [1, 2, 1] };
  return {
    type: "run.eval", run_id: "run", step, train_loss: 2, val_loss: 3, sample: "",
    layers: [{ name: "tok_emb.weight", weight_norm: 1, grad_norm: gradient, weight_hist: hist, grad_hist: gradient === null ? null : hist }],
  };
}

it("labels the parameter and preceding update after clipping and shows the initial absence", () => {
  render(<LayerStats evals={[evaluation(0, null), evaluation(3, 0.4)]} />);
  expect(screen.getByText(/The gradient is from the preceding training update, after any clipping/)).toBeVisible();
  expect(screen.getByRole("figure", { name: /Gradient norm after clipping.*against step/ })).toHaveTextContent("0.4 at step 3");
  expect(screen.getByRole("img", { name: "Gradient of tok_emb.weight after clipping, update ending at step 3" })).toBeVisible();
  expect(within(screen.getByRole("table")).getByRole("columnheader", { name: "Preceding update's gradient norm after clipping" })).toBeVisible();
  fireEvent.change(screen.getByRole("slider"), { target: { value: "0" } });
  expect(screen.getByText("The initial weights have no preceding update or gradient.")).toBeVisible();
  expect(within(screen.getByRole("table")).getByText("No preceding update")).toBeVisible();
});
