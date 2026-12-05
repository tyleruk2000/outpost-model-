import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { expect, it } from "vitest";
import type { RunStepRow } from "../../api/types";
import { LayerGradientsChart } from "./LayerGradientsChart";

const row = (step: number, norms?: Record<string, number>) =>
  ({ type: "run.step", run_id: "r", step, loss: 4, lr: 1e-3, grad_norm: 1, tokens_per_s: 1, ...(norms ? { layer_grad_norms: norms } : {}) }) as RunStepRow;

it("draws one line per layer from the recorded norms", () => {
  render(<MemoryRouter><LayerGradientsChart runId="r" steps={[
    row(1, { embeddings: 0.2, "block 1": 0.5, "final layer norm": 0.01 }),
    row(2, { embeddings: 0.1, "block 1": 0.4, "final layer norm": 0.02 }),
  ]} /></MemoryRouter>);
  expect(screen.getByRole("img", { name: "Gradient norm by layer against step" })).toBeInTheDocument();
  expect(screen.getByText(/At step 2 the largest is block 1, 0.400/)).toBeInTheDocument();
});

it("says why nothing is drawn for a run that did not record them, and links the replay and the layer table", () => {
  render(<MemoryRouter><LayerGradientsChart runId="abc" steps={[row(1), row(2)]} /></MemoryRouter>);
  expect(screen.getByText(/was off\s+when it started/)).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "One step" })).toHaveAttribute("href", "/runs/abc/one-step");
  expect(screen.getByRole("link", { name: "layer table" })).toHaveAttribute("href", "#layer-measurements");
  expect(screen.getByText(/about 0.4 per cent more time per step/)).toBeInTheDocument();
});
