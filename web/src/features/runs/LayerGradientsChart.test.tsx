import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { expect, it } from "vitest";
import type { RunStepRow } from "../../api/types";
import { LayerGradientsChart } from "./LayerGradientsChart";

const row = (step: number, norms?: Record<string, number>) =>
  ({ type: "run.step", run_id: "r", step, loss: 4, lr: 1e-3, grad_norm: 1, tokens_per_s: 1, ...(norms ? { layer_grad_norms: norms } : {}) }) as RunStepRow;

it("draws one line per layer from the recorded norms, numbering blocks from 0 though the saved rows say \"block 1\" for blocks.0", () => {
  render(<MemoryRouter><LayerGradientsChart runId="r" recording status="running" steps={[
    row(1, { embeddings: 0.2, "block 1": 0.5, "final layer norm": 0.01 }),
    row(2, { embeddings: 0.1, "block 1": 0.4, "final layer norm": 0.02 }),
  ]} /></MemoryRouter>);
  expect(screen.getByRole("img", { name: "Gradient norm by layer against step" })).toBeInTheDocument();
  expect(screen.getByText(/At step 2 the largest is block 0, 0.400/)).toBeInTheDocument();
  expect(document.body).toHaveTextContent(/block 0/);
  expect(document.body).not.toHaveTextContent(/block 1/);
});

it("says why nothing is drawn for a run that did not record them, and links the replay and the layer table", () => {
  render(<MemoryRouter><LayerGradientsChart runId="abc" recording={false} status="finished" steps={[row(1), row(2)]} /></MemoryRouter>);
  expect(screen.getByText(/was off\s+when it started/)).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "One step" })).toHaveAttribute("href", "/runs/abc/one-step");
  expect(screen.getByRole("link", { name: "layer table" })).toHaveAttribute("href", "#layer-measurements");
  expect(screen.getByText(/about 2 per cent\s+or less of a Tiny or Small step/)).toBeInTheDocument();
});

it("waits for the first step, not says the setting was off, when the run is recording but has no steps yet", () => {
  render(<MemoryRouter><LayerGradientsChart runId="r" recording status="running" steps={[]} /></MemoryRouter>);
  expect(screen.getByRole("status")).toHaveTextContent("Waiting for the first step's gradients by layer");
  expect(screen.queryByText(/was off/)).toBeNull();
});

it("says none were recorded when a recording run has stopped before its first step", () => {
  render(<MemoryRouter><LayerGradientsChart runId="r" recording status="stopped" steps={[]} /></MemoryRouter>);
  expect(screen.getByRole("heading", { name: "No gradients by layer recorded" })).toBeInTheDocument();
  expect(screen.queryByText(/was off/)).toBeNull();
});
