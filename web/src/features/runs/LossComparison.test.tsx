import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { expect, it } from "vitest";
import type { RunEvalRow, RunStepRow } from "../../api/types";
import { LossComparison } from "./LossComparison";

const step = { type: "run.step", run_id: "r", step: 1, loss: 4.71 } as RunStepRow;
const evaluation = { type: "run.eval", run_id: "r", step: 50, train_loss: 3.2, val_loss: 3.4 } as RunEvalRow;

it("puts ln V for the run's vocabulary beside its first recorded losses and links the other loss", () => {
  render(<MemoryRouter><LossComparison steps={[step]} evals={[evaluation]} vocabSize={100} /></MemoryRouter>);
  expect(screen.getByText(/ln 100 = 4.605 nats/)).toBeInTheDocument();
  expect(screen.getByText(/4.710 nats: the practice batch of step 1, measured before that step's update/)).toBeInTheDocument();
  expect(screen.getByText(/3.200 on sampled practice text and 3.400 on held-back text, at step 50/)).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Embeddings" })).toHaveAttribute("href", "/embeddings");
  expect(screen.getByRole("link", { name: "Read how that loss is calculated" })).toHaveAttribute("href", "/guides/embedding-training#6-turn-scores-into-a-penalty-then-change-the-weights");
});

it("says what is unknown before anything is recorded", () => {
  render(<MemoryRouter><LossComparison steps={[]} evals={[]} vocabSize={null} /></MemoryRouter>);
  expect(screen.getByText(/vocabulary size, and ln V, are unknown/)).toBeInTheDocument();
  expect(screen.getByText("No training step has been recorded yet.")).toBeInTheDocument();
  expect(screen.getByText("No evaluation has been recorded yet.")).toBeInTheDocument();
});

it("says the tokeniser is loading, not unavailable, while its query is in flight, and names the first batch loss", () => {
  render(<MemoryRouter><LossComparison steps={[step]} evals={[]} vocabSize={null} vocabLoading /></MemoryRouter>);
  expect(screen.getByRole("status")).toHaveTextContent("Loading the run's tokeniser to find its vocabulary size");
  expect(screen.queryByText(/unavailable/)).toBeNull();
  expect(screen.getByText("First recorded batch loss")).toBeInTheDocument();
  expect(screen.queryByText(/a little above or below/)).toBeNull();
});
