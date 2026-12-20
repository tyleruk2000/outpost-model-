import { fireEvent, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { RunEvalRow, RunInfo, RunStepRow } from "../../api/types";
import { renderWithApp } from "../../test/render";
import { RunSummary } from "./RunSummary";

const RUN: RunInfo = {
  id: "aaaaaaaaaaaa", kind: "gpt", status: "finished", step: 120, total_steps: 120, error: null, created_at: "2026-12-06T12:00:00+00:00",
  checkpoints: [0, 120], last_train_loss: 1.716, last_val_loss: 1.677,
  config: { n_layer: 2, n_embd: 32, block_size: 64, dataset_id: "dddddddddddd", trained_on: { dataset_name: "Review hen story" } },
  hardware_summary: { peak_rss_bytes: null, peak_gpu_bytes: null, mean_tokens_per_s: null, duration_s: 75, device: "cpu" },
};

const step = (at: number, loss: number): RunStepRow => ({ type: "run.step", run_id: RUN.id, step: at, loss, lr: 0.003, grad_norm: 1, tokens_per_s: 1000 });
const evaluation = (at: number, train: number, val: number): RunEvalRow => ({ type: "run.eval", run_id: RUN.id, step: at, train_loss: train, val_loss: val, sample: "", layers: [] });

function item(label: string) {
  const term = within(screen.getByRole("region", { name: "This run at a glance" })).getByText(label, { selector: "dt" });
  return term.parentElement as HTMLElement;
}

describe("RunSummary", () => {
  it("says what was trained, on what, for how long, and the first and latest loss against a uniform guess", () => {
    renderWithApp(<RunSummary run={RUN} kindName="Text generator (GPT)" steps={[step(1, 3.415), step(120, 1.62)]}
      evals={[evaluation(30, 2.311, 2.278), evaluation(120, 1.716, 1.677)]} vocabSize={30} vocabLoading={false} />);
    expect(item("Trained")).toHaveTextContent("Text generator (GPT)");
    expect(item("Trained")).toHaveTextContent("2 layers of width 32, context 64");
    expect(item("On")).toHaveTextContent("Review hen story");
    expect(item("On")).toHaveTextContent("vocabulary of 30 tokens");
    expect(item("For")).toHaveTextContent("120 of 120 updates");
    expect(item("For")).toHaveTextContent("Training time: about 1 minute, every session added up. A pause counts");
    expect(item("Loss")).toHaveTextContent("3.415 → 1.620");
    expect(item("Loss")).toHaveTextContent("practice batch at step 1 and at step 120");
    expect(item("Loss")).toHaveTextContent("ln 30 = 3.401");
    expect(item("Held-back text")).toHaveTextContent("1.677");
    expect(item("Held-back text")).toHaveTextContent("at step 120");
    expect(item("Status")).toHaveTextContent("Finished");
    expect(item("Status")).toHaveTextContent("Ended at update 120 of 120.");
  });

  it("says what is not known yet instead of inventing it", () => {
    renderWithApp(<RunSummary run={{ ...RUN, status: "running", step: 3, hardware_summary: null, config: { n_layer: 1, n_embd: 8 } }}
      kindName={null} steps={[]} evals={[]} vocabSize={null} vocabLoading />);
    expect(item("Trained")).toHaveTextContent("gpt");
    expect(item("On")).toHaveTextContent("Not recorded for this run");
    expect(item("On")).toHaveTextContent("Loading the vocabulary size");
    expect(item("For")).toHaveTextContent("3 of 120 updates");
    expect(item("For")).toHaveTextContent("Training time is recorded when this session ends");
    expect(item("Loss")).toHaveTextContent("No update recorded yet");
    expect(screen.queryByText("Held-back text")).not.toBeInTheDocument();
    expect(item("Status")).toHaveTextContent("Running");
    expect(item("Status")).toHaveTextContent("The numbers on this page change as it trains.");
  });

  it("says a paused run is waiting, not changing", () => {
    renderWithApp(<RunSummary run={{ ...RUN, status: "paused", step: 6356, total_steps: 100000, hardware_summary: null }}
      kindName={null} steps={[]} evals={[]} vocabSize={30} vocabLoading={false} />);
    expect(item("Status")).toHaveTextContent("Paused after update 6,356 of 100,000. Nothing changes until you press Resume.");
  });

  it("says a queued run's place in the queue", () => {
    renderWithApp(<RunSummary run={{ ...RUN, status: "queued", step: 0, queue_position: 1, hardware_summary: null }}
      kindName={null} steps={[]} evals={[]} vocabSize={30} vocabLoading={false} />);
    expect(item("Status")).toHaveTextContent("Queued");
    expect(item("Status")).toHaveTextContent("Next in the queue: it starts when the lab is next free to train.");
  });

  it("says an older run's saved steps need the deleted tokeniser, as they have no copy of it", () => {
    // Before input evidence was recorded, a GPT step was opened with the lab's tokeniser (gpt_kind.py load).
    renderWithApp(<RunSummary run={{ ...RUN, config: { ...RUN.config, tokeniser_id: "a73cf51e0af6" } }} kindName={null}
      steps={[step(1, 3.415)]} evals={[]} vocabSize={null} vocabLoading={false} tokeniserMissing />);
    expect(item("On")).toHaveTextContent("Its tokeniser a73cf51e0af6 is no longer in the lab, so its vocabulary size is not shown here. This run's saved steps were made before each kept its own copy of the tokeniser, so Explore and Chat cannot open them without it.");
    expect(item("On")).not.toHaveTextContent("still open");
  });

  it("says a deleted tokeniser is gone and that the saved steps keep their own copy", () => {
    renderWithApp(<RunSummary run={{ ...RUN, config: { ...RUN.config, tokeniser_id: "a73cf51e0af6", input_evidence: { version: 1 } } }} kindName={null}
      steps={[step(1, 3.415)]} evals={[]} vocabSize={null} vocabLoading={false} tokeniserMissing />);
    expect(item("On")).toHaveTextContent("Its tokeniser a73cf51e0af6 is no longer in the lab, so its vocabulary size is not shown here. Each saved step keeps its own copy of the tokeniser, so Explore and Chat still open them.");
    expect(item("On")).not.toHaveTextContent("unknown");
  });

  describe("on a phone-narrow window", () => {
    afterEach(() => { vi.unstubAllGlobals(); });
    const narrow = () => vi.stubGlobal("matchMedia", (query: string) => ({
      matches: query === "(max-width: 48rem)", media: query, addEventListener: () => undefined, removeEventListener: () => undefined,
    }));

    it("shows the updates, the loss and the held-back loss in a compact strip, with everything else one action away", () => {
      narrow();
      renderWithApp(<RunSummary run={RUN} kindName="Text generator (GPT)" steps={[step(1, 3.415), step(120, 1.62)]}
        evals={[evaluation(120, 1.716, 1.677)]} vocabSize={30} vocabLoading={false} />);
      const strip = screen.getByRole("region", { name: "This run at a glance" });
      expect(item("For")).toHaveTextContent("120 of 120 updates");
      expect(item("Loss")).toHaveTextContent("3.415 → 1.620");
      expect(item("Held-back text")).toHaveTextContent("1.677");
      // The detail lines and the other facts wait behind one disclosure.
      expect(within(strip).queryByText("Trained", { selector: "dt" })).not.toBeInTheDocument();
      expect(strip).not.toHaveTextContent("ln 30 = 3.401");
      const more = within(strip).getByRole("button", { name: "All six facts and what they mean" });
      expect(more).toHaveAttribute("aria-expanded", "false");
      fireEvent.click(more);
      expect(more).toHaveAttribute("aria-expanded", "true");
      expect(item("Trained")).toHaveTextContent("Text generator (GPT)");
      expect(item("Loss")).toHaveTextContent("ln 30 = 3.401");
      expect(item("Status")).toHaveTextContent("Ended at update 120 of 120.");
    });
  });
});
