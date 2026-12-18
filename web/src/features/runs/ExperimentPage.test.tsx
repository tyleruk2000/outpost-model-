import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { beforeEach, describe, expect, it } from "vitest";
import type { RunInfo } from "../../api/types";
import { fakeEventSource, fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { A, B, catalogueList, compareLosses, compareRoutes, compareRun, experimentRecord } from "./compareFixtures";
import { ExperimentPage } from "./ExperimentPage";

const EXPERIMENT = "e0e0e0e0e0e0";
const tag = (role: "baseline" | "variant") => ({ id: EXPERIMENT, name: "Attention only (no MLP)", role });
const never = () => new Promise<Response>(() => undefined);

function routes(runs: RunInfo[], overrides = {}) {
  return compareRoutes(runs, {
    [`/api/experiments/${EXPERIMENT}`]: { body: experimentRecord(runs) },
    "/api/experiments/catalogue": { body: catalogueList },
    ...overrides,
  });
}

function renderPage() {
  return renderWithApp(
    <Routes>
      <Route path="/experiments/:id" element={<ExperimentPage />} />
    </Routes>,
    { path: `/experiments/${EXPERIMENT}` },
  );
}

const finished = () => [compareRun(A, { experiment: tag("baseline") }), compareRun(B, { experiment: tag("variant"), config: { ...compareRun(B).config, use_mlp: false } })];

describe("Experiment page", () => {
  beforeEach(() => fakeEventSource());

  it("says it is loading", () => {
    fakeFetch(routes(finished(), { [`/api/experiments/${EXPERIMENT}`]: never }));
    renderPage();
    expect(screen.getByText("Loading the experiment…")).toBeInTheDocument();
  });

  it("shows the server's error for an experiment that is not there", async () => {
    fakeFetch(
      routes(finished(), {
        [`/api/experiments/${EXPERIMENT}`]: {
          status: 404,
          body: { error: { code: "experiment_not_found", message: "There is no experiment with the id 'e0e0e0e0e0e0'.", hint: "Choose an experiment from the list, or start a new one." } },
        },
      }),
    );
    renderPage();
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("There is no experiment");
    expect(alert).toHaveTextContent("Choose an experiment from the list");
    expect(screen.getByRole("link", { name: "Browse guided experiments" })).toHaveAttribute("href", "/train/experiments");
    expect(within(alert).queryByRole("button", { name: "Try again" })).toBeNull();
  });

  it("retries a temporary experiment read failure and keeps the selected record", async () => {
    const runs = finished();
    let reads = 0;
    fakeFetch(routes(runs, { [`/api/experiments/${EXPERIMENT}`]: () => ++reads === 1
      ? { status: 500, body: { error: { code: "internal_error", message: "Could not read this experiment." } } }
      : { body: experimentRecord(runs) } }));
    renderPage();
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Could not read this experiment.");
    expect(screen.queryByRole("link", { name: "Browse guided experiments" })).toBeNull();
    await userEvent.click(within(alert).getByRole("button", { name: "Try again" }));
    await waitFor(() => expect(reads).toBe(2));
    await waitFor(() => expect(screen.queryByText("Could not read this experiment.")).toBeNull());
  });

  it("names your runs' tokenisers by method and short id, never the full id", async () => {
    const runs = [compareRun(A, { experiment: tag("baseline") }),
      compareRun(B, { experiment: tag("variant"), config: { ...compareRun(B).config, tokeniser_id: "eeeeeeeeeeee", use_mlp: false } })];
    fakeFetch(routes(runs, {
      "/api/tokenisers": { body: [{ id: "cccccccccccc", type: "char", dataset_id: "dddddddddddd", vocab_size: 57, status: "ready" }] },
    }));
    renderPage();
    const line = (await screen.findByText("Your runs:")).closest("p")!;
    expect(line).toHaveTextContent("Your runs: Built-in sample, character tokeniser cccccc for the baseline and tokeniser eeeeee for the variant, seed 0.");
    expect(line).not.toHaveTextContent("cccccccccccc");
    expect(line).not.toHaveTextContent("eeeeeeeeeeee");
  });

  it("says when both runs have been deleted", async () => {
    fakeFetch(routes([]));
    renderPage();
    expect(await screen.findByRole("heading", { name: "Both runs have been deleted" })).toBeInTheDocument();
  });

  it("shows the question, what to look for, why, and both runs' status", async () => {
    const runs = [compareRun(A, { status: "running", step: 120, experiment: tag("baseline"), hardware_summary: null }), compareRun(B, { status: "queued", step: 0, queue_position: 1, experiment: tag("variant") })];
    fakeFetch(routes(runs));
    renderPage();
    expect(await screen.findByRole("heading", { level: 1, name: "Attention only (no MLP)" })).toBeInTheDocument();
    expect(screen.getByText("What does the feed-forward layer in each block add?")).toBeInTheDocument();
    const lookFor = screen.getByRole("region", { name: "What to look for" });
    expect(lookFor).toHaveTextContent("The variant still learns, with a higher final loss");
    expect(screen.getByRole("region", { name: "Why it happens" })).toHaveTextContent("Attention moves information between tokens");
    const status = screen.getByRole("table", { name: "The two runs" });
    const baseline = within(status).getByRole("rowheader", { name: /Baseline/ }).closest("tr") as HTMLElement;
    expect(baseline).toHaveTextContent("Running");
    expect(baseline).toHaveTextContent("step 120 of 500");
    expect(within(baseline).getByRole("link", { name: A })).toHaveAttribute("href", `/runs/${A}`);
    const variant = within(status).getByRole("rowheader", { name: /Variant/ }).closest("tr") as HTMLElement;
    expect(variant).toHaveTextContent("Queued");
    expect(variant).toHaveTextContent("next in the queue");
    expect(screen.getByText(/The result is compared here once both runs have finished/)).toBeInTheDocument();
  });

  it("links to the panel named in where", async () => {
    fakeFetch(routes(finished()));
    renderPage();
    const link = await screen.findByRole("link", { name: /the loss chart \(training and validation\)/ });
    expect(link).toHaveAttribute("href", "#compare-loss");
    await waitFor(() => expect(document.getElementById("compare-loss")).not.toBeNull());
    expect(screen.getAllByText("Practise this workflow in Terminal")).toHaveLength(1);
  });

  it("leaves the GPT Terminal lesson off an experiment with an encoder run", async () => {
    fakeFetch(routes([finished()[0]!, compareRun(B, { kind: "embedding", experiment: tag("variant") })]));
    renderPage();
    expect(await screen.findByRole("heading", { name: "Evaluate an encoder using its own checkpoints" })).toBeVisible();
    expect(screen.queryByText("Practise this workflow in Terminal")).not.toBeInTheDocument();
  });

  it("puts this pair's result beside the measured one when both have finished", async () => {
    fakeFetch(routes(finished()));
    renderPage();
    const result = await screen.findByRole("region", { name: "Your result beside the measured one" });
    const row = await within(result).findByRole("rowheader", { name: "Final validation loss" });
    const cells = (row.closest("tr") as HTMLElement).textContent ?? "";
    expect(cells).toContain("1.893 (1.885 to 1.902)");
    expect(cells).toContain("2.338 (2.265 to 2.395)");
    expect(cells).toContain("1.900");
    expect(cells).toContain("2.300");
    // The check that held in all three seeds, and whether it holds for these two.
    expect(result).toHaveTextContent("the variant's final validation loss was more than 0.2 above the baseline's");
    expect(result).toHaveTextContent("In your two runs it holds: your variant's 2.300 against your baseline's 1.900.");
    // The comparison is the compare view below, for these two runs.
    expect(screen.getByRole("table", { name: "Settings that differ" })).toHaveTextContent("No MLP");
  });

  it("says what a stopped run means for the comparison", async () => {
    const runs = [compareRun(A, { experiment: tag("baseline") }), compareRun(B, { status: "stopped", step: 230, experiment: tag("variant") })];
    const partial = compareLosses(2.3, "x");
    partial.evals = partial.evals.slice(0, 2);
    fakeFetch(routes(runs, { [`/api/runs/${B}/losses`]: { body: partial } }));
    renderPage();
    const note = await screen.findByRole("note", { name: "About this comparison" });
    expect(note).toHaveTextContent("The variant was stopped at step 230 of 500");
    expect(note).toHaveTextContent("not comparable with the measured result");
    expect(screen.queryByRole("region", { name: "Your result beside the measured one" })).not.toBeInTheDocument();
  });

  it("says what a failed run means for the comparison", async () => {
    const error = { code: "loss_not_finite", message: "The loss became infinite at step 40.", hint: "Lower the learning rate." };
    const runs = [compareRun(A, { experiment: tag("baseline") }), compareRun(B, { status: "failed", step: 40, error, experiment: tag("variant") })];
    fakeFetch(routes(runs));
    renderPage();
    const note = await screen.findByRole("note", { name: "About this comparison" });
    expect(note).toHaveTextContent("The variant failed at step 40: The loss became infinite at step 40.");
    expect(note).toHaveTextContent("uses the losses recorded before the failure");
    // Judged as the calibration judges a run that broke down: its evaluations before the break.
    const result = await screen.findByRole("region", { name: "Your result beside the measured one" });
    expect(result).toHaveTextContent("The variant broke down at step 40.");
    await waitFor(() => expect(result).toHaveTextContent("In your two runs it holds: your variant's 2.300 against your baseline's 1.900."));
  });

  it("counts a number a broken-down run never reached as infinitely high, as the calibration does", async () => {
    const error = { code: "loss_not_finite", message: "The loss became infinite at step 3.", hint: "Lower the learning rate." };
    const runs = [compareRun(A, { experiment: tag("baseline") }), compareRun(B, { status: "failed", step: 3, error, experiment: tag("variant") })];
    fakeFetch(routes(runs, { [`/api/runs/${B}/losses`]: { body: { steps: [{ step: 1, loss: 4 }], evals: [], tokens_per_step: 2048 } } }));
    renderPage();
    const result = await screen.findByRole("region", { name: "Your result beside the measured one" });
    await waitFor(() => expect(result).toHaveTextContent("No evaluation (∞ in the calibration check)"));
    expect(result).toHaveTextContent("In your two runs it holds: your variant's ∞ against your baseline's 1.900.");
  });

  it.each([{ steps: [] }, { steps: [{ step: 1, loss: 4 }] }])("explains the zero rise convention with fewer than two recorded losses ($steps)", async ({ steps }) => {
    const error = { code: "loss_not_finite", message: "The loss became infinite.", hint: "Lower the learning rate." };
    const runs = [compareRun(A, { experiment: tag("baseline") }), compareRun(B, { status: "failed", step: steps.length + 1, error, experiment: tag("variant") })];
    const entry = catalogueList.find((one) => one.id === "no_mlp")!;
    const measure = { baseline: [0.3, 0.3, 0.3], variant: [0.7, 0.7, 0.7] };
    fakeFetch(routes(runs, {
      [`/api/runs/${B}/losses`]: { body: { steps, evals: [], tokens_per_step: 2048 } },
      "/api/experiments/catalogue": { body: [{ ...entry, measured: {
        ...entry.measured, numbers: { largest_rise: measure, early_rise: measure },
        check: { metric: "largest_rise", op: "variant_above", value: 0.1 },
      } }] },
    }));
    renderPage();
    const result = await screen.findByRole("region", { name: "Your result beside the measured one" });
    await waitFor(() => expect(result).toHaveTextContent("In your two runs it does not hold: your variant's is 0.000."));
    const convention = steps.length === 0 ? "0.000 by convention (no step losses)" : "0.000 by convention (one step loss)";
    expect(within(result).getAllByText(convention)).toHaveLength(2);
  });
});

describe("storage measurements on the experiment page", () => {
  beforeEach(() => fakeEventSource());
  it.each(["stopped", "interrupted", "failed", "finished", "running"] as const)(
    "uses recorded intervals when a pair member is %s and a catalogue entry has no calibration", async status => {
      const runs = [
        compareRun(A, { experiment: tag("baseline"), config: { measure_phases: true }, step: 20, total_steps: 20 }),
        compareRun(B, { experiment: tag("variant"), config: { measure_phases: true }, status, step: 12, total_steps: 20,
          error: status === "failed" ? {code:"loss_not_finite",message:"The next update failed.",hint:"Reduce the learning rate."} : null }),
      ];
      const measured = { type:"run.phases", session:"s1", start_step:1, step:10, steps:10,
        seconds:{data:.1,transfer:0,forward:.2,backward:.3,optimiser:.4,evaluation:0,checkpoint:0,snapshot:0,other:0},
        elapsed_s:1,device:"mps",read_mode:"memory",location_name:"Mounted drive",logical_bytes:2048,logical_mb_per_s:.02048 };
      const record = { ...experimentRecord(runs), catalogue_id:"local_against_nas", title:"Local disk against the NAS", where:"Runs → Compare → Time per training step" };
      fakeFetch(routes(runs, {
        [`/api/experiments/${EXPERIMENT}`]: { body:record },
        "/api/experiments/catalogue": { body:[{ ...catalogueList[0], id:record.catalogue_id, needs:["variant_location"], measured:null }] },
        [`/api/runs/${A}/phases`]: { body:[] },
        [`/api/runs/${B}/phases`]: { body:[{ ...measured, run_id:B }] },
      }));
      renderPage();
      const variant = await screen.findByRole("region", { name: `Phase timings for ${B}` });
      const coverage = status === "running" ? "The latest timed step is 10" : "10 of 12 completed steps in 1 recorded interval";
      await waitFor(() => expect(variant).toHaveTextContent(coverage));
      expect(await screen.findByText(/0 of 20 completed steps have a recorded timing/i)).toBeInTheDocument();
      expect(document.body).not.toHaveTextContent(/not comparable with the measured result|infinitely high|when this experiment was measured|the result is compared here once/i);
      const link = within(screen.getByRole("region",{name:"What to look for"})).getByRole("link",{name:record.where});
      expect(link).toHaveAttribute("href","#where-the-time-goes");
      expect(document.getElementById(link.getAttribute("href")!.slice(1))).toHaveTextContent("Time per training step");
    }
  );
});
