/** The training loop's flow on the run page, from the server-made runs in trainingFlowFixture.json. */
import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { RunInfo, RunMetrics } from "../../api/types";
import { fakeEventSource, fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import fixture from "./trainingFlowFixture.json";
import { TrainingLoopFlow } from "./TrainingLoopFlow";

type Read = (typeof fixture.runs)["finished"];
const runOf = (read: Read) => ({ ...read.run, kind: "gpt", created_at: "2026-12-28T08:00:00Z", last_train_loss: null, last_val_loss: null }) as unknown as RunInfo;
const metricsOf = (read: Read) => ({ steps: read.steps, evals: read.evals, saved: read.saved }) as unknown as RunMetrics;
const drawing = () => screen.getByRole("group", { name: /^One training step, and what the loop did: one tab stop/ });
const boxes = () => within(drawing()).getAllByRole("button");

beforeEach(() => {
  vi.unstubAllGlobals();
  fakeEventSource();
});

describe("TrainingLoopFlow", () => {
  it("draws a finished, timed run's loop folded, with its counts, the arrow back, and each step's detail by keyboard", async () => {
    const read = fixture.runs.finished;
    fakeFetch({ [`/api/runs/${read.run.id}/phases`]: { body: read.phases } });
    renderWithApp(<TrainingLoopFlow run={runOf(read)} metrics={metricsOf(read)} />);
    expect(await screen.findByRole("group", { name: /^One training step/ })).toBeInTheDocument();
    expect(boxes().map(b => b.textContent)).toEqual([
      expect.stringContaining("Save the starting weights"), expect.stringContaining("Preparing the batch"), expect.stringContaining("Moving to the device"),
      expect.stringContaining("Making predictions"), expect.stringContaining("Finding gradients"), expect.stringContaining("Updating weights"),
      expect.stringContaining("Evaluating progress"), expect.stringContaining("Saving checkpoints"), expect.stringContaining("Saving snapshots"),
      expect.stringContaining("Finished")]);
    expect(boxes()[3]).toHaveTextContent("Ran 24 times");
    expect(boxes()[3]).toHaveAccessibleName(/loss at step 24: \d\.\d{3}; share of measured time: [\d.]+% \(worked out\)\./);
    expect(drawing().closest("figure")).toHaveTextContent("Went back 23 times to Preparing the batch: the next step");
    await userEvent.tab();
    await userEvent.keyboard("{End}{ArrowLeft}{ArrowLeft}{ArrowLeft}{Enter}");
    expect(boxes()[6]).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByText("At steps 10, 20, 24.")).toBeInTheDocument();
  });

  it("an untimed run fetches no phase timings and says so", () => {
    const read = fixture.runs.untimed;
    const fetch = fakeFetch({});
    renderWithApp(<TrainingLoopFlow run={runOf(read)} metrics={metricsOf(read)} />);
    expect(drawing().closest("figure")).toHaveTextContent("Phase timing was off for this run");
    expect(fetch).not.toHaveBeenCalled();
  });

  it("loading while the metrics are on their way, and the phase timings' error with a retry", async () => {
    const read = fixture.runs.finished;
    fakeFetch({ [`/api/runs/${read.run.id}/phases`]: { status: 500, body: { error: { code: "server_error", message: "Could not read the timings.", hint: null } } } });
    const first = renderWithApp(<TrainingLoopFlow run={runOf(fixture.runs.untimed)} metrics={undefined} />);
    expect(screen.getByText("Loading the run's records…")).toBeInTheDocument();
    first.unmount();
    renderWithApp(<TrainingLoopFlow run={runOf(read)} metrics={metricsOf(read)} />);
    expect(await screen.findByText("Could not read the timings.")).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: /Try again|Retry/ }).length).toBeGreaterThan(0);
  });
});
