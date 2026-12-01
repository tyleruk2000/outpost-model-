import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes, useLocation } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { eventSources, fakeEventSource, fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { A, B, compareLosses, compareRoutes, compareRun, tinyConfig, trainedOn } from "./compareFixtures";
import { RunsScreen } from "./RunsScreen";

function Where() {
  const location = useLocation();
  return <p data-testid="where">{`${location.pathname}${location.search}`}</p>;
}

function renderAt(path: string) {
  return renderWithApp(
    <>
      <Routes>
        <Route path="/runs/*" element={<RunsScreen />} />
      </Routes>
      <Where />
    </>,
    { path },
  );
}

const never = () => new Promise<Response>(() => undefined);

describe("Runs list: selecting runs to compare", () => {
  beforeEach(() => fakeEventSource());

  it("shows each run's queue place, experiment, disk and a checkbox, and compares the chosen ones", async () => {
    const runs = [
      compareRun(A, { experiment: { id: "e0e0e0e0e0e0", name: "Attention only (no MLP)", role: "baseline" } }),
      compareRun(B, { status: "queued", queue_position: 2, disk_bytes: 431_000, experiment: { id: "e0e0e0e0e0e0", name: "Attention only (no MLP)", role: "variant" } }),
      compareRun("cccccc333333", { disk_bytes: null }),
    ];
    fakeFetch(compareRoutes(runs));
    renderAt("/runs");
    const rowB = (await screen.findByRole("link", { name: B })).closest("tr") as HTMLElement;
    expect(rowB).toHaveTextContent("Queued");
    expect(rowB).toHaveTextContent("second in the queue");
    expect(rowB).toHaveTextContent("431 kB");
    expect(within(rowB).getByRole("link", { name: /Attention only \(no MLP\)/ })).toHaveAttribute("href", "/experiments/e0e0e0e0e0e0");
    expect(rowB).toHaveTextContent("variant");
    const rowA = screen.getByRole("link", { name: A }).closest("tr") as HTMLElement;
    expect(rowA).toHaveTextContent("4.2 MB");
    expect(screen.getByRole("link", { name: "cccccc333333" }).closest("tr")).toHaveTextContent("not measured");

    const compare = screen.getByRole("button", { name: "Compare selected" });
    expect(compare).toBeDisabled();
    await userEvent.click(screen.getByRole("checkbox", { name: `Compare run ${A}` }));
    expect(compare).toBeDisabled();
    expect(screen.getByText(/Choose at least two runs/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("checkbox", { name: `Compare run ${B}` }));
    expect(compare).toBeEnabled();
    await userEvent.click(compare);
    expect(screen.getByTestId("where")).toHaveTextContent(`/runs/compare?ids=${A},${B}`);
  });
});

describe("Runs list on a phone", () => {
  beforeEach(() => fakeEventSource());
  afterEach(() => vi.unstubAllGlobals());

  it("shows each run as a stacked item with its figures named, and compares the chosen ones oldest first", async () => {
    vi.stubGlobal("matchMedia", (query: string) => ({ matches: query === "(max-width: 48rem)", addEventListener: () => undefined, removeEventListener: () => undefined }));
    fakeEventSource();
    const older = compareRun(A, { created_at: "2026-11-28T10:00:00+00:00", experiment: { id: "e0e0e0e0e0e0", name: "Attention only (no MLP)", role: "baseline" } });
    const newer = compareRun(B, { created_at: "2026-11-28T11:00:00+00:00", status: "queued", queue_position: 1 });
    fakeFetch(compareRoutes([newer, older]));
    renderAt("/runs");
    const list = await screen.findByRole("list", { name: "Training runs" });
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
    const items = within(list).getAllByRole("listitem");
    expect(items).toHaveLength(2);
    const first = items[0] as HTMLElement;
    expect(within(first).getByRole("link", { name: B })).toHaveAttribute("href", `/runs/${B}`);
    expect(first).toHaveTextContent("next in the queue");
    expect(within(first).getByText("Disk").nextElementSibling).toHaveTextContent("4.2 MB");
    expect(within(first).getByText("Last validation loss").nextElementSibling).toHaveTextContent("1.900");
    expect(within(items[1] as HTMLElement).getByRole("link", { name: /Attention only \(no MLP\)/ })).toHaveAttribute("href", "/experiments/e0e0e0e0e0e0");
    await userEvent.click(within(first).getByRole("checkbox", { name: `Compare run ${B}` }));
    await userEvent.click(screen.getByRole("checkbox", { name: `Compare run ${A}` }));
    await userEvent.click(screen.getByRole("button", { name: "Compare selected" }));
    // Oldest first: the baseline before the run made after it, whatever order they were ticked in.
    expect(screen.getByTestId("where")).toHaveTextContent(`/runs/compare?ids=${A},${B}`);
  });
});

describe("Compare runs", () => {
  beforeEach(() => fakeEventSource());

  it.each(["mixed", "encoder only"])("routes %s run comparisons to same-encoder evaluation before fetching losses", async (choice) => {
    const fetch = fakeFetch(compareRoutes([
      compareRun(A, choice === "mixed" ? {} : { kind: "embedding", checkpoints: [0, 12] }),
      compareRun(B, { kind: "embedding", checkpoints: [0, 24] }),
    ]));
    renderAt(`/runs/compare?ids=${A},${B}`);
    expect(await screen.findByRole("link", { name: `Evaluate this encoder · ${B.slice(0, 6)}` }))
      .toHaveAttribute("href", `/embeddings/evaluate?run=${B}&step=24`);
    expect(screen.queryByRole("region", { name: "Loss" })).not.toBeInTheDocument();
    expect(fetch.mock.calls.every(([input]) => !String(input).endsWith("/losses"))).toBe(true);
    expect(screen.queryByText("Practise this workflow in Terminal")).not.toBeInTheDocument();
  });

  it("says it is loading", () => {
    fakeFetch(compareRoutes(undefined, { [`/api/runs/${A}`]: never }));
    renderAt(`/runs/compare?ids=${A},${B}`);
    expect(screen.getByText("Loading the runs…")).toBeInTheDocument();
  });

  it("asks for two runs when fewer are given", async () => {
    fakeFetch(compareRoutes());
    renderAt(`/runs/compare?ids=${A}`);
    expect(await screen.findByRole("heading", { name: "Choose two or more runs" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "trackio" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Choose runs" })).toHaveAttribute("href", "/runs");
  });

  it("shows the server's error for a run that is not there", async () => {
    fakeFetch(
      compareRoutes(undefined, {
        [`/api/runs/${B}`]: { status: 404, body: { error: { code: "run_not_found", message: `There is no run ${B}.`, hint: "Choose a run from the list." } } },
      }),
    );
    renderAt(`/runs/compare?ids=${A},${B}`);
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(`There is no run ${B}.`);
    expect(alert).toHaveTextContent("Choose a run from the list.");
  });

  it("asks for the losses, never the metrics", async () => {
    const fetch = fakeFetch(compareRoutes());
    renderAt(`/runs/compare?ids=${A},${B}`);
    await screen.findByRole("region", { name: "Loss" });
    await waitFor(() => expect(document.querySelectorAll("path[data-series]")).toHaveLength(4));
    expect(screen.getAllByText("Practise this workflow in Terminal")).toHaveLength(1);
    const paths = fetch.mock.calls.map(([input]) => String(input));
    expect(paths).toContain(`/api/runs/${A}/losses`);
    expect(paths.some((path) => path.includes("/metrics"))).toBe(false);
  });

  it("draws one training and one validation series per run, by step or by tokens seen", async () => {
    fakeFetch(compareRoutes());
    renderAt(`/runs/compare?ids=${A},${B}`);
    const loss = await screen.findByRole("region", { name: "Loss" });
    await waitFor(() => expect(loss.querySelectorAll("path[data-series]")).toHaveLength(4));
    const names = [...loss.querySelectorAll("path[data-series]")].map((path) => path.getAttribute("data-series"));
    expect(names).toEqual(["aaaaaa training", "aaaaaa validation", "bbbbbb training", "bbbbbb validation"]);
    // The legend is the text alternative: every series with its last value.
    expect(within(loss).getByRole("list", { name: "Latest values" })).toHaveTextContent("bbbbbb validation 2.3 at step 500");
    await userEvent.click(within(loss).getByRole("radio", { name: "Tokens seen" }));
    expect(within(loss).getByRole("list", { name: "Latest values" })).toHaveTextContent("bbbbbb validation 2.3 at tokens seen 1,024,000");
    expect(within(loss).getByText(/same next-token targets on the same text/)).toBeVisible();
    const help = within(loss).getByRole("button", { name: "Help with comparing loss" });
    await userEvent.click(help);
    expect(within(loss).getByText(/changes only the horizontal axis/)).toBeVisible();
    expect(within(loss).getByRole("radio", { name: "Tokens seen" })).toBeChecked();
  });

  it("lists the final losses, speed and peak memory, saying when a run recorded none", async () => {
    fakeFetch(compareRoutes([compareRun(A), compareRun(B, { hardware_summary: null })]));
    renderAt(`/runs/compare?ids=${A},${B}`);
    const table = await screen.findByRole("table", { name: "Final losses and speed" });
    const rowA = within(table).getByRole("rowheader", { name: /aaaaaa/ }).closest("tr") as HTMLElement;
    await waitFor(() => expect(rowA).toHaveTextContent("1.900"));
    expect(rowA).toHaveTextContent("1.800");
    expect(rowA).toHaveTextContent("41,234 tokens/s");
    expect(rowA).toHaveTextContent("512 MB");
    expect(rowA).toHaveTextContent("no GPU used");
    const rowB = within(table).getByRole("rowheader", { name: /bbbbbb/ }).closest("tr") as HTMLElement;
    expect(rowB).toHaveTextContent("2.300");
    expect(within(rowB).getAllByText("not recorded")).toHaveLength(3);
  });

  it("lists only the settings that differ, in the form's words", async () => {
    const variant = compareRun(B, { config: { ...tinyConfig, learning_rate: 0.05, use_mlp: false } });
    fakeFetch(compareRoutes([compareRun(A), variant]));
    renderAt(`/runs/compare?ids=${A},${B}`);
    const table = await screen.findByRole("table", { name: "Settings that differ" });
    await waitFor(() => expect(within(table).getAllByRole("row")).toHaveLength(3));
    expect(screen.getAllByRole("region", { name: "Settings that differ" })).toHaveLength(1);
    expect(within(table).getByRole("rowheader", { name: "Learning rate" }).closest("tr")).toHaveTextContent("0.0030.05");
    expect(within(table).getByRole("rowheader", { name: "No MLP" }).closest("tr")).toHaveTextContent("offon");
    expect(within(table).queryByRole("rowheader", { name: "Layers" })).not.toBeInTheDocument();
  });

  it("says when every setting is the same", async () => {
    fakeFetch(compareRoutes());
    renderAt(`/runs/compare?ids=${A},${B}`);
    expect(await screen.findByText(/Every setting is the same/)).toBeInTheDocument();
  });

  it("warns when the runs trained on different data", async () => {
    const other = compareRun(B, { config: { ...tinyConfig, trained_on: trainedOn({ dataset_fingerprint: "e".repeat(64) }) } });
    fakeFetch(compareRoutes([compareRun(A), other]));
    renderAt(`/runs/compare?ids=${A},${B}`);
    const warning = await screen.findByRole("note", { name: "Before you compare" });
    expect(warning).toHaveTextContent(/trained on different data/);
    const table = screen.getByRole("table", { name: "Settings that differ" });
    expect(within(table).getByRole("rowheader", { name: "Dataset fingerprint" })).toBeInTheDocument();
  });

  it("shows the samples side by side at the nearest matching evaluations", async () => {
    const losses = compareLosses(2.3, "teh cta");
    losses.evals = losses.evals.map((row) => (row.step === 250 ? { ...row, step: 240, sample: "teh cta at 240" } : row));
    fakeFetch(compareRoutes(undefined, { [`/api/runs/${B}/losses`]: { body: losses } }));
    renderAt(`/runs/compare?ids=${A},${B}`);
    const samples = await screen.findByRole("region", { name: "Samples" });
    await waitFor(() => expect(samples).toHaveTextContent("the cat at 500"));
    expect(samples).toHaveTextContent("teh cta at 500");
    const slider = within(samples).getByRole("slider", { name: "Evaluation step" });
    // The steps of either run's evaluations: 50, 100, 240, 250 and 500.
    fireEvent.change(slider, { target: { value: "3" } });
    expect(samples).toHaveTextContent("the cat at 250");
    expect(samples).toHaveTextContent("teh cta at 240");
    expect(samples).toHaveTextContent("step 240");
  });

  it("adds a live evaluation to a training run's losses", async () => {
    const running = compareRun(B, { status: "running", step: 250, hardware_summary: null });
    const partial = compareLosses(2.3, "teh cta");
    partial.evals = partial.evals.slice(0, 3);
    fakeFetch(compareRoutes([compareRun(A), running], { [`/api/runs/${B}/losses`]: { body: partial } }));
    renderAt(`/runs/compare?ids=${A},${B}`);
    const loss = await screen.findByRole("region", { name: "Loss" });
    await waitFor(() => expect(within(loss).getByRole("list", { name: "Latest values" })).toHaveTextContent(/bbbbbb validation [\d.]+ at step 250/));
    act(() =>
      eventSources[0]?.emit({ type: "run.eval", run_id: B, step: 300, train_loss: 2.4, val_loss: 2.5, sample: "live", layers: [] }),
    );
    await waitFor(() => expect(within(loss).getByRole("list", { name: "Latest values" })).toHaveTextContent("bbbbbb validation 2.5 at step 300"));
  });
});
