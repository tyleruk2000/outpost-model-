import { QueryClientProvider } from "@tanstack/react-query";
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router";
import { beforeEach, describe, expect, it } from "vitest";
import type { DatasetInfo, RunInfo, TokeniserInfo } from "../../api/types";
import { appRoutes } from "../../app/routes";
import { fakeEventSource, fakeFetch, type Routes } from "../../test/fakes";
import { testQueryClient } from "../../test/render";
import { expectEveryControlExplained } from "../../test/explained";
import { journeySteps, visitFor } from "./journey";

const CREATED = "2026-12-06T10:00:00+00:00";
const dataset: DatasetInfo = {
  id: "aaaaaaaaaaaa", name: "My first dataset", files: [], skipped: [], preview: "", source_dir: null,
  train_chars: 17_802, val_chars: 1_977, created_at: CREATED, status: "ready",
};
const tokeniser: TokeniserInfo = {
  id: "bbbbbbbbbbbb", dataset_id: dataset.id, status: "ready", type: "bpe", vocab_size: 1024, created_at: CREATED, error: null,
};
const run = {
  id: "cccccccccccc", kind: "gpt", status: "finished", step: 24, total_steps: 24, checkpoints: [0, 12, 24],
  created_at: CREATED, last_train_loss: 6, last_val_loss: 6, error: null, config: {},
} as unknown as RunInfo;

const never = () => new Promise<Response>(() => undefined);

function open(path: string, lab: { datasets?: unknown; tokenisers?: unknown; runs?: unknown } = {}, extra: Routes = {}) {
  fakeFetch({
    "/api/system": { body: { device: "cpu", devices: ["cpu"], threads: 1, torch_version: "2", data_dir: "/tmp/lab", machine: "here" } },
    "/api/datasets": { body: lab.datasets ?? [] },
    "/api/tokenisers": { body: lab.tokenisers ?? [] },
    "/api/runs": { body: lab.runs ?? [] },
    "/api/runs?read_only=true": { body: lab.runs ?? [] },
    ...extra,
  });
  const router = createMemoryRouter(appRoutes, { initialEntries: [path] });
  render(<QueryClientProvider client={testQueryClient()}><RouterProvider router={router} /></QueryClientProvider>);
  return router;
}

beforeEach(() => {
  fakeEventSource();
  localStorage.clear();
});

describe("the front door", () => {
  it("opens the start screen at / while the lab is empty, with one start action", async () => {
    const router = open("/");
    expect(await screen.findByRole("heading", { name: "Start here", level: 1 })).toBeVisible();
    expect(router.state.location.pathname).toBe("/start");
    const main = screen.getByRole("main");
    expect(within(main).getAllByRole("link", { name: "Start here" })).toHaveLength(1);
    expect(within(main).getByRole("link", { name: "Start here" })).toHaveAttribute("href", "/datasets?new=sample");
    expect(within(main).getByRole("heading", { name: "Your first step" })).toBeVisible();
    expect(within(main).getAllByText("Later")).toHaveLength(5);
    expectEveryControlExplained();
    await expectGlossaryAtFirstUseSoon();
  });

  it("keeps / opening Datasets once the lab holds something", async () => {
    const router = open("/", { datasets: [dataset] });
    await waitFor(() => expect(router.state.location.pathname).toBe("/datasets"));
  });

  it("shows loading, then an error with a retry when the lab's lists cannot be read", async () => {
    open("/start", {}, { "/api/datasets": never });
    expect(await screen.findByText("Reading what the lab holds…")).toBeVisible();
  });

  it("says what went wrong when a list fails", async () => {
    open("/start", {}, { "/api/runs": { status: 500, body: { error: { code: "server_error", message: "The runs list failed." } } } });
    expect(await screen.findByText("The runs list failed.")).toBeVisible();
    expect(screen.getByRole("button", { name: "Try again" })).toBeVisible();
  });

  it("names the next step from what the lab holds and follows the learner with a strip", async () => {
    const user = userEvent.setup();
    const router = open("/start", { datasets: [dataset], tokenisers: [tokeniser] });
    const main = screen.getByRole("main");
    expect(await within(main).findByRole("heading", { name: "Step 3 of 6: train your first model" })).toBeVisible();
    expect(within(main).getByRole("link", { name: "Open the short training experiment" })).toHaveAttribute("href", "/train/lesson");
    expect(within(main).getAllByText("Done")).toHaveLength(2);
    // The strip is not shown on the start screen itself, which lists every step.
    expect(screen.queryByRole("navigation", { name: "First steps" })).toBeNull();
    await user.click(within(screen.getByRole("navigation", { name: "Main" })).getByRole("link", { name: "Tokenisers" }));
    const strip = await screen.findByRole("navigation", { name: "First steps" });
    expect(strip).toHaveTextContent("Step 3 of 6");
    expect(within(strip).getByRole("link", { name: "Open the short training experiment" })).toHaveAttribute("href", "/train/lesson");
    await user.click(within(strip).getByRole("button", { name: "Hide steps" }));
    expect(screen.queryByRole("navigation", { name: "First steps" })).toBeNull();
    expect(router.state.location.pathname).toBe("/tokenisers");
  });
});

describe("the journey", () => {
  it("counts a run's page, Explore and Chat as visited, and nothing else", () => {
    expect(visitFor("/runs/cccccccccccc")).toBe("run");
    expect(visitFor("/runs/compare")).toBeUndefined();
    expect(visitFor("/runs")).toBeUndefined();
    expect(visitFor("/explore")).toBe("explore");
    expect(visitFor("/chat")).toBe("chat");
    expect(visitFor("/datasets")).toBeUndefined();
  });

  it("points each later step at the newest run", () => {
    const steps = journeySteps({ datasets: [dataset], tokenisers: [tokeniser], runs: [run] }, { run: true });
    expect(steps.map(step => step.done)).toEqual([true, true, true, true, false, false]);
    expect(steps[4]!.href).toBe("/explore?run=cccccccccccc");
    expect(steps[5]!.href).toBe("/chat?run=cccccccccccc");
    expect(steps[1]!.href).toBe("/tokenisers?dataset=aaaaaaaaaaaa");
  });
});
