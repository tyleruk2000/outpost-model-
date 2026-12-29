import { QueryClientProvider } from "@tanstack/react-query";
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import { act, fireEvent, render, renderHook, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import type { RunInfo } from "../../api/types";
import { appRoutes } from "../../app/routes";
import { fakeEventSource, fakeFetch, type Route, type Routes } from "../../test/fakes";
import { testQueryClient } from "../../test/render";
import { catalogueFixture } from "./architecture/architectureFixtures";
import { BUSY_RETRY_DELAYS_MS, useSavedObservations } from "./useSavedObservations";
import { FRAME_MS } from "../runs/index.saves";
import { expectEveryControlExplained } from "../../test/explained";

const id = "0123456789ab";
const otherId = "123456789abc";
const route = `/microscope?run=${id}`;
const endpoint = `POST /api/runs/${id}/model-state`;
const revision = (step: number) => String(step + 1).repeat(64);

function run(overrides: Partial<RunInfo> = {}): RunInfo {
  return {
    id, kind: "gpt", status: "finished", step: 6, total_steps: 6, checkpoints: [0, 6], snapshots: [3],
    steps_available: [0, 3, 6], created_at: "2026-12-01T10:00:00Z", last_train_loss: null,
    last_val_loss: null, error: null, config: { trained_on: { dataset_id: "authored-data", dataset_private: false } },
    ...overrides,
  };
}

function saved(step: number, runId = id) {
  return {
    run_id: runId, step, revision: revision(step), kind: "gpt",
    format: step === 3 ? "snapshot" : "checkpoint", file_bytes: 120_000 + step,
    architecture: {
      vocab_size: 29, n_layer: 2, n_head: 2, n_embd: 16, block_size: 8, head_size: 8, dropout: 0,
      use_position: true, use_causal_mask: false, use_residual: true, use_layer_norm: true,
      use_mlp: true, tie_weights: true, parameter_count: 27_132, parameter_bytes: 108_528,
    },
    settings: { seed: 1, batch_size: 2, steps: 6, learning_rate: 0.01, weight_decay: 0.1, warmup_steps: 0,
      grad_clip: 1, sampling: "random" },
    tokeniser: { id: "authored-tokeniser", type: "char", sha256: "a".repeat(64) },
    capabilities: ["architecture"],
  };
}

type Answer = (init?: RequestInit) => Route | Promise<Route>;
function setup(path: string, listing: RunInfo[] | Answer, answer?: Answer, extraRoutes: Routes = {}) {
  const fetch = fakeFetch({
    "/api/system": { body: { device: "cpu", devices: ["cpu"] } },
    "/api/runs?read_only=true": typeof listing === "function" ? listing : { body: listing },
    "/api/runs": { body: [] },
    [endpoint]: answer ?? (init => ({ body: saved(body(init).step) })),
    [`POST /api/runs/${otherId}/model-state`]: init => ({ body: saved(body(init).step, otherId) }),
    ...extraRoutes,
  });
  const client = testQueryClient();
  const router = createMemoryRouter(appRoutes, { initialEntries: [path] });
  render(<QueryClientProvider client={client}><RouterProvider router={router} /></QueryClientProvider>);
  return { router, fetch, client };
}

function body(init?: RequestInit): { step: number; confirm_private: boolean; expected_revision?: string; expected_frame?: string; format?: "snapshot" | "checkpoint" } {
  return JSON.parse(String(init?.body));
}

function pending() {
  let resolve!: (response: Route) => void;
  const reply = new Promise<Route>(done => { resolve = done; });
  return { reply, resolve };
}

function refusal(code: string, message: string, status = 409): Route {
  return { status, body: { error: { code, message } } };
}

const primary = () => screen.getByRole("combobox", { name: "Saved step" });
const secondary = () => screen.getByRole("combobox", { name: "Compare with" });
const summary = () => screen.getByRole("region", { name: "Saved model state" });
/** Every read a busy selection makes before it shows the refusal: the first and each retry. */
const BUSY_READS = BUSY_RETRY_DELAYS_MS.length + 1;
const BUSY_WAIT_MS = BUSY_RETRY_DELAYS_MS.reduce((total, delay) => total + delay, 0);
/** Run fake timers forward, letting each read settle between them. */
const flush = (ms = 0) => act(() => vi.advanceTimersByTimeAsync(ms));

// The route's screen and the glossary its terms link to are loaded on demand. Under Vitest
// each first load transforms and evaluates the module graph in this worker, which took up
// to about a second on a busy two-core runner: charged to the first test's wait, or, for a
// load a finished test started, to whichever test the worker was running when it settled.
// Loading both once here keeps every test's wait for what the screen itself does. The same
// holds for the panels the screen loads on demand and for the Follow screen a test opens from
// here. On 18 and 19 December 2026, with several agents loading the Mac, the one-second wait
// for "Follow this example" ran out while the Follow screen's code was still loading: measured
// on 20 December, that load took 200 to 500 ms of the wait on a busy Mac; loaded here first,
// the wait took 20 to 45 ms.
beforeAll(async () => {
  await Promise.all([
    import("./MicroscopeScreen"), import("../../content/guideGlossary"), import("../follow/FollowScreen"),
    import("./architecture/ArchitecturePanel"), import("./targets/TargetPanel"),
    import("./tokenFrequencies/TokenFrequencyPanel"), import("./embeddings/EmbeddingsPanel"),
    import("./debugger/DebuggerPanel"), import("./prompt/PromptPanel"), import("./metrics/TrainingMeasurementsPanel"),
  ]);
});

beforeEach(() => {
  fakeEventSource();
  localStorage.clear();
  sessionStorage.clear();
});

describe("the microscope route", () => {
  it("shows loading and a visual explanation when there are no runs", async () => {
    const catalogue = pending();
    const { fetch } = setup("/microscope", () => catalogue.reply);
    expect(await screen.findByText(/Loading training runs/)).toBeVisible();
    await act(() => catalogue.resolve({ body: [] }));
    expect(await screen.findByRole("heading", { name: "No saved model yet" })).toBeVisible();
    expect(screen.getByText(/this page opens one of its saves so you can see how text becomes numbers/)).toBeVisible();
    expect(screen.getByText(/A saved step is a copy of the weights, the numbers training adjusts/)).toBeVisible();
    expect(screen.getByText(/The nine stages from saved text to a weight update/)).toBeVisible();
    expect(screen.getByRole("link", { name: "Train a model" })).toHaveAttribute("href", "/train");
    expect(screen.getByRole("link", { name: "Try a short training experiment" })).toHaveAttribute("href", "/train/lesson");
    expect(fetch.mock.calls.filter(([url]) => String(url).endsWith("/model-state"))).toHaveLength(0);
  });

  it("opens the newest GPT run with saved weights when the address names none", async () => {
    const { router } = setup("/microscope", [run()]);
    await waitFor(() => expect(screen.getByRole("combobox", { name: "Training run" })).toHaveValue(id));
    expect(screen.queryByRole("heading", { name: "Choose a saved model" })).not.toBeInTheDocument();
    await waitFor(() => expect(router.state.location.search).toContain(`run=${id}`));
  });

  it.each(["queued", "running", "stopped"] as const)("shows a %s run without saves without inventing weights", async status => {
    const { fetch } = setup(route, [run({ status, step: 0, checkpoints: [], steps_available: [] })]);
    expect(await screen.findByRole("heading", { name: "No saved weights yet" })).toBeVisible();
    expect(screen.getByRole("link", { name: "Open the training run" })).toHaveAttribute("href", `/runs/${id}`);
    expect(screen.queryByRole("region", { name: "Saved model state" })).not.toBeInTheDocument();
    expect(fetch.mock.calls.filter(([url]) => String(url).endsWith("/model-state"))).toHaveLength(0);
  });

  it("leaves a pending storage operation in Runs", async () => {
    const { fetch } = setup(`${route}&step=3`, [run({ checkpoint_operation_pending: true })]);
    expect(await screen.findByRole("heading", { name: "A saved-weights operation is pending" })).toBeVisible();
    expect(screen.getByRole("link", { name: "Open the training run" })).toHaveAttribute("href", `/runs/${id}`);
    expect(fetch.mock.calls.filter(([url]) => String(url).endsWith("/model-state"))).toHaveLength(0);
  });

  it("says the saved storage is disconnected without reading any weights", async () => {
    const { fetch } = setup(`${route}&step=3`, [run({ archived: true, archive_connected: false })]);
    expect(await screen.findByRole("heading", { name: "Saved weights disconnected" })).toBeVisible();
    expect(screen.getByRole("link", { name: "Open Storage" })).toHaveAttribute("href", "/storage");
    expect(fetch.mock.calls.filter(([url]) => String(url).endsWith("/model-state"))).toHaveLength(0);
  });

  it("picks and pins the latest real step without calling a legacy positive save initial or finished", async () => {
    const { router, client } = setup(route, [run({ status: "stopped", checkpoints: [2], steps_available: [2] })]);
    expect(await screen.findByRole("heading", { name: "Saved step 2" })).toBeVisible();
    expect(router.state.location.search).toBe(`?run=${id}&step=2`);
    expect(screen.queryByRole("option", { name: /Before training/ })).not.toBeInTheDocument();
    act(() => client.setQueryData(["runs", "read-only-catalogue"], [run({ status: "running", steps_available: [0, 2, 3, 6] })]));
    expect(await within(primary()).findByRole("option", { name: /Saved step 6/i })).toBeVisible();
    expect(primary()).toHaveValue("2"); // It was explicitly selected before the catalogue changed.
  });

  it("opens the named snapshot even when the same step also has a full checkpoint", async () => {
    const user = userEvent.setup();
    const { router, fetch } = setup(`${route}&step=3&format=snapshot&view=architecture`,
      [run({ checkpoints: [0, 3, 6] })], init => {
        const requested = body(init);
        const pinnedRevision = requested.format === "snapshot" ? "a".repeat(64) : revision(requested.step);
        return { body: { ...saved(requested.step), revision: pinnedRevision, format: requested.format ?? "checkpoint" } };
      });
    expect(await within(await screen.findByRole("region", { name: "Saved model state" }))
      .findByText("Weights-only snapshot")).toBeVisible();
    const reads = () => fetch.mock.calls.filter(([url]) => String(url).endsWith("/model-state")).map(([, init]) => body(init));
    expect(reads().at(-1)).toMatchObject({ step: 3, format: "snapshot" });
    expect(router.state.location.search).toBe(`?run=${id}&step=3&format=snapshot&view=architecture`);

    expect(screen.getByText(/How this model is built: its layers and parts/)).toBeVisible();
    // The map opens part by part, not one token at a time.
    expect(screen.getByText(/How this model is built/)).toHaveTextContent(/a map you can open piece by piece\.$/);
    await user.click(screen.getByRole("link", { name: "Model stages" }));
    expect(router.state.location.search).toBe(`?run=${id}&step=3&format=snapshot`);
    await user.selectOptions(secondary(), "0");
    expect(await screen.findByRole("link", { name: "Compare the same saved weight cells" })).toHaveAttribute(
      "href", `/microscope?run=${id}&step=3&compare=0&format=snapshot&view=tensors`);
    await user.selectOptions(secondary(), "");
    const follow = await screen.findByRole("link", { name: "Open a verified training example" });
    expect(follow).toHaveAttribute("href", `/learn/follow?run=${id}&step=3&format=snapshot`);
    await user.click(follow);
    const begin = await screen.findByRole("button", { name: "Follow this example" });
    await waitFor(() => expect(begin).toBeEnabled());
    await user.click(begin);
    await waitFor(() => expect(reads().at(-1)).toMatchObject({
      step: 3, format: "snapshot", expected_revision: "a".repeat(64),
    }));
    await act(() => router.navigate(-1));
    await user.selectOptions(primary(), "6");
    await waitFor(() => expect(reads().at(-1)).toMatchObject({ step: 6 }));
    expect(reads().at(-1)?.format).toBeUndefined();
    expect(router.state.location.search).toBe(`?run=${id}&step=6`);
    await act(() => router.navigate(-1));
    await waitFor(() => expect(reads().at(-1)).toMatchObject({
      step: 3, format: "snapshot", expected_revision: "a".repeat(64),
    }));
    expect(router.state.location.search).toBe(`?run=${id}&step=3&format=snapshot`);
  });

  it("keeps an invalid saved format visible without opening the default file", async () => {
    const { fetch } = setup(`${route}&step=3&format=unknown&view=architecture`, [run()]);
    expect(await screen.findByRole("heading", { name: "Requested saved format unavailable" })).toBeVisible();
    expect(fetch.mock.calls.filter(([url]) => String(url).endsWith("/model-state"))).toHaveLength(0);
  });

  it("offers the real step zero, snapshot and final save with exact checkpoint metadata", async () => {
    const user = userEvent.setup();
    const { router } = setup(route, [run()]);
    expect(await screen.findByRole("heading", { name: "Finished model — saved step 6" })).toBeVisible();
    // Arriving without a step folds the file's details behind one button (6 Dec 2026).
    await user.click(screen.getByRole("button", { name: "Play through saved steps and check this save" }));
    expect(within(summary()).getByText("120,006 bytes")).toBeVisible();
    expectEveryControlExplained();
    await expectGlossaryAtFirstUseSoon();
    const help = screen.getByRole("button", { name: "Help with unique parameters" });
    await user.click(help);
    expect(screen.getByRole("region", { name: "About unique parameters" })).toHaveTextContent(/adjustable numbers.*A table shared by two parts counts once/);
    await user.keyboard("{Escape}");
    expect(help).toHaveFocus();
    expect(help).toHaveAttribute("aria-expanded", "false");
    await user.selectOptions(primary(), "0");
    expect(await screen.findByRole("heading", { name: "Before training — saved step 0" })).toBeVisible();
    await user.selectOptions(primary(), "3");
    expect(await screen.findByRole("heading", { name: "Saved step 3" })).toBeVisible();
    expect(within(summary()).getByText("Weights-only snapshot")).toBeVisible();
    await act(() => router.navigate(-1));
    expect(await screen.findByRole("heading", { name: "Before training — saved step 0" })).toBeVisible();
    await act(() => router.navigate(1));
    expect(await screen.findByRole("heading", { name: "Saved step 3" })).toBeVisible();
  });

  it("folds playback and the save's file details behind one button when the address names no step", async () => {
    const user = userEvent.setup();
    setup(route, [run()]);
    // The save's name stays in view; playback, the file's facts and Verify wait behind one button.
    expect(await screen.findByRole("heading", { name: "Finished model — saved step 6" })).toBeVisible();
    expect(screen.queryByRole("region", { name: "Saved-step playback" })).not.toBeInTheDocument();
    expect(within(summary()).queryByText("120,006 bytes")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Verify saved state again" })).not.toBeInTheDocument();
    // The comparison with the starting weights is a way into the save, not a file detail: it stays reachable.
    expect(within(summary()).getByRole("link", { name: "Compare starting weights with step 6" })).toBeVisible();
    const more = screen.getByRole("button", { name: "Play through saved steps and check this save" });
    expect(more).toHaveAttribute("aria-expanded", "false");
    await user.click(more);
    expect(more).toHaveAttribute("aria-expanded", "true");
    expect(more).toHaveFocus();
    expect(screen.getByRole("region", { name: "Saved-step playback" })).toBeVisible();
    expect(within(summary()).getByText("120,006 bytes")).toBeVisible();
    expect(screen.getByRole("button", { name: "Verify saved state again" })).toBeVisible();
    // It stays open while the person moves to another save.
    await user.selectOptions(primary(), "3");
    expect(await screen.findByRole("heading", { name: "Saved step 3" })).toBeVisible();
    expect(screen.getByRole("region", { name: "Saved-step playback" })).toBeVisible();
  });

  it("shows playback and the save's details at once when the address names a saved step", async () => {
    setup(`${route}&step=3`, [run()]);
    expect(await screen.findByRole("heading", { name: "Saved step 3" })).toBeVisible();
    expect(screen.getByRole("region", { name: "Saved-step playback" })).toBeVisible();
    expect(within(summary()).getByText("120,003 bytes")).toBeVisible();
    expect(screen.getByRole("button", { name: "Play through saved steps and check this save" }))
      .toHaveAttribute("aria-expanded", "true");
  });

  it("says what Learn, Explore and Inspect each show, at the point of choice", async () => {
    setup(`${route}&step=6`, [run()]);
    const modes = await screen.findByRole("group", { name: "How to read this model" });
    expect(modes).toHaveTextContent(/Three ways to read the same save/);
    for (const [name, words] of [["Learn", /idea first/], ["Explore", /how the parts connect/i], ["Inspect", /exact saved numbers/]] as const) {
      const button = within(modes).getByRole("button", { name });
      expect(button.closest("li")).toHaveTextContent(words);
    }
  });

  it.each(["untrusted words", "9007199254740993", "-1", "7"])("refuses exact unavailable or invalid URL step %s", async step => {
    const { fetch } = setup(`${route}&step=${encodeURIComponent(step)}`, [run()]);
    expect(await screen.findByRole("heading", { name: "Requested step unavailable" })).toBeVisible();
    expect(fetch.mock.calls.filter(([url]) => String(url).endsWith("/model-state"))).toHaveLength(0);
    expect(primary()).not.toHaveValue("6");
  });

  it("links scratch back to its own inspection", async () => {
    const { fetch } = setup(`${route}&step=3`, [run({ kind: "embedding" })]);
    expect(await screen.findByRole("heading", { name: "This model has its own inspector" })).toBeVisible();
    expect(screen.getByRole("link", { name: "Inspect the scratch encoder" })).toHaveAttribute("href", `/embeddings/inspect?run=${id}&step=3`);
    expect(fetch.mock.calls.filter(([url]) => String(url).endsWith("/model-state"))).toHaveLength(0);
  });

  it("scopes consent to one run and keeps URL and browser storage free of prompt, token IDs and consent", async () => {
    const privateData = { trained_on: { dataset_id: "private-data-id", dataset_name: "Private notebook", dataset_private: true } };
    const user = userEvent.setup();
    const requests: Array<ReturnType<typeof body>> = [];
    const { router, client } = setup(`${route}&step=0&text=secret+prompt&ids=3,7&confirm_private=true`, [
      run({ config: privateData }), run({ id: otherId, config: privateData }),
    ], init => { requests.push(body(init)); return { body: saved(0) }; });
    const choice = await screen.findByRole("checkbox", { name: "Use this private model" });
    expect(choice).not.toBeChecked();
    expect(requests).toEqual([]);
    expect(router.state.location.search).toBe(`?run=${id}&step=0`);
    await user.click(choice);
    expect(await screen.findByRole("heading", { name: "Before training — saved step 0" })).toBeVisible();
    expect(requests).toEqual([{ step: 0, confirm_private: true }]);
    await user.click(choice);
    expect(screen.queryByRole("region", { name: "Saved model state" })).not.toBeInTheDocument();
    await user.selectOptions(screen.getByRole("combobox", { name: "Training run" }), otherId);
    expect(await screen.findByRole("checkbox", { name: "Use this private model" })).not.toBeChecked();
    expect(router.state.location.search).not.toMatch(/private-data-id|secret|confirm|ids/);
    expect(JSON.stringify(client.getQueryCache().getAll().map(query => query.queryKey))).not.toContain("secret prompt");
    expect(JSON.stringify(localStorage)).not.toMatch(/private-data-id|secret|confirm/);
    expect(JSON.stringify(sessionStorage)).not.toMatch(/private-data-id|secret|confirm/);
  });

  it("never commits an address holding a prompt, token IDs or consent, on arrival, a later move or a recorded reply", async () => {
    const privateData = { trained_on: { dataset_id: "private-data-id", dataset_name: "Private notebook", dataset_private: true } };
    const secret = "&text=secret+prompt&ids=3,7&confirm_private=true";
    const { router } = setup(`${route}&step=0${secret}`, [run({ config: privateData })]);
    // Every address the router commits, from its first: the screen never renders under one holding private text.
    const committed: string[] = router.state.initialized ? [router.state.location.search] : [];
    router.subscribe(state => { if (state.initialized) committed.push(state.location.search); });
    expect(await screen.findByRole("checkbox", { name: "Use this private model" })).not.toBeChecked();
    expect(router.state.location.search).toBe(`?run=${id}&step=0`);
    await act(() => router.navigate(`/microscope?run=${id}&step=3${secret}`));
    await waitFor(() => expect(router.state.location.search).toBe(`?run=${id}&step=3`));
    await act(() => router.navigate(`/microscope?reply=${"a".repeat(32)}${secret}`));
    await waitFor(() => expect(router.state.location.search).toBe(`?reply=${"a".repeat(32)}`));
    expect(committed.length).toBeGreaterThan(0);
    expect(committed.filter(search => /secret|ids|confirm/.test(search))).toEqual([]);
  });

  it("honours a server privacy refusal after the run header changed", async () => {
    const answers: Array<ReturnType<typeof body>> = [];
    const user = userEvent.setup();
    setup(`${route}&step=0`, [run()], init => {
      const request = body(init);
      answers.push(request);
      return request.confirm_private ? { body: saved(0) } : refusal("private_training_data", "Use requires consent", 403);
    });
    expect(await screen.findByRole("checkbox", { name: "Use this private model" })).not.toBeChecked();
    expect(screen.getByRole("checkbox", { name: "Use this private model" }))
      .toHaveAccessibleDescription(/this run uses private training data.*weights trained on it may retain/);
    expect(answers).toEqual([{ step: 0, confirm_private: false }]);
    await user.click(screen.getByRole("checkbox", { name: "Use this private model" }));
    expect(await screen.findByRole("heading", { name: "Before training — saved step 0" })).toBeVisible();
    expect(answers.at(-1)).toEqual({ step: 0, confirm_private: true });
  });

  it("carries the pinned revision through a private refusal and explicit consent", async () => {
    const user = userEvent.setup();
    const calls: Array<ReturnType<typeof body>> = [];
    const replacement = { ...saved(0), revision: "f".repeat(64) };
    setup(`${route}&step=0`, [run()], init => {
      const request = body(init);
      calls.push(request);
      if (calls.length === 1) return { body: saved(0) };
      if (!request.confirm_private) return refusal("private_training_data", "Use requires consent", 403);
      if (request.expected_revision) return refusal("checkpoint_changed", "The saved file changed.");
      return { body: replacement };
    });

    await screen.findByRole("heading", { name: "Before training — saved step 0" });
    await user.click(screen.getByRole("button", { name: "Verify saved state again" }));
    const choice = await screen.findByRole("checkbox", { name: "Use this private model" });
    expect(choice).not.toBeChecked();
    expect(screen.queryByRole("region", { name: "Saved model state" })).not.toBeInTheDocument();
    await user.click(choice);
    await waitFor(() => expect(calls).toHaveLength(3));
    expect(calls.at(-1)).toEqual({ step: 0, confirm_private: true, expected_revision: revision(0) });
    expect(await screen.findByText("The saved file changed.")).toBeVisible();
    expect(screen.queryByRole("region", { name: "Saved model state" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Reopen step 0" }));
    expect(await screen.findByRole("heading", { name: "Before training — saved step 0" })).toBeVisible();
    expect(calls.at(-1)).toEqual({ step: 0, confirm_private: true });
  });

  it("describes private training at run scope when inspecting the saved starting weights", async () => {
    const user = userEvent.setup();
    setup(`${route}&step=0&compare=3`, [run({
      config: { trained_on: { dataset_id: "private-data", dataset_name: "Private notebook", dataset_private: true } },
    })]);

    const choice = await screen.findByRole("checkbox", { name: "Use this private model" });
    expect(choice).toHaveAccessibleDescription(/This run uses the private dataset “Private notebook”.*weights trained on it may retain/);
    expect(screen.queryByRole("region", { name: "Saved model state" })).not.toBeInTheDocument();
    await user.click(choice);
    expect(await screen.findByRole("heading", { name: "Before training — saved step 0" })).toBeVisible();
    expect(await screen.findByRole("table", { name: "Saved state comparison" })).toBeVisible();
  });

  it("removes the primary manifest if its comparison reports a new consent requirement", async () => {
    setup(`${route}&step=0&compare=3`, [run()], init => {
      const { step } = body(init);
      return step === 0 ? { body: saved(0) } : refusal("private_training_data", "Use requires consent", 403);
    });
    expect(await screen.findByRole("checkbox", { name: "Use this private model" })).not.toBeChecked();
    expect(screen.queryByRole("region", { name: "Saved model state" })).not.toBeInTheDocument();
    expect(screen.queryByText("Raw manifest for step 0")).not.toBeInTheDocument();
  });

  it("loads A and B in series and discloses original JSON without rounding an exact seed", async () => {
    const first = pending();
    const calls: number[] = [];
    const raw = JSON.stringify(saved(0)).replace('"seed":1', '"seed":4611686018427387903');
    setup(`${route}&step=0&compare=3`, [run()], init => {
      expect(init?.cache).toBe("no-store");
      const { step } = body(init);
      calls.push(step);
      return step === 0 ? first.reply : { body: saved(step) };
    });
    expect(await screen.findByText(/Checking selected saved step/)).toBeVisible();
    await waitFor(() => expect(calls).toEqual([0]));
    await act(() => first.resolve({ text: raw, headers: { "Content-Type": "application/json" } }));
    const table = await screen.findByRole("table", { name: "Saved state comparison" });
    expect(within(table).getByText("120,003 bytes")).toBeVisible();
    expect(within(table).getAllByText("27,132", { selector: "td" })).toHaveLength(2);
    expect(calls).toEqual([0, 3]);
    await userEvent.click(screen.getByText("Raw manifest for step 0"));
    expect(screen.getByText(raw, { selector: "pre" })).toBeVisible();
  });

  it("aborts a delayed old response and never displays it under a new selection", async () => {
    const old = pending();
    let previous: AbortSignal | null | undefined;
    const user = userEvent.setup();
    setup(`${route}&step=0`, [run()], init => {
      const { step } = body(init);
      if (step !== 0) return { body: saved(step) };
      previous = init?.signal;
      return old.reply;
    });
    await waitFor(() => expect(previous).toBeDefined());
    await user.selectOptions(primary(), "3");
    expect(await screen.findByRole("heading", { name: "Saved step 3" })).toBeVisible();
    expect(previous?.aborted).toBe(true);
    await act(() => old.resolve({ body: saved(0) }));
    expect(screen.queryByRole("heading", { name: "Before training — saved step 0" })).not.toBeInTheDocument();
    expect(within(summary()).getByText("120,003 bytes")).toBeVisible();
  });

  it("reopens a private selected save only when asked after an earlier read keeps it busy past the retries", async () => {
    const held = pending();
    const calls: Array<ReturnType<typeof body>> = [];
    let firstSignal: AbortSignal | null | undefined;
    let reading = true;
    const user = userEvent.setup();
    setup(`${route}&step=0`, [run({ config: {
      trained_on: { dataset_id: "authored-data", dataset_private: true },
    } })], init => {
      const request = body(init);
      calls.push(request);
      if (request.step === 0) {
        firstSignal = init?.signal;
        return held.reply;
      }
      return reading ? refusal("model_state_busy", "Another inspection is in progress.") : { body: saved(3) };
    });
    const consent = await screen.findByRole("checkbox", { name: "Use this private model" });
    expect(calls).toEqual([]);
    await user.click(consent);
    await waitFor(() => expect(calls).toEqual([{ step: 0, confirm_private: true }]));
    vi.useFakeTimers();
    try {
      fireEvent.change(primary(), { target: { value: "3" } });
      await flush(BUSY_WAIT_MS);
    } finally {
      vi.useRealTimers();
    }
    const retry = screen.getByRole("button", { name: "Try selected save again" });
    expect(firstSignal?.aborted).toBe(true);
    expect(consent).toBeChecked();
    expect(calls).toEqual([{ step: 0, confirm_private: true }, ...Array(BUSY_READS).fill({ step: 3, confirm_private: true })]);
    expect(screen.queryByRole("region", { name: "Saved model state" })).not.toBeInTheDocument();

    reading = false;
    await act(() => held.resolve({ body: saved(0) }));
    expect(calls).toHaveLength(1 + BUSY_READS);
    retry.focus();
    await user.keyboard("{Enter}");
    expect(await screen.findByRole("heading", { name: "Saved step 3" })).toBeVisible();
    expect(calls).toEqual([
      { step: 0, confirm_private: true }, ...Array(BUSY_READS + 1).fill({ step: 3, confirm_private: true }),
    ]);
    expect(screen.queryByRole("heading", { name: "Before training — saved step 0" })).not.toBeInTheDocument();
  });

  it("pins on refresh, retries busy a bounded number of times per action and requires reopening stale evidence", async () => {
    const calls: Array<ReturnType<typeof body>> = [];
    const user = userEvent.setup();
    const changedAt = 2 + BUSY_READS;
    setup(`${route}&step=0`, [run()], init => {
      calls.push(body(init));
      if (calls.length > 1 && calls.length < changedAt) return refusal("model_state_busy", "Another inspection is in progress.");
      if (calls.length === changedAt) return refusal("checkpoint_changed", "The saved file changed.");
      return { body: { ...saved(0), ...(calls.length > changedAt ? { revision: "f".repeat(64) } : {}) } };
    });
    await screen.findByRole("heading", { name: "Before training — saved step 0" });
    vi.useFakeTimers();
    try {
      fireEvent.click(screen.getByRole("button", { name: "Verify saved state again" }));
      await flush(BUSY_WAIT_MS);
    } finally {
      vi.useRealTimers();
    }
    expect(screen.getByText("Another inspection is in progress.")).toBeVisible();
    expect(calls).toHaveLength(1 + BUSY_READS);
    await user.click(screen.getByRole("button", { name: "Try selected save again" }));
    expect(await screen.findByText("The saved file changed.")).toBeVisible();
    expect(calls.slice(1).map(call => call.expected_revision)).toEqual(Array(BUSY_READS + 1).fill(revision(0)));
    expect(screen.queryByRole("region", { name: "Saved model state" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Reopen step 0" }));
    expect(await screen.findByRole("heading", { name: "Before training — saved step 0" })).toBeVisible();
    expect(calls.at(-1)).toEqual({ step: 0, confirm_private: false });
  });

  describe("when an earlier read still holds the server's one inspection slot", () => {
    const busy = () => refusal("model_state_busy", "Another inspection is in progress.");
    /** Step 3's read holds the slot until `held` resolves, as the server does after a browser cancels it. */
    function slot(answer: (step: number, taken: boolean) => Route | undefined) {
      const held = pending();
      const calls: number[] = [];
      let taken = false;
      setup(`${route}&step=0`, [run()], init => {
        const { step } = body(init);
        calls.push(step);
        if (step === 3 && calls.filter(value => value === 3).length === 1) {
          taken = true;
          return held.reply.then(reply => { taken = false; return reply; });
        }
        return answer(step, taken) ?? { body: saved(step) };
      });
      return { calls, release: () => held.resolve({ body: saved(3) }) };
    }

    afterEach(() => {
      vi.useRealTimers();
    });

    it("waits for the earlier read and then shows the newest step without being asked", async () => {
      const { calls, release } = slot((step, taken) => step === 6 && taken ? busy() : undefined);
      await screen.findByRole("heading", { name: "Before training — saved step 0" });
      vi.useFakeTimers();
      fireEvent.change(primary(), { target: { value: "3" } });
      await flush();
      fireEvent.change(primary(), { target: { value: "6" } });
      await flush();
      expect(calls).toEqual([0, 3, 6]);
      expect(screen.getByText("Waiting for an earlier saved model read to finish…")).toBeVisible();
      expect(screen.queryByRole("region", { name: "Saved model state" })).not.toBeInTheDocument();
      expect(screen.queryByRole("button", { name: "Try selected save again" })).not.toBeInTheDocument();
      release();
      await flush(BUSY_RETRY_DELAYS_MS[0]);
      expect(screen.getByRole("heading", { name: "Finished model — saved step 6" })).toBeVisible();
      expect(screen.queryByText(/Waiting for an earlier saved model read/)).not.toBeInTheDocument();
      expect(screen.queryByText("Another inspection is in progress.")).not.toBeInTheDocument();
      await flush(BUSY_WAIT_MS);
      expect(calls).toEqual([0, 3, 6, 6]);
    });

    it("shows the busy refusal and its retry button once the bounded retries are spent", async () => {
      const { calls, release } = slot((step, taken) => step === 6 && taken ? busy() : undefined);
      await screen.findByRole("heading", { name: "Before training — saved step 0" });
      vi.useFakeTimers();
      fireEvent.change(primary(), { target: { value: "3" } });
      await flush();
      fireEvent.change(primary(), { target: { value: "6" } });
      await flush(BUSY_WAIT_MS);
      expect(screen.getByText("Another inspection is in progress.")).toBeVisible();
      expect(screen.queryByText(/Waiting for an earlier saved model read/)).not.toBeInTheDocument();
      const retry = screen.getByRole("button", { name: "Try selected save again" });
      expect(calls).toEqual([0, 3, ...Array(BUSY_READS).fill(6)]);
      await flush(60_000);
      expect(calls).toHaveLength(2 + BUSY_READS);
      release();
      fireEvent.click(retry);
      await flush();
      expect(screen.getByRole("heading", { name: "Finished model — saved step 6" })).toBeVisible();
    });

    it("never retries a selection the person has already left", async () => {
      const { calls } = slot((step, taken) => step === 6 && taken ? busy() : undefined);
      await screen.findByRole("heading", { name: "Before training — saved step 0" });
      vi.useFakeTimers();
      fireEvent.change(primary(), { target: { value: "3" } });
      await flush();
      fireEvent.change(primary(), { target: { value: "6" } });
      await flush();
      expect(calls).toEqual([0, 3, 6]);
      fireEvent.change(primary(), { target: { value: "0" } });
      await flush();
      expect(screen.getByRole("heading", { name: "Before training — saved step 0" })).toBeVisible();
      await flush(BUSY_WAIT_MS * 2);
      expect(calls).toEqual([0, 3, 6, 0]);
      expect(screen.getByRole("heading", { name: "Before training — saved step 0" })).toBeVisible();
      expect(screen.queryByText("Another inspection is in progress.")).not.toBeInTheDocument();
    });
  });

  it("keeps one selection's retry budget and back-off when a callback changes identity mid-wait", async () => {
    vi.useFakeTimers();
    try {
      const reads: number[] = [];
      fakeFetch({ [endpoint]: () => {
        reads.push(Date.now());
        return refusal("model_state_busy", "Another inspection is in progress.");
      } });
      const pins = new Map<string, string>();
      const props = (onPrivateRefusal: (value: boolean) => void) => ({
        runId: id, step: 6, confirmPrivate: false, pins, onPrivateRefusal, entry: "entry", catalogueFormats: "",
      });
      const { rerender, result } = renderHook(useSavedObservations, { initialProps: props(() => {}) });
      await flush();
      expect(reads).toHaveLength(1);
      // Each new identity lands part-way through a pause; the selection is the same.
      for (let change = 0; change < 12; change += 1) {
        const before = reads.length;
        rerender(props(() => {}));
        await flush();
        expect(reads).toHaveLength(before);
        await flush(150);
      }
      await flush(BUSY_WAIT_MS * 2);
      expect(reads).toHaveLength(BUSY_READS);
      reads.slice(1).forEach((at, index) => expect(at - (reads[index] ?? 0)).toBeGreaterThanOrEqual(BUSY_RETRY_DELAYS_MS[index] ?? 0));
      expect(result.current.progress?.primary).toHaveProperty("error.code", "model_state_busy");
      act(() => result.current.verifyAgain());
      await flush();
      expect(reads).toHaveLength(BUSY_READS + 1);
    } finally {
      vi.useRealTimers();
    }
  });

  it("shows a deleted comparison as a failure without moving the verified primary", async () => {
    const user = userEvent.setup();
    setup(`${route}&step=0`, [run()], init => body(init).step === 3
      ? refusal("checkpoint_not_found", "The selected saved file is missing.", 404) : { body: saved(0) });
    await screen.findByRole("heading", { name: "Before training — saved step 0" });
    await user.selectOptions(secondary(), "3");
    expect(await screen.findByText("The selected saved file is missing.")).toBeVisible();
    expect(primary()).toHaveValue("0");
    expect(secondary()).toHaveValue("3");
    expect(within(summary()).getByText("120,000 bytes")).toBeVisible();
    expect(screen.queryByRole("table", { name: "Saved state comparison" })).not.toBeInTheDocument();
  });

  it("clears an unavailable comparison when only the primary save remains", async () => {
    const user = userEvent.setup();
    const { router } = setup(`${route}&step=0&compare=3`, [run({ checkpoints: [0], steps_available: [0] })]);

    expect(await screen.findByRole("heading", { name: "Requested comparison unavailable" })).toBeVisible();
    await screen.findByRole("heading", { name: "Before training — saved step 0" });
    expect(secondary()).toHaveValue("3");
    expect(secondary()).toBeEnabled();
    await user.selectOptions(secondary(), "");
    expect(router.state.location.search).toBe(`?run=${id}&step=0`);
    expect(screen.queryByRole("heading", { name: "Requested comparison unavailable" })).not.toBeInTheDocument();
    expect(within(summary()).getByText("120,000 bytes")).toBeVisible();
  });

  it("withholds saved tensors for a deleted comparison until it is explicitly cleared", async () => {
    const user = userEvent.setup();
    const tensor = {
      name: "ln_f.weight", shape: [1], dtype: "float32", elements: 1, payload_bytes: 4,
      aliases: [], role: "Final layer normalisation scale",
    };
    const { router, fetch } = setup(`${route}&step=0&compare=3&view=tensors`,
      [run({ checkpoints: [0], snapshots: [], steps_available: [0] })], undefined, {
        "POST /api/model-tensors/catalogue": { body: {
          manifest: saved(0), tensors: [tensor], optimiser: { status: "empty", states: [] },
        } },
        "POST /api/model-tensors/window": { body: {
          name: tensor.name, tensor, axes: ["index"], array: "weight", scope: "parameter_window", order: "row-major",
          window: { row: 0, column: 0, rows: 1, columns: 1 },
          primary: {
            source: { run_id: id, step: 0, revision: revision(0), format: "checkpoint" },
            values: [1], optimiser_step: null,
            statistics: { scope: "full_tensor", minimum: 1, maximum: 1, mean: 1,
              population_stddev: 0, finite: 1, nonfinite: 0, histogram: { edges: [1, 1], counts: [1] } },
          },
          comparison: null, difference: null,
        } },
      });
    const tensorRequests = () => fetch.mock.calls.filter(([url]) => String(url).startsWith("/api/model-tensors/"));

    expect(await screen.findByRole("heading", { name: "Requested comparison unavailable" })).toBeVisible();
    expect(within(await screen.findByRole("region", { name: "Saved model state" })).getByText("120,000 bytes")).toBeVisible();
    expect(secondary()).toHaveValue("3");
    expect(screen.queryByRole("region", { name: "Saved tensors" })).not.toBeInTheDocument();
    expect(tensorRequests()).toHaveLength(0);

    await user.selectOptions(secondary(), "");
    expect(router.state.location.search).toBe(`?run=${id}&step=0&view=tensors`);
    await user.click(await screen.findByRole("button", { name: "Show values" }));
    expect(await screen.findByRole("button", { name: "Download window" })).toBeVisible();
    expect(tensorRequests().map(([url]) => url)).toEqual(["/api/model-tensors/catalogue", "/api/model-tensors/window"]);

    await act(() => router.navigate(-1));
    expect(secondary()).toHaveValue("3");
    expect(within(summary()).getByText("120,000 bytes")).toBeVisible();
    expect(screen.queryByRole("region", { name: "Saved tensors" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Download window" })).not.toBeInTheDocument();
    expect(tensorRequests()).toHaveLength(2);
  });

  it("shows one beginner lesson at a time and moves between stages by keyboard", async () => {
    setup(`${route}&step=0`, [run()]);
    const text = await screen.findByRole("tab", { name: "Saved text" });
    expect(screen.getAllByRole("tab")).toHaveLength(9);
    expect(screen.getAllByRole("tabpanel")).toHaveLength(1);
    text.focus();
    await userEvent.keyboard("{ArrowRight}");
    expect(screen.getByRole("tab", { name: "Tokeniser" })).toHaveFocus();
    const lesson = screen.getByRole("tabpanel", { name: "Tokeniser" });
    expect(lesson).toBeVisible();
    expect(within(lesson).getByText("Why it matters")).toBeVisible();
    expect(within(lesson).getByText(/A fixed vocabulary gives the network/)).toBeVisible();
    expect(within(lesson).getByText(/The entry may have changed/)).toBeVisible();
    expect(await screen.findByRole("link", { name: "Open tokeniser catalogue entry" })).toHaveAttribute("href", "/tokenisers/authored-tokeniser");
  });

  it("names the recorded training text on the Saved text stage, from the run's own record", async () => {
    setup(`${route}&step=0`, [run({ config: { trained_on: { dataset_id: "authored-data", dataset_name: "Radio notes", dataset_private: false,
      text_sha256: { train: "a".repeat(64), val: "b".repeat(64) }, cleaning: [{ name: "strip", options: {} }, { name: "nfc", options: {} }],
      sampling: "epochs" } } })]);
    const lesson = await screen.findByRole("tabpanel", { name: "Saved text" });
    expect(await within(lesson).findByText(/Trained on Radio notes/)).toHaveTextContent(
      "Trained on Radio notes, made with 2 cleaning steps. The run recorded a fingerprint of its training and validation text, and drew its windows in passes over sequences that do not overlap, in a shuffled order.");
    expect(within(lesson).getByRole("link", { name: "Read the text in its dataset" })).toHaveAttribute("href", "/datasets/authored-data");
  });

  it("keeps the verified save while moving between stages, so quick key presses never meet a busy read", async () => {
    // The server holds one inspection at a time. A stage is a view of the same verified
    // save, so changing stage must not read the save again: a second read sent while the
    // first is still running would be refused as busy and hide the saved evidence.
    const { fetch, router } = setup(`${route}&step=0`, [run()], init => {
      const request = body(init);
      return reads().length > 1 ? refusal("model_state_busy", "Another inspection is in progress.") : { body: saved(request.step) };
    });
    const reads = () => fetch.mock.calls.filter(([url]) => String(url).endsWith("/model-state"));
    const text = await screen.findByRole("tab", { name: "Saved text" });
    await screen.findByRole("heading", { name: "Before training — saved step 0" });
    expect(reads()).toHaveLength(1);
    text.focus();
    await userEvent.keyboard("{ArrowRight}{ArrowRight}{ArrowRight}");
    expect(screen.getByRole("tab", { name: "Embeddings" })).toHaveFocus();
    const lesson = screen.getByRole("tabpanel", { name: "Embeddings" });
    expect(await within(lesson).findByText(/^The token table has 29 rows with 16 values each\./)).toBeVisible();
    expect(router.state.location.search).toContain("panel=embeddings");
    await act(() => router.navigate(-1));
    expect(screen.getByRole("tabpanel", { name: "Token IDs" })).toBeVisible();
    expect(within(screen.getByRole("tabpanel")).getByText(/^There are 29 possible IDs/)).toBeVisible();
    expect(screen.queryByText("Another inspection is in progress.")).not.toBeInTheDocument();
    expect(reads()).toHaveLength(1);
  });
});

describe("the saved token frequencies stage link", () => {
  const name = "Explore saved token frequencies";
  const stage = () => screen.getByRole("tabpanel", { name: "Tokeniser" });

  it("waits for both saved steps and supports exact keyboard navigation without starting a count", async () => {
    const user = userEvent.setup();
    const compare = pending();
    const { router, fetch } = setup(`${route}&step=0&compare=3&panel=tokeniser`, [run()], init =>
      body(init).step === 0 ? { body: saved(0) } : compare.reply);
    expect(await screen.findByText(/Checking comparison step/)).toBeVisible();
    expect(within(stage()).queryByRole("link", { name })).not.toBeInTheDocument();
    await act(() => compare.resolve({ body: saved(3) }));
    const link = await within(stage()).findByRole("link", { name });
    expect(link).toHaveAttribute("href", `${route}&step=0&compare=3&panel=tokeniser&view=token-frequencies`);
    link.focus();
    await user.keyboard("{Enter}");
    expect(await screen.findByRole("button", { name: "Count tokens" })).toBeVisible();
    expect(router.state.location.search).toBe(`?run=${id}&step=0&compare=3&panel=tokeniser&view=token-frequencies`);
    expect(fetch.mock.calls.some(([url]) => String(url).includes("/model-token-frequencies/"))).toBe(false);
  });

  it.each([["8", "Requested comparison unavailable"], ["3", "Could not verify comparison step 3"]])(
    "withholds the link for an unavailable or unverified comparison step %s",
    async (comparison, heading) => {
      setup(`${route}&step=0&compare=${comparison}&panel=tokeniser`, [run()], init =>
        body(init).step === 0 ? { body: saved(0) } : refusal("checkpoint_changed", "The saved file changed."));
      expect(await screen.findByRole("heading", { name: heading })).toBeVisible();
      expect(within(stage()).queryByRole("link", { name })).not.toBeInTheDocument();
    },
  );

  it("shows the link only while confirmed private access is active", async () => {
    const user = userEvent.setup();
    setup(`${route}&step=0&panel=tokeniser`, [run({
      config: { trained_on: { dataset_id: "private-data", dataset_private: true } },
    })]);
    const consent = await screen.findByRole("checkbox", { name: "Use this private model" });
    expect(within(stage()).queryByRole("link", { name })).not.toBeInTheDocument();
    await user.click(consent);
    expect(await within(stage()).findByRole("link", { name })).toBeVisible();
    await user.click(consent);
    expect(within(stage()).queryByRole("link", { name })).not.toBeInTheDocument();
  });
});

describe("the architecture route", () => {
  it("offers the architecture link from verified model stages and retains the exact steps", async () => {
    const user = userEvent.setup();
    setup(`${route}&step=0&compare=3&panel=layers`, [run()], undefined, {
      "POST /api/model-tensors/catalogue": { status: 503, body: { error: { code: "inspection_busy", message: "Still waiting for the catalogue." } } },
    });
    const stage = await screen.findByRole("tabpanel", { name: "Transformer layers" });
    const open = await within(stage).findByRole("link", { name: "Inspect this architecture" });
    expect(open).toHaveAttribute("href", `${route}&step=0&compare=3&panel=layers&view=architecture`);
    await user.click(open);
    expect(await screen.findByRole("link", { name: "Architecture", current: "page" })).toBeVisible();
    expect(await screen.findByRole("heading", { name: "Model architecture" })).toBeVisible();
    expect(await screen.findByText("Still waiting for the catalogue.")).toBeVisible();
  });

  it("does not mount an architecture panel when the requested comparison disappeared", async () => {
    const { fetch } = setup(`${route}&step=0&compare=8&view=architecture`, [run()]);
    expect(await screen.findByRole("heading", { name: "Requested comparison unavailable" })).toBeVisible();
    await screen.findByRole("region", { name: "Saved model state" });
    expect(screen.queryByRole("heading", { name: "Model architecture" })).not.toBeInTheDocument();
    expect(fetch.mock.calls.some(([url]) => String(url).includes("/model-tensors/"))).toBe(false);
  });

  it.each(["unknown.weight", "blocks.12.attn.qkv.weight"])(
    "keeps the requested array %s through verified catalogue lookup",
    async tensorName => {
      const catalogue = catalogueFixture();
      catalogue.manifest.revision = revision(0);
      const search = `?run=${id}&step=0&view=tensors&tensor=${tensorName}`;
      const { router, fetch } = setup(`/microscope${search}`, [run()], undefined, {
        "POST /api/model-tensors/catalogue": { body: catalogue },
      });
      expect(await screen.findByRole("heading", { name: "Requested tensor unavailable" })).toBeVisible();
      expect(router.state.location.search).toBe(search);
      expect(screen.queryByRole("combobox", { name: "Tensor" })).not.toBeInTheDocument();
      expect(fetch.mock.calls.filter(([url]) => String(url).startsWith("/api/model-tensors/")).map(([url]) => url))
        .toEqual(["/api/model-tensors/catalogue"]);
    },
  );
});

it("loads the targets workspace only after its saved state is verified", async () => {
  const requested = pending();
  const { fetch } = setup(`${route}&step=0&view=targets&tensor=head.weight`, [run()], () => requested.reply);
  expect(await screen.findByRole("link", { name: "Training data and targets", current: "page" }))
    .toHaveAttribute("href", `${route}&step=0&view=targets`);
  expect(screen.queryByRole("heading", { name: "Training data and targets" })).not.toBeInTheDocument();
  await act(() => requested.resolve({ body: saved(0) }));
  expect(await screen.findByRole("heading", { name: "Training data and targets" })).toBeVisible();
  expect(fetch.mock.calls.filter(([url]) => String(url).startsWith("/api/model-tensors/"))).toHaveLength(0);
});

it("keeps an embedding row pinned when the tensor catalogue reports a stale revision", async () => {
  const user = userEvent.setup();
  const projection = "/api/model-projections";
  const ticket = "z".repeat(32);
  const source = { run_id: id, step: 0, revision: revision(0), format: "checkpoint" };
  const spread = { total: 1, shown: 1, fraction: 1 };
  const receipt = {
    method: "fixed_reference_pca_v1", tensor: "tok_emb.weight", reference: source, shape: [2, 2],
    tokeniser: { id, type: "char", sha256: "a".repeat(64) },
    pieces: [{ id: 0, text: "�", kind: "unknown" }, { id: 1, text: "a", kind: "piece" }],
    basis: { mean: [0, 0], axes: [[1, 0]], rank: 1, eigenvalue_threshold: 0, tied_blocks: [] },
    frames: [{ source, coordinates: [[0, 0, 0], [1, 0, 0]], spread_2d: spread, spread_3d: spread }],
    radius_2d: 1, radius_3d: 1,
  };
  let reopen = false;
  const { router, fetch } = setup(`${route}&step=0&view=embeddings`, [run()], init => ({
    body: { ...saved(body(init).step), revision: reopen ? "f".repeat(64) : revision(0) },
  }), {
    [`POST ${projection}/start`]: { status: 202, body: { ticket, phase: "queued" } },
    [`POST ${projection}/status`]: { body: { ticket, phase: "ready", expires_in_ms: 120_000, receipt } },
    [`POST ${projection}/verify`]: { body: { sources: [source], expires_in_ms: 119_000 } },
    [`POST ${projection}/token`]: { body: { token_id: 1, tensor: "tok_emb.weight", frames: [{
      source, row: [1, 0], norm: 1, cosine_defined: true, vocabulary: 2, candidates: 1,
      scored: 0, undefined: 1, returned: 0, neighbours: [],
    }] } },
    [`POST ${projection}/cancel`]: { body: { ticket, phase: "cancelled" } },
    "POST /api/model-tensors/catalogue": refusal("checkpoint_changed", "The selected file was replaced."),
  });

  await user.click(await screen.findByRole("button", { name: "Analyse saved embeddings" }));
  await user.click(await screen.findByRole("button", { name: "Select token ID 1, a" }));
  await user.click(await screen.findByRole("button", { name: "Open saved tensor row 1 at step 0" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("The selected file was replaced.");
  expect(router.state.location.search).toBe(`?run=${id}&step=0&format=checkpoint&view=tensors&tensor=tok_emb.weight`);
  const sent = fetch.mock.calls.find(([path]) => path === "/api/model-tensors/catalogue");
  expect(JSON.parse(String(sent?.[1]?.body)).primary).toEqual({
    run_id: id, step: 0, format: "checkpoint", expected_revision: revision(0), confirm_private: false,
  });

  reopen = true;
  await user.click(screen.getByRole("button", { name: "Reopen step 0" }));
  expect(await screen.findByRole("heading", { name: "Requested tensor row unavailable" })).toBeVisible();
  expect(screen.queryByRole("button", { name: "Show values" })).toBeNull();
  expect(fetch.mock.calls.filter(([path]) => path === "/api/model-tensors/catalogue")).toHaveLength(1);
});

describe("the prompt observation route", () => {
  it("waits for both verified saves and opens attention without starting a calculation", async () => {
    const user = userEvent.setup();
    const compare = pending();
    const { router, fetch } = setup(`${route}&step=0&compare=3&panel=layers`, [run()], init =>
      body(init).step === 0 ? { body: saved(0) } : compare.reply);
    const stage = await screen.findByRole("tabpanel", { name: "Transformer layers" });
    expect(await screen.findByText(/Checking comparison step/)).toBeVisible();
    expect(within(stage).queryByRole("link", { name: "Follow attention for your text" })).not.toBeInTheDocument();
    await act(() => compare.resolve({ body: saved(3) }));
    const link = await within(stage).findByRole("link", { name: "Follow attention for your text" });
    expect(link).toHaveAttribute("href", `${route}&step=0&compare=3&panel=layers&view=prompt`);
    link.focus();
    await user.keyboard("{Enter}");
    expect(await screen.findByRole("heading", { name: "Follow an actual prediction" })).toBeVisible();
    expect(screen.getByRole("combobox", { name: "What to inspect" })).toHaveValue("attention");
    expect(router.state.location.search).toContain("step=0&compare=3");
    expect(fetch.mock.calls.some(([url]) => String(url).includes("/model-prompt/"))).toBe(false);
  });

  it("withholds the prompt form for a missing requested comparison", async () => {
    const user = userEvent.setup();
    const { fetch } = setup(`${route}&step=0&compare=8&view=prompt`, [run()]);
    expect(await screen.findByRole("heading", { name: "Requested comparison unavailable" })).toBeVisible();
    expect(screen.queryByRole("button", { name: "Follow the input" })).not.toBeInTheDocument();
    await user.selectOptions(secondary(), "");
    expect(await screen.findByRole("button", { name: "Follow the input" })).toBeVisible();
    expect(fetch.mock.calls.some(([url]) => String(url).includes("/model-prompt/"))).toBe(false);
  });
});

it("keeps the training measurements panel behind both verified saves", async () => {
  const comparison = pending();
  const endpoint = `/api/runs/${id}/metrics`;
  const { router, fetch } = setup(`${route}&step=0&compare=3&view=metrics`, [run()], init =>
    body(init).step === 0 ? { body: saved(0) } : comparison.reply, {
    [endpoint]: { body: { steps: [], evals: [] } },
  });
  expect(await screen.findByText(/Checking comparison step/)).toBeVisible();
  expect(screen.queryByRole("heading", { name: "Training measurements" })).not.toBeInTheDocument();
  expect(fetch.mock.calls.some(([url]) => url === endpoint)).toBe(false);
  await act(() => comparison.resolve({ body: saved(3) }));
  expect(await screen.findByRole("heading", { name: "Training measurements" })).toBeVisible();
  expect(await screen.findByRole("heading", { name: "Compared saved step 3" })).toBeVisible();
  expect(router.state.location.search).toBe(`?run=${id}&step=0&compare=3&view=metrics`);
});

it("keeps the initially pinned final revision when playback wraps through earlier saves", async () => {
  const user = userEvent.setup();
  const requests: ReturnType<typeof body>[] = [];
  let replaced = false;
  const stamp = "b".repeat(64);
  setup(`${route}&step=6&compare=3`, [run()], init => {
    const request = body(init);
    requests.push(request);
    const current = request.step === 6 && replaced ? "a".repeat(64) : revision(request.step);
    return request.expected_revision && request.expected_revision !== current
      ? refusal("checkpoint_changed", "The pinned saved file changed.")
      : { body: { ...saved(request.step), revision: current } };
  }, { [`POST /api/runs/${id}/model-frames`]: {
    body: { run_id: id, frames: [0, 3, 6].map(step => ({ step, format: step === 3 ? "snapshot" : "checkpoint", stamp })) },
  } });

  await screen.findByRole("heading", { name: "Finished model — saved step 6" });
  await screen.findByRole("table", { name: "Saved state comparison" });
  replaced = true;
  await user.click(screen.getByRole("button", { name: "Play saved steps" }));
  await waitFor(() => expect(requests.filter(request => request.step === 6)).toHaveLength(2), { timeout: 4800 });
  expect(requests.at(-1)).toMatchObject({ step: 6, expected_revision: revision(6), expected_frame: stamp });
  expect(requests.find(request => request.step === 3 && request.expected_frame))
    .toMatchObject({ step: 3, expected_revision: revision(3), expected_frame: stamp });
  expect(await screen.findByText("The pinned saved file changed.")).toBeVisible();
  expect(screen.queryByRole("heading", { name: "Finished model — saved step 6" })).toBeNull();
}, 7500);

async function privatePromptInput() {
  const user = userEvent.setup();
  setup(`${route}&step=0&view=prompt`, [run({
    config: { trained_on: { dataset_private: true, dataset_id: "private", dataset_name: "Authored private notes" } },
  })]);
  await user.click(await screen.findByRole("checkbox", { name: "Use this private model" }));
  return screen.findByRole("textbox", { name: "Text for the model" });
}

it("erases an overdue mounted private draft when a control changes before its queued expiry", async () => {
  const input = await privatePromptInput();
  vi.useFakeTimers();
  try {
    const start = Date.now();
    fireEvent.change(input, { target: { value: "Private old prompt" } });
    vi.setSystemTime(start + 16 * 60_000);
    fireEvent.change(screen.getByRole("combobox", { name: "What to inspect" }), { target: { value: "attention" } });
    expect(screen.getByRole("textbox", { name: "Text for the model" })).toHaveValue("");
    expect(screen.getByText(/The retained prompt has expired/)).toBeVisible();
    await act(async () => { await vi.advanceTimersByTimeAsync(16 * 60_000); });
    expect(screen.getByRole("textbox", { name: "Text for the model" })).toHaveValue("");
  } finally {
    vi.useRealTimers();
  }
});

it("keeps a deliberate newer private input when the old deadline passes", async () => {
  const input = await privatePromptInput();
  vi.useFakeTimers();
  try {
    const start = Date.now();
    fireEvent.change(input, { target: { value: "Private old prompt" } });
    await act(async () => { await vi.advanceTimersByTimeAsync(14 * 60_000); });
    fireEvent.change(input, { target: { value: "Fresh private input" } });
    vi.setSystemTime(start + 16 * 60_000);
    await act(async () => { await vi.advanceTimersByTimeAsync(60_000); });
    expect(screen.getByRole("textbox", { name: "Text for the model" })).toHaveValue("Fresh private input");
    await act(async () => { await vi.advanceTimersByTimeAsync(15 * 60_000); });
    expect(screen.getByRole("textbox", { name: "Text for the model" })).toHaveValue("");
  } finally {
    vi.useRealTimers();
  }
});

it("retains a private prompt across panels at the same verified revision and discards it on consent withdrawal", async () => {
  const user = userEvent.setup();
  const input = await privatePromptInput();
  fireEvent.change(input, { target: { value: "Remember only in this tab" } });
  await user.click(screen.getByRole("link", { name: "Model stages" }));
  await user.click(screen.getByRole("link", { name: "Prompt inspector" }));
  expect(await screen.findByRole("textbox", { name: "Text for the model" })).toHaveValue("Remember only in this tab");
  await user.click(screen.getByRole("checkbox", { name: "Use this private model" }));
  await user.click(screen.getByRole("checkbox", { name: "Use this private model" }));
  expect(await screen.findByRole("textbox", { name: "Text for the model" })).toHaveValue("");
});

it("shows the configured output shape and next consumer for a verified stage", async () => {
  setup(`${route}&step=0&panel=layers`, [run()]);
  const table = await screen.findByRole("table", { name: "Layer stack connections" });
  expect(table).toHaveTextContent("Next use");
  expect(table).toHaveTextContent("Vocabulary scores");
  expect(table).toHaveTextContent(/per position/);
});

it("reopens the selected query and key without a second calculation, then clears them when the primary is replaced", async () => {
  const user = userEvent.setup();
  const pieces = ["a", "b"].map((text, id) => ({ text, id, kind: "piece", bytes_hex: null }));
  let replaced = false;
  const { fetch } = setup(`${route}&step=0&panel=layers&view=prompt`, [run()], init => {
    if (replaced && body(init).expected_revision === revision(0)) return refusal("checkpoint_changed", "Saved revision replaced");
    return { body: { ...saved(0), revision: replaced ? "f".repeat(64) : revision(0) } };
  }, {
    "POST /api/model-prompt/observe": { body: {
      version: 1, mode: "cpu_eval_uncached", dtype: "float32", input: { kind: "text", ids: [0, 1], pieces,
        first: 0, total: 2, position: 1, absolute_position: 1, inspector_crop: 0 },
      primary: { source: saved(0), embedding: { token: [2], position: null, combined: [2] }, evidence: {
        kind: "attention", layer: 0, head: 0, weights: [[1, 0], [0.25, 0.75]], visible_counts: [1, 2], row_sums: [1, 1],
      } }, comparison: null, candidates: null,
    } },
  });
  fireEvent.change(await screen.findByRole("textbox", { name: "Text for the model" }), { target: { value: "ab" } });
  await user.click(screen.getByRole("button", { name: "Follow the input" }));
  const keyButton = await screen.findByRole("button", { name: /Key position 0:.*weight 0.25/ });
  await user.click(screen.getByRole("button",{name:"Learn"}));
  expect(screen.getByText(/First token-row coordinate:/)).toHaveTextContent("First token-row coordinate: 2. First combined coordinate: 2.");
  expect(fetch.mock.calls.filter(([url])=>String(url).includes("model-prompt/observe"))).toHaveLength(1);
  await user.click(screen.getByRole("button",{name:"Inspect"}));
  expect(screen.getByRole("table", { name: "Layer stack connections" })).toHaveTextContent("2 retained positions");
  await user.click(keyButton);
  await user.click(screen.getByRole("link", { name: "Model stages" }));
  await user.click(screen.getByRole("link", { name: "Prompt inspector" }));
  expect(await screen.findByRole("button", { name: /Key position 0:.*weight 0.25/ })).toHaveAttribute("aria-pressed", "true");
  expect(fetch.mock.calls.filter(([url]) => String(url).includes("model-prompt/observe"))).toHaveLength(1);
  await user.click(screen.getByRole("checkbox", { name: /If the input is longer/ }));
  expect(screen.getByRole("table", { name: "Layer stack connections" })).not.toHaveTextContent("2 retained positions");
  await user.click(screen.getByRole("button", { name: "Follow the input" }));
  await screen.findByRole("table", { name: "Saved step attention percentages" });
  expect(screen.getByRole("table", { name: "Layer stack connections" })).toHaveTextContent("2 retained positions");
  replaced = true;
  await user.click(screen.getByRole("link", { name: "Model stages" }));
  await user.click(await screen.findByRole("button", { name: "Reopen step 0" }));
  await user.click(screen.getByRole("link", { name: "Prompt inspector" }));
  expect(await screen.findByRole("textbox", { name: "Text for the model" })).toHaveValue("");
  expect(screen.queryByRole("table", { name: "Saved step attention percentages" })).toBeNull();
  expect(fetch.mock.calls.filter(([url]) => String(url).includes("model-prompt/observe"))).toHaveLength(2);
});

it("expires the tensor coordinates without reading the catalogue or a numerical window again", async () => {
  const catalogue = catalogueFixture();
  const { fetch } = setup(`${route}&step=0&view=tensors`, [run()], undefined, {
    "POST /api/model-tensors/catalogue": { body: { ...catalogue, manifest: { ...catalogue.manifest, ...saved(0) } } },
  });
  const row = await screen.findByRole("spinbutton", { name: "Start row" });
  vi.useFakeTimers();
  try {
    fireEvent.change(row, { target: { value: "1" } });
    expect(row).toHaveValue(1);
    const requests = () => fetch.mock.calls.filter(([url]) => String(url).includes("model-tensors/"));
    const before = requests().length;
    vi.setSystemTime(Date.now() + 16 * 60_000);
    fireEvent.change(row, { target: { value: "2" } });
    expect(screen.getByRole("spinbutton", { name: "Start row" })).toHaveValue(0);
    expect(requests()).toHaveLength(before);
  } finally {
    vi.useRealTimers();
  }
});

it.each(["timeline", "dropdown"])("carries the exact prompt through the %s without reusing or calculating the destination's evidence", async control => {
  const user = userEvent.setup();
  const requests: { input: { kind: string; ids?: number[] }; primary: { step: number } }[] = [];
  setup(`${route}&step=3&panel=layers&view=prompt`, [run()], undefined, {
    "POST /api/model-prompt/observe": init => {
      const request = JSON.parse(String(init?.body));
      requests.push(request);
      const source = saved(request.primary.step);
      const pieces = ["x", "y"].map((text, id) => ({ text, id, kind: "piece", bytes_hex: null }));
      return { body: { version: 1, mode: "cpu_eval_uncached", dtype: "float32", input: { kind: request.input.kind,
        ids: [0, 1], pieces, total: 2, first: 0, position: 1, absolute_position: 1, inspector_crop: 0 },
        primary: { source, embedding: { token: [source.step], position: null, combined: [source.step] }, evidence: {
          kind: "attention", layer: 0, head: 0, weights: [[1, 0], [0.25, 0.75]], visible_counts: [1, 2], row_sums: [1, 1],
        } }, comparison: null, candidates: null } };
    },
  });
  fireEvent.change(await screen.findByRole("textbox", { name: "Text for the model" }), { target: { value: "xy" } });
  await user.click(screen.getByRole("button", { name: "Follow the input" }));
  await screen.findByRole("table", { name: "Saved step attention percentages" });
  if (control === "timeline") await user.click(screen.getByRole("button", { name: "Previous saved step" }));
  else await user.selectOptions(screen.getByRole("combobox", { name: "Saved step" }), "0");
  await screen.findByRole("heading", { name: "Before training — saved step 0" });
  expect(await screen.findByRole("textbox", { name: "Text for the model" })).toHaveValue("xy");
  expect(screen.queryByRole("table", { name: "Saved step attention percentages" })).toBeNull();
  expect(requests).toHaveLength(1);
  await user.click(screen.getByRole("button", { name: "Follow the input" }));
  await screen.findByRole("table", { name: "Saved step attention percentages" });
  expect(requests[1]).toMatchObject({ primary: { step: 0, expected_revision: revision(0) }, input: {
    kind: "ids", ids: [0, 1], tokeniser_sha256: saved(0).tokeniser.sha256, supplied_window: { first: 0, total: 2 },
  } });
});

it("keeps the typed prompt and its retained IDs when a comparison is chosen and cleared", async () => {
  const user = userEvent.setup();
  const requests: { input: { kind: string; ids?: number[] }; comparison?: { step: number } | null }[] = [];
  setup(`${route}&step=3&view=prompt`, [run()], undefined, {
    "POST /api/model-prompt/observe": init => {
      const request = JSON.parse(String(init?.body));
      requests.push(request);
      const source = saved(request.primary.step);
      const pieces = ["x", "y"].map((text, id) => ({ text, id, kind: "piece", bytes_hex: null }));
      return { body: { version: 1, mode: "cpu_eval_uncached", dtype: "float32", input: { kind: request.input.kind,
        ids: [0, 1], pieces, total: 2, first: 0, position: 1, absolute_position: 1, inspector_crop: 0 },
        primary: { source, embedding: { token: [source.step], position: null, combined: [source.step] }, evidence: {
          kind: "attention", layer: 0, head: 0, weights: [[1, 0], [0.25, 0.75]], visible_counts: [1, 2], row_sums: [1, 1],
        } }, comparison: null, candidates: null } };
    },
  });
  const what = await screen.findByRole("combobox", { name: "What to inspect" });
  await user.selectOptions(what, "attention");
  fireEvent.change(screen.getByRole("textbox", { name: "Text for the model" }), { target: { value: "xy" } });
  await user.click(screen.getByRole("button", { name: "Follow the input" }));
  await screen.findByRole("table", { name: "Saved step attention percentages" });
  await user.selectOptions(screen.getByRole("combobox", { name: "Compare with" }), "0");
  await waitFor(() => expect(screen.getByRole("textbox", { name: "Text for the model" })).toHaveValue("xy"));
  expect(requests).toHaveLength(1);
  await user.click(screen.getByRole("button", { name: "Follow the input" }));
  await waitFor(() => expect(requests).toHaveLength(2));
  expect(requests[1]).toMatchObject({ input: { kind: "ids", ids: [0, 1] } });
  await user.selectOptions(screen.getByRole("combobox", { name: "Compare with" }), "");
  await waitFor(() => expect(screen.getByRole("textbox", { name: "Text for the model" })).toHaveValue("xy"));
});

it("drops a timeline input when the destination has a different frozen vocabulary", async () => {
  const user = userEvent.setup();
  const { fetch } = setup(`${route}&step=3&view=prompt`, [run()], init => {
    const manifest = saved(body(init).step);
    if (manifest.step === 0) manifest.tokeniser.sha256 = "d".repeat(64);
    return { body: manifest };
  });
  fireEvent.change(await screen.findByRole("textbox", { name: "Text for the model" }), { target: { value: "Original text" } });
  await user.click(screen.getByRole("button", { name: "Previous saved step" }));
  await screen.findByRole("heading", { name: "Before training — saved step 0" });
  expect(await screen.findByRole("textbox", { name: "Text for the model" })).toHaveValue("");
  expect(fetch.mock.calls.filter(([url]) => String(url).includes("/model-prompt/"))).toHaveLength(0);
});

it("presents the same verified save in all reading modes without another model-state request", async () => {
  const user = userEvent.setup();
  const {fetch} = setup(`${route}&step=3`,[run()]);
  await screen.findByRole("heading",{name:/saved step 3/i});
  expect(screen.getByRole("figure",{name:"From a token to numbers the network can use"})).toHaveTextContent("16 numbers");
  const count = () => fetch.mock.calls.filter(([,init])=>init?.method==="POST").length;
  const before=count();
  for (const name of ["Explore","Inspect"]) await user.click(screen.getByRole("button",{name}));
  expect(screen.getByRole("heading",{name:"Which save this is"})).toBeVisible();
  expect(screen.getByText("Exact saved identity")).toBeVisible();
  expect(screen.getByText(/checkpoint revision|snapshot revision/)).not.toBeVisible();
  await user.click(screen.getByRole("button",{name:"Learn"}));
  expect(count()).toBe(before);
  expect(screen.getByRole("link",{name:/open a verified training example/i})).toHaveAttribute("href",`/learn/follow?run=${id}&step=3&format=snapshot`);
});

describe("the reading mode in the address", () => {
  const modeOf = (router: ReturnType<typeof setup>["router"]) => new URLSearchParams(router.state.location.search).get("mode");
  const pressed = (name: string) => screen.getByRole("button", { name, pressed: true });

  it("writes the mode beside the stage, sends no request on switching, and keeps the stage and focus", async () => {
    const user = userEvent.setup();
    const { router, fetch } = setup(`${route}&step=3&panel=embeddings`, [run()]);
    await screen.findByRole("heading", { name: /saved step 3/i });
    const reads = fetch.mock.calls.length;
    await user.click(screen.getByRole("button", { name: "Explore" }));
    await waitFor(() => expect(modeOf(router)).toBe("explore"));
    expect(new URLSearchParams(router.state.location.search).get("panel")).toBe("embeddings");
    expect(screen.getByRole("heading", { name: "Embeddings in this model" })).toBeVisible();
    expect(pressed("Explore")).toHaveFocus();
    await user.click(screen.getByRole("button", { name: "Inspect" }));
    await waitFor(() => expect(modeOf(router)).toBe("inspect"));
    expect(pressed("Inspect")).toHaveFocus();
    await user.click(screen.getByRole("button", { name: "Learn" }));
    // Learn is what a stage opens in, so the address leaves it out, as an older link does.
    await waitFor(() => expect(modeOf(router)).toBeNull());
    expect(pressed("Learn")).toHaveFocus();
    expect(screen.getByRole("tab", { name: "Embeddings" })).toHaveAttribute("aria-selected", "true");
    expect(fetch.mock.calls.length).toBe(reads);
    // A mode switch replaces this history entry rather than adding one, as the Tiny laboratory's does.
    expect(router.state.historyAction).toBe("REPLACE");
  });

  it("reopens the mode the address names, and an unknown one as the view's own", async () => {
    const { router, fetch } = setup(`${route}&step=3&panel=loss&mode=explore`, [run()]);
    expect(await screen.findByRole("heading", { name: "Loss in this model" })).toBeVisible();
    expect(pressed("Explore")).toBeVisible();
    expect(fetch.mock.calls.filter(([url]) => String(url).endsWith("/model-state"))).toHaveLength(1);
    expect(modeOf(router)).toBe("explore");
    const second = setup(`${route}&step=3&mode=sideways`, [run()]);
    await waitFor(() => expect(modeOf(second.router)).toBeNull());
    // The address settles before the second screen has drawn its mode buttons.
    await waitFor(() => expect(screen.getAllByRole("button", { name: "Learn", pressed: true }).at(-1)).toBeVisible());
  });

  it("opens a view in Inspect, as before, whatever mode the stages were read in", async () => {
    const user = userEvent.setup();
    const { router } = setup(`${route}&step=3&mode=explore`, [run()]);
    await screen.findByRole("heading", { name: /in this model/ });
    await user.click(within(screen.getByRole("navigation", { name: "Microscope views" })).getByRole("link", { name: "Training measurements" }));
    await waitFor(() => expect(new URLSearchParams(router.state.location.search).get("view")).toBe("metrics"));
    expect(modeOf(router)).toBeNull();
    expect(await screen.findByRole("button", { name: "Inspect", pressed: true })).toBeVisible();
  });

  it("keeps a view's chosen mode in the address and leaves the view's panel in place", async () => {
    const user = userEvent.setup();
    const { router, fetch } = setup(`${route}&step=3&view=metrics`, [run()]);
    expect(await screen.findByRole("button", { name: "Inspect", pressed: true })).toBeVisible();
    const reads = fetch.mock.calls.length;
    await user.click(screen.getByRole("button", { name: "Learn" }));
    await waitFor(() => expect(modeOf(router)).toBe("learn"));
    expect(new URLSearchParams(router.state.location.search).get("view")).toBe("metrics");
    await user.click(screen.getByRole("button", { name: "Inspect" }));
    await waitFor(() => expect(modeOf(router)).toBeNull());
    expect(fetch.mock.calls.length).toBe(reads);
  });

  it("moves focus to the architecture map that Show the saved architecture map reveals, and keeps Inspect in the address", async () => {
    const user = userEvent.setup();
    const { router } = setup(`${route}&step=3&view=architecture&mode=explore`, [run()], undefined,
      { [`POST /api/runs/${id}/model-state/catalogue`]: { body: catalogueFixture() } });
    const show = await screen.findByRole("button", { name: "Show the saved architecture map" });
    await user.click(show);
    await waitFor(() => expect(modeOf(router)).toBeNull());
    await waitFor(() => expect(document.activeElement).toHaveAttribute("data-shown-view", "architecture"));
    expect(document.activeElement).toBeVisible();
  });

  it("shows loading, error and empty states whatever mode the address names", async () => {
    const reply = pending();
    setup(`${route}&step=3&mode=inspect`, [run()], () => reply.reply);
    expect(await screen.findByText(/Checking selected saved step/)).toBeVisible();
    expect(screen.queryByRole("group", { name: "How to read this model" })).toBeNull();
    await act(() => reply.resolve(refusal("checkpoint_changed", "Saved revision replaced")));
    expect(await screen.findByText(/Saved revision replaced/)).toBeVisible();
    expect(screen.queryByRole("group", { name: "How to read this model" })).toBeNull();
  });

  it("shows the empty state with a mode in the address and no runs", async () => {
    setup("/microscope?mode=explore", []);
    expect(await screen.findByRole("heading", { name: "No saved model yet" })).toBeVisible();
  });
});

describe("Learn leads through the stages in order", () => {
  it("moves to the next and previous stage, keeps it in the address, keeps focus and sends no request", async () => {
    const user = userEvent.setup();
    const { router, fetch } = setup(`${route}&step=3`, [run()]);
    await screen.findByRole("heading", { name: /saved step 3/i });
    const reads = fetch.mock.calls.length;
    const reading = screen.getByRole("navigation", { name: "Stages in order" });
    expect(reading).toHaveTextContent("Stage 1 of 9: Saved text");
    const back = within(reading).getByRole("button", { name: "Previous stage" });
    expect(back).toHaveAttribute("aria-disabled", "true");
    await user.click(back);
    expect(new URLSearchParams(router.state.location.search).get("panel")).toBeNull();
    const next = within(reading).getByRole("button", { name: "Next stage: Tokeniser" });
    await user.click(next);
    await waitFor(() => expect(new URLSearchParams(router.state.location.search).get("panel")).toBe("tokeniser"));
    expect(reading).toHaveTextContent("Stage 2 of 9: Tokeniser");
    expect(within(reading).getByRole("button", { name: "Next stage: Token IDs" })).toHaveFocus();
    await user.keyboard("{Enter}");
    await waitFor(() => expect(new URLSearchParams(router.state.location.search).get("panel")).toBe("ids"));
    await user.click(within(reading).getByRole("button", { name: "Previous stage: Tokeniser" }));
    await waitFor(() => expect(new URLSearchParams(router.state.location.search).get("panel")).toBe("tokeniser"));
    expect(within(reading).getByRole("button", { name: "Previous stage: Saved text" })).toHaveFocus();
    expect(fetch.mock.calls.length).toBe(reads);
  });

  it("is in Learn only", async () => {
    const user = userEvent.setup();
    setup(`${route}&step=3`, [run()]);
    await screen.findByRole("navigation", { name: "Stages in order" });
    await user.click(screen.getByRole("button", { name: "Explore" }));
    expect(screen.queryByRole("navigation", { name: "Stages in order" })).toBeNull();
  });
});

it("keeps playing an explicitly pinned snapshot when a full save also occupies that step", async () => {
  const user = userEvent.setup();
  const requests: Array<ReturnType<typeof body> & { format?: string }> = [];
  const stamp = "b".repeat(64);
  setup(`${route}&step=0`, [run({ checkpoints: [0, 3, 6] })], init => {
    const request = body(init);
    requests.push(request);
    return { body: saved(request.step) };
  }, { [`POST /api/runs/${id}/model-frames`]: {
    body: { run_id: id, frames: [0, 3, 6].map(step => ({ step, format: step === 3 ? "snapshot" : "checkpoint", stamp })) },
  } });
  const play = await screen.findByRole("button", { name: "Play saved steps" });
  await waitFor(() => expect(play).toBeEnabled());
  await user.click(play);
  // Playback holds each save on screen for FRAME_MS before it reads the next, so the default
  // one-second wait left a tenth of a second for the read itself.
  await waitFor(() => expect(requests.some(request => request.step === 3 && request.format === "snapshot")).toBe(true),
    { timeout: FRAME_MS + 2500 });
  expect(await screen.findByRole("heading", { name: "Finished model — saved step 6" }, { timeout: 4300 })).toBeVisible();
}, 6000);

it("pauses playback when the person chooses another stage, so the stage they read holds still", async () => {
  const reads: number[] = [];
  setup(`${route}&step=0`, [run()], init => {
    reads.push(body(init).step);
    return { body: saved(body(init).step) };
  }, { [`POST /api/runs/${id}/model-frames`]: {
    body: { run_id: id, frames: [0, 3, 6].map(step => ({ step, format: step === 3 ? "snapshot" : "checkpoint", stamp: "b".repeat(64) })) },
  } });
  const play = await screen.findByRole("button", { name: "Play saved steps" });
  await waitFor(() => expect(play).toBeEnabled());
  vi.useFakeTimers();
  try {
    fireEvent.click(play);
    await flush();
    expect(screen.getByRole("button", { name: "Pause playback" })).toBeVisible();
    fireEvent.click(screen.getByRole("tab", { name: "Token IDs" }));
    await flush();
    expect(screen.getByRole("tab", { name: "Token IDs" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("button", { name: "Play saved steps" })).toBeVisible();
    const shown = reads.length;
    await flush(2_500);
    expect(reads).toHaveLength(shown);
    expect(screen.getByRole("tab", { name: "Token IDs" })).toHaveAttribute("aria-selected", "true");
  } finally {
    vi.useRealTimers();
  }
});

it("protects the two exact saved formats only after a deliberate action", async () => {
  const focus = vi.spyOn(document, "hasFocus").mockReturnValue(true);
  const user = userEvent.setup();
  const observe = `POST /api/runs/${id}/model-state/protection-receipt`;
  const acquire = "POST /api/saved-source-protection/acquire";
  const { fetch } = setup(`${route}&step=0&compare=3`, [run()], undefined, {
    "/api/system": { body: { device: "cpu", devices: ["cpu"], saved_source_protection: true } },
    [observe]: init => ({ body: { receipt: String(body(init).step + 1).repeat(32), expires_in_ms: 30000 } }),
    [acquire]: { body: { lease: "k".repeat(32), expires_in_ms: 90000 } },
    "POST /api/saved-source-protection/release": { body: { released: true } },
  });
  const protect = await screen.findByRole("button", { name: "Protect these saved steps" });
  expectEveryControlExplained();
  expect(fetch.mock.calls.some(([url]) => String(url).includes("protection"))).toBe(false);
  await user.click(protect);
  expect(await screen.findByText("2 saved steps protected while this tab is active.")).toBeVisible();
  const requests = fetch.mock.calls.filter(([url]) => String(url).endsWith("protection-receipt")).map(([, init]) => JSON.parse(String(init?.body)));
  expect(requests).toEqual([
    { tab: expect.stringMatching(/^[A-Za-z0-9_-]{32}$/), step: 0, format: "checkpoint", expected_revision: revision(0), confirm_private: false },
    { tab: requests[0].tab, step: 3, format: "snapshot", expected_revision: revision(3), confirm_private: false },
  ]);
  await user.click(screen.getByRole("button", { name: "Release protection" }));
  expect(screen.queryByText("2 saved steps protected while this tab is active.")).toBeNull();
  expect(fetch.mock.calls.some(([url]) => String(url).endsWith("protection/release"))).toBe(true);
  focus.mockRestore();
});
