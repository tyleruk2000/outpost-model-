import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import userEvent from "@testing-library/user-event";
import { Link, Route, Routes, useNavigate } from "react-router";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { LayerStat, RunEvalRow, RunInfo, RunMetrics, RunStepRow, TokeniserInfo } from "../../api/types";
import { eventSources, fakeEventSource, fakeFetch, type Routes as FakeRoutes } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { RunsScreen } from "./RunsScreen";

const RUN_ID = "123456789abc";

function run(overrides: Partial<RunInfo> = {}): RunInfo {
  return {
    id: RUN_ID,
    kind: "gpt",
    config: {
      dataset_id: "dddddddddddd",
      tokeniser_id: "cccccccccccc",
      n_layer: 2,
      n_head: 2,
      n_embd: 64,
      block_size: 64,
      steps: 500,
      grad_clip: 1,
      eval_interval: 2,
      checkpoint_interval: 250,
      sample_prompt: "\n",
    },
    status: "running",
    step: 2,
    total_steps: 500,
    error: null,
    created_at: "2026-11-28T12:00:00+00:00",
    checkpoints: [],
    last_train_loss: 3.8,
    last_val_loss: 3.9,
    ...overrides,
  };
}

const tokeniser: TokeniserInfo = {
  id: "cccccccccccc",
  type: "char",
  dataset_id: "dddddddddddd",
  vocab_size: 96,
  status: "ready",
  created_at: "2026-11-28T11:00:00+00:00",
  error: null,
};

function step(n: number, loss = 4.5 - n * 0.1): RunStepRow {
  return { type: "run.step", run_id: RUN_ID, step: n, loss, lr: 0.003 * Math.min(1, n / 50), grad_norm: 1.5, tokens_per_s: 20_000 };
}

function layer(name: string): LayerStat {
  return {
    name,
    weight_norm: 1.2,
    grad_norm: 0.05,
    weight_hist: { min: -0.1, max: 0.1, counts: [1, 4, 9, 4, 1] },
    grad_hist: { min: -0.01, max: 0.01, counts: [0, 2, 12, 2, 0] },
  };
}

function evalRow(n: number, sample: string): RunEvalRow {
  return {
    type: "run.eval",
    run_id: RUN_ID,
    step: n,
    train_loss: 4 - n * 0.1,
    val_loss: 4.1 - n * 0.1,
    sample,
    layers: [layer("tok_emb.weight"), layer("pos_emb.weight"), layer("blocks.0.attn.qkv.weight"), layer("ln_f.bias")],
  };
}

const metrics: RunMetrics = { steps: [step(1), step(2)], evals: [evalRow(2, "xq#z!w")] };

const excerpts: FakeRoutes = Object.fromEntries(
  ["training_step", "loss", "lr_schedule", "evaluate", "hardware_sample", "get_batch"].map((name) => [
    `/api/source/${name}`,
    { body: { name, file: "server/modellab/training/loop.py", start_line: 1, code: `# ${name}` } },
  ]),
);

function routes(overrides: FakeRoutes = {}): FakeRoutes {
  return {
    ...excerpts,
    "/api/runs": { body: [run()] },
    [`/api/runs/${RUN_ID}`]: { body: run() },
    [`/api/runs/${RUN_ID}/metrics`]: { body: metrics },
    [`/api/runs/${RUN_ID}/hardware`]: { body: [] },
    "/api/tokenisers/cccccccccccc": { body: tokeniser },
    ...overrides,
  };
}

function renderAt(path: string) {
  return renderWithApp(
    <Routes>
      <Route path="/runs/*" element={<RunsScreen />} />
    </Routes>,
    { path },
  );
}

const never = () => new Promise<Response>(() => undefined);

describe("Runs list", () => {
  beforeEach(() => {
    fakeEventSource();
  });

  it("says it is loading", () => {
    fakeFetch(routes({ "/api/runs": never }));
    renderAt("/runs");
    expect(screen.getByText("Loading runs…")).toBeInTheDocument();
  });

  it("says when there are none, and offers to train one", async () => {
    fakeFetch(routes({ "/api/runs": { body: [] } }));
    renderAt("/runs");
    expect(await screen.findByRole("heading", { name: "No runs yet" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Train a model" })).toHaveAttribute("href", "/train");
  });

  it("shows the server's error", async () => {
    fakeFetch(routes({ "/api/runs": { status: 500, body: { error: { code: "server_error", message: "Could not list runs.", hint: "Look at the log." } } } }));
    renderAt("/runs");
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Could not list runs.");
    expect(alert).toHaveTextContent("Look at the log.");
  });

  it("lists each run with its status, step of total and last validation loss, without fetching metrics", async () => {
    const fetch = fakeFetch(routes({ "/api/runs": { body: [run(), run({ id: "fedcba987654", status: "finished", last_val_loss: null })] } }));
    renderAt("/runs");
    const link = await screen.findByRole("link", { name: RUN_ID });
    expect(link).toHaveAttribute("href", `/runs/${RUN_ID}`);
    const row = link.closest("tr") as HTMLElement;
    expect(row).toHaveTextContent("Running");
    expect(row).toHaveTextContent("2 / 500");
    expect(row).toHaveTextContent("3.900");
    const other = (screen.getByRole("link", { name: "fedcba987654" }).closest("tr") as HTMLElement);
    expect(other).toHaveTextContent("none yet");
    expectEveryControlExplained();
    await expectGlossaryAtFirstUseSoon();
    const paths = fetch.mock.calls.map(([input]) => String(input));
    expect(paths.some((path) => path.includes("/metrics"))).toBe(false);
  });

  it("gives the reason for a failed run and for a run the lab stopped, but not for a stop the person asked for", async () => {
    fakeFetch(routes({ "/api/runs": { body: [
      run({ status: "failed", error: { code: "location_offline", message: "The storage location 'Second drive' is disconnected or has changed.", hint: null } }),
      run({ id: "bbbbbbbbbbbb", status: "stopped", error: { code: "disk_low", message: "Training stopped: only 4 MB is free on the saved-weights location 'Tiny drive'.", hint: null } }),
      run({ id: "cccccccccccc", status: "stopped", error: null }),
      // A failed run carried on, then stopped by the person while it waited in the queue, keeps its old error (worker.py stop).
      run({ id: "dddddddddddd", status: "stopped", error: { code: "loss_not_finite", message: "The loss became NaN at step 12.", hint: null } }),
    ] } }));
    renderAt("/runs");
    const row = (id: string) => screen.getByRole("link", { name: id }).closest("tr") as HTMLElement;
    expect(await screen.findByRole("link", { name: RUN_ID })).toBeInTheDocument();
    expect(row(RUN_ID)).toHaveTextContent("disconnected or has changed");
    expect(row("bbbbbbbbbbbb")).toHaveTextContent("Training stopped: only 4 MB is free");
    expect(row("cccccccccccc").querySelector(".run-row__error")).toBeNull();
    expect(row("dddddddddddd")).not.toHaveTextContent("The loss became NaN");
  });

  it("names what each run trained on and says when validation losses can be compared", async () => {
    const trained = run({ config: { ...run().config, trained_on: { dataset_id: "dddddddddddd", dataset_name: "Review hen story" } } });
    fakeFetch(routes({ "/api/runs": { body: [trained, run({ id: "fedcba987654", last_val_loss: null })] } }));
    renderAt("/runs");
    const row = (await screen.findByRole("link", { name: RUN_ID })).closest("tr") as HTMLElement;
    expect(row).toHaveTextContent("Trained on Review hen story");
    // A run made before the record was kept says nothing rather than guessing.
    expect(screen.getByRole("link", { name: "fedcba987654" }).closest("tr")).not.toHaveTextContent("Trained on");
    // The words are glossary links now, so the note is matched whole.
    expect(screen.getByText((_, element) => element?.tagName === "P" && /only between runs trained on the same dataset with the same tokeniser/.test(element.textContent ?? ""))).toBeInTheDocument();
    // The screen's guide line links its own first "loss" too (changed on purpose); every one goes to the entry.
    for (const link of screen.getAllByRole("link", { name: "loss" })) expect(link).toHaveAttribute("href", "/guides/glossary#loss");
    expect(screen.getByRole("link", { name: "nats" })).toHaveAttribute("href", "/guides/glossary#nat-nats");
  });

  it("names the run's dataset under its title, linked", async () => {
    fakeFetch(routes({ [`/api/runs/${RUN_ID}`]: { body: run({ config: { ...run().config, trained_on: { dataset_id: "dddddddddddd", dataset_name: "Review hen story" } } }) } }));
    renderAt(`/runs/${RUN_ID}`);
    expect(await screen.findByRole("link", { name: "Review hen story" })).toHaveAttribute("href", "/datasets/dddddddddddd");
  });

  it("marks an archived run in the list even when its archive is disconnected", async () => {
    fakeFetch(routes({ "/api/runs": { body: [run({ status: "finished", archived: true, archive_connected: false })] } }));
    renderAt("/runs");
    const row = (await screen.findByRole("link", { name: RUN_ID })).closest("tr") as HTMLElement;
    expect(row).toHaveTextContent("Archived · archive not connected");
  });

  it("keeps focus on the same run controls when switching between table and phone layouts", async () => {
    const match = Object.assign(new EventTarget(), { matches: false });
    vi.stubGlobal("matchMedia", () => match);
    const resize = (matches: boolean) => act(() => {
      match.matches = matches;
      match.dispatchEvent(new Event("change"));
    });
    fakeFetch(routes());
    renderAt("/runs");
    const desktop = await screen.findByRole("link", { name: RUN_ID });
    desktop.focus();
    resize(true);
    const mobile = screen.getByRole("link", { name: RUN_ID });
    expect(mobile.closest("li")).not.toBeNull();
    expect(mobile).toHaveFocus();
    const choose = screen.getByRole("checkbox", { name: `Compare ${RUN_ID}` });
    choose.focus();
    resize(false);
    const desktopChoose = screen.getByRole("checkbox", { name: `Compare ${RUN_ID}` });
    expect(desktopChoose.closest("tr")).not.toBeNull();
    expect(desktopChoose).toHaveFocus();
  });

  it("marks a run built with parts removed", async () => {
    const kinds = (await import("../train/fixtures/kinds.json")).default;
    const broken = run({ id: "fedcba987654", config: { ...run().config, use_mlp: false, use_position: true } });
    fakeFetch(routes({ "/api/runs": { body: [run(), broken] }, "/api/kinds": { body: kinds } }));
    renderAt("/runs");
    const row = (await screen.findByRole("link", { name: "fedcba987654" })).closest("tr") as HTMLElement;
    await waitFor(() => expect(row).toHaveTextContent("Parts removed: No MLP"));
    expect(screen.getByRole("link", { name: RUN_ID }).closest("tr")).not.toHaveTextContent("Parts removed");
  });

  it("marks a run another lab sent, by that lab's name, in the table and on a phone", async () => {
    const match = Object.assign(new EventTarget(), { matches: false });
    vi.stubGlobal("matchMedia", () => match);
    const sent = run({ id: "fedcba987654", sent_by: { name: "Office lab" } });
    fakeFetch(routes({ "/api/runs": { body: [run({ sent_by: null }), sent] } }));
    renderAt("/runs");
    const row = (await screen.findByRole("link", { name: "fedcba987654" })).closest("tr") as HTMLElement;
    expect(row).toHaveTextContent("Sent by Office lab");
    expect(screen.getByRole("link", { name: RUN_ID }).closest("tr")).not.toHaveTextContent("Sent by");
    act(() => {
      match.matches = true;
      match.dispatchEvent(new Event("change"));
    });
    const item = screen.getByRole("link", { name: "fedcba987654" }).closest("li") as HTMLElement;
    expect(item).toHaveTextContent("Sent by Office lab");
    expect(screen.getByRole("link", { name: RUN_ID }).closest("li")).not.toHaveTextContent("Sent by");
  });
});

describe("Run view", () => {
  it("returns to the saved primary and comparison steps from Training measurements", async () => {
    fakeFetch(routes({ [`/api/runs/${RUN_ID}`]: { body: run({ checkpoints: [0, 3], snapshots: [2], steps_available: [0, 2, 3] }) } }));
    renderAt(`/runs/${RUN_ID}?step=2&compare=0`);
    expect(await screen.findByRole("link", { name: "Read training measurements at saved step 2" }))
      .toHaveAttribute("href", `/microscope?run=${RUN_ID}&step=2&compare=0&view=metrics`);
  });

  it("reports a removed requested save and keeps a direct visit's latest-save default", async () => {
    fakeFetch(routes({ [`/api/runs/${RUN_ID}`]: { body: run({ checkpoints: [0, 3] }) } }));
    const { unmount } = renderAt(`/runs/${RUN_ID}?step=2&compare=0`);
    expect(await screen.findByText("The saved step requested for training measurements is unavailable.")).toBeVisible();
    expect(screen.queryByRole("link", { name: /Read training measurements at saved step/ })).not.toBeInTheDocument();
    unmount();
    renderAt(`/runs/${RUN_ID}`);
    expect(await screen.findByRole("link", { name: "Read training measurements at saved step 3" }))
      .toHaveAttribute("href", `/microscope?run=${RUN_ID}&step=3&view=metrics`);
  });
  beforeEach(() => {
    fakeEventSource();
  });

  it.each([
    ["queued", "Starting weights appear once the run saves them before its first update."],
    ["running", "Starting weights appear once the run saves them before its first update."],
    ["stopped", "This run ended with no saved starting weights."],
    ["failed", "This run ended with no saved starting weights."],
  ] as const)("describes a %s run before the starting checkpoint is available", async (status, message) => {
    fakeFetch(routes({
      [`/api/runs/${RUN_ID}`]: { body: run({ status, step: 0, config: { ...run().config, save_initial: true } }) },
      [`/api/runs/${RUN_ID}/metrics`]: { body: { steps: [], evals: [] } },
    }));
    renderAt(`/runs/${RUN_ID}`);
    const checkpoints = await screen.findByRole("region", { name: "Checkpoints" });
    expect(checkpoints).toHaveTextContent(message);
  });

  it("only teaches the encoder objective and keeps its shared measurements and saved weights", async () => {
    fakeFetch(routes({
      [`/api/runs/${RUN_ID}`]: { body: run({ kind: "embedding", status: "finished", config: {}, checkpoints: [0, 2] }) },
      [`/api/runs/${RUN_ID}/metrics`]: { body: { steps: [step(1), step(2)], evals: [] } },
    }));
    renderAt(`/runs/${RUN_ID}`);
    const teaching = await screen.findByRole("region", { name: "What you are looking at" });
    expect(within(teaching).getByRole("heading", { name: "How to read contrastive batch loss" })).toBeVisible();
    expect(teaching).toHaveTextContent(/one series/i);
    expect(teaching).not.toHaveTextContent(/next token|warm-up|writes a sample|three lines/i);
    expect(screen.getByRole("heading", { name: "Hardware" })).toBeVisible();
    expect(screen.getByRole("link", { name: "Inspect encoder at update 0" })).toBeVisible();
    expect(screen.queryByText("Practise this workflow in Terminal")).not.toBeInTheDocument();
  });

  it.each([false, true])("keeps archived charts and requires restoration for training (connected %s)", async (connected) => {
    const kinds = (await import("../train/fixtures/kinds.json")).default;
    fakeFetch(routes({ [`/api/runs/${RUN_ID}`]: { body: run({ status: "stopped", archived: true, archive_connected: connected, checkpoints: [2], snapshots: [1] }) },
      "/api/kinds": { body: kinds } }));
    renderAt(`/runs/${RUN_ID}`);
    expect(await screen.findByText(/Restore the run before continuing training/)).toBeVisible();
    expect(await screen.findByRole("region", { name: "Loss" })).toBeVisible();
    expect(screen.queryByRole("button", { name: /Continue from/ })).toBeNull();
    expect(screen.queryByRole("link", { name: /Open one step from/ })).toBeNull();
    expect(screen.queryByRole("button", { name: "Delete the snapshots" })).toBeNull();
    if (connected) {
      expect(screen.getByRole("link", { name: "Open step 2 in Explore" })).toBeVisible();
      expect(screen.getByRole("button", { name: "Delete this run" })).toBeEnabled();
    } else {
      expect(screen.queryByRole("link", { name: "Open step 2 in Explore" })).toBeNull();
      expect(screen.getByRole("button", { name: "Delete this run" })).toBeDisabled();
    }
  });

  it("says when the run was built with parts removed", async () => {
    const kinds = (await import("../train/fixtures/kinds.json")).default;
    fakeFetch(routes({ [`/api/runs/${RUN_ID}`]: { body: run({ config: { ...run().config, use_causal_mask: false, use_layer_norm: false } }) }, "/api/kinds": { body: kinds } }));
    renderAt(`/runs/${RUN_ID}`);
    expect(await screen.findByText(/Built with parts removed: No causal mask, No layer norm/)).toBeInTheDocument();
    expect(screen.getAllByText("Practise this workflow in Terminal")).toHaveLength(1);
  });

  it("says which lab sent a run here, and that it can be stopped or deleted here", async () => {
    fakeFetch(routes({ [`/api/runs/${RUN_ID}`]: { body: run({ sent_by: { name: "Office lab" } }) } }));
    renderAt(`/runs/${RUN_ID}`);
    expect(await screen.findByText(/^Sent by Office lab\. It trains in this lab like any other run, and you can stop or delete it here\.$/))
      .toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Stop" })).toBeEnabled();
  });

  it("says nothing of a sender for a run made here", async () => {
    fakeFetch(routes());
    renderAt(`/runs/${RUN_ID}`);
    await screen.findByRole("button", { name: "Stop" });
    expect(screen.queryByText(/Sent by/)).not.toBeInTheDocument();
  });

  it("says it is loading", () => {
    fakeFetch(routes({ [`/api/runs/${RUN_ID}`]: never }));
    renderAt(`/runs/${RUN_ID}`);
    expect(screen.getByText("Loading the run…")).toBeInTheDocument();
  });

  it("shows the server's error for a run that is not there", async () => {
    fakeFetch(
      routes({
        [`/api/runs/${RUN_ID}`]: {
          status: 404,
          body: { error: { code: "run_not_found", message: `There is no run with the id '${RUN_ID}'.`, hint: "Choose a run from the list, or start a new one." } },
        },
      }),
    );
    renderAt(`/runs/${RUN_ID}`);
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("There is no run with the id");
    expect(alert).toHaveTextContent("Choose a run from the list");
    expect(screen.getByRole("link", { name: "Back to every run" })).toHaveAttribute("href", "/runs");
    expect(within(alert).queryByRole("button", { name: "Try again" })).toBeNull();
  });

  it("retries a temporary run read failure and keeps the selected run", async () => {
    let reads = 0;
    fakeFetch(routes({ [`/api/runs/${RUN_ID}`]: () => ++reads === 1
      ? { status: 500, body: { error: { code: "internal_error", message: "Could not read this run." } } }
      : { body: run({ status: "finished" }) } }));
    renderAt(`/runs/${RUN_ID}`);
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Could not read this run.");
    expect(screen.queryByRole("link", { name: "Back to every run" })).toBeNull();
    await userEvent.click(within(alert).getByRole("button", { name: "Try again" }));
    await waitFor(() => expect(reads).toBe(2));
    await waitFor(() => expect(screen.queryByText("Could not read this run.")).toBeNull());
  });

  it("says when no step has been taken yet", async () => {
    fakeFetch(routes({ [`/api/runs/${RUN_ID}`]: { body: run({ step: 0 }) }, [`/api/runs/${RUN_ID}/metrics`]: { body: { steps: [], evals: [] } } }));
    renderAt(`/runs/${RUN_ID}`);
    expect(await screen.findByRole("heading", { name: "No steps yet" })).toBeInTheDocument();
  });

  it("shows the server's error when the metrics cannot be read", async () => {
    fakeFetch(routes({ [`/api/runs/${RUN_ID}/metrics`]: { status: 500, body: { error: { code: "server_error", message: "Could not read metrics.", hint: null } } } }));
    renderAt(`/runs/${RUN_ID}`);
    expect(await screen.findByText("Could not read metrics.")).toBeInTheDocument();
  });

  it("draws the loss with the baseline of a uniform guess", async () => {
    fakeFetch(routes());
    renderAt(`/runs/${RUN_ID}`);
    const chart = await screen.findByRole("figure", { name: "Loss against step" });
    expect(within(chart).getByRole("list", { name: "Latest values" })).toHaveTextContent("Update batch loss 4.3 at step 2");
    expect(within(chart).getByRole("list", { name: "Latest values" })).toHaveTextContent("Validation loss on held-back text 3.9 at step 2");
    await waitFor(() => expect(within(chart).getByText("ln 96 = 4.56")).toBeInTheDocument());
  });

  it("says what a nat is where the unit first appears, one link from the glossary", async () => {
    fakeFetch(routes());
    renderAt(`/runs/${RUN_ID}`);
    const reading = (await screen.findByText("Lower ↓ smaller prediction penalty")).nextElementSibling as HTMLElement;
    expect(reading).toHaveTextContent("in nats per token: a next token the model gave a chance p costs −ln p nats, so a chance of 1 costs 0.");
    expect(within(reading).getByRole("link", { name: "nats" })).toHaveAttribute("href", "/guides/glossary#nat-nats");
  });

  it("shows measured gradient norms without a clipping reference when the limit is zero", async () => {
    const info = run();
    fakeFetch(routes({ [`/api/runs/${RUN_ID}`]: { body: { ...info, config: { ...info.config, grad_clip: 0 } } } }));
    // The gradient norm is one tile of the run page; the address opens it.
    renderAt(`/runs/${RUN_ID}#gradient-norm`);
    const section = await screen.findByRole("region", { name: "Gradient norm" });
    const chart = within(section).getByRole("figure", { name: "Gradient norm against step" });
    expect(within(chart).getByRole("list", { name: "Latest values" })).toHaveTextContent("Gradient norm 1.5 at step 2");
    expect(chart.querySelector(".chart__reference")).toBeNull();
    expect(chart.closest(".run-chart")).toHaveTextContent("Clipping was switched off");
  });

  it("appends a live training step to the loss chart", async () => {
    fakeFetch(routes());
    renderAt(`/runs/${RUN_ID}`);
    const chart = await screen.findByRole("figure", { name: "Loss against step" });
    const lines = () => chart.querySelector('path[data-series="Update batch loss"]')?.getAttribute("d")?.split("L").length;
    expect(lines()).toBe(2);
    act(() => {
      eventSources[0]?.emit(step(3, 4.05));
      eventSources[0]?.emit({ ...step(3, 4.05), run_id: "someoneelse1" });
    });
    await waitFor(() => expect(within(chart).getByRole("list", { name: "Latest values" })).toHaveTextContent("Update batch loss 4.05 at step 3"));
    expect(lines()).toBe(3);
    // The same step heard twice is drawn once.
    act(() => eventSources[0]?.emit(step(3, 4.05)));
    await new Promise((resolve) => setTimeout(resolve, 200));
    expect(lines()).toBe(3);
  });

  it("moves the header's step with live training steps", async () => {
    fakeFetch(routes());
    renderAt(`/runs/${RUN_ID}`);
    const header = await screen.findByRole("region", { name: "Run status" });
    await waitFor(() => expect(header).toHaveTextContent("step 2 of 500"));
    act(() => eventSources[0]?.emit(step(3)));
    await waitFor(() => expect(header).toHaveTextContent("step 3 of 500"));
    expect(within(header).getByRole("progressbar")).toHaveAttribute("aria-valuenow", "3");
  });

  it("keeps the charts when a background refetch fails, and says so", async () => {
    let fail = false;
    fakeFetch(
      routes({
        [`/api/runs/${RUN_ID}/metrics`]: () =>
          fail ? { status: 500, body: { error: { code: "server_error", message: "Could not read metrics.", hint: null } } } : { body: metrics },
      }),
    );
    renderAt(`/runs/${RUN_ID}`);
    await screen.findByRole("figure", { name: "Loss against step" });
    fail = true;
    act(() => eventSources[0]?.emit({ type: "run.status", run_id: RUN_ID, status: "running", error: null }));
    expect(await screen.findByText("Could not read metrics.")).toBeInTheDocument();
    expect(screen.getByRole("figure", { name: "Loss against step" })).toBeInTheDocument();
  });

  it("uses the loss chart's keyboard and pointer selection, including a step without an evaluation", async () => {
    const snippets: unknown[] = [];
    fakeFetch(routes({
      [`/api/runs/${RUN_ID}`]: { body: run({ checkpoints: [10, 20], step: 20 }) },
      [`/api/runs/${RUN_ID}/metrics`]: { body: { steps: [step(5), step(10), step(20)], evals: [evalRow(10, "a"), evalRow(20, "b")] } },
      "POST /api/snippets/loss_curve": (init) => {
        const body = JSON.parse(String(init?.body));
        snippets.push(body);
        return { body: { name: "loss_curve", code: `print(${body.step})\n`, expects: "Prints the evaluation." } };
      },
    }));
    renderAt(`/runs/${RUN_ID}`);
    const chart = await screen.findByRole("group", { name: /Loss against step: use/ });
    const loss = within(chart.closest(".run-chart") as HTMLElement);
    await userEvent.click(loss.getByRole("button", { name: "Reproduce this in Python" }));
    await waitFor(() => expect(snippets.at(-1)).toEqual({ run_id: RUN_ID, step: 20 }));
    fireEvent.keyDown(chart, { key: "Home" });
    await waitFor(() => expect(chart.closest(".run-chart")?.querySelector("[aria-live=polite].run-chart__note")).toHaveTextContent(/step 5.*evaluation/i));
    fireEvent.keyDown(chart, { key: "ArrowRight" });
    await waitFor(() => expect(snippets.at(-1)).toEqual({ run_id: RUN_ID, step: 10 }));
    const overlay = chart.querySelector(".chart__overlay") as SVGElement;
    // Moving to the disclosure can take the pointer across the chart. Keep the intentional selection.
    fireEvent(overlay, new MouseEvent("pointermove", { bubbles: true, clientX: 600 }));
    expect(loss.getByText(/Python uses the recorded evaluation/)).toHaveTextContent("step 10");
    for (const [x, value] of [[600, 20], [190, 10]] as const) {
      const event = new MouseEvent("pointerdown", { bubbles: true, clientX: x });
      fireEvent(overlay, event);
      await waitFor(() => {
        const program = loss.getByRole("region", { name: "The program" });
        expect(program.querySelector("code")?.textContent).toBe(`print(${value})\n`);
      });
    }
  });

  it("shows recorded losses in a table and selects the same step on the chart", async () => {
    const user = userEvent.setup();
    fakeFetch(routes({
      [`/api/runs/${RUN_ID}`]: { body: run({ checkpoints: [2], steps_available: [2, 5], step: 9 }) },
      [`/api/runs/${RUN_ID}/metrics`]: { body: { steps: [step(2), step(9, 3.25)], evals: [evalRow(2, "a"), evalRow(5, "b"), evalRow(9, "c")] } },
    }));
    renderAt(`/runs/${RUN_ID}`);
    // The table and the Python check sit in the chart's reading, one action under the chart.
    await user.click(await screen.findByText(/^Read this chart/));
    const readings = within(await screen.findByRole("table", { name: "Recorded evaluations in nats per token" }));
    expect(readings.getByRole("row", { name: /Step 9/ })).toHaveTextContent(/3\.250.*3\.100.*3\.200.*Unavailable/);
    expect(readings.getByRole("row", { name: /Step 5/ })).toHaveTextContent(/Not recorded.*Snapshot/);
    const chart = await screen.findByRole("figure", { name: "Loss against step" });
    expect(readings.getByRole("button", { name: "Step 5" })).toHaveAttribute("aria-pressed", "true");
    expect(chart.querySelector(".chart__marker--selected title")).toHaveTextContent("Selected step, step 5");
    expect(screen.getByText(/Python uses the recorded evaluation at step 5/)).toBeVisible();
    const point = readings.getByRole("button", { name: "Step 2" });
    point.focus();
    await user.keyboard("{Enter}");
    expect(point).toHaveAttribute("aria-pressed", "true");
    expect(chart.querySelector(".chart__marker--selected title")).toHaveTextContent("Selected step, step 2");
    expect(screen.getByText(/Python uses the recorded evaluation at step 2/)).toBeVisible();
  });

  it.each([false, true])("links the exact loss and layer step even when saved weights are offline (%s)", async offline => {
    const user = userEvent.setup();
    const fetch = fakeFetch(routes({
      [`/api/runs/${RUN_ID}`]: { body: run({ checkpoints: [0, 4], steps_available: [0, 4], step: 4,
        archived: offline, archive_connected: !offline }) },
      [`/api/runs/${RUN_ID}/metrics`]: { body: {
        steps: [step(1), step(2), step(3), step(4)],
        evals: [evalRow(0, "a"), { ...evalRow(2, "b"), layers: [{ ...layer("blocks.0.attn.qkv.weight"), weight_norm: 4.25 }] }, evalRow(4, "c")],
      } },
    }));
    // The weights and gradients are one tile of the run page; the address opens it.
    renderAt(`/runs/${RUN_ID}#weights-and-gradients`);
    const readings = within(await screen.findByRole("table", { name: "Recorded evaluations in nats per token" }));
    const layers = within(screen.getByRole("region", { name: "Weights and gradients" }));
    const chooseTwo = readings.getByRole("button", { name: "Step 2" });
    chooseTwo.focus();
    await user.keyboard("{Enter}");
    expect(layers.getByRole("slider")).toHaveAttribute("aria-valuetext", "Step 2");
    expect(layers.getByRole("table", { name: /evaluation step 2/ })).toHaveTextContent("4.25");
    expect(layers.getByRole("img", { name: "Weights of blocks.0.attn.qkv.weight at step 2" })).toBeVisible();
    const norms = layers.getByRole("figure", { name: "Weight norm against step" });
    expect(within(norms).getByTestId("chart-readout")).toHaveTextContent(/Step 2.*Weight norm 4\.25/);
    if (offline) expect(screen.queryByText(/Python uses the recorded evaluation/)).not.toBeInTheDocument();

    const chart = screen.getByRole("group", { name: /Loss against step: use/ });
    chart.focus();
    await user.keyboard("{ArrowLeft}");
    expect(layers.getByText("No layer statistics were recorded at step 1.")).toBeVisible();
    expect(layers.queryByRole("table")).not.toBeInTheDocument();
    expect(layers.queryByRole("img", { name: /Weights of .* at step 2/ })).not.toBeInTheDocument();
    expect(chart.querySelector(".chart__marker--selected title")).toHaveTextContent("Selected step, step 1");

    await user.click(layers.getByRole("button", { name: "Read the latest recorded evaluation" }));
    expect(layers.getByRole("table", { name: /evaluation step 4/ })).toBeVisible();
    await waitFor(() => expect(layers.getByRole("slider")).toHaveFocus());
    fireEvent.change(layers.getByRole("slider"), { target: { value: "0" } });
    expect(readings.getByRole("button", { name: "Step 0" })).toHaveAttribute("aria-pressed", "true");
    expect(layers.getByRole("table", { name: /evaluation step 0/ })).toHaveTextContent("No preceding update");
    expect(fetch.mock.calls.some(([url]) => String(url).includes("/snippets/") || String(url).endsWith("/model-state"))).toBe(false);
  });

  it("keeps the same loss chart, with its focus, when the window crosses the narrow width", async () => {
    const match = Object.assign(new EventTarget(), { matches: false });
    vi.stubGlobal("matchMedia", () => match);
    const record = run({ checkpoints: [0, 3], snapshots: [2], steps_available: [0, 2, 3], step: 3 });
    fakeFetch(routes({
      [`/api/runs/${RUN_ID}`]: () => ({ body: record }),
      [`/api/runs/${RUN_ID}/metrics`]: { body: { steps: [step(1, 3.229), step(2, 3.202), step(3, 3.19)], evals: [evalRow(1, "a"), evalRow(2, "b"), evalRow(3, "c")] } },
    }));
    renderWithApp(<Routes><Route path="/runs/*" element={<RunsScreen />} /></Routes>, { path: `/runs/${RUN_ID}` });
    const loss = within(await screen.findByRole("region", { name: "Loss" }));
    const chart = loss.getByRole("group", { name: /Loss against step: use/ });
    chart.focus();
    act(() => { match.matches = true; match.dispatchEvent(new Event("change")); });
    expect(loss.getByRole("group", { name: /Loss against step: use/ })).toBe(chart);
    expect(chart).toHaveFocus();
    act(() => { match.matches = false; match.dispatchEvent(new Event("change")); });
    expect(loss.getByRole("group", { name: /Loss against step: use/ })).toBe(chart);
    expect(chart).toHaveFocus();
  });

  it("reads the real save at the chosen loss step and keeps the choice after returning", async () => {
    const user = userEvent.setup();
    let record = run({ checkpoints: [0, 3], snapshots: [2], steps_available: [0, 2, 3], step: 3 });
    fakeFetch(routes({
      [`/api/runs/${RUN_ID}`]: () => ({ body: record }),
      [`/api/runs/${RUN_ID}/metrics`]: { body: {
        steps: [step(1, 3.229), step(2, 3.202), step(3, 3.19)],
        evals: [
          evalRow(1, "a"),
          { ...evalRow(2, "b"), train_loss: 3.204, val_loss: 3.198 },
          evalRow(3, "c"),
        ],
      } },
    }));
    function DeeperReading() {
      const navigate = useNavigate();
      return <button onClick={() => navigate(-1)}>Back to run</button>;
    }
    const { client } = renderWithApp(<Routes>
      <Route path="/runs/*" element={<RunsScreen />} />
      <Route path="/microscope" element={<DeeperReading />} />
    </Routes>, { path: `/runs/${RUN_ID}` });
    const loss = within(await screen.findByRole("region", { name: "Loss" }));
    const chart = loss.getByRole("group", { name: /Loss against step: use/ });
    chart.focus();
    await user.keyboard("{Home}");
    expect(loss.getByTestId("chart-readout")).toHaveTextContent("Step 0: Selected step. No measurement");
    expect(chart.querySelectorAll(".chart__cursor circle")).toHaveLength(0);
    expect(loss.getByText("Step 0 · starting weights · checkpoint")).toBeVisible();
    expect(loss.getByRole("link", { name: "Follow a training example at step 0" }))
      .toHaveAttribute("href", `/learn/follow?run=${RUN_ID}&step=0&format=checkpoint`);

    await user.keyboard("{ArrowRight}");
    expect(loss.getByText("Step 1 · no saved weights")).toBeVisible();
    expect(loss.queryByRole("link", { name: /Open model diagram at step/ })).not.toBeInTheDocument();
    await user.keyboard("{ArrowRight}");
    expect(loss.getByTestId("chart-readout")).toHaveTextContent(
      "Update batch loss 3.202, Sampled training loss 3.204, Validation loss on held-back text 3.198");
    expect(loss.getByText("Step 2 · weights-only snapshot")).toBeVisible();
    const explore = loss.getByRole("link", { name: "Open model diagram at step 2" });
    expect(explore).toHaveAttribute("href", `/microscope?run=${RUN_ID}&step=2&format=snapshot&view=architecture`);
    await user.click(explore);
    record = { ...record, checkpoints: [0, 2, 3] };
    act(() => client.setQueryData(["runs", RUN_ID], record));
    await user.click(await screen.findByRole("button", { name: "Back to run" }));
    const returned = within(await screen.findByRole("region", { name: "Loss" }));
    expect(returned.getByTestId("chart-readout")).toHaveTextContent("Step 2: Selected step");
    expect(returned.getByRole("link", { name: "Open model diagram at step 2" }))
      .toHaveAttribute("href", `/microscope?run=${RUN_ID}&step=2&format=snapshot&view=architecture`);
    record = { ...record, snapshots: [] };
    act(() => client.setQueryData(["runs", RUN_ID], record));
    expect(await returned.findByText("Step 2 · selected snapshot unavailable")).toBeVisible();
    expect(returned.queryByRole("link", { name: "Open model diagram at step 2" })).not.toBeInTheDocument();
  });

  it("pins the current default before opening its model and restores it after a new evaluation", async () => {
    const user = userEvent.setup();
    let record = run({ snapshots: [2], steps_available: [2], step: 2 });
    let measured = metrics;
    fakeFetch(routes({
      [`/api/runs/${RUN_ID}`]: () => ({ body: record }),
      [`/api/runs/${RUN_ID}/metrics`]: () => ({ body: measured }),
    }));
    function DeeperReading() {
      const navigate = useNavigate();
      return <button onClick={() => navigate(-1)}>Back to run</button>;
    }
    const { client } = renderWithApp(<Routes>
      <Route path="/runs/*" element={<RunsScreen />} />
      <Route path="/microscope" element={<DeeperReading />} />
    </Routes>, { path: `/runs/${RUN_ID}?step=2` });
    await user.click(await screen.findByRole("link", { name: "Open model diagram at step 2" }));
    record = { ...record, checkpoints: [3], steps_available: [2, 3], step: 3 };
    measured = { steps: [...metrics.steps, step(3)], evals: [...metrics.evals, evalRow(3, "later")] };
    act(() => { client.setQueryData(["runs", RUN_ID], record); });
    await user.click(await screen.findByRole("button", { name: "Back to run" }));
    const loss = within(await screen.findByRole("region", { name: "Loss" }));
    expect(await screen.findByRole("link", { name: "Read training measurements at saved step 2" })).toBeVisible();
    expect(loss.getByRole("link", { name: "Open model diagram at step 2" }))
      .toHaveAttribute("href", `/microscope?run=${RUN_ID}&step=2&format=snapshot&view=architecture`);
  });

  it("does not substitute another loss reading for a stale saved choice", async () => {
    fakeFetch(routes({
      [`/api/runs/${RUN_ID}`]: { body: run({ checkpoints: [0, 2], steps_available: [0, 2] }) },
    }));
    renderAt(`/runs/${RUN_ID}?lossStep=99`);
    const loss = within(await screen.findByRole("region", { name: "Loss" }));
    expect(loss.getByText(/The requested loss step is unavailable/)).toBeVisible();
    expect(loss.queryByRole("link", { name: /Open model diagram at step/ })).not.toBeInTheDocument();
    const chart = loss.getByRole("group", { name: /Loss against step: use/ });
    chart.focus();
    await userEvent.keyboard("{Home}");
    expect(loss.queryByText(/The requested loss step is unavailable/)).not.toBeInTheDocument();
    expect(loss.getByRole("link", { name: "Open model diagram at step 0" })).toBeVisible();
  });

  it("does not apply one run's linked evaluation choice to another run", async () => {
    const other = "def123456789";
    fakeFetch(routes({
      [`/api/runs/${other}`]: { body: run({ id: other, checkpoints: [6], steps_available: [6], step: 6 }) },
      [`/api/runs/${other}/metrics`]: { body: { steps: [], evals: [{ ...evalRow(6, "next"), run_id: other }] } },
    }));
    renderWithApp(<><Link to={`/runs/${other}#weights-and-gradients`}>Open another run</Link>
      <Routes><Route path="/runs/*" element={<RunsScreen />} /></Routes></>, { path: `/runs/${RUN_ID}#weights-and-gradients` });
    const chart = await screen.findByRole("group", { name: /Loss against step: use/ });
    chart.focus();
    await userEvent.keyboard("{Home}");
    expect(screen.getByText("No layer statistics were recorded at step 1.")).toBeVisible();
    await userEvent.click(screen.getByRole("link", { name: "Open another run" }));
    expect(await screen.findByRole("table", { name: /evaluation step 6/ })).toBeVisible();
    expect(screen.queryByText("No layer statistics were recorded at step 1.")).not.toBeInTheDocument();
  });

  it("shows each evaluation's sample, moved through with the slider, and a new one live", async () => {
    const snippets: unknown[] = [];
    fakeFetch(routes({
      [`/api/runs/${RUN_ID}/metrics`]: { body: { ...metrics, evals: [evalRow(2, "xq#z!w"), evalRow(4, "the ho")] } },
      "POST /api/snippets/saved_sample": (init) => {
        snippets.push(JSON.parse(String(init?.body)));
        return { body: { name: "saved_sample", code: "print(1)", expects: "Prints the saved sample." } };
      },
    }));
    renderAt(`/runs/${RUN_ID}#samples`);
    const sample = await screen.findByTestId("sample-text");
    expect(sample).toHaveTextContent("the ho");
    const slider = screen.getByRole("slider", { name: "Sample at evaluation" });
    fireEvent.change(slider, { target: { value: "0" } });
    expect(sample).toHaveTextContent("xq#z!w");
    const section = within(screen.getByRole("region", { name: "Samples" }));
    await userEvent.click(section.getByRole("button", { name: "Reproduce this in Python" }));
    await waitFor(() => expect(snippets.at(-1)).toEqual({ run_id: RUN_ID, step: 2 }));
    expect(screen.getByTestId("sample-step")).toHaveTextContent("Step 2");
    // Back at the latest, the view follows new evaluations as they arrive.
    fireEvent.change(slider, { target: { value: "1" } });
    act(() => eventSources[0]?.emit(evalRow(6, "the house")));
    await waitFor(() => expect(sample).toHaveTextContent("the house"));
  });

  it("shows a chosen parameter's norms and histograms", async () => {
    const user = userEvent.setup();
    fakeFetch(routes());
    renderAt(`/runs/${RUN_ID}#weights-and-gradients`);
    const picker = await screen.findByRole("combobox", { name: "Parameter" });
    await user.selectOptions(picker, "tok_emb.weight");
    expect(screen.getByRole("img", { name: "Weights of tok_emb.weight at step 2" })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "Gradient of tok_emb.weight after clipping, update ending at step 2" })).toBeInTheDocument();
    expect(screen.getByRole("figure", { name: "Weight norm against step" })).toBeInTheDocument();
    expectEveryControlExplained();
  });

  it("lists checkpoints with links to explore and chat with each", async () => {
    fakeFetch(routes({ [`/api/runs/${RUN_ID}`]: { body: run({ checkpoints: [2] }) } }));
    renderAt(`/runs/${RUN_ID}`);
    const explore = await screen.findByRole("link", { name: "Open step 2 in Explore" });
    expect(explore).toHaveAttribute("href", `/explore?run=${RUN_ID}&step=2`);
    const chat = screen.getByRole("link", { name: "Chat with step 2" });
    expect(chat).toHaveAttribute("href", `/chat?run=${RUN_ID}&step=2`);
    // What is seen is part of what is read out (WCAG 2.5.3).
    for (const link of [explore, chat]) expect(link.textContent).toBe(link.getAttribute("aria-label") ?? link.textContent);
  });

  it("pauses a running run, and shows a refusal in place", async () => {
    const user = userEvent.setup();
    let paused = false;
    fakeFetch(
      routes({
        [`POST /api/runs/${RUN_ID}/pause`]: () => {
          paused = true;
          return {
            status: 409,
            body: { error: { code: "run_not_active", message: `The run ${RUN_ID} is not training (it is finished).`, hint: "Pause, resume and stop apply to the run that is training now." } },
          };
        },
      }),
    );
    renderAt(`/runs/${RUN_ID}`);
    await user.click(await screen.findByRole("button", { name: "Pause" }));
    expect(paused).toBe(true);
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("is not training (it is finished)");
    expect(screen.getByRole("button", { name: "Stop" })).toBeInTheDocument();
  });

  it("explains Pause, Resume and Stop only while the run can still use them", async () => {
    fakeFetch(routes({}));
    const { unmount } = renderAt(`/runs/${RUN_ID}`);
    expect(await screen.findByText(/Pause waits between updates/)).toBeInTheDocument();
    unmount();
    fakeFetch(routes({ [`/api/runs/${RUN_ID}`]: { body: run({ status: "finished" }) } }));
    renderAt(`/runs/${RUN_ID}`);
    expect(await screen.findByText(/one training attempt created on Train/)).toBeInTheDocument();
    expect(screen.queryByText(/Pause waits between updates/)).not.toBeInTheDocument();
  });

  it("says what a run's page is for and where to go next", async () => {
    fakeFetch(routes({ [`/api/runs/${RUN_ID}`]: { body: run({ status: "finished" }) } }));
    renderAt(`/runs/${RUN_ID}`);
    const purpose = await screen.findByText(/This run's record: what training measured and what it saved/);
    expect(purpose).toHaveTextContent("open one of its saves below in Explore or Chat to try the model it made");
    expect(within(purpose).getByRole("link", { name: "Runs" })).toHaveAttribute("href", "/runs");
  });

  it("hides Pause once a stop has been asked for", async () => {
    const user = userEvent.setup();
    fakeFetch(routes({ [`POST /api/runs/${RUN_ID}/stop`]: { body: run() } }));
    renderAt(`/runs/${RUN_ID}`);
    await user.click(await screen.findByRole("button", { name: "Stop" }));
    expect(await screen.findByText("Saving a checkpoint, then stopping…")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Pause" })).not.toBeInTheDocument();
  });

  it("offers Resume and Stop for a paused run", async () => {
    fakeFetch(routes({ [`/api/runs/${RUN_ID}`]: { body: run({ status: "paused" }) } }));
    renderAt(`/runs/${RUN_ID}`);
    expect(await screen.findByRole("button", { name: "Resume" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Stop" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Pause" })).not.toBeInTheDocument();
    expectEveryControlExplained();
  });

  it("offers Stop for a queued run, says its place, and takes it out of the queue", async () => {
    const user = userEvent.setup();
    let stopped = false;
    fakeFetch(routes({
      [`/api/runs/${RUN_ID}`]: { body: run({ status: "queued", step: 0, queue_position: 2 }) },
      [`POST /api/runs/${RUN_ID}/stop`]: () => { stopped = true; return { body: run({ status: "stopped", step: 0 }) }; },
    }));
    renderAt(`/runs/${RUN_ID}`);
    const header = await screen.findByRole("region", { name: "Run status" });
    expect(header).toHaveTextContent("It has not started: it is second in the queue and waits for the runs ahead of it. Stop takes it out of the queue.");
    expect(header).not.toHaveTextContent("Pause waits between updates");
    expect(screen.queryByRole("button", { name: "Pause" })).not.toBeInTheDocument();
    expectEveryControlExplained();
    await user.click(within(header).getByRole("button", { name: "Stop" }));
    expect(stopped).toBe(true);
    expect(screen.queryByText("Saving a checkpoint, then stopping…")).not.toBeInTheDocument();
  });

  it("says a failed run can carry on only once its disconnected saved weights are back", async () => {
    fakeFetch(routes({ [`/api/runs/${RUN_ID}`]: { body: run({
      status: "failed", step: 4000, checkpoints: [2000], checkpoint_location_connected: false,
      config: { ...run().config, checkpoint_location_id: "abc", checkpoint_location_name: "Second drive" },
      error: { code: "location_offline", message: "The storage location 'Second drive' is disconnected or has changed.", hint: "Reconnect the original folder at its registered path and try again." },
    }) } }));
    renderAt(`/runs/${RUN_ID}`);
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Its metrics up to then are kept below. Once Second drive is connected again it can carry on from its checkpoint at step 2,000.");
    expect(screen.queryByRole("button", { name: /Continue from step/ })).not.toBeInTheDocument();
  });

  it("says a stopped run waits for its disconnected token file before carrying on", async () => {
    fakeFetch(routes({ [`/api/runs/${RUN_ID}`]: { body: run({
      status: "stopped", step: 1500, checkpoints: [1200], token_location_connected: false,
      config: { ...run().config, token_location_name: "Fast drive" },
    }) } }));
    renderAt(`/runs/${RUN_ID}`);
    expect(await screen.findByText("Stopped at step 1,500. Once Fast drive is connected again it can carry on from its checkpoint at step 1,200; the steps after it are taken again.")).toBeInTheDocument();
  });

  it("shows a failed run's error and hint above its kept metrics, and carries it on", async () => {
    const user = userEvent.setup();
    const failed = run({
      status: "failed",
      checkpoints: [2],
      error: {
        code: "loss_not_finite",
        message: "Training broke down at step 3: the loss (nan) or the size of the gradients (inf) is no longer a finite number.",
        hint: "Lower the learning rate, or raise the warm-up steps, and start the run again.",
      },
    });
    let continued = false;
    fakeFetch(
      routes({
        [`/api/runs/${RUN_ID}`]: () => ({ body: continued ? run({ status: "running", checkpoints: [2] }) : failed }),
        [`POST /api/runs/${RUN_ID}/continue`]: () => {
          continued = true;
          return { body: run({ status: "running", checkpoints: [2] }) };
        },
      }),
    );
    renderAt(`/runs/${RUN_ID}`);
    const failure = await screen.findByRole("alert");
    expect(failure).toHaveTextContent("Training broke down at step 3");
    expect(failure).toHaveTextContent("Lower the learning rate, or raise the warm-up steps");
    expect(await screen.findByRole("figure", { name: "Loss against step" })).toBeInTheDocument();
    // The failure comes before the metrics it kept.
    expect(failure.compareDocumentPosition(screen.getByRole("figure", { name: "Loss against step" })) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    await user.click(screen.getByRole("button", { name: "Continue from step 2" }));
    expect(continued).toBe(true);
    expect(await screen.findByRole("button", { name: "Pause" })).toBeInTheDocument();
    expect(screen.queryByText("Training broke down at step 3", { exact: false })).not.toBeInTheDocument();
  });

  it("asks for the private confirmation the server reports before continuing a native fine-tuning run", async () => {
    const user = userEvent.setup();
    const message = "This model was trained on the private dataset 'notes'.";
    const stopped = run({ status: "stopped", checkpoints: [2], continue_confirmation: { code: "private_training_data", message } });
    const sent: unknown[] = [];
    fakeFetch(routes({
      [`/api/runs/${RUN_ID}`]: { body: stopped },
      [`POST /api/runs/${RUN_ID}/continue`]: (init?: RequestInit) => {
        sent.push(init?.body ? JSON.parse(String(init.body)) : null);
        return { body: run({ status: "running", checkpoints: [2] }) };
      },
    }));
    renderAt(`/runs/${RUN_ID}`);
    const carryOn = await screen.findByRole("button", { name: "Continue from step 2" });
    expect(carryOn).toBeDisabled();
    expect(screen.getByText(message)).toBeVisible();
    const box = screen.getByRole("checkbox", { name: "Confirm continuing with private training data" });
    expectEveryControlExplained();
    box.focus();
    await user.keyboard(" ");
    expect(carryOn).toBeEnabled();
    await user.click(carryOn);
    await waitFor(() => expect(sent).toEqual([{ confirm_private: true }]));
  });

  it("continues a run the server needs no confirmation for without one", async () => {
    fakeFetch(routes({ [`/api/runs/${RUN_ID}`]: { body: run({ status: "stopped", checkpoints: [2], continue_confirmation: null }) } }));
    renderAt(`/runs/${RUN_ID}`);
    expect(await screen.findByRole("button", { name: "Continue from step 2" })).toBeEnabled();
    expect(screen.queryByRole("checkbox", { name: "Confirm continuing with private training data" })).toBeNull();
  });

  it("warns that a run whose loss stopped being finite would break again if carried on", async () => {
    const failed = run({
      status: "failed",
      checkpoints: [2],
      config: { ...run().config, learning_rate: 0.05 },
      error: { code: "loss_not_finite", message: "Training broke down at step 3.", hint: "Lower the learning rate, or raise the warm-up steps, and start the run again." },
    });
    fakeFetch(routes({ [`/api/runs/${RUN_ID}`]: { body: failed } }));
    renderAt(`/runs/${RUN_ID}`);
    const note = await screen.findByText(/takes the same batches again/);
    expect(note).toHaveTextContent("most likely break down at the same step");
    const link = screen.getByRole("link", { name: "Start a new run with a tenth of the learning rate" });
    const params = new URL(link.getAttribute("href") ?? "", "http://lab").searchParams;
    expect(new URL(link.getAttribute("href") ?? "", "http://lab").pathname).toBe("/train");
    expect(params.get("learning_rate")).toBe("0.005");
    expect(params.get("n_layer")).toBe("2");
    expect(params.get("tokeniser_id")).toBe("cccccccccccc");
  });

  it("keeps the suggested learning rate within the Train form's limits", async () => {
    const failed = run({
      status: "failed",
      checkpoints: [2],
      config: { ...run().config, learning_rate: 0.00005 },
      error: { code: "loss_not_finite", message: "Training broke down at step 3.", hint: "Lower the learning rate." },
    });
    const field = { name: "learning_rate", label: "Learning rate", type: "float", default: 0.003, min: 0.00001, max: 0.1, help: "", too_low: "", too_high: "" };
    const kinds = [{ id: "gpt", name: "GPT", capabilities: ["generate"], explore_panels: [], settings: { presets: {}, fields: [field] } }];
    fakeFetch(routes({ [`/api/runs/${RUN_ID}`]: { body: failed }, "/api/kinds": { body: kinds } }));
    renderAt(`/runs/${RUN_ID}`);
    const link = await screen.findByRole("link", { name: "Start a new run with the lowest learning rate the form allows" });
    expect(new URL(link.getAttribute("href") ?? "", "http://lab").searchParams.get("learning_rate")).toBe("0.00001");
  });

  it("offers Continue for a stopped or interrupted run, but not a finished one", async () => {
    fakeFetch(routes({ [`/api/runs/${RUN_ID}`]: { body: run({ status: "interrupted", checkpoints: [] }) } }));
    const { unmount } = renderAt(`/runs/${RUN_ID}`);
    expect(await screen.findByRole("button", { name: "Start again from step 0" })).toBeInTheDocument();
    unmount();
    fakeFetch(routes({ [`/api/runs/${RUN_ID}`]: { body: run({ status: "finished", step: 500, checkpoints: [500] }) } }));
    renderAt(`/runs/${RUN_ID}`);
    await screen.findByRole("figure", { name: "Loss against step" });
    expect(screen.queryByRole("button", { name: /^Continue|^Start again/ })).not.toBeInTheDocument();
  });

  it("refetches the metrics when the run's status changes", async () => {
    let fetches = 0;
    fakeFetch(
      routes({
        [`/api/runs/${RUN_ID}/metrics`]: () => {
          fetches++;
          return { body: metrics };
        },
      }),
    );
    renderAt(`/runs/${RUN_ID}`);
    await screen.findByRole("figure", { name: "Loss against step" });
    expect(fetches).toBe(1);
    act(() => eventSources[0]?.emit({ type: "run.status", run_id: RUN_ID, status: "finished", error: null }));
    await waitFor(() => expect(fetches).toBe(2));
  });
});

it.each([{checkpoints:[]},{checkpoints:[0,1]}])('routes GPT-2 continuation through checked saved states $checkpoints', async ({checkpoints}) => {
 fakeEventSource();
 const saved=run({kind:'gpt2_lora',status:'stopped',checkpoints,config:{steps:3,gpt2_product:{effective_private:true}}});
 fakeFetch(routes({[`/api/runs/${RUN_ID}`]:{body:saved}}));
 renderAt(`/runs/${RUN_ID}`);
 expect(await screen.findByRole('link',{name:'Open GPT-2 fine-tuning'})).toHaveAttribute('href',`/train/fine-tune?origin=local&gpt2_run=${RUN_ID}`);
 expect(screen.queryByRole('button',{name:/Continue from step|Start again from step/})).not.toBeInTheDocument();
 expect(screen.getByText(/Continue requires a verified saved state and current access/)).toBeVisible();
 expect(screen.queryByText(/carrying on starts again from step 0/)).not.toBeInTheDocument();
});
