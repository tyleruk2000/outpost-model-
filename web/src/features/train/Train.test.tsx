import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes, useParams } from "react-router";
import { Layout } from "../../app/Layout";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { DatasetInfo, KindEstimate, KindInfo, RunConfig, RunInfo, SettingField, SystemInfo, TokeniserInfo } from "../../api/types";
import { eventSources, fakeEventSource, fakeFetch, type Routes as FakeRoutes } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { trainControls as controls } from "../../content/controls/train";
import kindsFixture from "./fixtures/kinds.json";
import { TrainScreen } from "./TrainScreen";
import scheduleCases from "./fixtures/schedule-preview.json";

const escapeRegExp = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

const kinds = kindsFixture as KindInfo[];
const fields = (kinds[0] as KindInfo).settings.fields;

const dataset: DatasetInfo = {
  id: "dddddddddddd",
  name: "Sample",
  source_dir: null,
  files: [{ path: "sample.txt", chars: 100 }],
  skipped: [],
  train_chars: 90_000,
  val_chars: 10_000,
  created_at: "2026-11-28T10:00:00+00:00",
  preview: "Being ready",
};
const otherDataset: DatasetInfo = { ...dataset, id: "eeeeeeeeeeee", name: "Guides" };

function tokeniser(overrides: Partial<TokeniserInfo> = {}): TokeniserInfo {
  return {
    id: "cccccccccccc",
    type: "char",
    dataset_id: dataset.id,
    vocab_size: 96,
    status: "ready",
    created_at: "2026-11-28T11:00:00+00:00",
    error: null,
    ...overrides,
  };
}

const system: SystemInfo = { network: false, machine: "lab", roots: [], version: "test", cpu_count: 4,
  memory_bytes: 1000000, free_disk_bytes: 1000000, activity: { active_run: null, queued: 0 }, device: "cpu", devices: ["cpu", "mps"], torch_version: "2.9.0", data_dir: "/tmp/data", threads: 4 };

const excerpts: FakeRoutes = {
  "/api/source/training_step": { body: { name: "training_step", file: "server/modellab/training/loop.py", start_line: 1, code: "def training_step():" } },
  "/api/source/lr_schedule": { body: { name: "lr_schedule", file: "server/modellab/training/schedule.py", start_line: 1, code: "def lr_at():" } },
  "/api/source/block": { body: { name: "block", file: "server/modellab/model/gpt.py", start_line: 1, code: "class Block:" } },
};

const VOCAB: Record<string, number> = { cccccccccccc: 96, aaaaaaaaaaaa: 70 };

/**
 * A stand-in for `POST /api/kinds/gpt/estimate`: the full GPT's parameter count (the
 * server's `GPT.parameter_count()` for these shapes), the device Auto picks for it on
 * `best`, and disk for a checkpoint of 12 bytes and a snapshot of 4 per parameter.
 */
function fakeEstimate(config: RunConfig, best: SystemInfo["device"] = "cpu"): KindEstimate {
  const { n_layer: L, n_embd: C, block_size: T, steps, checkpoint_interval, snapshot_interval } = config as { [name in "n_layer" | "n_embd" | "block_size" | "steps" | "checkpoint_interval" | "snapshot_interval"]: number };
  const V = VOCAB[String(config.tokeniser_id)] ?? 0;
  const parameters = V * C + T * C + L * (12 * C * C + 13 * C) + 2 * C;
  const laterCheckpoints = Math.ceil(steps / checkpoint_interval);
  const initialCheckpoint = config.save_initial === true ? 1 : 0;
  const checkpointBytes = (laterCheckpoints * 12 + initialCheckpoint * 4) * parameters;
  // As `gpt_kind.snapshot_count`: none where a checkpoint is saved (both multiples, and the last step).
  const gcd = (a: number, b: number): number => (b === 0 ? a : gcd(b, a % b));
  const lcm = (a: number, b: number) => (a * b) / gcd(a, b);
  const last = steps % snapshot_interval === 0 && steps % checkpoint_interval !== 0 ? 1 : 0;
  const snapshots = snapshot_interval > 0 ? Math.floor(steps / snapshot_interval) - Math.floor(steps / lcm(snapshot_interval, checkpoint_interval)) - last : 0;
  return {
    parameters,
    device: config.device !== "auto" ? (config.device as SystemInfo["device"]) : parameters < 1_000_000 ? "cpu" : best,
    disk: {
      checkpoints: laterCheckpoints + initialCheckpoint,
      snapshots,
      checkpoint_bytes: checkpointBytes,
      snapshot_bytes: snapshots * parameters * 4,
      total_bytes: checkpointBytes + snapshots * parameters * 4,
    },
  };
}

function estimateRoute(best: SystemInfo["device"] = "cpu", seen: RunConfig[] = []) {
  return (init: RequestInit | undefined) => {
    const { config } = JSON.parse(String(init?.body)) as { config: RunConfig };
    seen.push(config);
    return { body: fakeEstimate(config, best) };
  };
}

/** Any schedule preview answers with one of the server's own schedules; SchedulePreview.test.tsx checks the drawing. */
function withSchedule(table: FakeRoutes): FakeRoutes {
  return new Proxy(table, {
    get: (target, key) => typeof key === "string" && key.startsWith("/api/schedule/preview?") && !(key in target)
      ? { body: scheduleCases[0]!.preview } : target[key as string],
  });
}

function routes(overrides: FakeRoutes = {}): FakeRoutes {
  return withSchedule({
    ...excerpts,
    "/api/kinds": { body: kinds },
    "/api/datasets": { body: [dataset, otherDataset] },
    "/api/tokenisers": {
      body: [
        tokeniser(),
        tokeniser({ id: "bbbbbbbbbbbb", type: "bpe", vocab_size: 1024, status: "training" }),
        tokeniser({ id: "aaaaaaaaaaaa", dataset_id: otherDataset.id, vocab_size: 70 }),
      ],
    },
    "/api/system": { body: system },
    "/api/runs": { body: [] },
    "POST /api/kinds/gpt/estimate": estimateRoute(),
    ...overrides,
  });
}

function RunPage() {
  const { id } = useParams();
  return <p>Run page {id}</p>;
}

function renderTrain(path = "/train") {
  return renderWithApp(
    <Routes>
      <Route path="/train/*" element={<TrainScreen />} />
      <Route path="/runs/:id" element={<RunPage />} />
    </Routes>,
    { path },
  );
}

/** Every setting past the dataset, tokeniser and preset is one action away (changed on purpose): open it. */
async function openEverySetting() {
  fireEvent.click(await screen.findByText("Every setting, one line each"));
  await waitFor(() => expect(document.querySelector("details.train__more")).toHaveAttribute("open"));
}

const never = () => new Promise<Response>(() => undefined);
/** The scratch encoder's and MiniLM's fields as the server lists them (`EmbeddingKind.settings`, `MiniLMKind.settings`). */
const field = (name: string, label: string, type: string, value: unknown, min: number | null = null, max: number | null = null) =>
  ({ name, label, type, default: value, min, max }) as SettingField;
const encoderFields = (minilm: boolean) => [
  field("pair_bundle_id", minilm ? "Saved pair bundle" : "Saved corpus", "string", null),
  ...(minilm ? [field("base_id", "Pinned model", "string", "all-minilm-l6-v2-1110a243fdf4706b3f48f1d95db1a4f5529b4d41")] : [field("preset", "Preset", "string", "tiny")]),
  field("device", "Device", "string", "cpu"),
  field("steps", "Updates", "integer", minilm ? 12 : 24, 1, 120),
  field("checkpoint_interval", "Checkpoint interval", "integer", minilm ? 6 : 12, 1, 120),
  field("batch_queries", "Questions per update", "integer", 2, 1, 4),
  field("temperature", "Training temperature", "number", 0.2, 0.05, 1),
  field("dropout", "Dropout", "number", minilm ? 0.1 : 0, 0, 0.2),
  field("learning_rate", "Learning rate", "number", minilm ? 0.00002 : 0.003, minilm ? 0.000001 : 0.00001, minilm ? 0.001 : 0.1),
  field("seed", "Random seed", "integer", 7, 0, 2 ** 62),
  field("checkpoint_location_id", "Checkpoint location", "string", "local"),
];
const encoderKinds = {
  embedding: { id: "embedding", name: "Scratch encoder", abilities: [], capabilities: ["embed"], explore_panels: [],
    settings: { fields: encoderFields(false), presets: { tiny: {} } } } as KindInfo,
  minilm: { id: "minilm", name: "MiniLM encoder", abilities: [], capabilities: ["embed"], explore_panels: [],
    settings: { fields: encoderFields(true), presets: { pretrained: {} } } } as KindInfo,
};


function run(overrides: Partial<RunInfo> = {}): RunInfo {
  return {
    id: "123456789abc",
    kind: "gpt",
    config: {},
    status: "running",
    step: 0,
    total_steps: 500,
    error: null,
    created_at: "2026-11-28T12:00:00+00:00",
    checkpoints: [],
    last_train_loss: null,
    last_val_loss: null,
    ...overrides,
  };
}

describe("Train", () => {
  beforeEach(() => {
    fakeEventSource();
  });

  it.each(["Saved corpus", "Model kind"])("keeps the exact scratch admission across %s changes even when GPT catalogues cannot answer", async selection => {
    const user = userEvent.setup();
    const id = "pair-learning";
    const counts = { families: 1, sources: 1, passages: 2, queries: 1, judgements: 2, eligible_training_queries: 1 };
    const bundle = { bundle_id: id, corpus_id: "cor-learning", label: "Training fixture", private: false, source_kind: "authored", counts };
    const encoder: KindInfo = { id: "embedding", name: "Scratch encoder", abilities: [], capabilities: ["embed"],
      explore_panels: ["embedding_inspect", "embedding_evaluate"], settings: { fields: [], presets: { tiny: { steps: 24 } } } };
    let answer!: (receipt: unknown) => void;
    let listed: RunInfo[] = [];
    const fetch = fakeFetch(routes({
      "/api/kinds": { body: [encoder, ...kinds] }, "/api/datasets": never, "/api/tokenisers": never,
      "/api/runs": () => ({ body: listed }),
      "/api/embeddings/bundles": { body: { items: [bundle], unavailable: [], next_after: null } },
      [`/api/embeddings/bundles/${id}`]: { body: { ...bundle, splits: { train: counts, validation: counts, final: counts } } },
      [`/api/embeddings/bundles/${id}/queries?split=train&limit=12`]: { body: { items: [], next_after: null } },
      "POST /api/kinds/embedding/estimate": { body: { parameters: null, device: "cpu", disk: null, data: null, vocab_size: null } },
      "POST /api/runs": init => new Promise(resolve => {
        expect(JSON.parse(String(init?.body))).toMatchObject({ kind: "embedding", config: { pair_bundle_id: id, steps: 24 } });
        answer = receipt => resolve({ body: receipt });
      }),
    }));
    renderTrain(`/train?kind=embedding&bundle=${id}`);
    expect(await screen.findByRole("heading", { name: "Train an embedding model from scratch" })).toBeVisible();
    expect(await screen.findByRole("option", { name: "Training fixture · 1 eligible" })).toBeVisible();
    expect(screen.getByLabelText("Saved corpus")).toHaveValue(id);
    expectEveryControlExplained();
    expect(fetch.mock.calls.some(([path]) => path === "/api/datasets" || path === "/api/tokenisers")).toBe(false);
    const start = screen.getByRole("button", { name: "Start encoder training" });
    const form = start.closest("form")!;
    act(() => { fireEvent.submit(form); fireEvent.submit(form); });
    await waitFor(() => expect(fetch.mock.calls.filter(([path, init]) => path === "/api/runs" && init?.method === "POST")).toHaveLength(1));
    const changeSelection = async () => {
      if (selection === "Model kind") {
        await user.selectOptions(screen.getByLabelText("Model kind"), "gpt");
        expect(await screen.findByText(/could not confirm the start|Confirming encoder admission/)).toBeVisible();
        await user.selectOptions(screen.getByLabelText("Model kind"), "embedding");
        await screen.findByRole("option", { name: "Training fixture · 1 eligible" });
      } else {
        await user.selectOptions(screen.getByLabelText("Saved corpus"), "");
      }
      const corpus = screen.getByLabelText("Saved corpus");
      await user.selectOptions(corpus, id);
    };
    await changeSelection();
    expect(await screen.findByRole("button", { name: "Asking the queue…" })).toBeDisabled();
    await act(async () => answer(run({ kind: "embedding", config: { pair_bundle_id: "different-bundle" } })));
    expect(await screen.findByText("The lab could not confirm the start. A run may already be queued.")).toBeVisible();
    await changeSelection();
    expect(screen.getByRole("button", { name: "Start encoder training" })).toBeDisabled();
    expect(screen.queryByRole("button", { name: "I’ve checked Runs" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Check for the encoder run" }));
    expect(await screen.findByText(/No matching run was visible when checked/)).toBeVisible();
    expect(screen.getByRole("button", { name: "Start encoder training" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "I’ve checked Runs" })).toBeEnabled();
    expect(screen.getByText("I’ve checked Runs lets you start again. If the earlier start did go through, that makes a second encoder run.")).toBeVisible();
    listed = [run({ kind: "embedding", config: { pair_bundle_id: id, preset: "tiny", device: "cpu", steps: 24 }, status: "queued", queue_position: 1 })];
    await user.click(screen.getByRole("button", { name: "Check for the encoder run" }));
    const candidate = await screen.findByRole("link", { name: "Open matching run 123456" });
    expect(candidate).toHaveFocus();
    expect(screen.queryByText("The lab accepted the encoder run.")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Add encoder to the queue" })).toBeDisabled();
    await user.click(candidate);
    expect(await screen.findByText("Run page 123456789abc")).toBeVisible();
    expect(fetch.mock.calls.filter(([path, init]) => path === "/api/runs" && init?.method === "POST")).toHaveLength(1);
  });

  it("explains every scratch encoder setting the server lists, and the start button", async () => {
    const id = "pair-learning";
    const counts = { families: 1, sources: 1, passages: 2, queries: 1, judgements: 2, eligible_training_queries: 1 };
    const bundle = { bundle_id: id, corpus_id: "cor-learning", label: "Training fixture", private: false, source_kind: "authored", counts };
    fakeFetch(routes({
      "/api/kinds": { body: [encoderKinds.embedding, ...kinds] }, "/api/datasets": never, "/api/tokenisers": never,
      "/api/storage/locations": { body: { locations: [{ id: "local", name: "Lab data folder", connected: true }] } },
      "/api/embeddings/bundles": { body: { items: [bundle], unavailable: [], next_after: null } },
      [`/api/embeddings/bundles/${id}`]: { body: { ...bundle, splits: { train: counts, validation: counts, final: counts } } },
      [`/api/embeddings/bundles/${id}/queries?split=train&limit=12`]: { body: { items: [{ id: "prime-brine-pump", text: "How do I prime the pump?", use: "train_example" }], next_after: null } },
      "POST /api/kinds/embedding/estimate": { body: { parameters: null, device: "cpu", disk: null, data: null, vocab_size: null } },
    }));
    renderTrain(`/train?kind=embedding&bundle=${id}`);
    expect(await screen.findByRole("combobox", { name: "Training question" })).toBeInTheDocument();
    for (const label of ["Updates", "Checkpoint interval", "Questions per update", "Training temperature", "Dropout", "Learning rate", "Random seed"]) {
      expect(screen.getByLabelText(label)).toHaveAttribute("data-explain", `train.embedding.${encoderKinds.embedding.settings.fields.find(field => field.label === label)!.name}`);
    }
    expect(screen.getByRole("combobox", { name: "Checkpoint location" })).toHaveAttribute("data-explain", "train.embedding.checkpoint_location_id");
    expectEveryControlExplained();
  });

  it("explains every MiniLM setting the form shows, the private bundle confirmation and both buttons", async () => {
    const id = "pair-private";
    const bundle = { bundle_id: id, corpus_id: "cor-private", label: "Private notes", private: true, source_kind: "authored",
      counts: { families: 1, sources: 1, passages: 2, queries: 1, judgements: 2, eligible_training_queries: 1 } };
    fakeFetch(routes({
      "/api/kinds": { body: [encoderKinds.minilm, ...kinds] }, "/api/datasets": never, "/api/tokenisers": never,
      "/api/storage/locations": { body: { locations: [{ id: "local", name: "Lab data folder", connected: true }] } },
      "/api/embeddings/minilm/setup": never,
      "/api/embeddings/bundles": { body: { items: [bundle], unavailable: [], next_after: null } },
      [`/api/embeddings/bundles/${id}`]: { body: bundle },
    }));
    renderTrain(`/train?kind=minilm&bundle=${id}`);
    expect(await screen.findByRole("checkbox", { name: "Confirm local use of this private pair bundle" })).not.toBeChecked();
    expect(screen.getByRole("button", { name: "Check training input" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Start MiniLM run" })).toBeDisabled();
    expect(screen.getByLabelText("Learning rate")).toHaveValue(0.00002);
    expectEveryControlExplained();
  });

  it("keeps GPT as the default and guided kind when the encoder is listed first", async () => {
    const user = userEvent.setup();
    const encoder: KindInfo = { id: "embedding", name: "Scratch encoder", abilities: [], capabilities: ["embed"],
      explore_panels: ["embedding_inspect", "embedding_evaluate"], settings: { fields: [], presets: {} } };
    fakeFetch(routes({
      "/api/kinds": { body: [encoder, ...kinds] },
      "/api/embeddings/bundles": { body: { items: [], unavailable: [], next_after: null } },
    }));
    renderTrain();
    const choice = await screen.findByLabelText("Model kind");
    expect(choice).toHaveValue("gpt");
    expect(screen.getAllByText("Practise this workflow in Terminal")).toHaveLength(1);
    await user.selectOptions(choice, "embedding");
    expect(await screen.findByRole("heading", { name: "Train an embedding model from scratch" })).toBeVisible();
    expect(screen.getByRole("figure", { name: "How the technician finds a passage" })).toHaveTextContent(/stored passage vectors.*same saved encoder.*rank.*optional answer/i);
    expect(screen.getByRole("figure", { name: "What training does" })).toHaveTextContent(/saved grades.*change the weights.*held-back/i);
    expect(screen.getByRole("link", { name: "Open the field-station example" })).toHaveAttribute("href", "/embeddings");
    expect(screen.queryByText("Practise this workflow in Terminal")).not.toBeInTheDocument();
    await user.click(screen.getByRole("link", { name: "Guided experiments" }));
    expect(screen.queryByRole("heading", { name: "Train an embedding model from scratch" })).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Model kind")).not.toBeInTheDocument();
  });

  it("says it is loading", () => {
    fakeFetch(routes({ "/api/kinds": never }));
    renderTrain();
    expect(screen.getByText("Loading the settings…")).toBeInTheDocument();
  });

  it("shows the server's error when the settings cannot be loaded", async () => {
    fakeFetch(routes({ "/api/kinds": { status: 500, body: { error: { code: "server_error", message: "Could not list kinds.", hint: "Look at the log." } } } }));
    renderTrain();
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Could not list kinds.");
    expect(alert).toHaveTextContent("Look at the log.");
  });

  it("says a dataset is needed when there is none", async () => {
    fakeFetch(routes({ "/api/datasets": { body: [] } }));
    renderTrain();
    expect(await screen.findByRole("heading", { name: "Nothing to train on yet" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "TensorFlow Playground" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Make a dataset" })).toHaveAttribute("href", "/datasets");
    expect(screen.getByRole("region", { name: "How a layer fits into a prediction" })).toBeInTheDocument();
  });

  it("opens on what to choose and Start, with every other setting one action away", async () => {
    fakeFetch(routes());
    renderTrain();
    await screen.findByRole("combobox", { name: "Tokeniser" });
    const more = document.querySelector("details.train__more")!;
    expect(more).not.toHaveAttribute("open");
    expect(screen.getByText("Every setting, one line each")).toBeVisible();
    expect(screen.getByText(/The preset filled them all in\. Inside: the model, training/)).toBeVisible();
    expect(screen.getByLabelText("Width")).not.toBeVisible();
    expect(screen.getByRole("button", { name: "Start training" })).toBeVisible();
    await openEverySetting();
    expect(screen.getByLabelText("Width")).toBeVisible();
  });

  it("opens every setting when the address sets one, as a failed run's link does", async () => {
    fakeFetch(routes());
    renderTrain("/train?learning_rate=0.0003");
    await screen.findByRole("combobox", { name: "Tokeniser" });
    expect(document.querySelector("details.train__more")).toHaveAttribute("open");
    expect(screen.getByLabelText("Learning rate")).toBeVisible();
  });

  it("updates the layer diagram with the form and opens the worked examples", async () => {
    const user = userEvent.setup();
    fakeFetch(routes());
    renderTrain();
    await openEverySetting();
    const diagram = within(await screen.findByRole("region", { name: "How a layer fits into a prediction" }));
    expect(diagram.getByText("Layer 1")).toBeVisible();
    await user.click(screen.getByRole("button", { name: "Small" }));
    expect(diagram.getByText("Layer 3")).toBeVisible();
    const block = diagram.getByText("Look inside one layer");
    await user.click(block);
    expect(diagram.getByText(/4 heads work side by side/)).toBeVisible();
    await user.click(screen.getByRole("checkbox", { name: "No MLP" }));
    expect(diagram.getByText(/The feed-forward part is switched off/)).toBeVisible();
    const training = diagram.getByText("Follow one training step");
    await user.click(training);
    expect(diagram.getByText(/50% chance/)).toBeVisible();
    expect(diagram.getByText(/1% chance/)).toBeVisible();
    await user.clear(screen.getByLabelText("Layers"));
    expect(diagram.queryByText("Layer 3")).toBeNull();
  });

  it("shows what the three uses of the model read and change", async () => {
    fakeFetch(routes());
    renderTrain();
    const stages = within(await screen.findByRole("table", { name: "When the model’s weights change" }));
    expect(stages.getByRole("row", { name: /^Training/ })).toHaveTextContent(/adjusts the weights/);
    expect(stages.getByRole("row", { name: /^Validation/ })).toHaveTextContent(/held-back text.*weights stay fixed/i);
    expect(stages.getByRole("row", { name: /^Generation/ })).toHaveTextContent(/starting text.*weights stay fixed/i);
  });

  it("links the live shape of a practice batch to the action before an estimate is returned", async () => {
    const user = userEvent.setup();
    const fetch = fakeFetch(routes({ "POST /api/kinds/gpt/estimate": never }));
    renderTrain();
    await user.click(await screen.findByRole("button", { name: "Small" }));
    fireEvent.change(screen.getByLabelText("Batch size"), { target: { value: "3" } });
    fireEvent.change(screen.getByLabelText("Context length"), { target: { value: "12" } });
    const width = screen.getByLabelText("Width");
    fireEvent.change(width, { target: { value: "32" } });

    const actions = within(await screen.findByRole("region", { name: "Before you start training" }));
    const diagram = actions.getByRole("figure", { name: "What one practice batch will use" });
    expect(diagram).toHaveTextContent("3 windows × 12 positions");
    expect(diagram).toHaveTextContent("3 × 12 vectors of 32 numbers");
    expect(diagram).toHaveTextContent("3 × 12 × 96 scores");
    // One name per idea: the same words as the layer diagram below it.
    expect([...diagram.querySelectorAll("li > strong")].map(name => name.textContent)).toEqual(["Token IDs", "Vectors", "Next-token scores"]);
    expect(diagram).not.toHaveTextContent(/piece|features/i);
    expect(actions.getByText(/updates the weights.*Runs/i)).toBeVisible();
    expect(actions.getByRole("button", { name: "Start training" })).toBeEnabled();

    fireEvent.change(width, { target: { value: "64" } });
    expect(diagram).toHaveTextContent("3 × 12 vectors of 64 numbers");
    expect(diagram).toHaveTextContent("3 × 12 × 96 scores");
    fireEvent.change(width, { target: { value: "33" } });
    expect(diagram).toHaveTextContent("Vector size unavailable");
    expect(diagram).toHaveTextContent("3 windows × 12 positions");
    expect(diagram).not.toHaveTextContent("64 numbers");
    expect(actions.getByRole("button", { name: "Start training" })).toBeDisabled();
    expect(fetch.mock.calls.some(([url, init]) => url === "/api/runs" && init?.method === "POST")).toBe(false);
  });

  it("shows each setting's short line and opens its trade-offs one action away, without focusing the control", async () => {
    const user = userEvent.setup();
    const fetch = fakeFetch(routes());
    renderTrain();
    await openEverySetting();
    const width = await screen.findByLabelText("Width");
    const widthRow = within(width.closest(".setting") as HTMLElement);
    expect(width).not.toHaveFocus();
    expect(width).toHaveAccessibleDescription(/how many numbers represent each token/i);
    expect(widthRow.queryByText("Higher", { exact: true })).not.toBeInTheDocument();
    await user.click(widthRow.getByRole("button", { name: "Help with Width" }));
    expect(width).not.toHaveFocus();
    expect(widthRow.getByText("Higher", { exact: true })).toBeVisible();
    expect(widthRow.getByText(/memory and time per step grow fast/)).toBeVisible();
    expect(widthRow.getByText("Lower", { exact: true })).toBeVisible();
    expect(widthRow.getByText(/a much smaller, faster model/i)).toBeVisible();
    const saveRow = within(screen.getByLabelText("Save every").closest(".setting") as HTMLElement);
    await user.click(saveRow.getByRole("button", { name: "Help with Save every" }));
    expect(saveRow.getByText(/less disk space and time spent saving/i)).toBeVisible();
    const seed = within(screen.getByLabelText("Seed", { exact: true }).closest(".setting") as HTMLElement);
    await user.click(seed.getByRole("button", { name: "Help with Seed" }));
    expect(seed.getByText(/no seed is better than another/i)).toBeVisible();
    expect(seed.queryByText("Higher", { exact: true })).not.toBeInTheDocument();
    const mask = screen.getByRole("checkbox", { name: "No causal mask" });
    const switchRow = within(mask.closest(".switch") as HTMLElement);
    await user.click(switchRow.getByRole("button", { name: "Help with No causal mask" }));
    expect(switchRow.getByText("Keep causal mask")).toBeVisible();
    expect(switchRow.getByText("Remove causal mask")).toBeVisible();
    await user.click(mask);
    expect(mask).toBeChecked();
    expect(widthRow.getByText("Higher", { exact: true })).toBeVisible();
    expect(fetch.mock.calls.some(([url, init]) => url === "/api/runs" && init?.method === "POST")).toBe(false);
  });

  it("explains every GPT setting from the registry, under the setting's own name", async () => {
    const user = userEvent.setup();
    const fetch = fakeFetch(routes());
    renderTrain();
    await openEverySetting();
    await screen.findByRole("combobox", { name: "Tokeniser" });
    const explained = [...document.querySelectorAll<HTMLElement>("[data-explain^='train.gpt.']")];
    expect(explained.length).toBeGreaterThanOrEqual(fields.length);
    for (const control of explained) {
      const entry = controls[control.dataset.explain as keyof typeof controls];
      expect(entry, control.dataset.explain).toBeDefined();
      expect(control).toHaveAccessibleName(entry.label);
      expect(control).toHaveAccessibleDescription(new RegExp(escapeRegExp(entry.kind === "action" ? entry.does : entry.short)));
    }
    const kind = screen.getByRole("combobox", { name: "Model kind" });
    expect(kind).toHaveAttribute("data-explain", "train.screen.kind");
    expect(kind).toHaveAccessibleDescription(controls["train.screen.kind"].short);
    expect(screen.getByRole("button", { name: "Start training" })).toHaveAttribute("data-action", "train.screen.start");
    expect(screen.getByRole("button", { name: "Tiny" })).toHaveAttribute("data-explain", "train.screen.preset");
    const twenty = screen.getByRole("button", { name: "About 20 across the run" });
    expect(twenty).toHaveAttribute("data-action", "train.screen.twenty_snapshots");
    expect(twenty).toHaveAccessibleDescription(controls["train.screen.twenty_snapshots"].does);
    // Every linked control on the screen shows its own help and is read with it.
    expectEveryControlExplained();
    const clipping = within(screen.getByLabelText("Gradient clipping").closest(".setting") as HTMLElement);
    await user.click(clipping.getByRole("button", { name: "Help with Gradient clipping" }));
    const panel = within(clipping.getByRole("region", { name: "About Gradient clipping" }));
    expect(panel.getByText("Default")).toBeVisible();
    expect(panel.getByText("Allowed values")).toBeVisible();
    expect(await panel.findByRole("link", { name: "Gradient clipping" })).toHaveAttribute("href", expect.stringMatching(/^\/guides\/glossary#/));
    const field = fields.find(item => item.name === "grad_clip")!;
    expect(panel.getByText(field.too_low!)).toBeVisible();
    expect(panel.getByText(field.too_high!)).toBeVisible();
    await user.keyboard("{Escape}");
    expect(clipping.getByRole("button", { name: "Help with Gradient clipping" })).toHaveFocus();
    expect(fetch.mock.calls.some(([url, init]) => url === "/api/runs" && init?.method === "POST")).toBe(false);
  });

  it("puts the current after-training memory estimate before Start training", async () => {
    const user = userEvent.setup();
    fakeFetch(routes({
      "POST /api/kinds/gpt/estimate": init => {
        const { config } = JSON.parse(String(init?.body)) as { config: RunConfig };
        if (config.block_size !== 16) return never();
        return { body: {
          ...fakeEstimate(config),
          parameters: 102528,
          memory: {
            weights: { dtype: "float32", bytes: 410112 },
            training: { device: "cpu", gradient_bytes: 410112, adamw_moment_bytes: 820224, core_tensor_bytes: 1640448,
              batch_ids_bytes: 512, notes: ["activations_and_workspace_excluded"] },
            inference: { device: "cpu", weight_bytes: 410112,
              kv_cache: { bytes_per_context_token: 1024, max_context_tokens: 16, max_payload_bytes_per_sequence: 16384 } },
          },
        } };
      },
    }));
    renderTrain("/train?block_size=16");
    const start = within(await screen.findByRole("region", { name: "Before you start training" }));
    const summary = await start.findByRole("region", { name: "Memory to run after training" });
    const amount = await within(summary).findByText("426 kB");
    expect(amount).toBeVisible();
    expect(summary).toHaveTextContent("in accounted model arrays on CPU");
    expect(summary).toHaveTextContent(/one reply at 16 context tokens/);
    expect(summary).toHaveTextContent(/Temporary calculations.*more RAM/);
    expect(summary.compareDocumentPosition(start.getByRole("button", { name: "Start training" })))
      .toBe(Node.DOCUMENT_POSITION_FOLLOWING);
    await user.click(within(summary).getByText("What this estimate includes"));
    expect(within(summary).getByText("410,112 + 16,384 = 426,496 bytes")).toBeVisible();
    expect(within(summary).getByRole("link", { name: "Measure a native reply in Chat" })).toHaveAttribute(
      "href", "/guides/follow-a-chat-decision#measure-a-native-reply",
    );

    fireEvent.change(screen.getByLabelText("Context length"), { target: { value: "32" } });
    expect(within(summary).queryByText("426 kB")).not.toBeInTheDocument();
    expect(within(summary).getByText("Estimating memory for these settings…")).toBeVisible();
  });

  it("explains that the runtime estimate needs a fitted tokeniser", async () => {
    fakeFetch(routes({ "/api/tokenisers": { body: [] } }));
    renderTrain();
    const summary = await screen.findByRole("region", { name: "Memory to run after training" });
    expect(within(summary).getByText(/Choose a fitted tokeniser to estimate/)).toBeVisible();
  });

  it("uses the chosen fitted vocabulary for exact per-position scores even without a memory estimate", async () => {
    const user = userEvent.setup();
    fakeFetch(routes({ "POST /api/kinds/gpt/estimate": never }));
    renderTrain();
    await openEverySetting();
    expect(await screen.findByText(/96 next-token scores at each position/)).toBeVisible();
    await user.selectOptions(screen.getByRole("combobox", { name: "Dataset" }), otherDataset.id);
    expect(screen.getByText(/70 next-token scores at each position/)).toBeVisible();
    const walkthrough = screen.getByText("Look inside one layer", { selector: "summary" });
    walkthrough.focus();
    await user.keyboard("{Enter}");
    expect(walkthrough).toHaveFocus();
    expect(screen.getByRole("link", { name: "Read a saved model’s architecture map" })).toHaveAttribute("href", "/guides/inspect-model-numbers#start-with-the-architecture-map");
    expect(screen.getByRole("combobox", { name: "Dataset" })).toHaveValue(otherDataset.id);
  });

  it("keeps the fitted score count unknown when no vocabulary is ready", async () => {
    fakeFetch(routes({ "/api/tokenisers": { body: [] } }));
    renderTrain();
    await openEverySetting();
    expect(await screen.findByText(/Choose a ready tokeniser to see the number of scores per position/)).toBeVisible();
  });

  it("offers the inputs, presets and start action before the model walkthrough", async () => {
    fakeFetch(routes());
    renderTrain();
    const diagram = await screen.findByRole("region", { name: "How a layer fits into a prediction" });
    for (const control of [
      screen.getByRole("combobox", { name: "Dataset" }),
      screen.getByRole("combobox", { name: "Tokeniser" }),
      screen.getByRole("button", { name: "Tiny" }),
      screen.getByRole("button", { name: "Start training" }),
    ]) {
      expect(control.compareDocumentPosition(diagram) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    }
  });

  it("shows a field for every setting the kind lists, with its help", async () => {
    fakeFetch(routes());
    renderTrain();
    await screen.findByRole("combobox", { name: "Tokeniser" });
    for (const field of fields) {
      const input = screen.getByLabelText(field.label);
      expect(input).toBeInTheDocument();
      expect(input).toHaveAccessibleDescription(/\S/);
      const row = input.closest(field.removes ? ".switch" : ".setting") as HTMLElement;
      expect(within(row).getByRole("button", { name: `Help with ${field.label}` })).toHaveAttribute("aria-expanded", "false");
    }
    expect(screen.getByLabelText("Layers")).toHaveValue("2");
    expect(screen.getByLabelText("Learning rate")).toHaveValue("0.003");
    expect(screen.getByLabelText("Sample prompt")).toHaveValue("\n");
  });

  it("fills the model's fields from a preset and estimates its size", async () => {
    const user = userEvent.setup();
    fakeFetch(routes());
    renderTrain();
    const estimate = await screen.findByTestId("estimate");
    await waitFor(() => expect(estimate).toHaveTextContent("110,336 parameters"));
    await user.click(screen.getByRole("button", { name: "Small" }));
    expect(screen.getByLabelText("Layers")).toHaveValue("4");
    expect(screen.getByLabelText("Attention heads")).toHaveValue("4");
    expect(screen.getByLabelText("Width")).toHaveValue("128");
    expect(screen.getByLabelText("Context length")).toHaveValue("128");
    expect(screen.getByLabelText("Learning rate")).toHaveValue("0.001");
    expect(screen.getByRole("button", { name: "Small" })).toHaveAttribute("aria-pressed", "true");
    await waitFor(() => expect(estimate).toHaveTextContent("822,016 parameters"));
    expect(estimate).toHaveTextContent(/minute|second/);
  });

  it("explains the parameter count where it appears and links to the worked example", async () => {
    fakeFetch(routes());
    renderTrain();
    const estimate = within(await screen.findByRole("region", { name: "What this will train" }));
    expect(await estimate.findByText(/adjustable numbers inside the model/)).toBeVisible();
    expect(estimate.getByRole("link", { name: "What are parameters?" })).toHaveAttribute("href", "/guides/concepts-parameters");
    const runtime = within(screen.getByRole("region", { name: "Memory to run after training" }));
    expect(runtime.getByText("A runtime memory estimate is unavailable for these settings.")).toBeVisible();
  });

  it("starts from the settings in the address, as a run's page links to it", async () => {
    fakeFetch(routes());
    renderTrain(`/train?dataset_id=${otherDataset.id}&tokeniser_id=aaaaaaaaaaaa&n_layer=3&learning_rate=0.0003&unknown=1`);
    expect(await screen.findByLabelText("Layers")).toHaveValue("3");
    expect(screen.getByLabelText("Learning rate")).toHaveValue("0.0003");
    expect(screen.getByRole("combobox", { name: "Dataset" })).toHaveValue(otherDataset.id);
    expect(screen.getByRole("combobox", { name: "Tokeniser" })).toHaveValue("aaaaaaaaaaaa");
  });

  it.each([
    { name: "snapshot_interval", label: "Snapshot every", value: "10" },
    { name: "use_causal_mask", label: "No causal mask", value: "false" },
  ])("focuses the bookmarked $name control after loading the form", async ({ name, label, value }) => {
    fakeFetch(routes());
    renderTrain(`/train?${name}=${value}#train-field-${name}`);
    expect(screen.getByText("Loading the settings…")).toBeInTheDocument();
    const target = await screen.findByLabelText(label, { exact: true });
    expect(target).toHaveAttribute("id", `train-field-${name}`);
    expect(document.querySelectorAll(`[id="train-field-${name}"]`)).toHaveLength(1);
    expect(target).toHaveFocus();
  });

  it("lists only ready tokenisers of the chosen dataset", async () => {
    const user = userEvent.setup();
    fakeFetch(routes());
    renderTrain();
    const picker = await screen.findByRole("combobox", { name: "Tokeniser" });
    expect(within(picker).getAllByRole("option").map((option) => (option as HTMLOptionElement).value)).toEqual(["cccccccccccc"]);
    await user.selectOptions(screen.getByRole("combobox", { name: "Dataset" }), otherDataset.id);
    expect(within(picker).getAllByRole("option").map((option) => (option as HTMLOptionElement).value)).toEqual(["aaaaaaaaaaaa"]);
  });

  it("offers to make a tokeniser when the dataset has no ready one", async () => {
    fakeFetch(routes({ "/api/tokenisers": { body: [tokeniser({ status: "training" })] } }));
    renderTrain();
    const link = await screen.findByRole("link", { name: "Make a tokeniser for it" });
    expect(link).toHaveAttribute("href", `/tokenisers?dataset=${dataset.id}`);
    expect(screen.getByRole("button", { name: "Start training" })).toBeDisabled();
  });

  it("lists this computer's devices", async () => {
    fakeFetch(routes());
    renderTrain();
    const picker = await screen.findByRole("combobox", { name: "Device" });
    await waitFor(() => expect(within(picker).getAllByRole("option")).toHaveLength(3));
    expect(within(picker).getAllByRole("option").map((option) => option.textContent)).toEqual(["Auto (cpu)", "cpu", "mps"]);
  });

  it("says which device Auto will use for the settings, and why", async () => {
    const user = userEvent.setup();
    fakeFetch(routes({ "/api/system": { body: { ...system, device: "mps" } }, "POST /api/kinds/gpt/estimate": estimateRoute("mps") }));
    renderTrain();
    const picker = await screen.findByRole("combobox", { name: "Device" });
    // Tiny, the default: well under a million parameters, so the CPU.
    await waitFor(() => expect(within(picker).getAllByRole("option")[0]).toHaveTextContent("Auto (cpu)"));
    expect(screen.getByTestId("auto-device")).toHaveTextContent(/Auto uses the cpu for these settings: .* is under 1,000,000/);
    await waitFor(() => expect(screen.getByTestId("estimate")).toHaveTextContent("on the cpu"));
    await user.click(screen.getByRole("button", { name: "Medium" }));
    await waitFor(() => expect(within(picker).getAllByRole("option")[0]).toHaveTextContent("Auto (mps)"));
    expect(screen.getByTestId("auto-device")).toHaveTextContent(/Auto uses the mps for these settings/);
    expect(screen.getByTestId("estimate")).toHaveTextContent("on the mps");
    // Chosen by hand, the device is used whatever the size, and Auto's reason goes.
    await user.selectOptions(picker, "cpu");
    expect(screen.queryByTestId("auto-device")).toBeNull();
    await waitFor(() => expect(screen.getByTestId("estimate")).toHaveTextContent("on the cpu"));
  });

  it("withdraws a known Auto device while settings are invalid, including after the debounce", async () => {
    const seen: RunConfig[] = [];
    fakeFetch(routes({ "POST /api/kinds/gpt/estimate": estimateRoute("cpu", seen) }));
    renderTrain();
    const picker = await screen.findByRole("combobox", { name: "Device" });
    await waitFor(() => expect(within(picker).getAllByRole("option")[0]).toHaveTextContent("Auto (cpu)"));
    const layers = screen.getByRole("textbox", { name: /^Layers$/ });
    vi.useFakeTimers();
    try {
      fireEvent.change(layers, { target: { value: "13" } });
      const expectNoAnswer = () => {
        expect(within(picker).getAllByRole("option")[0]).toHaveTextContent("Auto (decided by size)");
        expect(screen.queryByTestId("auto-device")).not.toBeInTheDocument();
        expect(screen.getByTestId("estimate")).not.toHaveTextContent("parameters");
        expect(seen).toHaveLength(1);
      };
      expectNoAnswer();
      await act(async () => vi.advanceTimersByTimeAsync(300));
      expectNoAnswer();
    } finally {
      vi.useRealTimers();
    }
  });

  it("checks each value against its limits as it is typed", async () => {
    const user = userEvent.setup();
    fakeFetch(routes());
    renderTrain();
    const layers = await screen.findByLabelText("Layers");
    await user.clear(layers);
    await user.type(layers, "13");
    const field = layers.closest(".setting") as HTMLElement;
    expect(within(field).getByText("At most 12.")).toBeInTheDocument();
    expect(layers).toHaveAttribute("aria-invalid", "true");
    expect(screen.getByRole("button", { name: "Start training" })).toBeDisabled();
    await user.clear(layers);
    await user.type(layers, "2.5");
    expect(within(field).getByText("A whole number, please.")).toBeInTheDocument();
    await user.clear(layers);
    await user.type(layers, "3");
    expect(layers).toHaveAttribute("aria-invalid", "false");
  });

  it("says when the width does not divide between the heads", async () => {
    const user = userEvent.setup();
    fakeFetch(routes());
    renderTrain();
    const heads = await screen.findByLabelText("Attention heads");
    await user.clear(heads);
    await user.type(heads, "3");
    expect(within(heads.closest(".setting") as HTMLElement).getByText("The width, 64, does not divide evenly between 3 heads.")).toBeInTheDocument();
  });

  it("shows the break-it switches in their own group, each with what to look for and why", async () => {
    const user = userEvent.setup();
    fakeFetch(routes());
    renderTrain();
    await openEverySetting();
    const group = await screen.findByRole("group", { name: "Break it" });
    for (const field of fields.filter((item) => item.type === "switch" && item.removes)) {
      const toggle = within(group).getByRole("checkbox", { name: field.label });
      expect(toggle).not.toBeChecked();
      const row = within(toggle.closest(".switch") as HTMLElement);
      expect(toggle).toHaveAccessibleDescription(/\S/);
      await user.click(row.getByRole("button", { name: `Help with ${field.label}` }));
      expect(row.getByText(field.look_for ?? "")).toBeVisible();
      expect(row.getByText(field.why ?? "")).toBeVisible();
    }
  });

  it.each([true, false])("submits the initial checkpoint setting as %s", async (saveInitial) => {
    const user = userEvent.setup();
    let posted: RunConfig | undefined;
    fakeFetch(routes({ "POST /api/runs": (init) => {
      posted = JSON.parse(String(init?.body)).config;
      return { body: run() };
    } }));
    renderTrain();
    await openEverySetting();
    const group = await screen.findByRole("group", { name: "Evaluations, checkpoints and snapshots" });
    const setting = within(group).getByRole("checkbox", { name: "Save starting weights" });
    expect(setting).toBeChecked();
    expect(setting).toHaveAccessibleDescription(/before the first update/);
    await user.click(within(setting.closest(".setting") as HTMLElement).getByRole("button", { name: "Help with Save starting weights" }));
    expect(within(setting.closest(".setting") as HTMLElement).getByText(/one more save on disk/)).toBeVisible();
    expect(within(group).getByRole("link", { name: "Short training experiment" })).toHaveAttribute("href", "/train/lesson");
    expect(within(group).getByRole("link", { name: "What are parameters?" })).toHaveAttribute("href", "/guides/concepts-parameters");
    if (!saveInitial) await user.click(setting);
    await user.click(screen.getByRole("button", { name: "Start training" }));
    expect(await screen.findByText("Run page 123456789abc")).toBeInTheDocument();
    expect(posted).toMatchObject({ save_initial: saveInitial });
  });

  it("sends a switch that removes a part as false, and says the run will be marked", async () => {
    const user = userEvent.setup();
    let posted: { config: Record<string, unknown> } | undefined;
    fakeFetch(
      routes({
        "POST /api/runs": (init) => {
          posted = JSON.parse(String(init?.body));
          return { body: run() };
        },
      }),
    );
    renderTrain();
    const group = await screen.findByRole("group", { name: "Break it" });
    await user.click(within(group).getByRole("checkbox", { name: "No MLP" }));
    expect(within(group).getByRole("checkbox", { name: "No MLP" })).toBeChecked();
    expect(within(group).getByText(/Removed: No MLP/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Start training" }));
    expect(await screen.findByText("Run page 123456789abc")).toBeInTheDocument();
    expect(posted?.config).toMatchObject({ use_mlp: false, use_position: true, use_causal_mask: true, tie_weights: true, n_layer: 2 });
  });

  it("asks the server for the estimate with the current settings, switches included, and shows the disk it needs", async () => {
    const user = userEvent.setup();
    const seen: RunConfig[] = [];
    fakeFetch(routes({ "POST /api/kinds/gpt/estimate": estimateRoute("cpu", seen) }));
    renderTrain();
    const estimate = await screen.findByTestId("estimate");
    // Tiny: two mature checkpoints plus one with the starting weights and no snapshots.
    await waitFor(() => expect(estimate).toHaveTextContent("110,336 parameters"));
    expect(estimate).toHaveTextContent(/3 checkpoints, 3.1 MB/);
    expect(estimate).toHaveTextContent(/no snapshots/);
    await user.click(screen.getByRole("checkbox", { name: "No causal mask" }));
    const snapshots = screen.getByLabelText("Snapshot every");
    await user.clear(snapshots);
    await user.type(snapshots, "50");
    await waitFor(() => expect(estimate).toHaveTextContent(/8 snapshots, 3.5 MB/));
    const last = seen[seen.length - 1];
    expect(last).toMatchObject({ dataset_id: dataset.id, tokeniser_id: "cccccccccccc", n_layer: 2, steps: 500, snapshot_interval: 50, use_causal_mask: false });
  });

  it("says what the steps come to against the training text, as the server works it out", async () => {
    const plan = { mode: "random", train_tokens: 17_802, tokens_per_step: 2048, tokens_per_epoch: 17_802, steps_per_epoch: 9, epochs: 57.52, summary: "About 57.52 times the training text, with repeats." };
    fakeFetch(routes({ "POST /api/kinds/gpt/estimate": (init) => ({ body: { ...(estimateRoute()(init) as { body: KindEstimate }).body, data: plan } }) }));
    renderTrain();
    expect(await screen.findByTestId("estimate-data")).toHaveTextContent("About 57.52 times the training text, with repeats.");
  });

  it("shows the server's refusal of the settings in place of the estimate", async () => {
    fakeFetch(
      routes({
        "POST /api/kinds/gpt/estimate": { status: 400, body: { error: { code: "bad_config", message: "n_layer must be at most 12, not 13.", hint: "Change the setting named." } } },
      }),
    );
    renderTrain();
    const estimate = await screen.findByTestId("estimate");
    await waitFor(() => expect(estimate).toHaveTextContent("n_layer must be at most 12, not 13."));
  });

  it("says the estimate is updating while it shows the answer for the settings before", async () => {
    const user = userEvent.setup();
    let release: (() => void) | undefined;
    let calls = 0;
    fakeFetch(
      routes({
        "POST /api/kinds/gpt/estimate": (init) => {
          calls += 1;
          const { config } = JSON.parse(String(init?.body)) as { config: RunConfig };
          if (calls === 1) return { body: fakeEstimate(config) };
          return new Promise((resolve) => {
            release = () => resolve({ body: fakeEstimate(config) });
          });
        },
      }),
    );
    renderTrain();
    const estimate = await screen.findByTestId("estimate");
    await waitFor(() => expect(estimate).toHaveTextContent("110,336 parameters"));
    expect(within(estimate).getByRole("status")).toHaveTextContent("");
    await user.click(screen.getByRole("button", { name: "Small" }));
    const status = within(estimate).getByRole("status");
    expect(calls).toBe(1);
    expect(status).toHaveTextContent("Updating…");
    expect(status.closest('[aria-busy="true"]')).toBeNull();
    expect(estimate.querySelector(".estimate__body")).toHaveAttribute("aria-busy", "true");
    expect(estimate).toHaveTextContent("110,336 parameters");
    expect(screen.getByRole("combobox", { name: "Device" })).toHaveTextContent("Auto (decided by size)");
    expect(screen.queryByTestId("auto-device")).not.toBeInTheDocument();
    await waitFor(() => expect(release).toBeDefined());
    act(() => release?.());
    await waitFor(() => expect(estimate).toHaveTextContent("822,016 parameters"));
    expect(within(estimate).getByRole("status")).toHaveTextContent("");
  });

  it("asks nothing new when only a setting the estimate does not depend on changes", async () => {
    const user = userEvent.setup();
    const seen: RunConfig[] = [];
    fakeFetch(routes({ "POST /api/kinds/gpt/estimate": estimateRoute("cpu", seen) }));
    renderTrain();
    await waitFor(() => expect(screen.getByTestId("estimate")).toHaveTextContent("110,336 parameters"));
    const asked = seen.length;
    await user.clear(screen.getByLabelText("Learning rate"));
    await user.type(screen.getByLabelText("Learning rate"), "0.002");
    await user.clear(screen.getByLabelText("Seed"));
    await user.type(screen.getByLabelText("Seed"), "7");
    await new Promise((resolve) => setTimeout(resolve, 400));
    expect(seen.length).toBe(asked);
  });

  it("shows a choice setting the form has never heard of, in the group it names, and sends it", async () => {
    const user = userEvent.setup();
    const kind = kinds[0] as KindInfo;
    const sampling = {
      name: "sampling",
      label: "How batches are drawn",
      type: "choice",
      default: "random",
      min: null,
      max: null,
      choices: ["random", "epochs"],
      group: "Training",
      help: "Random windows, or every window once per pass.",
      too_low: "",
      too_high: "",
    };
    const withSampling: KindInfo[] = [{ ...kind, settings: { ...kind.settings, fields: [...kind.settings.fields, sampling] } }];
    let posted: { config: Record<string, unknown> } | undefined;
    fakeFetch(
      routes({
        "/api/kinds": { body: withSampling },
        "POST /api/runs": (init) => {
          posted = JSON.parse(String(init?.body));
          return { body: run() };
        },
      }),
    );
    renderTrain();
    const training = await screen.findByRole("group", { name: "Training" });
    const picker = within(training).getByRole("combobox", { name: "How batches are drawn" });
    expect(within(picker).getAllByRole("option").map((option) => (option as HTMLOptionElement).value)).toEqual(["random", "epochs"]);
    await user.selectOptions(picker, "epochs");
    await user.click(screen.getByRole("button", { name: "Start training" }));
    await screen.findByText("Run page 123456789abc");
    expect(posted?.config).toHaveProperty("sampling", "epochs");
  });

  it("offers automatic and mapped training data loading and saves the selected mode", async () => {
    const user = userEvent.setup();
    const kind = kinds[0] as KindInfo;
    const loading = {
      name: "token_read_mode", label: "Training data loading", type: "choice", default: "auto", min: null, max: null,
      choices: ["auto", "mapped"], group: "Where it runs", help: "Choose how to open the saved training and validation splits.",
    };
    const withLoading: KindInfo[] = [{ ...kind, settings: { ...kind.settings, fields: [...kind.settings.fields, loading] } }];
    let posted: { config: RunConfig } | undefined;
    fakeFetch(routes({
      "/api/kinds": { body: withLoading },
      "POST /api/runs": (init) => {
        posted = JSON.parse(String(init?.body));
        return { body: run() };
      },
    }));
    renderTrain();
    const picker = await screen.findByRole("combobox", { name: "Training data loading" });
    expect(within(picker).getByRole("option", { name: "Automatic" })).toHaveValue("auto");
    expect(picker).toHaveValue("auto");
    await user.selectOptions(picker, within(picker).getByRole("option", { name: "Read token windows from disk" }));
    await user.click(screen.getByRole("button", { name: "Start training" }));
    await screen.findByText("Run page 123456789abc");
    expect(posted?.config).toHaveProperty("token_read_mode", "mapped");
  });

  it("sets about 20 snapshots across the run", async () => {
    const user = userEvent.setup();
    fakeFetch(routes());
    renderTrain();
    const snapshots = await screen.findByLabelText("Snapshot every");
    expect(snapshots).toHaveValue("0");
    await user.click(screen.getByRole("button", { name: "About 20 across the run" }));
    expect(snapshots).toHaveValue("25");
    await user.clear(screen.getByLabelText("Training steps"));
    await user.type(screen.getByLabelText("Training steps"), "19");
    await user.click(screen.getByRole("button", { name: "About 20 across the run" }));
    expect(snapshots).toHaveValue("1");
    await user.clear(screen.getByLabelText("Training steps"));
    const button = screen.getByRole("button", { name: "About 20 across the run" });
    expect(button).toBeDisabled();
    expect(button).toHaveAccessibleDescription(`${controls["train.screen.twenty_snapshots"].does} Correct the training steps to work out about 20 across the run.`);
  });

  it("offers only ready datasets, and says when others cannot be used", async () => {
    const building: DatasetInfo = { ...dataset, id: "ffffffffffff", name: "Books", status: "building" };
    fakeFetch(routes({ "/api/datasets": { body: [building, { ...dataset, status: "ready" }, otherDataset] } }));
    renderTrain();
    const picker = await screen.findByRole("combobox", { name: "Dataset" });
    expect(within(picker).getAllByRole("option").map((option) => (option as HTMLOptionElement).value)).toEqual([dataset.id, otherDataset.id]);
    // "Not ready" would contradict a ready dataset whose source cannot be reached.
    expect(screen.getByText(/1 more dataset cannot be used now/)).toBeInTheDocument();
  });

  it.each(["/train", "/train/experiments"])("keeps disconnected sources out of new work on %s", async path => {
    fakeFetch(routes({ "/api/datasets": { body: [{ ...dataset, status: "ready", source_availability: { connected: false } }] } }));
    renderTrain(path);
    expect(await screen.findByRole("link", { name: /Sample.*Source unavailable/ })).toBeVisible();
    expect(screen.getByText(/Reconnect/)).toBeVisible();
    expect(screen.queryByRole("combobox", { name: "Dataset" })).toBeNull();
  });

  it("says when no dataset is ready yet", async () => {
    fakeFetch(routes({ "/api/datasets": { body: [{ ...dataset, status: "building" }] } }));
    renderTrain();
    expect(await screen.findByRole("heading", { name: "No dataset is ready yet" })).toBeInTheDocument();
  });

  it("opens the width calculation on demand and keeps it open when focus moves", async () => {
    const user = userEvent.setup();
    fakeFetch(routes());
    renderTrain();
    await openEverySetting();
    const width = await screen.findByLabelText("Width");
    const row = within(width.closest(".setting") as HTMLElement);
    expect(row.queryByText(/weight tables grow with the width squared/)).not.toBeInTheDocument();
    await user.click(row.getByRole("button", { name: "Help with Width" }));
    const calculation = row.getByText(/weight tables grow with the width squared/);
    expect(row.getByText("Technical detail")).toBeVisible();
    expect(calculation).toBeVisible();
    width.focus();
    expect(calculation).toBeVisible();
  });

  it("starts the run with the settings as numbers, then opens it", async () => {
    const user = userEvent.setup();
    let posted: unknown;
    fakeFetch(
      routes({
        "POST /api/runs": (init) => {
          posted = JSON.parse(String(init?.body));
          return { body: run() };
        },
      }),
    );
    renderTrain();
    await screen.findByRole("combobox", { name: "Tokeniser" });
    await user.clear(screen.getByLabelText("Training steps"));
    await user.type(screen.getByLabelText("Training steps"), "200");
    await user.click(screen.getByRole("button", { name: "Start training" }));
    expect(await screen.findByText("Run page 123456789abc")).toBeInTheDocument();
    expect(posted).toMatchObject({
      kind: "gpt",
      config: {
        dataset_id: dataset.id,
        tokeniser_id: "cccccccccccc",
        n_layer: 2,
        n_embd: 64,
        steps: 200,
        learning_rate: 0.003,
        dropout: 0,
        sample_prompt: "\n",
        device: "auto",
      },
    });
  });

  it("says the run will queue behind the run training, and queues it", async () => {
    const user = userEvent.setup();
    let posted = false;
    fakeFetch(
      routes({
        "/api/runs": { body: [run({ id: "fedcba987654" })] },
        "POST /api/runs": () => {
          posted = true;
          return { body: run({ status: "queued", queue_position: 1 }) };
        },
      }),
    );
    renderTrain();
    expect(await screen.findByText(/This will queue behind run fedcba/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Watch run fedcba" })).toHaveAttribute("href", "/runs/fedcba987654");
    await user.click(screen.getByRole("button", { name: "Add to the queue" }));
    expect(await screen.findByText("Run page 123456789abc")).toBeInTheDocument();
    expect(posted).toBe(true);
  });

  it("changes the queue notice when a run's status changes while the form is open", async () => {
    let runs: RunInfo[] = [run({ id: "fedcba987654" })];
    fakeFetch(routes({ "/api/runs": () => ({ body: runs }), "/api/hardware": { status: 404, body: null } }));
    renderWithApp(
      <Routes>
        <Route element={<Layout />}>
          <Route path="/train/*" element={<TrainScreen />} />
        </Route>
      </Routes>,
      { path: "/train" },
    );
    expect(await screen.findByText(/This will queue behind run fedcba/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Add to the queue" })).toBeInTheDocument();
    runs = [run({ id: "fedcba987654", status: "finished" })];
    act(() => eventSources[0]?.emit({ type: "run.status", run_id: "fedcba987654", status: "finished", error: null }));
    await waitFor(() => expect(screen.queryByText(/This will queue behind/)).not.toBeInTheDocument());
    expect(screen.getByRole("button", { name: "Start training" })).toBeInTheDocument();
  });

  it("queues behind the last run waiting, not the one training", async () => {
    fakeFetch(
      routes({
        "/api/runs": {
          body: [run({ id: "aaaa00000002", status: "queued", queue_position: 2 }), run({ id: "aaaa00000001", status: "queued", queue_position: 1 }), run({ id: "fedcba987654" })],
        },
      }),
    );
    renderTrain();
    expect(await screen.findByText(/This will queue behind run aaaa00, third in line/)).toBeInTheDocument();
  });

  it("shows plainly that the queue is full", async () => {
    const user = userEvent.setup();
    fakeFetch(
      routes({
        "/api/runs": { body: [run({ id: "fedcba987654" })] },
        "POST /api/runs": {
          status: 409,
          body: {
            error: {
              code: "queue_full",
              message: "10 runs are already waiting, and the queue holds at most 10.",
              hint: "Wait for a run to finish, or stop a queued one to take it out of the queue.",
            },
          },
        },
      }),
    );
    renderTrain();
    await user.click(await screen.findByRole("button", { name: "Add to the queue" }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("10 runs are already waiting, and the queue holds at most 10.");
    expect(alert).toHaveTextContent("Wait for a run to finish, or stop a queued one");
  });

  it("shows a refusal of one setting beside that setting", async () => {
    const user = userEvent.setup();
    fakeFetch(
      routes({
        "POST /api/runs": {
          status: 400,
          body: { error: { code: "dataset_too_small", message: "The validation split has 40 tokens, but a context length of 64 needs at least 65.", hint: "Use a shorter context length, or a dataset with more text." } },
        },
      }),
    );
    renderTrain();
    await screen.findByRole("combobox", { name: "Tokeniser" });
    await user.click(screen.getByRole("button", { name: "Start training" }));
    const field = screen.getByLabelText("Context length").closest(".setting") as HTMLElement;
    const alert = await within(field).findByRole("alert");
    expect(alert).toHaveTextContent("The validation split has 40 tokens");
    expect(alert).toHaveTextContent("Use a shorter context length");
    await user.type(screen.getByLabelText("Context length"), "0");
    expect(within(field).queryByRole("alert")).not.toBeInTheDocument();
  });
});
