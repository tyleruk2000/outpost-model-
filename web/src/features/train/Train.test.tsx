import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes, useParams } from "react-router";
import { beforeEach, describe, expect, it } from "vitest";
import type { DatasetInfo, KindInfo, RunInfo, SettingField, SystemInfo, TokeniserInfo } from "../../api/types";
import { fakeEventSource, fakeFetch, type Routes as FakeRoutes } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import kindsFixture from "./fixtures/kinds.json";
import { TrainScreen } from "./TrainScreen";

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

const system: SystemInfo = { device: "cpu", devices: ["cpu", "mps"], torch_version: "2.9.0", data_dir: "/tmp/data", threads: 4 };

const excerpts: FakeRoutes = {
  "/api/source/training_step": { body: { name: "training_step", file: "server/modellab/training/loop.py", start_line: 1, code: "def training_step():" } },
  "/api/source/lr_schedule": { body: { name: "lr_schedule", file: "server/modellab/training/schedule.py", start_line: 1, code: "def lr_at():" } },
};

function routes(overrides: FakeRoutes = {}): FakeRoutes {
  return {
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
    ...overrides,
  };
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

const never = () => new Promise<Response>(() => undefined);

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
    expect(screen.getByRole("link", { name: "Make a dataset" })).toHaveAttribute("href", "/datasets");
  });

  it("shows a field for every setting the kind lists, with its help", async () => {
    fakeFetch(routes());
    renderTrain();
    await screen.findByRole("combobox", { name: "Tokeniser" });
    for (const field of fields) {
      const input = screen.getByLabelText(field.label);
      expect(input).toBeInTheDocument();
      expect(screen.getByText(field.help)).toBeInTheDocument();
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
    expect(estimate).toHaveTextContent("822,016 parameters");
    expect(estimate).toHaveTextContent(/minute|second/);
  });

  it("starts from the settings in the address, as a run's page links to it", async () => {
    fakeFetch(routes());
    renderTrain(`/train?dataset_id=${otherDataset.id}&tokeniser_id=aaaaaaaaaaaa&n_layer=3&learning_rate=0.0003&unknown=1`);
    expect(await screen.findByLabelText("Layers")).toHaveValue("3");
    expect(screen.getByLabelText("Learning rate")).toHaveValue("0.0003");
    expect(screen.getByRole("combobox", { name: "Dataset" })).toHaveValue(otherDataset.id);
    expect(screen.getByRole("combobox", { name: "Tokeniser" })).toHaveValue("aaaaaaaaaaaa");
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
    fakeFetch(routes({ "/api/system": { body: { ...system, device: "mps" } } }));
    renderTrain();
    const picker = await screen.findByRole("combobox", { name: "Device" });
    // Tiny, the default: well under a million parameters, so the CPU.
    await waitFor(() => expect(within(picker).getAllByRole("option")[0]).toHaveTextContent("Auto (cpu)"));
    expect(screen.getByTestId("auto-device")).toHaveTextContent(/Auto uses the cpu for these settings: .* is under 1,000,000/);
    expect(screen.getByTestId("estimate")).toHaveTextContent("on the cpu");
    await user.click(screen.getByRole("button", { name: "Medium" }));
    expect(within(picker).getAllByRole("option")[0]).toHaveTextContent("Auto (mps)");
    expect(screen.getByTestId("auto-device")).toHaveTextContent(/Auto uses the mps for these settings/);
    expect(screen.getByTestId("estimate")).toHaveTextContent("on the mps");
    // Chosen by hand, the device is used whatever the size, and Auto's reason goes.
    await user.selectOptions(picker, "cpu");
    expect(screen.queryByTestId("auto-device")).toBeNull();
    expect(screen.getByTestId("estimate")).toHaveTextContent("on the cpu");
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

  it("does not show a setting of a type it has no control for, and leaves it out of the run", async () => {
    const user = userEvent.setup();
    const kind = kinds[0] as KindInfo;
    const switchField = {
      name: "use_position",
      label: "No position embeddings",
      type: "switch",
      default: true,
      min: null,
      max: null,
      help: "Leaves out the table of position vectors.",
      removes: true,
      group: "Break it",
    } as unknown as SettingField;
    const withSwitch: KindInfo[] = [{ ...kind, settings: { ...kind.settings, fields: [...kind.settings.fields, switchField] } }];
    let posted: { config: Record<string, unknown> } | undefined;
    fakeFetch(
      routes({
        "/api/kinds": { body: withSwitch },
        "POST /api/runs": (init) => {
          posted = JSON.parse(String(init?.body));
          return { body: run() };
        },
      }),
    );
    renderTrain();
    await screen.findByRole("combobox", { name: "Tokeniser" });
    expect(screen.queryByLabelText("No position embeddings")).not.toBeInTheDocument();
    expect(screen.queryByText("Leaves out the table of position vectors.")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Start training" }));
    expect(await screen.findByText("Run page 123456789abc")).toBeInTheDocument();
    expect(posted?.config).not.toHaveProperty("use_position");
    expect(posted?.config).toHaveProperty("n_layer", 2);
  });

  it("shows what goes wrong too low and too high while a field has focus", async () => {
    const user = userEvent.setup();
    fakeFetch(routes());
    renderTrain();
    const width = await screen.findByLabelText("Width");
    const field = fields.find((item) => item.name === "n_embd");
    expect(screen.queryByText(field?.too_low ?? "")).not.toBeInTheDocument();
    await user.click(width);
    expect(screen.getByText(field?.too_low ?? "")).toBeInTheDocument();
    expect(screen.getByText(field?.too_high ?? "")).toBeInTheDocument();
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

  it("shows a refusal because a run is training, with a link to it", async () => {
    const user = userEvent.setup();
    fakeFetch(
      routes({
        "/api/runs": { body: [run({ id: "fedcba987654" })] },
        "POST /api/runs": {
          status: 409,
          body: {
            error: {
              code: "run_in_progress",
              message: "The run fedcba987654 is still training; only one run trains at a time.",
              hint: "Wait for it to finish, or stop it, then try again.",
            },
          },
        },
      }),
    );
    renderTrain();
    await screen.findByRole("combobox", { name: "Tokeniser" });
    await user.click(screen.getByRole("button", { name: "Start training" }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("The run fedcba987654 is still training; only one run trains at a time.");
    expect(alert).toHaveTextContent("Wait for it to finish, or stop it, then try again.");
    expect(screen.getByRole("link", { name: "Watch run fedcba" })).toHaveAttribute("href", "/runs/fedcba987654");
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
