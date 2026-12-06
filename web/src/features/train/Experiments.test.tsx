import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes, useParams } from "react-router";
import { beforeEach, describe, expect, it } from "vitest";
import type { CatalogueEntry, DatasetInfo, KindInfo, RunInfo, TokeniserInfo } from "../../api/types";
import { fakeEventSource, fakeFetch, type Routes as FakeRoutes } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { describeCheck } from "./Experiments";
import catalogueFixture from "./fixtures/catalogue.json";
import kindsFixture from "./fixtures/kinds.json";
import { TrainScreen } from "./TrainScreen";

const kinds = kindsFixture as KindInfo[];
const catalogue = catalogueFixture as unknown as CatalogueEntry[];
const noPosition = catalogue.find((entry) => entry.id === "no_position") as CatalogueEntry;
const bytePairs = catalogue.find((entry) => entry.id === "characters_or_byte_pairs") as CatalogueEntry;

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
  status: "ready",
  error: null,
};

function tokeniser(overrides: Partial<TokeniserInfo> = {}): TokeniserInfo {
  return { id: "cccccccccccc", type: "char", dataset_id: dataset.id, vocab_size: 57, status: "ready", created_at: "2026-11-28T11:00:00+00:00", error: null, ...overrides };
}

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

const excerpts: FakeRoutes = Object.fromEntries(
  ["training_step", "lr_schedule", "block"].map((name) => [`/api/source/${name}`, { body: { name, file: "server/modellab/model/gpt.py", start_line: 1, code: `# ${name}` } }]),
);

function routes(overrides: FakeRoutes = {}): FakeRoutes {
  return {
    ...excerpts,
    "/api/kinds": { body: kinds },
    "/api/datasets": { body: [dataset] },
    "/api/tokenisers": { body: [tokeniser()] },
    "/api/system": { body: { device: "cpu", devices: ["cpu"], torch_version: "2.9.0", data_dir: "/tmp/data", threads: 4 } },
    "/api/runs": { body: [] },
    "/api/experiments/catalogue": { body: catalogue },
    ...overrides,
  };
}

function ExperimentPage() {
  const { id } = useParams();
  return <p>Experiment page {id}</p>;
}

function renderExperiments() {
  return renderWithApp(
    <Routes>
      <Route path="/train/*" element={<TrainScreen />} />
      <Route path="/experiments/:id" element={<ExperimentPage />} />
    </Routes>,
    { path: "/train/experiments" },
  );
}

const never = () => new Promise<Response>(() => undefined);

function entryOf(title: string): HTMLElement {
  return screen.getByRole("heading", { name: title }).closest("li") as HTMLElement;
}

describe("Guided experiments", () => {
  beforeEach(() => {
    fakeEventSource();
  });

  it("is a tab of the Train screen", async () => {
    fakeFetch(routes());
    renderExperiments();
    const tabs = await screen.findByRole("navigation", { name: "Train" });
    expect(within(tabs).getByRole("link", { name: "Guided experiments" })).toHaveAttribute("aria-current", "page");
    expect(within(tabs).getByRole("link", { name: "A run of your own" })).toHaveAttribute("href", "/train");
  });

  it("says it is loading", async () => {
    fakeFetch(routes({ "/api/experiments/catalogue": never }));
    renderExperiments();
    expect(await screen.findByText("Loading the experiments…")).toBeInTheDocument();
  });

  it("shows the server's error when the catalogue cannot be read", async () => {
    fakeFetch(routes({ "/api/experiments/catalogue": { status: 500, body: { error: { code: "internal_error", message: "No catalogue.", hint: "Look at the log." } } } }));
    renderExperiments();
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("No catalogue.");
  });

  it("says when the lab lists no experiments", async () => {
    fakeFetch(routes({ "/api/experiments/catalogue": { body: [] } }));
    renderExperiments();
    expect(await screen.findByRole("heading", { name: "No guided experiments" })).toBeInTheDocument();
  });

  it("explains Run both once, and every experiment's button points to that one explanation", async () => {
    fakeFetch(routes());
    renderExperiments();
    await screen.findByRole("heading", { name: noPosition.title });
    const buttons = screen.getAllByRole("button", { name: "Run both" });
    expect(buttons.length).toBeGreaterThan(1);
    const ids = new Set(buttons.map((button) => button.getAttribute("aria-describedby")));
    expect(ids.size).toBe(1);
    const help = document.getElementById([...ids][0]!);
    expect(help).not.toBeNull();
    expect(help!.closest("li")).toBeNull();
    expectEveryControlExplained();
  });

  it("lists each experiment's question, what to look for, and, apart from that, what happened when it was run", async () => {
    fakeFetch(routes());
    renderExperiments();
    await screen.findByRole("heading", { name: noPosition.title });
    expect(within(screen.getByRole("list", { name: "Guided experiments" })).getAllByRole("listitem")).toHaveLength(catalogue.length);
    const entry = entryOf(noPosition.title);
    expect(entry).toHaveTextContent(noPosition.question);
    expect(within(entry).getByRole("button", { name: "Run both" })).toBeVisible();
    expect(screen.getAllByText("Practise this workflow in Terminal")).toHaveLength(1);
    expect(within(entry).getByText(noPosition.look_for)).not.toBeVisible();
    // The measured answer sits under the question, not inside the details.
    const answer = within(entry).getByText(noPosition.measured?.summary ?? "", { exact: false });
    expect(answer).toBeVisible();
    expect(answer.closest("p")).toHaveTextContent(`When it was run: ${noPosition.measured?.summary ?? ""}`);
    await userEvent.click(within(entry).getByText("Compare settings and results"));
    expect(within(entry).getByText(noPosition.look_for)).toBeInTheDocument();
    expect(within(entry).getByText(noPosition.why)).toBeInTheDocument();
    const measured = within(entry).getByRole("region", { name: "What happened when this was run" });
    expect(measured).not.toHaveTextContent(noPosition.measured?.summary ?? "");
    // The numbers over three seeds: mean, then lowest to highest.
    const table = within(measured).getByRole("table");
    const row = within(table).getByRole("row", { name: /Final validation loss/ });
    expect(row).toHaveTextContent("1.893 (1.885 to 1.902)");
    expect(row).toHaveTextContent("2.260 (2.254 to 2.268)");
    expect(within(table).getByRole("caption")).toHaveTextContent("Losses are in nats per token");
    expect(within(table).getByRole("row", { name: /real words/ })).toHaveTextContent("46% (37% to 54%)");
    expect(measured).toHaveTextContent("Held in all three seeds: the variant's final validation loss was more than 1.1 times the baseline's.");
    // What the two runs are.
    expect(entry).toHaveTextContent("Variant: No position embeddings.");
  });

  it("keeps significant figures for gradients, and never shows a tiny one as 0", async () => {
    fakeFetch(routes());
    renderExperiments();
    await screen.findByRole("heading", { name: "No residual connections" });
    const entry = within(entryOf("No residual connections"));
    await userEvent.click(entry.getByText("Compare settings and results"));
    const table = entry.getByRole("table");
    const first = within(table).getByRole("row", { name: /First block's gradient/ });
    expect(first).toHaveTextContent("0.475 (0.289 to 0.614)");
    expect(first).toHaveTextContent("<0.00001 (<0.00001 to <0.00001)");
    expect(within(table).getByRole("row", { name: /Last block's gradient/ })).toHaveTextContent("0.0491 (0.0451 to 0.0557)");
  });

  it("starts both runs on the dataset and tokeniser chosen, then opens the experiment", async () => {
    const user = userEvent.setup();
    let posted: unknown;
    fakeFetch(
      routes({
        "POST /api/experiments": (init) => {
          posted = JSON.parse(String(init?.body));
          return { body: { id: "e00000000001", catalogue_id: "no_position", runs: [run(), run({ id: "223456789abc", status: "queued", queue_position: 1 })] } };
        },
      }),
    );
    renderExperiments();
    await screen.findByRole("heading", { name: noPosition.title });
    expectEveryControlExplained();
    expect(screen.getByRole("combobox", { name: "Dataset" })).toHaveValue(dataset.id);
    expect(screen.getByRole("combobox", { name: "Tokeniser" })).toHaveValue("cccccccccccc");
    await user.click(within(entryOf(noPosition.title)).getByRole("button", { name: "Run both" }));
    expect(await screen.findByText("Experiment page e00000000001")).toBeInTheDocument();
    expect(posted).toEqual({ catalogue_id: "no_position", dataset_id: dataset.id, tokeniser_id: "cccccccccccc" });
  });

  it("says both runs will queue behind a run that is training", async () => {
    fakeFetch(routes({ "/api/runs": { body: [run({ id: "fedcba987654" })] } }));
    renderExperiments();
    expect(await screen.findByText(/Both runs will queue behind run fedcba/)).toBeInTheDocument();
  });

  it("shows a refusal beside the experiment it is about", async () => {
    const user = userEvent.setup();
    fakeFetch(
      routes({
        "POST /api/experiments": {
          status: 409,
          body: { error: { code: "queue_full", message: "9 runs are already waiting, and the queue holds at most 10.", hint: "Wait for a run to finish." } },
        },
      }),
    );
    renderExperiments();
    await screen.findByRole("heading", { name: noPosition.title });
    const entry = entryOf(noPosition.title);
    await user.click(within(entry).getByRole("button", { name: "Run both" }));
    expect(await within(entry).findByRole("alert")).toHaveTextContent("9 runs are already waiting");
  });

  it("runs characters as the baseline and byte pairs as the variant, with tokenisers in the server's order (newest first)", async () => {
    const user = userEvent.setup();
    const posted: unknown[] = [];
    fakeFetch(
      routes({
        // `list_tokenisers` answers newest first: the byte-pair one made after the character one.
        "/api/tokenisers": { body: [tokeniser({ id: "bbbbbbbbbbbb", type: "bpe", vocab_size: 512 }), tokeniser()] },
        "POST /api/experiments": (init) => {
          posted.push(JSON.parse(String(init?.body)));
          return { body: { id: "e00000000002", catalogue_id: bytePairs.id, runs: [] } };
        },
      }),
    );
    renderExperiments();
    await screen.findByRole("heading", { name: bytePairs.title });
    // The shared picker starts on the character tokeniser: every measurement used one.
    expect(screen.getByRole("combobox", { name: "Tokeniser" })).toHaveValue("cccccccccccc");
    const entry = entryOf(bytePairs.title);
    const baseline = within(entry).getByRole("combobox", { name: "The baseline's tokeniser (characters)" });
    const variant = within(entry).getByRole("combobox", { name: "The variant's tokeniser (byte pairs)" });
    expectEveryControlExplained();
    expect(within(baseline).getAllByRole("option").map((option) => (option as HTMLOptionElement).value)).toEqual(["cccccccccccc"]);
    expect(within(variant).getAllByRole("option").map((option) => (option as HTMLOptionElement).value)).toEqual(["bbbbbbbbbbbb"]);
    await user.click(within(entry).getByRole("button", { name: "Run both" }));
    await waitFor(() => expect(posted[0]).toEqual({ catalogue_id: bytePairs.id, dataset_id: dataset.id, tokeniser_id: "cccccccccccc", variant_tokeniser_id: "bbbbbbbbbbbb" }));
  });

  it("keeps characters as the baseline even when byte pairs are chosen for the other experiments", async () => {
    const user = userEvent.setup();
    const posted: unknown[] = [];
    fakeFetch(
      routes({
        "/api/tokenisers": { body: [tokeniser({ id: "bbbbbbbbbbbb", type: "bpe", vocab_size: 512 }), tokeniser()] },
        "POST /api/experiments": (init) => {
          posted.push(JSON.parse(String(init?.body)));
          return { body: { id: "e00000000003", catalogue_id: bytePairs.id, runs: [] } };
        },
      }),
    );
    renderExperiments();
    await screen.findByRole("heading", { name: bytePairs.title });
    await user.selectOptions(screen.getByRole("combobox", { name: "Tokeniser" }), "bbbbbbbbbbbb");
    await user.click(within(entryOf(bytePairs.title)).getByRole("button", { name: "Run both" }));
    await waitFor(() => expect(posted[0]).toMatchObject({ tokeniser_id: "cccccccccccc", variant_tokeniser_id: "bbbbbbbbbbbb" }));
  });

  it("cannot start an experiment that compares two tokenisers without a byte-pair one, and says what to make", async () => {
    fakeFetch(routes());
    renderExperiments();
    await screen.findByRole("heading", { name: bytePairs.title });
    const entry = entryOf(bytePairs.title);
    expect(within(entry).getByRole("button", { name: "Run both" })).toBeDisabled();
    expect(within(entry).getByRole("link", { name: "Make a byte-pair tokeniser" })).toHaveAttribute("href", `/tokenisers?dataset=${dataset.id}`);
  });

  it("says what to make when the dataset has only a byte-pair tokeniser", async () => {
    fakeFetch(routes({ "/api/tokenisers": { body: [tokeniser({ id: "bbbbbbbbbbbb", type: "bpe", vocab_size: 512 })] } }));
    renderExperiments();
    await screen.findByRole("heading", { name: bytePairs.title });
    const entry = entryOf(bytePairs.title);
    expect(within(entry).getByRole("button", { name: "Run both" })).toBeDisabled();
    expect(within(entry).getByRole("link", { name: "Make a character tokeniser" })).toBeInTheDocument();
    expect(screen.getByText(/No character tokeniser is ready for this dataset/)).toBeVisible();
    expect(screen.getByText(/choose a separate tokeniser for each run/)).toBeVisible();
  });

  it("offers to make a tokeniser when the dataset has none ready", async () => {
    fakeFetch(routes({ "/api/tokenisers": { body: [] } }));
    renderExperiments();
    expect(await screen.findByRole("link", { name: "Make a tokeniser for it" })).toBeInTheDocument();
    await screen.findByRole("heading", { name: noPosition.title });
    expect(within(entryOf(noPosition.title)).getByRole("button", { name: "Run both" })).toBeDisabled();
  });
});

describe("describeCheck", () => {
  it("says each kind of check in words", () => {
    expect(describeCheck({ metric: "val_loss", op: "diff_above", value: 0.5 })).toBe("the variant's final validation loss was more than 0.5 above the baseline's");
    expect(describeCheck({ metric: "word_share", op: "diff_below", value: -0.2 })).toBe(
      "the variant's share of sample words that are real words was more than 20 percentage points below the baseline's",
    );
    expect(describeCheck({ metric: "val_loss", op: "close", value: 0.1 })).toBe("the two runs' final validation loss was within 0.1 of each other");
    expect(describeCheck({ metric: "share_over_1", op: "baseline_above", value: 0.5 })).toBe("the baseline's share of steps whose gradient was over 1.0 was above 50%");
  });
});

it("starts the storage pair using a connected second token location", async () => {
  fakeEventSource();
  const pair = { ...noPosition, id: "local_against_nas", title: "Local disk against the NAS", needs: ["variant_location"], measured: null };
  let sent: unknown;
  fakeFetch(routes({
    "/api/experiments/catalogue": {body:[pair]},
    "/api/storage/locations": {body:{locations:[{id:"local",name:"Lab data folder",connected:true},{id:"loft",name:"Loft share",connected:true},{id:"away",name:"Unplugged",connected:false}]}},
    "POST /api/experiments": (init) => { sent = JSON.parse(String(init?.body)); return {body:{id:"pair",runs:[]}}; },
  }));
  renderExperiments();
  const picker = await screen.findByRole("combobox", {name:"Second token location"});
  expect(within(picker).getByRole("option", {name:/unplugged/i})).toBeDisabled();
  expectEveryControlExplained();
  await userEvent.click(within(entryOf(pair.title)).getByRole("button", {name:"Run both"}));
  await waitFor(() => expect(sent).toMatchObject({catalogue_id:pair.id,variant_location_id:"loft"}));
});
