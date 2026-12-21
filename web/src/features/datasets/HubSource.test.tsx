import { act, fireEvent, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { fakeFetch, type Routes } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { NewDatasetForm } from "./NewDatasetForm";
import { HubSource, validateHubSource } from "./HubSource";

const base = "/api/hub/datasets";
const id = "lab/stories";
const path = base + "/" + id;
const disk = { free_bytes: 5e9, pending_bytes: 5e8, free_after_bytes: 4.5e9, reserve_bytes: 1e9 };
const train = {
  name: "train", rows: 30, bytes: 400, parquet_files: 3, parquet_bytes: 90e6, first_file_bytes: 1e6,
  largest_file_bytes: 80e6, cap_bytes: 20e9, fetchable: true, needs_download: true,
  needs_confirmation: true, download_bytes_at_most: 90e6, reason: null,
};
const tiny = { ...train, name: "validation", parquet_files: 1, first_file_bytes: 500, largest_file_bytes: 500,
  parquet_bytes: 500, download_bytes_at_most: 500, needs_download: false, needs_confirmation: false };
const item = { id, licence: "CC0", description: "Short stories.", downloads: 40, likes: 12, rows: "n<1K", gated: false, url: "https://huggingface.co/datasets/" + id };
const preview = { config: "en", split: "train", columns: ["text", "turns"], rows: [{ text: "It was raining.", turns: "Sam: Hello" }], reason: null };
const detail = {
  ...item, card: ["Short stories for readers."], revision: "a355b", usable: true, gated: false, partial: false, preview,
  configs: [{ name: "en", columns: [
    { name: "text", type: "text", text: true }, { name: "turns", type: "a chat (one turn per line)", text: true },
    { name: "count", type: "not text (int64)", text: false },
  ], splits: [train, tiny] }],
};
const source = { type: "hub" as const, id, config: "en", split: "train", columns: ["text"], max_bytes: 50e6, confirmed_bytes: 90e6 };
const selectionPath = path + "?config=en&split=train";
function setup(extra: Routes = {}) {
  const fetch = fakeFetch({
    [base + "?search=rain&limit=20"]: { body: { results: [item], filtered: 2 } }, [path]: { body: detail },
    "/api/downloads/plan": { body: { disk } }, ...extra,
  });
  const add = vi.fn();
  renderWithApp(<HubSource onAdd={add} />);
  return { fetch, add };
}
async function search() {
  await userEvent.type(screen.getByRole("searchbox", { name: /search/i }), "rain{Enter}");
}
async function open() {
  await search();
  await userEvent.click(await screen.findByRole("button", { name: `Open a Hub dataset ${id}` }));
  await screen.findByText("It was raining.");
}
const addButton = () => screen.getByRole("button", { name: "Add Hub source" });
/** The Use checkbox in the row of the column named `name`. */
const column = (name: string) =>
  within(screen.getByRole("rowheader", { name }).closest("tr")!).getByRole("checkbox", { name: `Use ${name}` });
const confirm = () => screen.getByRole("checkbox", { name: "Allow this download" });

describe("Hub sources", () => {
  it("sends the search only on request, shows the filtered count and card, and adds only after confirming the file budget", async () => {
    const { fetch, add } = setup();
    const input = screen.getByRole("searchbox", { name: /search/i });
    await userEvent.type(input, "rain");
    act(() => { window.dispatchEvent(new Event("focus")); window.dispatchEvent(new Event("online")); });
    expect(fetch).not.toHaveBeenCalled();
    await userEvent.keyboard("{Enter}");
    expect(await screen.findByText(/2 results left out/i)).toBeVisible();
    expect(fetch).toHaveBeenCalledTimes(1);
    await userEvent.click(await screen.findByRole("button", { name: `Open a Hub dataset ${id}` }));
    expect(await screen.findByText("It was raining.")).toBeVisible();
    expect(screen.getByText("Short stories for readers.")).toBeVisible();
    expect(column("count")).toBeDisabled();
    expectEveryControlExplained();
    expect(addButton()).toBeDisabled();
    await userEvent.click(column("turns"));
    await userEvent.click(confirm());
    expect(addButton()).toBeEnabled();
    await userEvent.click(addButton());
    expect(add).toHaveBeenCalledWith({ ...source, columns: ["text", "turns"] }, expect.stringContaining(id));
  });

  it("moves keyboard focus into a result and returns it to the same search result", async () => {
    setup();
    await search();
    const result = await screen.findByRole("button", { name: `Open a Hub dataset ${id}` });
    result.focus();
    await userEvent.keyboard("{Enter}");
    const back = await screen.findByRole("button", { name: "Back to results" });
    expect(back).toHaveFocus();
    await userEvent.keyboard("{Enter}");
    expect(await screen.findByRole("button", { name: `Open a Hub dataset ${id}` })).toHaveFocus();
  });

  it("says beside Split that the lab splits the chosen rows again, whatever the Hub calls them", async () => {
    setup({ [selectionPath]: { body: detail } });
    await open();
    expect(screen.getByText("Each row you take becomes a document of its own, with a blank line before the next. Whichever split you choose, the lab holds back whole rows for validation when the dataset is made: the last rows, from the row boundary nearest the start of the last tenth of their text. No row is cut between training and validation. A Hub split named validation or test is not used as the lab’s validation text.")).toBeVisible();
    // Rows are always separated by a blank line, so there is no separator to choose.
    expect(screen.queryByLabelText("Between rows")).toBeNull();
  });

  it("removes the old preview, choices and authorisation while fetching a changed split, even if options arrive out of order", async () => {
    let respond!: (value: { body: unknown }) => void;
    setup({
      [path + "?config=en&split=validation"]: () => new Promise(resolve => { respond = resolve; }),
      [selectionPath]: { body: detail },
    });
    await open();
    await userEvent.click(confirm());
    await userEvent.selectOptions(screen.getByLabelText("Split"), "validation");
    expect(screen.queryByText("It was raining.")).toBeNull();
    expect(screen.queryByRole("button", {name: "Add Hub source"})).toBeNull();
    await userEvent.selectOptions(screen.getByLabelText("Split"), "train");
    expect(await screen.findByText("It was raining.")).toBeVisible();
    await act(async () => respond({ body: { ...detail, preview: { ...preview, split: "validation", rows: [{ text: "Too late" }] } } }));
    expect(screen.queryByText("Too late")).toBeNull();
    expect(confirm()).not.toBeChecked();
    expect(addButton()).toBeDisabled();
  });

  it("enforces text and download bounds, clears consent on edits and accepts a ceiling smaller than the whole split", async () => {
    const { add } = setup();
    await open();
    const budget = screen.getByRole("spinbutton", { name: /download limit/i });
    const limit = screen.getByRole("spinbutton", { name: /text limit/i });
    await userEvent.click(confirm());
    await userEvent.clear(budget);
    await userEvent.type(budget, "999999");
    expect(addButton()).toBeDisabled();
    await userEvent.clear(budget);
    await userEvent.type(budget, "1000000");
    expect(confirm()).not.toBeChecked();
    await userEvent.click(confirm());
    await userEvent.clear(limit);
    await userEvent.type(limit, "20000000001");
    expect(addButton()).toBeDisabled();
    await userEvent.clear(limit);
    await userEvent.type(limit, "100");
    await userEvent.click(confirm());
    await userEvent.click(addButton());
    expect(add).toHaveBeenCalledWith({ ...source, max_bytes: 100, confirmed_bytes: 1000000 }, expect.any(String));
  });

  it("shows disk pressure before fetching the first file", async () => {
    setup({ "/api/downloads/plan": { body: { disk: { ...disk, free_after_bytes: 1e9 } } } });
    await open();
    expect(screen.getByText(/too little.*first file/i)).toBeVisible();
    expect(addButton()).toBeDisabled();
  });

  it("explains gated data and never offers to add it", async () => {
    setup({ [path]: { body: { ...detail, configs: [], preview: null, gated: true, usable: false, reason: "You must sign in first." } } });
    await search();
    await userEvent.click(await screen.findByRole("button", { name: `Open a Hub dataset ${id}` }));
    expect(await screen.findByText("You must sign in first.")).toBeVisible();
    expect(screen.getByRole("link", { name: /on hugging face/i })).toHaveAttribute("href", item.url);
    expect(screen.queryByRole("button", { name: "Add Hub source" })).toBeNull();
  });

  it("renders an empty response, then an offline refusal and hint on a new search", async () => {
    setup({
      [base + "?search=rain&limit=20"]: { body: { results: [], filtered: 1 } },
      [base + "?search=snow&limit=20"]: { status: 503, body: { error: { code: "hub_busy", message: "The Hub is busy.", hint: "Try again later." } } },
    });
    await search();
    expect(await screen.findByText(/no matching datasets/i)).toBeVisible();
    const input = screen.getByRole("searchbox", { name: /search/i });
    await userEvent.clear(input);
    await userEvent.type(input, "snow{Enter}");
    expect(await screen.findByRole("alert")).toHaveTextContent("Try again later.");
  });

  it("uses the requested configuration and split with a small text limit and skips download consent for small splits", async () => {
    const other = { ...detail.configs[0], name: "fr", splits: [tiny], columns: [{ name: "récit", type: "text", text: true }] };
    const full = { ...detail, configs: [...detail.configs, other] };
    const { add, fetch } = setup({ [path]: { body: full }, [path + "?config=fr&split=validation"]: { body: {
      ...full, preview: { ...preview, config: "fr", split: "validation", columns: ["récit"], rows: [{ "récit": "Bonjour" }] },
    } } });
    await open();
    await userEvent.selectOptions(screen.getByLabelText("Configuration"), "fr");
    expect(await screen.findByText("Bonjour")).toBeVisible();
    expect(screen.queryByText("It was raining.")).toBeNull();
    expect(screen.queryByRole("checkbox", { name: "Allow this download" })).toBeNull();
    await userEvent.click(addButton());
    expect(add).toHaveBeenCalledWith({ type: "hub", id, config: "fr", split: "validation", columns: ["récit"], max_bytes: 50000000 }, expect.any(String));
    const stored = add.mock.calls[0]![0];
    const before = fetch.mock.calls.length;
    await validateHubSource(stored);
    expect(fetch.mock.calls[before]?.[0]).toBe(path + "?config=fr&split=validation");
  });

  it.each(["newly gated dataset", "unavailable download service"])("holds the Make dataset POST for a %s", async reason => {
    let refused = false;
    const create = vi.fn((_init?: RequestInit) => ({ body: { id: "demo" } }));
    fakeFetch({
      "/api/datasets/default-source": { body: { path: "", exists: false } },
      "/api/source/dataset_reader": { body: { name: "dataset_reader", file: "test.py", start_line: 1, code: "pass" } },
      [base + "?search=rain&limit=20"]: { body: { results: [item], filtered: 0 } },
      [path]: { body: detail },
      [selectionPath]: () => ({ body: refused && reason === "newly gated dataset" ? { ...detail, gated: true, usable: false, reason: "Access now requires signing in." } : detail }),
      "/api/downloads/plan": () => refused && reason === "unavailable download service"
        ? { status: 503, body: { error: { code: "downloads_unavailable", message: "Downloads could not start.", hint: "Check the downloads folder." } } }
        : { body: { disk: { ...disk, free_bytes: null, free_after_bytes: null } } },
      "POST /api/datasets": create,
    });
    renderWithApp(<NewDatasetForm onCreated={() => {}} onCancel={() => {}} />);
    await userEvent.click(screen.getByRole("tab", { name: "From Hugging Face" }));
    await userEvent.type(screen.getByRole("textbox", { name: "Name" }), "Stories");
    const make = screen.getByRole("button", { name: "Make dataset" });
    expect(make).toBeDisabled();
    await open();
    await userEvent.click(confirm());
    expect(screen.getByText(/Free disk space is unknown/)).toBeVisible();
    await userEvent.click(addButton());
    refused = true;
    await userEvent.click(make);
    const alert = await screen.findByRole("alert");
    if (reason === "unavailable download service") {
      expect(alert).toHaveTextContent("Downloads could not start.");
      expect(alert).toHaveTextContent("Check the downloads folder.");
      expect(alert).toHaveTextContent("downloads_unavailable");
    } else {
      expect(alert).toHaveTextContent("Access now requires signing in.");
    }
    expect(create).not.toHaveBeenCalled();
    refused = false;
    await userEvent.click(make);
    expect(create).toHaveBeenCalledOnce();
    const init = create.mock.calls[0]![0]!;
    expect(JSON.parse(String(init.body))).toMatchObject({ name: "Stories", sources: [source] });
  });

  it("keeps Spark selected after adding a Hub source and blocks submit before any Hub check", async () => {
    const fetch = fakeFetch({
      "/api/system": { body: { network: false } },
      "/api/datasets/processors": { body: { default: "python", python: { available: true }, spark: {
        available: true, reason: null, source_types: ["sample", "text", "upload"],
        limits: { documents: 1000, document_utf8_bytes: 4194304, total_utf8_bytes: 16777216 },
      } } },
      [base + "?search=rain&limit=20"]: { body: { results: [item], filtered: 0 } },
      [path]: { body: detail },
      [selectionPath]: { body: detail },
      "/api/downloads/plan": { body: { disk } },
      "POST /api/datasets": { body: { id: "demo" } },
    });
    renderWithApp(<NewDatasetForm onCreated={() => {}} onCancel={() => {}} />);
    await userEvent.selectOptions(screen.getByLabelText("Source type"), "sample");
    await userEvent.click(screen.getByRole("button", { name: "Add source" }));
    await userEvent.click(screen.getByText(/^Advanced: split processor/));
    const spark = await screen.findByRole("radio", { name: "Apache Spark (local)" });
    await userEvent.click(spark);
    await userEvent.type(screen.getByRole("textbox", { name: "Name" }), "Stories");
    await userEvent.click(screen.getByRole("tab", { name: "From Hugging Face" }));
    await open();
    await userEvent.click(confirm());
    await userEvent.click(addButton());
    expect(spark).toBeChecked();
    expect(screen.getByText(/Spark only accepts the built-in sample/)).toBeVisible();
    const make = screen.getByRole("button", { name: "Make dataset" });
    expect(make).toBeDisabled();
    const hubRequests = () => fetch.mock.calls.filter(([url]) => String(url).startsWith(base)).length;
    const before = hubRequests();
    await act(async () => { fireEvent.submit(make.closest("form")!); });
    expect(hubRequests()).toBe(before);
    expect(fetch.mock.calls.some(([, init]) => init?.method === "POST")).toBe(false);
    await userEvent.click(screen.getByRole("radio", { name: "Python (default)" }));
    expect(make).toBeEnabled();
    await userEvent.click(make);
    expect(hubRequests()).toBe(before + 1);
  });

  it("rejects an invalid Hub id before forming a local detail request", async () => {
    const fetch = fakeFetch({});
    await expect(validateHubSource({ ...source, id: "../invalid" })).rejects.toThrow(/dataset id/i);
    expect(fetch).not.toHaveBeenCalled();
  });

  it.each([
    ["unavailable", { ...detail, usable: false, reason: "The conversion is unavailable." }],
    ["non-text column", { ...detail, configs: [{ ...detail.configs[0], columns: [{ name: "text", text: false }] }] }],
    ["unfetchable split", { ...detail, configs: [{ ...detail.configs[0], splits: [{ ...train, fetchable: false, reason: "No Parquet files." }] }] }],
    ["another split's preview", { ...detail, preview: { ...preview, split: "validation" } }],
    ["a different dataset", { ...detail, id: "other/id" }],
    ["a larger first file", { ...detail, configs: [{ ...detail.configs[0], splits: [{ ...train, first_file_bytes: 1e8 }] }] }],
  ])("rechecks a queued source on Make dataset and refuses %s", async (_name, body) => {
    fakeFetch({ [selectionPath]: { body }, "/api/downloads/plan": { body: { disk } } });
    await expect(validateHubSource(source)).rejects.toThrow();
  });
});
