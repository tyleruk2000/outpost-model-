import { readFileSync } from "node:fs";
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { beforeEach, describe, expect, it } from "vitest";
import type { DatasetInfo } from "../../api/types";
import { fakeEventSource, fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { DatasetsScreen } from "./DatasetsScreen";

const excerpt = { name: "dataset_split", file: "server/modellab/datasets/store.py", start_line: 70, code: "def split_texts(texts):" };

function dataset(overrides: Partial<DatasetInfo> = {}): DatasetInfo {
  return {
    id: "aaaaaaaaaaaa",
    name: "Outpost docs",
    source_dir: "/home/me/outpost/docs",
    files: [
      { path: "ai.md", chars: 1000 },
      { path: "guide/start.md", chars: 255 },
    ],
    skipped: [{ path: "broken.txt", reason: "Not UTF-8 text." }],
    train_chars: 1132,
    val_chars: 127,
    created_at: "2026-11-28T10:00:00+00:00",
    preview: "# Outpost\n\nOutpost keeps your files.",
    ...overrides,
  };
}

function renderAt(path: string) {
  return renderWithApp(
    <Routes>
      <Route path="/datasets/*" element={<DatasetsScreen />} />
    </Routes>,
    { path },
  );
}

const never = () => new Promise<Response>(() => undefined);

describe("Datasets list", () => {
  beforeEach(() => {
    fakeEventSource();
  });

  it("says it is loading", () => {
    fakeFetch({ "/api/datasets": never, "/api/source/dataset_split": { body: excerpt } });
    renderAt("/datasets");
    expect(screen.getByText("Loading datasets…").closest("[role=status]")).toBeInTheDocument();
  });

  it("opens with what a dataset is for, with a concrete example, before any definition (lab-sf8.2)", () => {
    fakeFetch({ "/api/datasets": never, "/api/source/dataset_split": { body: excerpt } });
    renderAt("/datasets");
    expect(screen.getByText(/^Collect the text a model learns from/)).toHaveTextContent(
      "Collect the text a model learns from, such as a folder of your notes or a pasted article, and keep part of it back to check the model’s guesses.");
  });

  it("says when there are no datasets, and offers to make one", async () => {
    fakeFetch({ "/api/datasets": { body: [] }, "/api/source/dataset_split": { body: excerpt } });
    renderAt("/datasets");
    expect(await screen.findByRole("heading", { name: "No datasets yet" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "New dataset" })).toBeInTheDocument();
    expect(screen.getAllByText("Practise this workflow in Terminal")).toHaveLength(1);
    expect(screen.getByText(/A dataset is the text a model learns from\. Press Try the built-in sample above, then Make dataset: it makes one from a short plain-English guide/)).toBeVisible();
    expect(screen.queryByText(/Outpost guides/)).toBeNull();
  });

  it("opens the existing upload draft from Import ZIP and returns to the shortcut on cancel", async () => {
    const fetch = fakeFetch({
      "/api/datasets": { body: [] },
      "/api/system": { body: { network: false, roots: [] } },
      "/api/source/dataset_split": { body: excerpt },
    });
    const user = userEvent.setup();
    renderAt("/datasets");
    const shortcut = screen.getByRole("button", { name: "Import ZIP" });
    shortcut.focus();
    await user.keyboard("{Enter}");
    const form = within(screen.getByRole("region", { name: "New dataset" }));
    expect(form.getByRole("combobox", { name: "Source type" })).toHaveValue("upload");
    expect(form.getByRole("option", { name: "Upload files or ZIP", selected: true })).toBeInTheDocument();
    expect(form.getByLabelText("Choose files", { exact: true })).toHaveFocus();
    expect(form.getByRole("button", { name: "Make dataset" })).toBeDisabled();
    await user.click(form.getByRole("button", { name: "Cancel" }));
    expect(screen.getByRole("button", { name: "Import ZIP" })).toHaveFocus();
    expect(fetch.mock.calls.filter(([, request]) => request?.method === "POST")).toEqual([]);
  });

  it("shows the server's error", async () => {
    fakeFetch({
      "/api/datasets": { status: 500, body: { error: { code: "server_error", message: "The disk is full.", hint: "Free some space." } } },
      "/api/source/dataset_split": { body: excerpt },
    });
    renderAt("/datasets");
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("The disk is full.");
    expect(alert).toHaveTextContent("Free some space.");
  });

  it("lists each dataset with its numbers and a link to it", async () => {
    fakeFetch({ "/api/datasets": { body: [dataset()] }, "/api/source/dataset_split": { body: excerpt } });
    renderAt("/datasets");
    const link = await screen.findByRole("link", { name: "Outpost docs" });
    expect(link).toHaveAttribute("href", "/datasets/aaaaaaaaaaaa");
    const row = link.closest("tr") as HTMLElement;
    expect(row).toHaveTextContent("1,132");
    expect(row).toHaveTextContent("127");
    expect(row).toHaveTextContent("/home/me/outpost/docs");
    expect(screen.getByText(/Training characters is the text the model practises on; validation characters is the text held back to check it/)).toBeVisible();
  });

  it("names the control lab that sent a dataset to this machine", async () => {
    const received = {
      controller: "c0".repeat(16), controller_name: "Laptop", at: "2026-12-21T10:00:00+00:00",
      train: "1".repeat(64), validation: "2".repeat(64),
    };
    fakeFetch({
      "/api/datasets": { body: [dataset({ received_from: received, sources: [
        { type: "text", label: "Snow", files: 1, chars: 100, imported_from: "An export received from Laptop" }] })] },
      "/api/source/dataset_split": { body: excerpt },
    });
    renderAt("/datasets");
    const row = (await screen.findByRole("link", { name: "Outpost docs" })).closest("tr") as HTMLElement;
    expect(row).toHaveTextContent("Received from Laptop");
    expect(row).not.toHaveTextContent("Snow");
  });

  it("makes a dataset from the default folder, posting its name and folder, and shows the new row", async () => {
    let list: DatasetInfo[] = [];
    let posted: unknown;
    fakeFetch({
      "/api/datasets": () => ({ body: list }),
      "/api/system": { body: { network: false, roots: [] } },
      "/api/source/dataset_reader": { body: excerpt },
      "/api/datasets/default-source": { body: { path: "/home/me/outpost/docs", exists: true } },
      "/api/source/dataset_split": { body: excerpt },
      "POST /api/datasets": (init) => {
        posted = JSON.parse(String(init?.body));
        list = [dataset({ name: "My docs" })];
        return { body: list[0] };
      },
    });
    renderAt("/datasets");
    await userEvent.click(await screen.findByRole("button", { name: "New dataset" }));
    const folder = await screen.findByRole("textbox", { name: "Folder" });
    await screen.findByDisplayValue("/home/me/outpost/docs");
    expect(folder).toHaveValue("/home/me/outpost/docs");
    await userEvent.type(screen.getByRole("textbox", { name: "Name" }), "My docs");
    await userEvent.click(screen.getByRole("button", { name: "Add source" }));
    await userEvent.click(screen.getByRole("button", { name: "Make dataset" }));
    expect(await screen.findByRole("link", { name: "My docs" })).toBeInTheDocument();
    // The form that had focus is gone; focus is on the new row's link.
    await waitFor(() => expect(screen.getByRole("link", { name: "My docs" })).toHaveFocus());
    expect(posted).toEqual({ name: "My docs", sources: [{ type: "folder", path: "/home/me/outpost/docs" }] });
  });

  it("says when a name is over the server's limit, and does not send it", async () => {
    let posted = false;
    fakeFetch({
      "/api/datasets": { body: [] },
      "/api/system": { body: { network: false, roots: [] } },
      "/api/source/dataset_reader": { body: excerpt },
      "/api/datasets/default-source": { body: { path: "/home/me/outpost/docs", exists: true } },
      "/api/source/dataset_split": { body: excerpt },
      "POST /api/datasets": () => { posted = true; return { body: dataset() }; },
    });
    renderAt("/datasets");
    await userEvent.click(await screen.findByRole("button", { name: "New dataset" }));
    await screen.findByDisplayValue("/home/me/outpost/docs");
    const name = screen.getByRole("textbox", { name: "Name" });
    fireEvent.change(name, { target: { value: "a".repeat(101) } });
    expect(await screen.findByText(/Shorten it by 1 character: the server takes up to 100 characters/)).toBeVisible();
    await userEvent.click(screen.getByRole("button", { name: "Add source" }));
    await userEvent.click(screen.getByRole("button", { name: "Make dataset" }));
    expect(posted).toBe(false);
    fireEvent.change(name, { target: { value: "a".repeat(100) } });
    await waitFor(() => expect(screen.queryByText(/Shorten it by/)).not.toBeInTheDocument());
  });

  it("says how to get the default folder when it is missing, and can use the built-in sample", async () => {
    let posted: unknown;
    fakeFetch({
      "/api/datasets": { body: [] },
      "/api/system": { body: { network: false, roots: [] } },
      "/api/source/dataset_reader": { body: excerpt },
      "/api/datasets/default-source": { body: { path: "/home/me/outpost/docs", exists: false } },
      "/api/source/dataset_split": { body: excerpt },
      "POST /api/datasets": (init) => {
        posted = JSON.parse(String(init?.body));
        return { body: dataset({ name: "Sample", source_dir: null }) };
      },
    });
    renderAt("/datasets");
    await userEvent.click(await screen.findByRole("button", { name: "New dataset" }));
    expect(await screen.findByText(/clone Outpost beside this repository/)).toBeInTheDocument();
    await userEvent.selectOptions(screen.getByLabelText("Source type"), "sample");
    await userEvent.type(screen.getByRole("textbox", { name: "Name" }), "Sample");
    await userEvent.click(screen.getByRole("button", { name: "Add source" }));
    await userEvent.click(screen.getByRole("button", { name: "Make dataset" }));
    await waitFor(() => expect(posted).toEqual({ name: "Sample", sources: [{ type: "sample" }] }));
  });

  it("says so when the suggested folder cannot be fetched, instead of leaving the field silently empty", async () => {
    fakeFetch({
      "/api/datasets": { body: [] },
      "/api/system": { body: { network: false, roots: [] } },
      "/api/source/dataset_reader": { body: excerpt },
      "/api/datasets/default-source": { status: 500, body: { error: { code: "internal_error", message: "Something went wrong in the lab's server (OSError).", hint: null } } },
      "/api/source/dataset_split": { body: excerpt },
    });
    renderAt("/datasets");
    await userEvent.click(await screen.findByRole("button", { name: "New dataset" }));
    expect(await screen.findByText(/The lab could not suggest a folder/)).toHaveTextContent("Something went wrong in the lab's server (OSError).");
    expect(screen.getByRole("textbox", { name: "Folder" })).toHaveAccessibleDescription(expect.stringContaining("could not suggest a folder"));
  });

  it("shows a refusal beside the form with the server's message and hint", async () => {
    fakeFetch({
      "/api/datasets": { body: [] },
      "/api/system": { body: { network: false, roots: [] } },
      "/api/source/dataset_reader": { body: excerpt },
      "/api/datasets/default-source": { body: { path: "/nowhere", exists: true } },
      "/api/source/dataset_split": { body: excerpt },
      "POST /api/datasets": {
        status: 400,
        body: { error: { code: "source_not_found", message: "There is no folder at /nowhere.", hint: "Check the path, or use the built-in sample." } },
      },
    });
    renderAt("/datasets");
    await userEvent.click(await screen.findByRole("button", { name: "New dataset" }));
    await screen.findByDisplayValue("/nowhere");
    await userEvent.type(screen.getByRole("textbox", { name: "Name" }), "X");
    await userEvent.click(screen.getByRole("button", { name: "Add source" }));
    await userEvent.click(screen.getByRole("button", { name: "Make dataset" }));
    const form = screen.getByRole("region", { name: "New dataset" });
    const alert = await within(form).findByRole("alert");
    expect(alert).toHaveTextContent("There is no folder at /nowhere.");
    expect(alert).toHaveTextContent("Check the path, or use the built-in sample.");
  });
});

describe("Dataset detail", () => {
  beforeEach(() => {
    fakeEventSource();
  });

  it("says it is loading", () => {
    fakeFetch({ "/api/datasets/aaaaaaaaaaaa": never, "/api/source/dataset_split": { body: excerpt } });
    renderAt("/datasets/aaaaaaaaaaaa");
    expect(screen.getByText("Loading the dataset…").closest("[role=status]")).toBeInTheDocument();
  });

  it("shows the server's error for a dataset that is not there", async () => {
    fakeFetch({
      "/api/datasets/aaaaaaaaaaaa": {
        status: 404,
        body: { error: { code: "dataset_not_found", message: "There is no dataset with the id 'aaaaaaaaaaaa'.", hint: "Choose a dataset from the list." } },
      },
      "/api/source/dataset_split": { body: excerpt },
    });
    renderAt("/datasets/aaaaaaaaaaaa");
    expect(await screen.findByRole("alert")).toHaveTextContent("There is no dataset with the id 'aaaaaaaaaaaa'.");
  });

  it("shows the recorded per-file split, skipped files with reasons, and the preview", async () => {
    const withRule = dataset({
      format_version: 2,
      split_rule: {
        rule: "The last 10% of each document, by characters, is held back for validation.",
        unit: "document", validation_fraction: 0.1, seed: null,
      },
    });
    fakeFetch({ "/api/datasets/aaaaaaaaaaaa": { body: withRule }, "/api/source/dataset_split": { body: excerpt } });
    renderAt("/datasets/aaaaaaaaaaaa");
    expect(await screen.findByRole("heading", { level: 1, name: "Outpost docs" })).toBeInTheDocument();
    expect(screen.getByText(/1,132/, { selector: ".num" })).toBeInTheDocument();
    expect(screen.getByText(/Outpost keeps your files\./)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("link", { name: "Statistics" }));
    const files = screen.getByRole("table", { name: "Files" });
    const first = within(files).getByText("ai.md").closest("tr") as HTMLElement;
    // 1,000 characters: the last int(1000 * 0.1) = 100 are held back.
    expect(first).toHaveTextContent("1,000");
    expect(first).toHaveTextContent("900");
    expect(first).toHaveTextContent("100");
    const second = within(files).getByText("guide/start.md").closest("tr") as HTMLElement;
    expect(second).toHaveTextContent("230");
    expect(second).toHaveTextContent("25");
    const skipped = screen.getByRole("table", { name: "Skipped files" });
    expect(within(skipped).getByText("broken.txt").closest("tr")).toHaveTextContent("Not UTF-8 text.");
  });

  it("says on a dataset's page which control lab sent it", async () => {
    const received = {
      controller: "c0".repeat(16), controller_name: "Laptop", at: "2026-12-21T10:00:00+00:00",
      train: "1".repeat(64), validation: "2".repeat(64),
    };
    fakeFetch({ "/api/datasets/aaaaaaaaaaaa": { body: dataset({ received_from: received, sources: [
      { type: "text", label: "Snow", files: 1, chars: 100, imported_from: "An export received from Laptop" }] }) },
      "/api/source/dataset_split": { body: excerpt } });
    renderAt("/datasets/aaaaaaaaaaaa");
    expect(await screen.findByRole("heading", { level: 1, name: "Outpost docs" })).toBeInTheDocument();
    expect(screen.getByText("Received from Laptop")).toBeVisible();
  });

  it("wraps a long control lab name inside a phone's width, as text", async () => {
    // A name is cut to 80 characters but may have no space: unbroken, it widened the page
    // to 941 px at 390 px (measured in Chromium).
    const name = "<b>W</b>" + "W".repeat(72);
    const received = {
      controller: "c0".repeat(16), controller_name: name, at: "2026-12-21T10:00:00+00:00",
      train: "1".repeat(64), validation: "2".repeat(64),
    };
    fakeFetch({ "/api/datasets/aaaaaaaaaaaa": { body: dataset({ received_from: received }) },
      "/api/source/dataset_split": { body: excerpt } });
    renderAt("/datasets/aaaaaaaaaaaa");
    const lines = await screen.findAllByText(`Received from ${name}`);
    expect(document.querySelector("b")).toBeNull();
    const line = lines.find((element) => element.closest(".dataset-meta"));
    expect(line).toHaveClass("dataset-received");
    const css = readFileSync("src/features/datasets/datasets.css", "utf8");
    expect(css).toMatch(/\.dataset-received\s*\{[^}]*overflow-wrap:\s*anywhere/);
  });

  it("shows that an empty saved split has no share of text to calculate", async () => {
    fakeFetch({ "/api/datasets/aaaaaaaaaaaa": { body: dataset({ train_chars: 0, val_chars: 0, preview: "" }) },
      "/api/source/dataset_split": { body: excerpt } });
    renderAt("/datasets/aaaaaaaaaaaa");
    const table = within(await screen.findByRole("table", { name: "Saved text split" }));
    expect(table.getAllByText("0", { exact: true })).toHaveLength(2);
    expect(table.queryAllByText(/\(0%\)/)).toHaveLength(0);
    expect(screen.getByText(/Both saved splits are empty.*no share/)).toBeVisible();
  });

  it("keeps one Terminal lesson on Overview, Statistics, Pipeline and Export", async () => {
    const dataPath = "/api/datasets/aaaaaaaaaaaa";
    fakeFetch({
      [dataPath]: { body: dataset() },
      [dataPath + "/pipeline"]: { body: {
        format_version: 1, data_folder: "/practice", fingerprint: null,
        stages: [{ stage: "sources", documents: 1, skipped: 0, sources: [] }],
      } },
      "/api/source/dataset_split": { body: excerpt },
    });
    renderAt("/datasets/aaaaaaaaaaaa");
    await screen.findByRole("heading", { name: "Outpost docs", level: 1 });
    const disclosure = () => screen.getByText("Practise this workflow in Terminal");
    expect(disclosure().closest("details")).not.toHaveAttribute("open");
    await userEvent.click(disclosure());

    await userEvent.click(screen.getByRole("link", { name: "Statistics" }));
    expect(disclosure()).toBeVisible();
    await userEvent.click(screen.getByRole("link", { name: "Pipeline" }));
    await screen.findByRole("heading", { name: "From source to training batch" });
    expect(disclosure().closest("details")).not.toHaveAttribute("open");
    await userEvent.click(screen.getByRole("link", { name: "Export" }));
    await userEvent.click(disclosure());
    expect(await screen.findByText(/results in a JSON record.*dataset ZIP.*model export/)).toBeVisible();
  });

  it("works the split by hand for one document cut by the recorded rule", async () => {
    const rule = { rule: "The last 10% of each document, by characters, is held back for validation.", unit: "document", validation_fraction: 0.1, seed: null };
    // The seeded hen story: int(6,810 × 0.1) = 681 held back, as store.split_texts computes.
    const one = dataset({ files: [{ path: "The little red hen", chars: 6810, format: "text" }], train_chars: 6129, val_chars: 681,
      processor: "python", split_rule: rule, cleaning: { steps: [], passages_in: 1, passages_out: 1 } });
    fakeFetch({ "/api/datasets/aaaaaaaaaaaa": { body: one }, "/api/source/dataset_split": { body: excerpt } });
    renderAt("/datasets/aaaaaaaaaaaa");
    const worked = await screen.findByText(/Worked by hand\./);
    expect(worked.closest("p")).toHaveTextContent(
      "Worked by hand. This dataset is one document of 6,810 characters. 6,810 × 0.1 = 681, rounded down to 681 whole characters held back. So characters 1–6,129 are training text and 6,130–6,810 are validation text.");
  });

  it("labels a Hub dataset made before rows became documents with the old rule and why its scores stand apart", async () => {
    // As fixtures/hub_one_document_dataset/info.json, made on main before the row rule: no hub_unit in its rule.
    const rule = { rule: "The last 10% of each document, by characters, is held back for validation.", unit: "document", validation_fraction: 0.1, seed: null };
    const old = dataset({
      files: [{ path: "lab/stories (default, validation)", chars: 278, source: 0, format: "parquet" }], train_chars: 251, val_chars: 27,
      sources: [{ type: "hub", label: "lab/stories (default, validation)", files: 1, chars: 278 }], processor: "python", split_rule: rule,
      cleaning: { steps: [], passages_in: 20, passages_out: 20 },
    });
    fakeFetch({ "/api/datasets/aaaaaaaaaaaa": { body: old }, "/api/source/dataset_split": { body: excerpt } });
    renderAt("/datasets/aaaaaaaaaaaa");
    const label = await screen.findByText("Hub split as one document.");
    expect(label.closest("p")).toHaveTextContent(
      "Hub split as one document. This dataset was made before the lab read each Hugging Face Hub row as a document of its own, so it kept the split as one document and held back the last tenth of its text, which can start partway through a row. Its validation scores are not comparable with a dataset made from the same Hub split with whole rows held back, because the two hold back different text.");
    // Its own split is still worked by hand: it is one document cut by the old rule.
    expect(screen.getByText(/Worked by hand\./)).toBeVisible();
  });

  it("says a new Hub dataset holds back whole rows and gives it no old-rule label", async () => {
    const rule = {
      rule: "The last 10% of each document, by characters, is held back for validation. Each row of a Hugging Face Hub split is a document of its own, and its rows are held back whole: the split is cut at the row boundary nearest the start of its last 10% of characters, and the rows after the cut go to validation.",
      unit: "document", validation_fraction: 0.1, seed: null, hub_unit: "row" as const,
    };
    const rows = dataset({
      files: [{ path: "lab/stories (default, validation)", chars: 272, source: 0, format: "parquet" }], train_chars: 244, val_chars: 28,
      sources: [{ type: "hub", label: "lab/stories (default, validation)", files: 1, chars: 278 }], processor: "python", split_rule: rule,
      cleaning: { steps: [], passages_in: 20, passages_out: 20 },
    });
    fakeFetch({ "/api/datasets/aaaaaaaaaaaa": { body: rows }, "/api/source/dataset_split": { body: excerpt } });
    renderAt("/datasets/aaaaaaaaaaaa");
    expect(await screen.findByText(rule.rule)).toBeVisible();
    expect(screen.queryByText("Hub split as one document.")).toBeNull();
    expect(screen.queryByText(/Worked by hand\./)).toBeNull();
    await userEvent.click(screen.getByRole("link", { name: "Pipeline" }));
    expect(await screen.findByRole("heading", { name: "Split with Python, Hub rows whole" })).toBeVisible();
  });

  it("does not work the split by hand when the totals do not prove one document cut by the rule", async () => {
    const rule = { rule: "The last 10% of each document, by characters, is held back for validation.", unit: "document", validation_fraction: 0.1, seed: null };
    fakeFetch({ "/api/datasets/aaaaaaaaaaaa": { body: dataset({ split_rule: rule }) }, "/api/source/dataset_split": { body: excerpt } });
    renderAt("/datasets/aaaaaaaaaaaa");
    await screen.findByRole("table", { name: "Saved text split" });
    expect(screen.queryByText(/Worked by hand\./)).toBeNull();
  });

  it("says when no files were skipped", async () => {
    fakeFetch({ "/api/datasets/aaaaaaaaaaaa": { body: dataset({ skipped: [] }) }, "/api/source/dataset_split": { body: excerpt } });
    renderAt("/datasets/aaaaaaaaaaaa");
    await userEvent.click(await screen.findByRole("link", { name: "Statistics" }));
    expect(await screen.findByText("No files were skipped.")).toBeInTheDocument();
  });
});

it("offers the built-in sample directly without creating data until the learner confirms", async () => {
  const user = userEvent.setup();
  const requests = fakeFetch({ "/api/datasets": { body: [] } });
  renderAt("/datasets");
  await user.click(await screen.findByRole("button", { name: "Try the built-in sample" }));
  // The pressed button is gone with the form open, so focus goes to the form's heading.
  expect(screen.getByRole("heading", { name: "New dataset" })).toHaveFocus();
  expect(screen.getByLabelText("Name")).toHaveValue("My first dataset");
  expect(screen.getByLabelText("Source type")).toHaveValue("sample");
  expect(screen.getByText(/plain-English guide to being ready for emergencies at home/)).toBeVisible();
  expect(screen.getByRole("list", { name: "Sources in reading order" })).toHaveTextContent("Built-in sample");
  expect(screen.getByRole("button", { name: "Make dataset" })).toBeEnabled();
  expect(requests.mock.calls.some(([, init]) => init?.method === "POST")).toBe(false);
  await user.click(screen.getByRole("button", { name: "Cancel" }));
  await user.click(screen.getByRole("button", { name: "New dataset" }));
  expect(screen.getByRole("heading", { name: "New dataset" })).toHaveFocus();
  expect(screen.getByLabelText("Name")).toHaveValue("");
  expect(screen.queryByRole("list", { name: "Sources in reading order" })).toBeNull();
});
