import { onlineManager } from "@tanstack/react-query";
import { act, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { beforeEach, expect, it } from "vitest";
import type { DatasetInfo } from "../../api/types";
import { Layout } from "../../app/Layout";
import { eventSources, fakeEventSource, fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { expectEveryControlExplained } from "../../test/explained";
import { NewTokeniserForm } from "../tokenisers/NewTokeniserForm";
import { DatasetsScreen } from "./DatasetsScreen";

const dataset: DatasetInfo = {
  id: "aaaaaaaaaaaa", name: "Books", status: "building", source_dir: null,
  files: [], skipped: [], train_chars: 0, val_chars: 0, preview: "", created_at: "2026-11-29",
};
const path = "/api/datasets/" + dataset.id;
// The shared deletion's preview of this dataset (server: the `dataset` kind in deletion_kinds.py).
const deletionPath = "/api/deletions/dataset/" + dataset.id;
const deletionPreview = { items: [{ id: dataset.id, kind: "dataset", name: `Dataset “${dataset.name}”`, path: `datasets/${dataset.id}`, files: 3, bytes: 900, used_by: [] }],
  files: 3, bytes: 900, used_by: [], working: null, token: "1.d", finished: [] };
function renderDataset(detail = true) {
  return renderWithApp(<Routes><Route element={<Layout />}>
    <Route path="/datasets/*" element={<DatasetsScreen />} />
    <Route path="/settings" element={<h1>Settings destination</h1>} />
  </Route></Routes>, { path: detail ? "/datasets/" + dataset.id : "/datasets" });
}
beforeEach(fakeEventSource);

it("shows Spark's background stages and keeps the same saved build through cancellation, retry and failure", async () => {
  const user = userEvent.setup();
  const building: DatasetInfo = { ...dataset, processor: "spark", processor_receipt: null };
  const cancelled: DatasetInfo = { ...building, status: "failed",
    error: { code: "dataset_cancelled", message: "Build cancelled.", hint: "Retry the build." } };
  let record = building;
  const fetch = fakeFetch({
    [path]: () => ({ body: record }),
    ["POST " + path + "/cancel"]: () => { record = cancelled; return { body: record }; },
    ["POST " + path + "/retry"]: () => { record = building; return { body: record }; },
  });
  renderDataset();
  const cancel = await screen.findByRole("button", { name: "Cancel build" });
  expectEveryControlExplained();
  act(() => eventSources[0]?.emit({ type: "dataset.progress", dataset_id: dataset.id,
    stage: "spark", label: "Running local Spark", done: 0, total: null }));
  expect(screen.getByText("Running local Spark", { exact: true })).toBeVisible();
  const progress = screen.getByRole("region", { name: "Building the dataset" });
  expect(within(progress).getByRole("link", { name: "Downloads and tasks" })).toHaveAttribute("href", "/downloads");
  await user.click(cancel);
  expect(await screen.findByText("Build cancelled.")).toBeVisible();
  await user.click(screen.getByRole("button", { name: "Retry build" }));
  expect(await screen.findByRole("button", { name: "Cancel build" })).toBeEnabled();
  expect(fetch.mock.calls.filter(([url]) => url === path + "/retry")).toHaveLength(1);
  record = { ...cancelled, error: { code: "spark_failed", message: "The Spark attempt failed.", hint: "Check the local setup." } };
  act(() => eventSources[0]?.emit({ type: "dataset.failed", dataset_id: dataset.id }));
  expect(await screen.findByText("The Spark attempt failed.")).toBeVisible();
  expect(screen.getByRole("button", { name: "Retry build" })).toBeEnabled();
  expect(screen.queryByRole("link", { name: "Pipeline" })).toBeNull();
});

it("shows background progress for this build and refetches the completed record on a ready event", async () => {
  let record = dataset;
  fakeFetch({ [path]: () => ({ body: record }) });
  renderDataset();
  expect(await screen.findByRole("button", { name: "Cancel build" })).toBeEnabled();
  expect(screen.queryByRole("link", { name: "Make a tokeniser from it" })).toBeNull();
  act(() => eventSources[0]?.emit({ type: "dataset.progress", dataset_id: "elsewhere", stage: "pages", label: "Other page", done: 4, total: 8 }));
  expect(screen.queryByText(/Other page/)).toBeNull();
  act(() => eventSources[0]?.emit({ type: "dataset.progress", dataset_id: dataset.id, stage: "pages", label: "Introduction", done: 2, total: 8 }));
  expect(await screen.findByText(/2 of 8 pages/)).toHaveTextContent("Introduction");
  const progress = screen.getByRole("region", { name: "Building the dataset" });
  // Not "offers Make a tokeniser" outright: a ready dataset whose linked source cannot be reached offers none (datasetIsUsable).
  expect(progress).toHaveTextContent("The lab is reading the sources into training and validation text. The build carries on if you leave this page; when it is ready and its source can still be reached, this page offers Make a tokeniser from it.");
  const bar = within(progress).getByRole("progressbar", { name: "Pages read" });
  expect(bar).toHaveAttribute("aria-valuenow", "2");
  expect(bar).toHaveAttribute("aria-valuemax", "8");
  // A download is named for what it does, not "Bytes read" (seen in a browser on 21 December 2026).
  act(() => eventSources[0]?.emit({ type: "dataset.progress", dataset_id: dataset.id, stage: "download", label: "corpus.parquet", done: 512, total: 2048 }));
  expect(await within(progress).findByRole("progressbar", { name: "Bytes downloaded" })).toHaveAttribute("aria-valuenow", "512");
  expect(progress).toHaveTextContent("corpus.parquet · 512 of 2,048 bytes downloaded");
  act(() => eventSources[0]?.emit({ type: "dataset.progress", dataset_id: dataset.id, stage: "decode", label: "corpus.parquet", done: 3, total: 9 }));
  expect(await within(progress).findByRole("progressbar", { name: "Rows decoded" })).toHaveAttribute("aria-valuenow", "3");
  expect(progress).toHaveTextContent("corpus.parquet · 3 of 9 rows decoded");
  // A stage this page does not know is named as the server names it, with no verb guessed for it.
  act(() => eventSources[0]?.emit({ type: "dataset.progress", dataset_id: dataset.id, stage: "sorting", label: "corpus.parquet", done: 4, total: 9 }));
  expect(await within(progress).findByRole("progressbar", { name: "Sorting" })).toHaveAttribute("aria-valuenow", "4");
  expect(within(progress).getByText(/4 of 9/)).toHaveTextContent(/^corpus\.parquet · 4 of 9 sorting$/);
  record ={ ...dataset, status: "ready" };
  act(() => eventSources[0]?.emit({ type: "dataset.ready", dataset_id: dataset.id }));
  expect(await screen.findByRole("link", { name: "Make a tokeniser from it" })).toBeInTheDocument();
  const splits = screen.getByRole("table", { name: "Saved text split" });
  expect(within(splits).getByRole("row", { name: /^Training/ })).toHaveTextContent("0 characters");
  expect(within(splits).getByRole("row", { name: /^Validation/ })).toHaveTextContent("0 characters");
  expect(screen.getByText(/Both saved splits are empty/)).toBeVisible();
  expect(screen.getByText("Source not recorded")).toBeInTheDocument();
});

it("shows only the available actions, displays cancellation and retry results, and requires confirmation for deletion", async () => {
  const user = userEvent.setup();
  const refused = { code: "dataset_in_use", message: "A tokeniser uses Books.", hint: "Keep this dataset." };
  const failed = { ...dataset, status: "failed", error: { code: "dataset_cancelled", message: "Build cancelled.", hint: "Retry the build." } };
  let record = dataset;
  const fetch = fakeFetch({
    [path]: () => ({ body: record }), ["POST " + path + "/cancel"]: { body: failed },
    ["POST " + path + "/retry"]: () => {
      record = { ...dataset, status: "ready" };
      // The worker finished before the building response reached the client.
      return { body: dataset };
    },
    [deletionPath]: { body: deletionPreview },
    ["POST " + deletionPath]: { status: 409, body: { error: refused } },
  });
  renderDataset();
  await user.click(await screen.findByRole("button", { name: "Cancel build" }));
  expect(await screen.findByText("Build cancelled.")).toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "Retry build" }));
  await user.click(await screen.findByRole("button", { name: "Delete dataset" }));
  expect(fetch.mock.calls.some(([url, init]) => init?.method === "DELETE" || (init?.method === "POST" && String(url).includes("/api/deletions")))).toBe(false);
  const confirmation = await screen.findByRole("region", { name: `Delete ${dataset.name}?` });
  expectEveryControlExplained();
  expect(confirmation).toHaveTextContent(/token files.*downloads/i);
  expect(confirmation).toHaveTextContent(/other drives/i);
  expect(confirmation).toHaveTextContent(/original source files.*keep|keep.*original source files/i);
  await user.click(screen.getByRole("button", { name: "Keep it" }));
  expect(screen.queryByRole("button", { name: "Confirm deletion" })).toBeNull();
  await user.click(screen.getByRole("button", { name: "Delete dataset" }));
  await user.click(await screen.findByRole("button", { name: "Confirm deletion" }));
  expect(await screen.findByText(refused.message)).toBeInTheDocument();
  expect(screen.getByText(refused.hint)).toBeInTheDocument();
});

it("lists the state, sources and private mark, and updates the state after a lost event", async () => {
  let state = "building";
  fakeFetch({ "/api/datasets": () => ({ body: [{ ...dataset, status: state, private: true, sources: [{ type: "text", label: "Journal" }] }] }) });
  renderDataset(false);
  const row = within((await screen.findByRole("link", { name: "Books" })).closest("tr")!);
  expect(row.getByText("Building")).toBeInTheDocument();
  expect(row.getByText("Private")).toBeInTheDocument();
  expect(row.getByText("Journal")).toBeInTheDocument();
  state = "failed";
  act(() => { eventSources[0]?.fail({ retrying: true }); eventSources[0]?.open(); });
  expect(await row.findByText("Failed")).toBeInTheDocument();
});

it("shows recorded Hub provenance, crawl decisions and the stored local preview of a private dataset", async () => {
  const user = userEvent.setup();
  fakeFetch({ [path]: { body: { ...dataset, status: "ready", private: true, preview: "My private note", sources: [
    { type: "hub", label: "Local fixture", files: 1, chars: 12, hub_id: "fixture/stories", revision: "aaa113", config: "en",
      split: "test", columns: ["story", "title"], taken: "first 3 rows of 8", licence: "CC0", fetched_at: "2026-11-29" },
    { type: "site", label: "Reading room", files: 1, chars: 21, pages: [{ url: "https://example.test/repeat", status: "duplicate", duplicate_of: "https://example.test/book" }] },
  ] } } });
  renderDataset();
  expect(await screen.findByText("fixture/stories")).toBeInTheDocument();
  await user.click(screen.getByText("Visited pages (1)"));
  for (const text of ["aaa113", "story, title", "first 3 rows of 8", "CC0", "https://example.test/repeat", "https://example.test/book"]) {
    expect(screen.getByText(text, { exact: false })).toBeInTheDocument();
  }
  expect(screen.getByText("Private")).toBeVisible();
  expect(screen.getByText("My private note")).toBeVisible();
});

it("only offers ready datasets to a tokeniser and explains what happened to the others", async () => {
  fakeFetch({ "/api/datasets": { body: [dataset, { ...dataset, id: "bb", name: "Draft", status: "failed" },
    { ...dataset, id: "zz", name: "Shelf", status: "ready", source_availability: { connected: false } },
    { ...dataset, id: "cc", name: "Guides", status: undefined }] } });
  renderWithApp(<NewTokeniserForm datasetId={dataset.id} onCancel={() => {}} onCreated={() => {}} />);
  const picker = await screen.findByRole("combobox", { name: "Dataset" });
  expect(picker).toHaveValue("cc");
  expect(within(picker).getAllByRole("option")).toHaveLength(1);
  expect(within(picker).getByRole("option", { name: /Guides.*Ready/ })).toBeVisible();
  expect(screen.getByRole("link", { name: /Books.*Building/ })).toBeVisible();
  expect(screen.getByRole("link", { name: /Draft.*Failed/ })).toBeVisible();
  expect(screen.getByRole("link", { name: /Shelf.*Source unavailable/ })).toBeVisible();
  expect(screen.getByText(/Reconnect/)).toBeVisible();
  // The dataset asked for is named, not silently swapped for another.
  expect(screen.getByRole("status")).toHaveTextContent("Books cannot be used to make a tokeniser now: it is still building. Guides is chosen instead.");
});

it("prevents creating a tokeniser until a dataset is ready", async () => {
  fakeFetch({ "/api/datasets": { body: [dataset] } });
  renderWithApp(<NewTokeniserForm onCancel={() => {}} onCreated={() => {}} />);
  expect(await screen.findByText("No dataset can be used to make a tokeniser now.")).toBeVisible();
  expect(screen.getByRole("link", { name: /\(Building\)/ })).toBeVisible();
  expect(screen.getByRole("button", { name: "Make tokeniser" })).toBeDisabled();
});

it("returns to the refreshed list after confirmed deletion", async () => {
  const user = userEvent.setup();
  let deleted = false;
  const ready = { ...dataset, status: "ready" };
  fakeFetch({
    [path]: { body: ready },
    "/api/datasets": () => ({ body: deleted ? [] : [ready] }),
    [deletionPath]: { body: deletionPreview },
    ["POST " + deletionPath]: () => { deleted = true; return { body: { deleted: [], files: 3, bytes: 900 } }; },
  });
  renderDataset();
  await user.click(await screen.findByRole("button", { name: "Delete dataset" }));
  await user.click(await screen.findByRole("button", { name: "Confirm deletion" }));
  expect(await screen.findByRole("heading", { name: "No datasets yet" })).toBeVisible();
});

it("attempts a retry only on activation, including when the browser reports it is offline", async () => {
  let attempts = 0;
  fakeFetch({
    [path]: { body: { ...dataset, status: "failed" } },
    ["POST " + path + "/retry"]: () => {
      attempts += 1;
      return { status: 503, body: { error: { code: "fetch_failed", message: "The host did not answer.", hint: null } } };
    },
  });
  renderDataset();
  const retry = await screen.findByRole("button", { name: "Retry build" });
  try {
    act(() => onlineManager.setOnline(false));
    await userEvent.click(retry);
    expect(await screen.findByText("The host did not answer.")).toBeVisible();
    await act(async () => { onlineManager.setOnline(true); });
    expect(attempts).toBe(1);
  } finally {
    act(() => onlineManager.setOnline(true));
  }
});


it.each([false, true])("reports the measured split without assigning an unverified per-file rule (converted %s)", async converted => {
  fakeFetch({ [path]: { body: {
    ...dataset, status: "ready", files: [{ path: "old.txt", chars: 100 }],
    train_chars: 75, val_chars: 25,
    ...(converted && {
      format_version: 2,
      converted: { at: "today", old_files: ["train.txt", "val.txt"], old_files_kept: true },
      split_rule: { rule: "The last 10% of each document, by characters, is held back for validation.", validation_fraction: 0.1, unit: "document", seed: null },
    }),
  } } });
  renderDataset();
  const split = await screen.findByRole("region", { name: "Training and validation" });
  const counts = within(split).getByRole("table", { name: "Saved text split" });
  expect(within(counts).getByRole("row", { name: /Training 75 characters \(75%\)/ })).toHaveTextContent(/guide changes/);
  expect(within(counts).getByRole("row", { name: /Validation 25 characters \(25%\)/ })).toHaveTextContent(/without updating/);
  expect(split).toHaveTextContent(converted ? /conversion preserved/i : /split rule was not recorded/i);
  expect(split).not.toHaveTextContent(/last (tenth|10%)/i);
});

it("finishes deleting from the cache without leaving a screen opened during the request", async () => {
  let finish!: () => void;
  const wait = new Promise<void>(resolve => { finish = resolve; });
  const ready = { ...dataset, status: "ready" };
  fakeFetch({
    [path]: { body: ready },
    [deletionPath]: { body: deletionPreview },
    ["POST " + deletionPath]: async () => { await wait; return { body: { deleted: [], files: 3, bytes: 900 } }; },
  });
  const { client } = renderDataset();
  client.setQueryData(["datasets"], [ready]);
  await userEvent.click(await screen.findByRole("button", { name: "Delete dataset" }));
  await userEvent.click(await screen.findByRole("button", { name: "Confirm deletion" }));
  await userEvent.click(screen.getByRole("link", { name: "Settings" }));
  expect(screen.getByRole("heading", { name: "Settings destination" })).toBeVisible();
  await act(async () => { finish(); await wait; });
  expect(client.getQueryData(["datasets"])).toEqual([]);
  expect(client.getQueryData(["datasets", dataset.id])).toBeUndefined();
  expect(screen.getByRole("heading", { name: "Settings destination" })).toBeVisible();
});


it("retains a disconnected dataset’s saved details and explains how to use it again", async () => {
  fakeFetch({ [path]: { body: { ...dataset, status: "ready", preview: "Recorded preview",
    source_availability: { connected: false, message: "Bookshelf is offline.", hint: "Reconnect Bookshelf." } } } });
  renderDataset();
  expect(await screen.findByText("Recorded preview")).toBeVisible();
  expect(screen.getByText(/Reconnect Bookshelf/)).toBeVisible();
  expect(screen.queryByRole("link", { name: "Make a tokeniser from it" })).toBeNull();
  expect(screen.queryByText("Ready")).toBeNull();
  // Its state's dot is not the ready colour: the label and the colour say the same thing.
  expect(screen.getByText("Source unavailable", { exact: true })).toHaveClass("status--unavailable");
  expect(screen.getByText("Source unavailable", { exact: true })).not.toHaveClass("status--ready");
});

it("offers a fresh upload form when a background build lost its temporary source", async () => {
  const user = userEvent.setup();
  fakeFetch({ [path]: { body: { ...dataset, status: "failed", error: {
    code: "upload_not_found", message: "The source upload is no longer available.", hint: "Upload again.",
  } } }, "/api/datasets": { body: [] } });
  renderDataset();
  await user.click(await screen.findByRole("link", { name: "Re-import source files" }));
  expect(await screen.findByLabelText("Choose files")).toBeVisible();
  expect(screen.getByLabelText("Source type")).toHaveValue("upload");
});

it("offers re-import when retrying an interrupted build discovers an expired upload", async () => {
  const user = userEvent.setup();
  fakeFetch({ [path]: { body: { ...dataset, status: "failed", error: {
    code: "dataset_interrupted", message: "The build was interrupted.",
  } } }, ["POST " + path + "/retry"]: { status: 400, body: { error: {
    code: "upload_not_found", message: "There is no upload with the id 'old'.", hint: "Upload again.",
  } } }, "/api/datasets": { body: [] } });
  renderDataset();
  await user.click(await screen.findByRole("button", { name: "Retry build" }));
  await user.click(await screen.findByRole("link", { name: "Re-import source files" }));
  expect(await screen.findByLabelText("Choose files")).toBeVisible();
});
