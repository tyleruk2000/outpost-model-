import { act, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, expect, it } from "vitest";
import type { DatasetInfo } from "../../api/types";
import { eventSources, fakeEventSource, fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { expectEveryControlExplained } from "../../test/explained";
import { Pipeline } from "./Pipeline";
import { PipelineCleaning } from "./PipelineCleaning";
import { PipelineProcessor } from "./PipelineProcessor";

const dataset: DatasetInfo = {
  id: "aaaaaaaaaaaa", name: "Field notebook", source_dir: null, files: [], skipped: [],
  train_chars: 4, val_chars: 1, preview: "plant", created_at: "2026-11-29",
};
const route = "/api/datasets/aaaaaaaaaaaa";
const ordinaryRule = {
  rule: "The last 10% of each document, by characters, is held back for validation.",
  seed: null, unit: "document", validation_fraction: 0.1,
};
const importedSource = {
  type: "text", label: "Imported field notebook", imported_from: "/fixtures/notebook", files: 1, chars: 100,
};
const examples = { train: { file: "data/train-part.parquet", row: { source: 0, doc: "field.txt", doc_index: 0, position: 10, chars: 4, text: "plan" } } };
const records = {
  stage: "records", format: "parquet", bytes: 135,
  files: [{ path: "data/train-part.parquet", split: "train", bytes: 135, rows: 1, sha256: "file-digest" }],
  splits: { train: { rows: 1, chars: 4, text_sha256: "split-digest" } },
  split_rule: { rule: "A recorded split rule.", seed: null, unit: "document", validation_fraction: 0.1 }, examples,
};
const oldRecords = {
  stage: "records", format: "text", convertible: true, files: [{ path: "train.txt", bytes: 4 }], example: "plan", conversion: null,
};
const sparkReceipt = { schema_version: 1, engine: "spark", engine_version: "4.1.4", documents: 2,
  train_chars: 17802, validation_chars: 1977, elapsed_seconds: 6.316,
  source_sha256: "a".repeat(64), output_sha256: "b".repeat(64) } as const;
const evidence = (stages: unknown[], version = 2) => ({
  dataset_id: dataset.id, format_version: version, fingerprint: version === 2 ? "content-digest" : null,
  data_folder: "/data/field", stages,
});
const excerpts = Object.fromEntries(["dataset_record", "get_batch"].map((name) => [
  "/api/source/" + name, { body: { name, file: "server/example.py", code: "pass", start_line: 1 } },
]));
beforeEach(fakeEventSource);

it("reads the selected cleaning rule even when the before and after passage bars are the same length", async () => {
  renderWithApp(<PipelineCleaning stage={{ stage: "cleaning", passages_in: 4, passages_out: 3, steps: [
    { name: "whitespace", label: "Tidy spaces", options: {}, passages_in: 4, passages_out: 4,
      chars_in: 32, chars_out: 30, changed: 2, dropped: 0, examples: [{ before: "field  notes", after: "field notes" }] },
    { name: "min_length", label: "Drop a short passage", options: {}, passages_in: 4, passages_out: 3,
      chars_in: 30, chars_out: 29, changed: 0, dropped: 1, examples: [{ removed: "q" }] },
  ] }} />);
  expect(screen.getByText(/Tidy spaces changed 2 passages.*4 remained.*32 to 30/)).toBeVisible();
  const bars = screen.getByRole("list", { name: "Passages before and after each cleaning step" });
  const tidySpaces = within(bars).getByRole("button", { name: /Tidy spaces/ });
  expect(within(tidySpaces).getAllByText("4")).toHaveLength(2);
  const user = userEvent.setup();
  expect(screen.getAllByText("field notes").map(example => example.textContent)).toEqual(["field  notes", "field notes"]);
  const drop = within(bars).getByRole("button", { name: /Drop a short passage/ });
  drop.focus();
  await user.keyboard("{Enter}");
  expect(drop).toHaveAttribute("aria-pressed", "true");
  expect(screen.getByText(/Drop a short passage changed 0 passages and removed 1.*3 remained/)).toBeVisible();
  expect(drop).toHaveFocus();
  expect(screen.queryByText("field notes")).not.toBeInTheDocument();
  expect(screen.getByRole("region", { name: "Recorded examples for Drop a short passage" })).toHaveTextContent("Removedq");
});

it("uses the saved Spark receipt and keeps both digests in expandable evidence", async () => {
  fakeFetch({ ...excerpts, [route + "/pipeline"]: { body: evidence([records]) } });
  renderWithApp(<Pipeline dataset={{ ...dataset, processor: "spark", processor_receipt: sparkReceipt }} />);
  const processor = await screen.findByRole("region", { name: "Text preparation" });
  expect(within(processor).getByRole("list", { name: "Text preparation steps" })).toHaveTextContent(/Extract.*Clean.*Split with Spark.*Save records/);
  const saved = within(processor).getByRole("region", { name: "Saved Spark receipt" });
  expect(saved).toHaveTextContent("Apache Spark 4.1.4");
  expect(saved).toHaveTextContent("Retained documents2");
  expect(saved).toHaveTextContent("Training characters17,802");
  expect(saved).toHaveTextContent("Validation characters1,977");
  expect(saved).toHaveTextContent("Spark stage6.316 s");
  expect(saved).toHaveTextContent(/exclude the separators/);
  expect(saved).toHaveTextContent(/Spark stage.*whole build/s);
  const summary = within(saved).getByText("Source and output digests", { selector: "summary" });
  expect(summary.parentElement).not.toHaveAttribute("open");
  await userEvent.click(summary);
  expect(summary.parentElement).toHaveAttribute("open");
  expect(within(saved).getByText(sparkReceipt.source_sha256)).toBeVisible();
  expect(within(saved).getByText(sparkReceipt.output_sha256)).toBeVisible();
});

it.each([
  { processorFields: {}, engine: "Python (default)", message: /The original split rule is unavailable/ },
  { processorFields: { processor: "spark", processor_receipt: null } as const, engine: "Apache Spark (local)", message: "Spark receipt unavailable." },
])("shows $engine when an older or incomplete manifest lacks a receipt", async ({ processorFields, engine, message }) => {
  fakeFetch({ ...excerpts, [route + "/pipeline"]: { body: evidence([]) } });
  renderWithApp(<Pipeline dataset={{ ...dataset, ...processorFields }} />);
  expect(await screen.findByText(engine)).toBeVisible();
  expect(screen.getByText(message)).toBeVisible();
  expect(screen.queryByRole("region", { name: "Saved Spark receipt" })).toBeNull();
  expect(screen.queryByText("Source and output digests")).toBeNull();
});

it.each([
  ["missing document count", { ...sparkReceipt, documents: undefined }],
  ["invalid character count", { ...sparkReceipt, validation_chars: -1 }],
  ["missing version", { ...sparkReceipt, engine_version: undefined }],
  ["missing time", { ...sparkReceipt, elapsed_seconds: undefined }],
  ["invalid time", { ...sparkReceipt, elapsed_seconds: Infinity }],
  ["invalid digest", { ...sparkReceipt, source_sha256: "incomplete" }],
  ["missing output digest", { ...sparkReceipt, output_sha256: undefined }],
])("leaves Spark evidence unavailable for a v1 receipt with %s", async (_reason, receipt) => {
  fakeFetch({ ...excerpts, [route + "/pipeline"]: { body: evidence([]) } });
  renderWithApp(<Pipeline dataset={{ ...dataset, processor: "spark",
    processor_receipt: receipt as DatasetInfo["processor_receipt"] }} />);
  const preparation = await screen.findByRole("region", { name: "Text preparation" });
  expect(within(preparation).getByText("Spark receipt unavailable.")).toBeVisible();
  expect(preparation).not.toHaveTextContent(/NaN|Infinity|Source and output digests/);
});

it("teaches the Python split when a new dataset records its rule", async () => {
  fakeFetch({ ...excerpts, [route + "/pipeline"]: { body: evidence([{ ...records, split_rule: ordinaryRule }]) } });
  renderWithApp(<Pipeline dataset={{ ...dataset, split_rule: ordinaryRule }} />);
  const preparation = await screen.findByRole("region", { name: "Text preparation" });
  expect(within(preparation).getByRole("list", { name: "Text preparation steps" }))
    .toHaveTextContent(/Extract.*Clean.*Split with Python.*Save records/);
});

it("describes both preserved rows and any new splits when an import records stored split rows", async () => {
  const split_rule = { rule: "Retain the imported training and validation rows. Hold back the final tenth of each new document.",
    unit: "document", validation_fraction: null, seed: null, stored_split_rows: true };
  fakeFetch({ ...excerpts, [route + "/pipeline"]: { body: evidence([{ ...records, split_rule }]) } });
  renderWithApp(<Pipeline dataset={{ ...dataset, split_rule }} />);
  const preparation = await screen.findByRole("region", { name: "Text preparation" });
  expect(preparation).toHaveTextContent("The lab kept the imported training and validation rows.");
  expect(preparation).toHaveTextContent("Any new documents were split separately with Python.");
  expect(preparation).not.toHaveTextContent("Split with Python");
});

it("shows the recorded funnel, example row, file and split digests and aligned shard bytes", async () => {
  fakeFetch({ ...excerpts, [route + "/pipeline"]: { body: evidence([
    { stage: "sources", documents: 1, skipped: 0, sources: [{ label: "Field notes", files: 1, chars: 5 }] },
    { stage: "cleaning", passages_in: 2, passages_out: 1, steps: [
      { name: "min_length", label: "Drop short passages", options: { min_chars: 3 }, passages_in: 2, passages_out: 1,
        chars_in: 6, chars_out: 5, changed: 0, dropped: 1, examples: [{ removed: "q" }] }] },
    records,
    { stage: "shards", encodings: [{ tokeniser_id: "first-encoder", dtype: "uint16", splits: { train: { tokens: 2, shards: 1, bytes: 4 } },
      example: { file: "train-00000.bin", bytes: ["04 00", "09 00"], ids: [4, 9], texts: ["p", " "] } }] },
    { stage: "loader", map_above_bytes: 16777216, modes: ["random", "epochs"] },
  ]) } });
  renderWithApp(<Pipeline dataset={dataset} />);
  expect(await screen.findByText("Field notes")).toBeVisible();
  expect(screen.getByRole("list", { name: "Passages before and after each cleaning step" })).toHaveTextContent("Drop short passages");
  expect(screen.getByText("Field notes").parentElement).toHaveTextContent("Source 1");
  expect(screen.getByText("q")).toBeVisible();
  expect(screen.getByText("min_chars = 3")).not.toBeVisible();
  await userEvent.click(screen.getByText("Rule settings", { selector: "summary" }));
  expect(screen.getByText("min_chars = 3")).toBeVisible();
  expect(screen.getByText(/A recorded split rule\./)).toBeVisible();
  expect(screen.getByText("plan")).toBeVisible();
  expect(screen.getByText("content-digest")).toBeVisible();
  await userEvent.click(screen.getByText("Files and hashes"));
  expect(screen.getByText("file-digest")).toBeVisible();
  expect(screen.getByText("split-digest")).toBeVisible();
  const bytes = screen.getByRole("table", { name: /train-00000.bin/ });
  expect(within(bytes).getByRole("row", { name: "09 00 9 ␣" })).toBeVisible();
  expect(screen.getByText(/16,777,216/)).toBeVisible();
  expect(screen.getByRole("link", { name: "DataTrove" })).toHaveAttribute("rel", "noreferrer");
});

it("preserves ids when the tokeniser has gone", async () => {
  fakeFetch({ ...excerpts, [route + "/pipeline"]: { body: evidence([
    { stage: "shards", encodings: [{ tokeniser_id: "missing", dtype: "uint32", splits: {},
      example: { file: "val.bin", bytes: ["23 01 00 00"], ids: [291], texts: null } }] },
  ]) } });
  renderWithApp(<Pipeline dataset={dataset} />);
  expect(await screen.findByRole("row", { name: "23 01 00 00 291 Unavailable" })).toBeVisible();
});

it("waits for confirmation before removing kept files and accepts cancellation by keyboard", async () => {
  const fetch = fakeFetch({ ...excerpts, [route + "/pipeline"]: { body: evidence([records]) },
    ["DELETE " + route + "/old-files"]: { body: { ...dataset, converted: { at: "today", old_files: ["train.txt", "val.txt"], old_files_kept: false } } } });
  renderWithApp(<Pipeline dataset={{ ...dataset, converted: { at: "today", old_files: ["train.txt", "val.txt"], old_files_kept: true } }} />);
  const remove = await screen.findByRole("button", { name: "Remove old text files" });
  await userEvent.click(remove);
  const cancel = screen.getByRole("button", { name: "Keep text files" });
  expect(cancel).toHaveFocus();
  await userEvent.keyboard("{Enter}");
  expect(remove).toHaveFocus();
  expect(fetch.mock.calls.filter(([path]) => String(path).endsWith("/old-files"))).toHaveLength(0);
  await userEvent.click(remove);
  await userEvent.click(screen.getByRole("button", { name: "Confirm removal" }));
  expect(await screen.findByText("The old text files have been removed.")).toBeVisible();
  expect(fetch.mock.calls.filter(([path, init]) => String(path).endsWith("/old-files") && init?.method === "DELETE")).toHaveLength(1);
});

it("keeps conversion explicit, tracks only its own events and recovers from a background failure", async () => {
  let state: unknown = null;
  const fetch = fakeFetch({ ...excerpts, [route + "/pipeline"]: () => ({ body: evidence([
    { ...oldRecords, conversion: state }, { stage: "shards", encodings: [] },
  ], 1) }),
    ["POST " + route + "/convert"]: () => { state = { state: "converting" }; return { body: { ...dataset, converting: true } }; } });
  renderWithApp(<Pipeline dataset={dataset} />);
  const convert = await screen.findByRole("button", { name: "Convert to Parquet" });
  expectEveryControlExplained();
  expect(screen.getByText(/No token shards/)).toBeVisible();
  expect(fetch.mock.calls.some(([, init]) => init?.method === "POST")).toBe(false);
  await userEvent.click(convert);
  expect(await screen.findByText(/Conversion in progress/)).toBeVisible();
  const countRequests = () => fetch.mock.calls.filter(([url]) => String(url).endsWith("/pipeline")).length;
  const count = countRequests();
  act(() => {
    eventSources[0]?.emit({ type: "dataset.progress", dataset_id: "other", stage: "convert", done: 99, total: 100 });
    eventSources[0]?.emit({ type: "dataset.progress", dataset_id: dataset.id, stage: "convert", done: 2, total: 7 });
  });
  expect(screen.getByText(/2 of 7 documents/)).toBeVisible();
  expect(countRequests()).toBe(count);
  state = { state: "failed", error: { code: "conversion_failed", message: "Could not write records.", hint: "Free disk space." } };
  act(() => eventSources[0]?.emit({ type: "dataset.conversion_failed", dataset_id: dataset.id }));
  expect(await screen.findByText("Could not write records.")).toBeVisible();
  expect(screen.getByText("Free disk space.")).toBeVisible();
  expect(screen.getByRole("button", { name: "Convert to Parquet" })).toBeEnabled();
});

it("shows loading, the server's error and retry, and the empty stage list", async () => {
  let ready = false;
  fakeFetch({ ...excerpts, [route + "/pipeline"]: () => ready ? { body: evidence([]) } : {
    status: 500, body: { error: { code: "shards_unreadable", message: "Cannot read the manifest.", hint: "Check the folder." } },
  } });
  renderWithApp(<Pipeline dataset={dataset} />);
  expect(screen.getByText("Loading pipeline…")).toBeVisible();
  expect(await screen.findByText("Cannot read the manifest.")).toBeVisible();
  ready = true;
  await userEvent.click(screen.getByRole("button", { name: "Try again" }));
  expect(await screen.findByText("No pipeline stages recorded")).toBeVisible();
});

it("keeps the old files available when the server refuses removal", async () => {
  fakeFetch({ ...excerpts, [route + "/pipeline"]: { body: evidence([records]) },
    ["DELETE " + route + "/old-files"]: { status: 409, body: {
      error: { code: "records_damaged", message: "The record files differ from the manifest.", hint: "Keep the old text files." },
    } } });
  renderWithApp(<Pipeline dataset={{ ...dataset, converted: { at: "today", old_files: ["train.txt", "val.txt"], old_files_kept: true } }} />);
  await userEvent.click(await screen.findByRole("button", { name: "Remove old text files" }));
  await userEvent.click(screen.getByRole("button", { name: "Confirm removal" }));
  expect(await screen.findByText("The record files differ from the manifest.")).toBeVisible();
  expect(screen.getByText("Keep the old text files.")).toBeVisible();
  expect(screen.queryByText("The old text files have been removed.")).toBeNull();
  await userEvent.click(screen.getByRole("button", { name: "Keep text files" }));
  expect(screen.getByRole("button", { name: "Remove old text files" })).toHaveFocus();
});

it("shows one kept document when cleaning removed a second document entirely", async () => {
  const skipped = [{ path: "short.txt", reason: "Cleaning removed every passage of it.", source: 0 }];
  fakeFetch({ ...excerpts, [route + "/pipeline"]: { body: evidence([
    { stage: "sources", documents: 1, skipped: skipped.length, sources: [{ label: "Two files", files: 1, chars: 100 }] },
  ]) } });
  renderWithApp(<Pipeline dataset={{ ...dataset, files: [{path: "field.txt", chars: 100}], skipped }} />);
  const counts = await screen.findByText(/Documents kept/);
  expect(counts).toHaveTextContent("Documents kept 1 · Skipped 1");
});

it("reports saved record totals for a conversion whose split sizes contradict the default rule", async () => {
  const converted = { at: "today", old_files: ["train.txt", "val.txt"], old_files_kept: true };
  const split_rule = { ...records.split_rule, rule: "The last 10% of each document is held back." };
  fakeFetch({ ...excerpts, [route + "/pipeline"]: { body: evidence([{ ...records,
    split_rule,
    splits: { train: { rows: 1, chars: 75, text_sha256: "train" }, validation: { rows: 1, chars: 25, text_sha256: "val" } },
  }]) } });
  renderWithApp(<Pipeline dataset={{ ...dataset, converted, split_rule, files: [{ path: "field.txt", chars: 100 }], train_chars: 75, val_chars: 25 }} />);
  const preparation = await screen.findByRole("region", { name: "Text preparation" });
  expect(preparation).toHaveTextContent("Conversion kept the saved training and validation text and wrote it as records.");
  expect(preparation).not.toHaveTextContent("Split with Python");
  expect(await screen.findByText(/Conversion preserved/)).toBeVisible();
  expect(screen.getByRole("region", { name: "validation records" })).toHaveTextContent("Characters 25");
  expect(screen.queryByText(/last 10%|Split seed/)).toBeNull();
});

const convertedDataset = { at: "today", old_files: ["train.txt", "val.txt"], old_files_kept: true };
const retainedRule = { ...records.split_rule, validation_fraction: null, stored_split_rows: true };

it.each([
  { history: "new Python", fields: { split_rule: ordinaryRule },
    claim: /Python holds back the final tenth of each prepared document/ },
  { history: "an import with cleaning", fields: { split_rule: ordinaryRule, sources: [importedSource],
    cleaning: { steps: [{ name: "whitespace" }] } },
    claim: /Python holds back the final tenth of each prepared document/ },
  { history: "an import with no cleaning history", fields: { split_rule: ordinaryRule, sources: [importedSource] },
    claim: /Cleaning history is unavailable.*cannot tell whether this build kept the imported split/ },
  { history: "unrecognised historical rule prose", fields: { split_rule: { ...ordinaryRule,
    rule: "Hold back a tenth chosen from each document." } },
    claim: /The current character counts cannot tell us how those assignments were made/ },
  { history: "new Spark", fields: { processor: "spark", processor_receipt: sparkReceipt } as const,
    claim: /Spark holds back the final tenth of each prepared document/ },
  { history: "preserved import", fields: { split_rule: retainedRule },
    claim: /Imported rows keep their existing split labels/ },
  { history: "mixed sources", fields: { split_rule: retainedRule, files: [{ path: "new.txt", chars: 100 }] },
    claim: /For new documents, Python uses the final tenth/ },
  { history: "converted mixed sources", fields: { converted: convertedDataset, split_rule: retainedRule },
    claim: /Existing training and validation text went straight into the corresponding records/ },
  { history: "unknown old records", fields: {},
    claim: /character counts cannot tell us how those assignments were made/ },
  { history: "Spark without split evidence", fields: { processor: "spark" } as const,
    claim: /character counts cannot tell us how those assignments were made/ },
])("explains $history without changing the saved evidence", async ({ fields, claim }) => {
  const fetch = fakeFetch({});
  renderWithApp(<PipelineProcessor dataset={{ ...dataset, ...fields }} />);
  const preparation = within(screen.getByRole("region", { name: "Text preparation" }));
  const details = preparation.getByText("How splitting works", { selector: "summary" });
  expect(details.parentElement).not.toHaveAttribute("open");
  await userEvent.click(details);
  const expanded = within(details.parentElement!);
  expect(expanded.getByText(claim)).toBeVisible();
  expect(expanded.getByText(/Illustrative example/)).toBeVisible();
  expect(expanded.getByText(/data leakage/)).toBeVisible();
  expect(fetch).not.toHaveBeenCalled();
});

it("explains each remaining preparation stage and distinguishes examples from recorded cleaning", async () => {
  fakeFetch({ ...excerpts, [route + "/pipeline"]: { body: evidence([]) } });
  renderWithApp(<Pipeline dataset={{ ...dataset, cleaning: { steps: [] } }} />);
  const prep = within(await screen.findByRole("region", { name: "Text preparation" }));
  for (const [name, claim] of [
    ["How extraction works", /PDF.*text layer/],
    ["How cleaning works", /No cleaning rules were recorded for this dataset/],
    ["How saving works", /saved training and validation text/],
  ] as const) {
    const summary = prep.getByText(name, { selector: "summary" });
    await userEvent.click(summary);
    const expanded = within(summary.parentElement!);
    expect(expanded.getByText(claim)).toBeVisible();
    expect(expanded.getByText(/Illustrative example/)).toBeVisible();
    expect(expanded.getByRole("link")).toHaveAttribute("href", expect.stringContaining("/guides/data-pipeline"));
  }
});


it("teaches the retained 75/25 cuts from an export without historical row markers", async () => {
  const stored = { ...records, split_rule: ordinaryRule,
    splits: { train: { rows: 1, chars: 75, text_sha256: "train" }, validation: { rows: 1, chars: 25, text_sha256: "val" } },
  };
  fakeFetch({ ...excerpts, [route + "/pipeline"]: { body: evidence([stored]) } });
  renderWithApp(<Pipeline dataset={{ ...dataset, split_rule: ordinaryRule, sources: [importedSource], cleaning: { steps: [] },
    files: [{ path: "field.txt", chars: 100 }], train_chars: 75, val_chars: 25 }} />);
  const preparation = within(screen.getByRole("region", { name: "Text preparation" }));
  expect(preparation.getByRole("heading", { name: "Keep imported split points" })).toBeVisible();
  expect(preparation.queryByRole("heading", { name: "Split with Python" })).not.toBeInTheDocument();
  await userEvent.click(preparation.getByText("How splitting works", { selector: "summary" }));
  expect(preparation.getByText(/An imported document keeps the amount of text assigned to each split/)).toBeVisible();
  expect(await screen.findByRole("region", { name: "train records" })).toHaveTextContent("Characters 75");
  expect(screen.getByRole("region", { name: "validation records" })).toHaveTextContent("Characters 25");
  expect(screen.getByText(/The lab kept the split points from the imported documents/)).toBeVisible();
  expect(screen.queryByText(ordinaryRule.rule, { exact: false })).not.toBeInTheDocument();
});
