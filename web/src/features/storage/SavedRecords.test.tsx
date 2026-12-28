import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { SavedRecords, type CatalogueRow } from "./SavedRecords";

afterEach(() => vi.unstubAllGlobals());

const corpus: CatalogueRow = { id: "pair_" + "a".repeat(64), name: "Embedding corpus “Relay notes”", bytes: 52_000, used_by: ["run 0123456789ab"], draft: true };
const report: CatalogueRow = { id: "older-development-reports", name: "2 older development reports (replaced by a later rerun)", bytes: 9_000, used_by: [] };
const empty = { "/api/deletions/practice-attempt": { body: [] }, "/api/deletions/thinking-run": { body: [] }, "/api/deletions/thinking-steps-run": { body: [] }, "/api/deletions/learn-lookup-run": { body: [] }, "/api/deletions/agent-safety": { body: [] }, "/api/deletions/course-progress": { body: [] }, "/api/deletions/embedding-corpus": { body: [] }, "/api/deletions/minilm-file": { body: [] }, "/api/deletions/model-tree": { body: [] }, "/api/deletions/edge-bench": { body: [] }, "/api/deletions/intervention-map": { body: [] }, "/api/deletions/inference-record": { body: [] }, "/api/deletions/notes-snapshot": { body: [] }, "/api/deletions/chat-export": { body: [] }, "/api/deletions/recorder-session": { body: [] }, "/api/deletions/outpost-chat-set": { body: [] }, "/api/deletions/outpost-chat-comparison": { body: [] }, "/api/deletions/knowledge-snapshot": { body: [] }, "/api/deletions/knowledge-search": { body: [] }, "/api/deletions/knowledge-comparison": { body: [] }, "/api/deletions/qwen-example-set": { body: [] }, "/api/deletions/gpt2-copy": { body: [] }, "/api/deletions/gpt2-preparation": { body: [] }, "/api/deletions/qwen-copy": { body: [] }, "/api/deletions/hub-lesson-download": { body: [] },"/api/deletions/qwen-preparation": { body: [] }, "/api/deletions/qwen-training-run": { body: [] }, "/api/deletions/qwen-evaluation": { body: [] }, "/api/deletions/qwen-export": { body: [] }, "/api/deletions/remote-run-export": { body: [] }, "/api/deletions/remote-run-mistral-files": { body: [] }, "/api/deletions/remote-run-mistral-run": { body: [] }, "/api/deletions/evaluation": { body: [] }, "/api/deletions/distil-set": { body: [] }, "/api/deletions/distil-student": { body: [] }, "/api/deletions/narrow-run": { body: [] } };

it("lists exports for Workers AI with where they were made, when they are sent, and that deleting one deletes nothing on Cloudflare", async () => {
  const row: CatalogueRow = { id: "a".repeat(32), name: "Export for Workers AI: Mistral adapter ffffffffffff, step 12", bytes: 6_833_000, used_by: [] };
  fakeFetch({ ...empty, "/api/deletions/remote-run-export": { body: [row] } });
  renderWithApp(<SavedRecords />);
  const group = within(await screen.findByRole("region", { name: "Exports for Workers AI" }));
  expect(await group.findByText("Export for Workers AI: Mistral adapter ffffffffffff, step 12")).toBeVisible();
  expect(group.getByText(/The lab sends them only when you press Send to Cloudflare/)).toBeVisible();
  expect(group.getByText(/Deleting one here deletes nothing on Cloudflare/)).toBeVisible();
  expect(group.getByText(/the adapter's numbers, learnt from the text it was trained on/)).toBeVisible();
  expect(group.getByRole("link", { name: "Train, Run elsewhere" })).toHaveAttribute("href", "/train/run-elsewhere");
  expect(group.getByRole("button", { name: `Delete: ${row.name}` })).toBeVisible();
});

it("lists Mistral's downloaded files with their size and where to download them again", async () => {
  const row: CatalogueRow = { id: "Mistral-7B-Instruct-v0.2-f34bdf28", name: "Mistral 7B Instruct v0.2 model files (Mistral-7B-Instruct-v0.2-f34bdf28)", bytes: 14_485_829_002, used_by: [] };
  fakeFetch({ ...empty, "/api/deletions/remote-run-mistral-files": { body: [row] } });
  renderWithApp(<SavedRecords />);
  const group = within(await screen.findByRole("region", { name: "Mistral 7B model files" }));
  expect(await group.findByText(row.name)).toBeVisible();
  expect(group.getByText(/Download them again from Train, Run elsewhere/)).toBeVisible();
  expect(group.getByRole("button", { name: `Delete: ${row.name}` })).toBeVisible();
  expect(within(screen.getByRole("region", { name: "Mistral adapter runs" })).getByText("None saved now.")).toBeVisible();
});

it("shows each group with what it takes and what still uses it", async () => {
  fakeFetch({ ...empty, "/api/deletions/embedding-corpus": { body: [corpus] }, "/api/deletions/minilm-file": { body: [report] } });
  renderWithApp(<SavedRecords />);
  const corpora = within(await screen.findByRole("region", { name: "Embedding corpora" }));
  expect(await corpora.findByText((_, element) => element?.tagName === "P" && element.textContent === "1 saved, 52 kB measured now.")).toBeVisible();
  expect(corpora.getByText("Used by run 0123456789ab.")).toBeVisible();
  expect(corpora.getByText(/with an unsaved grading draft/)).toBeVisible();
  expect(within(screen.getByRole("region", { name: "Knowledge practice attempts" })).getByText("None saved now.")).toBeVisible();
  expectEveryControlExplained();
});

it("deletes an item after its preview and focuses the line saying what went", async () => {
  let rows = [report];
  fakeFetch({ ...empty, "/api/deletions/minilm-file": () => ({ body: rows }),
    "/api/deletions/minilm-file/older-development-reports": { body: { items: [{ id: "c".repeat(64), name: "Development report cccccccccccc (replaced by a later rerun)",
      path: `minilm-exports/retrieval-development/${"c".repeat(64)}`, files: 1, bytes: 9_000, used_by: [] }], files: 1, bytes: 9_000, used_by: [], working: null, token: "1.r" } },
    "POST /api/deletions/minilm-file/older-development-reports": () => { rows = []; return { body: { files: 1, bytes: 9_000, deleted: [] } }; } });
  renderWithApp(<SavedRecords />);
  await userEvent.click(await screen.findByRole("button", { name: `Delete: ${report.name}` }));
  const question = await screen.findByRole("region", { name: "Delete 2 older development reports (replaced by a later rerun)?" });
  await userEvent.click(within(question).getByRole("button", { name: "Delete what is listed" }));
  const done = await screen.findByText(`Deleted ${report.name} (9.0 kB).`);
  await waitFor(() => expect(done).toHaveFocus());
  expect(await within(screen.getByRole("region", { name: "MiniLM exports, ONNX comparisons and older reports" })).findByText("None saved now.")).toBeVisible();
});

it("a corpus a run uses is listed but its delete stays out of reach", async () => {
  fakeFetch({ ...empty, "/api/deletions/embedding-corpus": { body: [corpus] },
    [`/api/deletions/embedding-corpus/${corpus.id}`]: { body: { items: [{ id: corpus.id, name: corpus.name, files: 1, bytes: 52_000, used_by: ["run 0123456789ab"] }],
      files: 1, bytes: 52_000, used_by: ["run 0123456789ab"], working: null, token: "1.c" } } });
  renderWithApp(<SavedRecords />);
  await userEvent.click(await screen.findByRole("button", { name: `Delete: ${corpus.name}` }));
  expect(await screen.findByText(/^Still used by run 0123456789ab\./)).toBeVisible();
  expect(screen.getByRole("button", { name: "Delete what is listed" })).toBeDisabled();
});

it("shows loading, then each group's error with Try again", async () => {
  fakeFetch({ ...empty, "/api/deletions/practice-attempt": { status: 500, body: { error: { code: "boom", message: "Could not list them.", hint: null } } } });
  renderWithApp(<SavedRecords />);
  expect(screen.getByText("Measuring knowledge practice attempts…")).toBeVisible();
  expect(await screen.findByRole("alert")).toHaveTextContent("Could not list them.");
});

it("lists notes snapshots, and one a dataset was made from cannot be deleted", async () => {
  const kept: CatalogueRow = { id: "c0ffee000000-1", name: "Snapshot 1 of “Station notes”", bytes: 4_000,
    used_by: ["dataset “d” (0123456789ab), made from this snapshot"] };
  fakeFetch({ ...empty, "/api/deletions/notes-snapshot": { body: [kept] },
    "/api/deletions/notes-snapshot/c0ffee000000-1": { body: { items: [
      { id: kept.id, kind: "notes snapshot", name: kept.name, path: "notes/c0ffee000000/snapshots/1", files: 1, bytes: 1_000, used_by: kept.used_by },
      { id: "b".repeat(64), kind: "page text", name: "Text of “Station.md”, kept by no other snapshot", path: `notes/c0ffee000000/blobs/${"b".repeat(64)}`,
        files: 1, bytes: 3_000, used_by: [] }], files: 2, bytes: 4_000, used_by: [], working: null, token: "1.n" } } });
  renderWithApp(<SavedRecords />);
  const group = within(await screen.findByRole("region", { name: "Notes snapshots" }));
  await userEvent.click(await group.findByRole("button", { name: `Delete: ${kept.name}` }));
  expect(await screen.findByText(`notes/c0ffee000000/blobs/${"b".repeat(64)}`)).toBeVisible();
  expect(screen.getByRole("button", { name: "Delete what is listed" })).toBeDisabled();
  expectEveryControlExplained();
});

it("lists course progress, deletes one course's after its preview, and says what stays", async () => {
  const progress: CatalogueRow = { id: "how-a-language-model-writes", name: "Course progress: How a language model writes", bytes: 1_200, used_by: [] };
  let rows = [progress];
  fakeFetch({ ...empty, "/api/deletions/course-progress": () => ({ body: rows }),
    [`/api/deletions/course-progress/${progress.id}`]: { body: { items: [{ id: progress.id, name: progress.name, path: `courses/${progress.id}.json`, files: 1, bytes: 1_200, used_by: [] }],
      files: 1, bytes: 1_200, used_by: [], working: null, token: "1.p" } },
    [`POST /api/deletions/course-progress/${progress.id}`]: () => { rows = []; return { body: { files: 1, bytes: 1_200, deleted: [] } }; } });
  renderWithApp(<SavedRecords />);
  const group = within(await screen.findByRole("region", { name: "Course progress" }));
  expect(group.getByText(/what the lessons made in the lab \(datasets, tokenisers, runs\) stays/)).toBeVisible();
  await userEvent.click(await group.findByRole("button", { name: `Delete: ${progress.name}` }));
  await userEvent.click(within(await screen.findByRole("region", { name: "Delete course progress: How a language model writes?" })).getByRole("button", { name: "Delete what is listed" }));
  expect(await screen.findByText("Deleted course progress: How a language model writes (1.2 kB).")).toBeVisible();
});

it("says a GPT-2 copy made by earlier code can no longer be opened, and offers its deletion", async () => {
  const note = "This copy was made by other GPT-2 code than the lab has now, so it can no longer be opened. You can delete it here, then admit the model again.";
  const older: CatalogueRow = { id: "asset_" + "a".repeat(32), name: "GPT-2 copy aaaaaaaaaaaa of source local-gpt2 (made by earlier code)", bytes: 498_000_000, used_by: [], note };
  const run: CatalogueRow = { id: "11111111-1111-4111-8111-111111111111", name: "Own-examples training run 11111111", bytes: 70_000_000, used_by: [] };
  fakeFetch({ ...empty, "/api/deletions/gpt2-copy": { body: [older] }, "/api/deletions/qwen-training-run": { body: [run] } });
  renderWithApp(<SavedRecords />);
  const copies = within(await screen.findByRole("region", { name: "GPT-2 copies" }));
  expect(await copies.findByText(note)).toBeVisible();
  expect(copies.getByRole("button", { name: `Delete: ${older.name}` })).toBeEnabled();
  const runs = within(screen.getByRole("region", { name: "Own-examples training runs" }));
  expect(await runs.findByRole("button", { name: `Delete: ${run.name}` })).toBeEnabled();
  for (const title of ["GPT-2 preparations", "Qwen copy", "Own-examples preparations"])
    expect(within(screen.getByRole("region", { name: title })).getByText("None saved now.")).toBeVisible();
  expectEveryControlExplained();
});

it("lists saved recorder captures, so each can be deleted from Storage", async () => {
  const capture: CatalogueRow = { id: "session-1", name: "Saved capture session-1 with qwen3:0.6b, 2026-12-18 10:00", bytes: 4_096, used_by: [] };
  fakeFetch({ ...empty, "/api/deletions/recorder-session": { body: [capture] } });
  renderWithApp(<SavedRecords />);
  const captures = within(await screen.findByRole("region", { name: "Recorder captures" }));
  expect(await captures.findByRole("button", { name: `Delete: ${capture.name}` })).toBeEnabled();
  expect(captures.getByRole("link", { name: "Outpost recorder, Saved captures" })).toHaveAttribute("href", "/recorder?view=captures");
  expectEveryControlExplained();
});
