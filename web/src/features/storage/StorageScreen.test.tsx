import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it } from "vitest";
import { eventSources, fakeEventSource, fakeFetch, type Routes } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { ArchiveSetting } from "./ArchiveSetting";
import { StorageScreen } from "./StorageScreen";
import { explanationFor } from "../../content/controls";

const run = { type: "run", id: "r", name: "A run", bytes: 1_100_000, archived: false, archived_bytes: 0 };
const storage = { data_dir: "/lab", total_bytes: 4e9, free_bytes: 2e9, items: [run],
  archive: { path: "/mounted/archive", connected: true, free_bytes: 3e9 }, transfers: [] };
const moving = { type: "storage.progress", run_id: "r", action: "archive", status: "running", done: 0, total: 1e6, error: null };
// Other saved records (SavedRecords.tsx): none, unless a test says otherwise.
const noRecords = { "/api/deletions/practice-attempt": { body: [] }, "/api/deletions/thinking-run": { body: [] }, "/api/deletions/thinking-steps-run": { body: [] }, "/api/deletions/learn-lookup-run": { body: [] }, "/api/deletions/agent-safety": { body: [] }, "/api/deletions/course-progress": { body: [] }, "/api/deletions/embedding-corpus": { body: [] }, "/api/deletions/minilm-file": { body: [] }, "/api/deletions/model-tree": { body: [] }, "/api/deletions/edge-bench": { body: [] }, "/api/deletions/intervention-map": { body: [] }, "/api/deletions/inference-record": { body: [] }, "/api/deletions/notes-snapshot": { body: [] }, "/api/deletions/chat-export": { body: [] }, "/api/deletions/recorder-session": { body: [] }, "/api/deletions/outpost-chat-set": { body: [] }, "/api/deletions/outpost-chat-comparison": { body: [] }, "/api/deletions/knowledge-snapshot": { body: [] }, "/api/deletions/knowledge-search": { body: [] }, "/api/deletions/knowledge-comparison": { body: [] }, "/api/deletions/qwen-example-set": { body: [] }, "/api/deletions/evaluation": { body: [] }, "/api/deletions/distil-set": { body: [] }, "/api/deletions/distil-student": { body: [] }, "/api/deletions/narrow-run": { body: [] } };
function open(routes: Routes = {}) {
  const requests = fakeFetch({ "/api/storage": { body: storage }, "/api/runs": { body: [{ id: "r", status: "finished" }] }, ...noRecords, ...routes });
  renderWithApp(<StorageScreen />);
  return requests;
}
describe("Storage", () => {
  beforeEach(fakeEventSource);
  it("explains which disk space is measured without starting a speed test or editing storage", async () => {
    const requests = open();
    const user = userEvent.setup();
    const help = await screen.findByRole("button", { name: "Help with local disk" });
    const archive = screen.getByLabelText("Archive folder");
    await user.clear(archive);
    await user.type(archive, "/separate/practice/archive");
    help.focus();
    await user.keyboard("{Enter}");
    expect(screen.getByRole("region", { name: "About local disk" })).toHaveTextContent(/catalogue.*storage locations.*working memory/i);
    const guide = screen.getByRole("link", { name: /read storage figures from a terminal/i });
    expect(guide).toHaveAttribute("href", "/guides/storage-and-timing#read-storage-figures-from-a-terminal");
    guide.focus();
    await user.keyboard("{Escape}");
    expect(help).toHaveFocus();
    expect(archive).toHaveValue("/separate/practice/archive");
    expect(requests.mock.calls.every(([, init]) => !init?.method || init.method === "GET")).toBe(true);
  });

  it("only reads the exact saved-file inventory on request and previews a target without applying it", async () => {
    const held = { measured_bytes: 3000, recorded_bytes: 0, recorded_files: 0, unknown_files: 0, exact_bytes: 3000 };
    const removable = { ...held, measured_bytes: 1000, exact_bytes: 1000 };
    const retained = { ...held, measured_bytes: 2000, exact_bytes: 2000 };
    const snapshot = { format: "snapshot", step: 2, bytes: 1000, byte_source: "measured", availability: "readable",
      ownership: "registered", eligible: true, protected: [], would_remove: false };
    const recorded = { version: 1, mode: "keep_all" };
    const path = "/api/runs/r/retention/preview";
    const requests = open({ [`POST ${path}`]: init => {
      const body = JSON.parse(String(init?.body));
      const proposing = Boolean(body.policy);
      return { body: { run_id: run.id, placement: "settled", supports_policy: true, policy_status: "keep_all_default",
        recorded_policy: recorded, preview_policy: body.policy ?? recorded, plan_state: proposing ? "protected_excess" : "keep_all",
        entries: [{ ...snapshot, would_remove: proposing }], totals: { held, retained, removable }, continuation: "unverified",
        protected_excess_bytes: proposing ? 1500 : null, estimate: null } };
    } });
    const user = userEvent.setup();
    const row = within(await screen.findByRole("group", { name: run.name }));
    const preview = row.getByRole("button", { name: "Preview saved files" });
    expect(requests.mock.calls.some(([address]) => address === path)).toBe(false);
    preview.focus();
    await user.keyboard("{Enter}");
    const panel = within(await row.findByRole("region", { name: "Saved files and their limit" }));
    expect(await panel.findByText(/3,000 bytes measured/)).toBeVisible();
    expect(panel.getByText("No files deleted by this preview.")).toBeVisible();
    // The data folder is not enrolled (the response does not say it is): nothing can be removed from here.
    expect(panel.getByText(/Removing files is switched off/)).toBeVisible();
    expect(within(panel.getByRole("region", { name: "Saved files" })).getByRole("cell", { name: "Snapshot" })).toBeVisible();
    await user.type(panel.getByRole("textbox", { name: "Proposed limit in bytes" }), "500");
    await user.click(panel.getByRole("button", { name: "Preview this limit" }));
    expect(await panel.findByText(/1,000 bytes could be removed/)).toBeVisible();
    expect(panel.getByText("2,000 bytes would be kept.")).toBeVisible();
    expect(panel.getByText(/1,500 bytes above the limit must be kept anyway/)).toBeVisible();
    expect(panel.getByRole("cell", { name: "Removed" })).toBeVisible();
    expectEveryControlExplained();
    expect(panel.queryByRole("button", { name: /^(Confirm and apply|Review removal|Check continued training|Delete)$/ })).toBeNull();
    expect(requests.mock.calls.filter(([, init]) => init?.method === "POST").map(([address, init]) =>
      [address, JSON.parse(String(init?.body))])).toEqual([[path, {}],
      [path, { policy: { version: 1, mode: "limit_bytes", limit_bytes: 500, keep_initial: true, keep_final: true } }]]);
    await user.click(panel.getByRole("button", { name: "Close saved-file preview" }));
    expect(preview).toHaveFocus();
    expect(row.queryByRole("region", { name: "Saved files and their limit" })).toBeNull();
  });

  it("keeps a damaged run visible with its error and disables its actions even with cached run information", async () => {
    const error = { code: "archive_files", message: "The archive record cannot be read.", hint: "Check the run folder." };
    open({ "/api/storage": { body: { ...storage, items: [{ ...run, archived: null, bytes: null, error }] } } });
    const row = within(await screen.findByRole("group", { name: run.name }));
    expect(await row.findByRole("alert")).toHaveTextContent(error.message);
    expect(row.getByRole("alert")).toHaveTextContent(error.hint);
    expect(row.getByText(run.id)).toBeVisible();
    expect(row.getByText("Size unknown")).toBeVisible();
    expect(row.getByRole("button", { name: "Archive" })).toBeDisabled();
    expect(row.getByRole("button", { name: "Delete" })).toBeDisabled();
    expect(row.queryByRole("link")).toBeNull();
    expect(screen.queryByText("No stored items")).toBeNull();
  });
  it("reads item sizes, resumes progress on reload and refreshes placement only after verification", async () => {
    let complete = false;
    const requests = open({ "/api/storage": () => ({ body: { ...storage, transfers: complete ? [{ ...moving, status: "done" }] : [moving],
      items: complete ? [{ ...run, archived: true, archived_bytes: 1e6 }] : [run] } }) });
    const row = within(await screen.findByRole("group", { name: run.name }));
    expect(row.getByText(/1.1 MB/)).toBeVisible();
    expect(screen.getByText(/Stored item sizes can include weights on another drive/)).toBeVisible();
    expect(row.getByRole("button", { name: "Archive" })).toHaveAttribute("aria-disabled", "true");
    act(() => eventSources[0]?.emit({ ...moving, done: 1e6 }));
    expect(await row.findByText(/1.0 MB of 1.0 MB/)).toBeVisible();
    expect(row.getByText(/All counted bytes have been copied.*checking the transfer/)).toBeVisible();
    expect(row.getByRole("button", { name: "Delete" })).toBeDisabled();
    expect(requests.mock.calls.filter(([url]) => url === "/api/storage")).toHaveLength(1);
    complete = true;
    act(() => eventSources[0]?.emit({ ...moving, done: 1e6, status: "done" }));
    expect(await row.findByRole("button", { name: "Restore" })).toBeEnabled();
    expect(row.getByText(/100 kB local/)).toBeVisible();
    expect(row.getByText(/1.0 MB in archive \(last recorded\)/)).toBeVisible();
  });
  it("says what Archive copies for a private run, as the server reports it", async () => {
    open({ "/api/storage": { body: { ...storage, items: [
      { ...run, private: true, saved_steps_hold_text: true },
      { ...run, id: "g", name: "GPT run", private: true, saved_steps_hold_text: false },
      { ...run, id: "u", name: "Unread run", private: null, saved_steps_hold_text: false },
      { ...run, id: "p", name: "Public run", private: false, saved_steps_hold_text: true },
      { ...run, id: "a", name: "Archived run", archived: true, archived_bytes: 1e6, private: true, saved_steps_hold_text: true },
    ] } } });
    const encoder = within(await screen.findByRole("group", { name: run.name }));
    expect(encoder.getByText(/saved steps contain a copy of its private text.*not on a synced or shared drive/)).toBeVisible();
    expect(within(screen.getByRole("group", { name: "GPT run" })).getByText(/saved weights may repeat parts of it.*synced or shared drive/)).toBeVisible();
    expect(within(screen.getByRole("group", { name: "Unread run" })).getByText(/cannot read whether this run's input was private/)).toBeVisible();
    expect(within(screen.getByRole("group", { name: "Public run" })).queryByText(/Archive asks no question before copying them/)).toBeNull();
    expect(within(screen.getByRole("group", { name: "Archived run" })).queryByText(/Archive asks no question before copying them/)).toBeNull();
  });
  it("shows a disconnected archive and keeps archived sizes distinct from free space", async () => {
    open({ "/api/storage": { body: { ...storage, archive: { ...storage.archive, connected: false, free_bytes: null },
      items: [{ ...run, archived: true, archived_bytes: 1e6 }] } } });
    expect(await screen.findByText("Archive not connected")).toBeVisible();
    const row = within(screen.getByRole("group", { name: run.name }));
    expect(row.getByRole("button", { name: "Restore" })).toBeDisabled();
    expect(row.getByRole("button", { name: "Delete" })).toBeDisabled();
    expect(row.getByText(/1.0 MB.*archive/)).toBeVisible();
  });
  it("keeps the saved path and focus while React is still showing the previous storage inventory", async () => {
    let finish!: (response: Response) => void;
    fakeFetch({ "PUT /api/settings": () => new Promise<Response>((resolve) => { finish = resolve; }) });
    // The parent has received no new inventory yet. PUT completion and the
    // inventory render are independent even when invalidation has finished.
    const { client } = renderWithApp(<ArchiveSetting archive={null} />);
    const user = userEvent.setup();
    const input = screen.getByLabelText("Archive folder");
    await user.type(input, "/disk");
    await user.tab();
    expect(screen.getByRole("button", { name: "Help with Archive folder" })).toHaveFocus();
    await user.tab();
    const save = screen.getByRole("button", { name: "Save archive folder" });
    expect(save).toHaveFocus();
    await user.keyboard("{Enter}");
    expect(await screen.findByText("Saving archive folder…")).toBeVisible();
    await act(async () => finish(Response.json({ openai_api: false, archive_dir: "/disk" })));
    await waitFor(() => expect(client.isMutating()).toBe(0));
    await waitFor(() => expect(save).not.toHaveAttribute("aria-disabled"));
    expect(input).toHaveValue("/disk");
    expect(save).toHaveFocus();
  });
  it("keeps keyboard focus on Save and returns it to the empty path after Clear", async () => {
    const user = userEvent.setup();
    let saved: string | null = null;
    open({ "/api/storage": () => ({ body: { ...storage, archive: saved ? { ...storage.archive, path: saved } : null } }),
      "PUT /api/settings": (init) => { saved = JSON.parse(String(init?.body)).archive_dir; return { body: { openai_api: false, archive_dir: saved } }; } });
    const input = await screen.findByLabelText("Archive folder");
    await user.type(input, "/disk");
    await user.tab();
    await user.tab();
    const save = screen.getByRole("button", { name: "Save archive folder" });
    expect(save).toHaveFocus();
    await user.keyboard("{Enter}");
    const clear = await screen.findByRole("button", { name: "Clear archive folder" });
    await waitFor(() => expect(clear).not.toHaveAttribute("aria-disabled"));
    expect(save).toHaveFocus();
    await user.tab();
    expect(screen.getByRole("button", { name: "Help with Save archive folder" })).toHaveFocus();
    await user.tab();
    expect(clear).toHaveFocus();
    await user.keyboard("{Enter}");
    await waitFor(() => expect(input).toHaveFocus());
    expect(input).toHaveValue("");
  });
  it("sends only the archive setting, and shows a refusal with its hint", async () => {
    const user = userEvent.setup();
    const requests = open({ "PUT /api/settings": { status: 400, body: { error: { code: "bad_archive", message: "Choose another folder.", hint: "Choose a writable folder." } } } });
    const field = await screen.findByLabelText("Archive folder");
    await user.clear(field);
    await user.type(field, "/missing");
    await user.click(screen.getByRole("button", { name: "Save archive folder" }));
    expect(await screen.findByText("Choose a writable folder.")).toBeVisible();
    expect(requests.mock.calls.find(([, init]) => init?.method === "PUT")?.[1]?.body).toBe(JSON.stringify({ archive_dir: "/missing" }));
  });
  it("keeps an archived run on a different drive unavailable even with the current archive connected", async () => {
    open({ "/api/storage": { body: { ...storage, items: [{ ...run, archived: true, archived_bytes: 1e6 }] } },
      "/api/runs": { body: [{ id: run.id, status: "finished", archived: true, archive_connected: false }] } });
    const row = within(await screen.findByRole("group", { name: run.name }));
    expect(await screen.findByText("Archive connected")).toBeVisible();
    expect(row.getByRole("button", { name: "Restore" })).toBeDisabled();
    expect(row.getByRole("button", { name: "Delete" })).toBeDisabled();
    expect(row.getByText(/last recorded/)).toBeVisible();
  });
  it.each(["paused", "queued", "running"])("protects files for a %s run", async (status) => {
    open({ "/api/runs": { body: [{ id: run.id, status }] } });
    const row = within(await screen.findByRole("group", { name: run.name }));
    expect(await row.findByText(/Stop this run/)).toBeVisible();
    expect(row.getByRole("button", { name: "Archive" })).toBeDisabled();
    expect(row.getByRole("button", { name: "Delete" })).toBeDisabled();
  });
  it.each([false, true])("starts a transfer and reports a copy failure after a stream reconnection (archived %s)", async (archived) => {
    const action = archived ? "restore" : "archive";
    const user = userEvent.setup();
    let transfers: unknown[] = [];
    const requests = open({ "/api/storage": () => ({ body: { ...storage, items: [{ ...run, archived }], transfers } }),
      ["POST /api/runs/r/" + action]: () => {
        transfers = [{ ...moving, action }];
        return { status: 202, body: transfers[0] };
      } });
    const row = within(await screen.findByRole("group", { name: run.name }));
    const button = row.getByRole("button", { name: archived ? "Restore" : "Archive" });
    await waitFor(() => expect(button).toBeEnabled());
    await user.click(button);
    expect(await row.findByText(/0 bytes of 1.0 MB/)).toBeVisible();
    expect(button).toHaveFocus();
    await user.keyboard("{Enter}");
    expect(requests.mock.calls.filter(([, init]) => init?.method === "POST")).toHaveLength(1);
    transfers = [{ ...moving, action, status: "failed", error: { code: "copy_failed", message: "The copy stopped.", hint: "Reconnect the drive." } }];
    act(() => { eventSources[0]?.fail({ retrying: true }); eventSources[0]?.open(); });
    expect(await row.findByText("Reconnect the drive.")).toBeVisible();
    expect(button).toBeEnabled();
  });
  it("reports loading and the server's error, then shows empty storage after retry", async () => {
    let available = false;
    open({ "/api/storage": () => available ? { body: { ...storage, archive: null, items: [] } }
      : { status: 503, body: { error: { code: "unavailable", message: "Storage is offline.", hint: "Check the data folder." } } } });
    expect(screen.getByText("Measuring storage…")).toBeVisible();
    expect(await screen.findByText("Check the data folder.")).toBeVisible();
    available = true;
    await userEvent.setup().click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByText("No stored items")).toBeVisible();
    expect(screen.getByText("No archive folder set.")).toBeVisible();
  });
  it("says which control lab sent a received dataset or tokeniser, and nothing for the lab's own", async () => {
    const items = [
      { type: "dataset", id: "c0ffee000000", name: "April notes", bytes: 200, archived: false, received_from: "Laptop" },
      { type: "tokeniser", id: "0123456789ab", name: "Character tokeniser", bytes: 300, archived: false, received_from: "" },
      { type: "tokeniser", id: "0123456789ac", name: "Byte-pair tokeniser", bytes: 300, archived: false, received_from: null },
    ];
    open({ "/api/storage": { body: { ...storage, items } } });
    expect(within(await screen.findByRole("group", { name: "April notes" })).getByText(/Received from Laptop/)).toBeVisible();
    expect(within(screen.getByRole("group", { name: "Character tokeniser" })).getByText(/Received from a control lab/)).toBeVisible();
    expect(screen.getByRole("group", { name: "Byte-pair tokeniser" })).not.toHaveTextContent("Received from");
  });
  it("keeps a dataset a run uses, naming the run, with the delete out of reach", async () => {
    const user = userEvent.setup();
    const dataset = { type: "dataset", id: "c0ffee000000", name: "My corpus", bytes: 200, archived: false };
    open({ "/api/storage": { body: { ...storage, items: [dataset] } },
      "/api/deletions/dataset/c0ffee000000": { body: { items: [{ id: dataset.id, kind: "dataset", name: "Dataset “My corpus”", path: "datasets/c0ffee000000",
        files: 3, bytes: 200, used_by: ["run fedcba987654"] }], files: 3, bytes: 200, used_by: [], working: null, token: "1.d", finished: [] } } });
    const row = within(await screen.findByRole("group", { name: dataset.name }));
    await user.click(row.getByRole("button", { name: "Delete" }));
    const question = await row.findByRole("region", { name: "Delete this dataset?" });
    expect(question).toHaveFocus();
    expect(within(question).getByText(/^Still used by run fedcba987654\./)).toBeVisible();
    expect(within(question).getByText(/token files and downloaded payloads/)).toBeVisible();
    expect(within(question).getByRole("button", { name: "Delete what is listed" })).toBeDisabled();
    expectEveryControlExplained();
  });
  it("deletes a tokeniser through the shared preview, which names a run that uses it", async () => {
    const user = userEvent.setup();
    let deleted = false;
    const tokeniser = { type: "tokeniser", id: "0123456789ab", name: "char tokeniser", bytes: 300, archived: false };
    const listing = (usedBy: string[]) => ({ body: { items: [{ id: tokeniser.id, kind: "tokeniser", name: "Character tokeniser 0123456789ab, fitted on “Sample”",
      path: "tokenisers/0123456789ab", files: 2, bytes: 300, used_by: usedBy }], files: 2, bytes: 300, used_by: [], working: null, token: "1.t", finished: [] } });
    let users = ["run fedcba987654"];
    const requests = open({ "/api/storage": () => ({ body: { ...storage, items: deleted ? [] : [tokeniser] } }),
      "/api/deletions/tokeniser/0123456789ab": () => listing(users),
      "POST /api/deletions/tokeniser/0123456789ab": () => { deleted = true; return { body: { deleted: [], files: 2, bytes: 300 } }; } });
    const row = within(await screen.findByRole("group", { name: tokeniser.name }));
    await user.click(row.getByRole("button", { name: "Delete" }));
    const question = await row.findByRole("region", { name: "Delete this tokeniser?" });
    expect(within(question).getByText(/^Still used by run fedcba987654\./)).toBeVisible();
    expect(within(question).getByRole("button", { name: "Delete what is listed" })).toBeDisabled();
    await user.click(within(question).getByRole("button", { name: "Keep it" }));
    users = [];
    await user.click(row.getByRole("button", { name: "Delete" }));
    await user.click(within(await row.findByRole("region", { name: "Delete this tokeniser?" })).getByRole("button", { name: "Delete what is listed" }));
    await waitFor(() => expect(screen.queryByRole("group", { name: tokeniser.name })).toBeNull());
    expect(requests.mock.calls.every(([, init]) => init?.method !== "DELETE")).toBe(true);
  });
  it("deletes a temporary upload through the shared preview, restores focus on Escape and removes the row after success", async () => {
    const user = userEvent.setup();
    let deleted = false;
    const upload = { type: "upload", id: "a b", name: "A book", bytes: 24, archived: false };
    const requests = open({ "/api/storage": () => ({ body: { ...storage, items: deleted ? [] : [upload] } }),
      "/api/deletions/upload/a%20b": { body: { items: [{ id: upload.id, kind: "temporary upload", name: "Temporary upload “A book”",
        path: "uploads/a b", files: 2, bytes: 24, used_by: [] }], files: 2, bytes: 24, used_by: [], working: null, token: "1.u", finished: [] } },
      "POST /api/deletions/upload/a%20b": () => { deleted = true; return { body: { deleted: [], files: 2, bytes: 24 } }; } });
    const row = within(await screen.findByRole("group", { name: upload.name }));
    const remove = row.getByRole("button", { name: "Delete" });
    await user.click(remove);
    const question = await row.findByRole("region", { name: "Delete this temporary upload?" });
    expect(question).toHaveFocus();
    expect(within(question).getByText("Temporary upload “A book”")).toBeVisible();
    await user.keyboard("{Escape}");
    expect(remove).toHaveFocus();
    expect(requests.mock.calls.every(([, init]) => init?.method !== "POST")).toBe(true);
    await user.click(remove);
    await user.click(within(await row.findByRole("region", { name: "Delete this temporary upload?" })).getByRole("button", { name: "Delete what is listed" }));
    await waitFor(() => expect(screen.queryByRole("group", { name: upload.name })).toBeNull());
    expect(await screen.findByText("No stored items")).toBeVisible();
    // The preview's token went back, and nothing used the removed direct route.
    expect(requests.mock.calls.some(([, init]) => init?.method === "POST" && String(init.body).includes("1.u"))).toBe(true);
    expect(requests.mock.calls.every(([, init]) => init?.method !== "DELETE")).toBe(true);
  });
});

it("links a stored run to its timing section and names external weights in the deletion question", async () => {
  fakeEventSource();
  const user = userEvent.setup();
  const sent: unknown[] = [];
  const preview = { items: [{ kind: "run", id: "r", name: "GPT run r", path: "runs/r", files: 4, bytes: 1_100_000, used_by: [] }], files: 4, bytes: 1_100_000,
    elsewhere: ["Its checkpoints and snapshots on the named location “Shared drive”"], used_by: [], working: null, token: "1.r" };
  open({"/api/runs": {body: [{id:run.id,status:"finished",checkpoint_location_connected:true,config:{checkpoint_location_id:"abc",checkpoint_location_name:"Shared drive"}}]},
    "/api/deletions/run/r": {body: preview},
    "POST /api/deletions/run/r": init => { sent.push(JSON.parse(String(init?.body))); return {body: {deleted: preview.items, files: 4, bytes: 1_100_000, finished: []}}; }});
  const row = within(await screen.findByRole("group", {name:run.name}));
  expect(row.getByRole("link", {name:"Where the time goes"})).toHaveAttribute("href", "/runs/r#where-the-time-goes");
  const opener = row.getByRole("button", {name:"Delete"});
  await user.click(opener);
  // The shared question: focused, listing the folder measured now and naming the location's files in words.
  const question = await row.findByRole("region", {name:"Delete A run r?"});
  expect(question).toHaveFocus();
  expect(question).toHaveTextContent("runs/r");
  expect(question).toHaveTextContent("Shared drive");
  await user.keyboard("{Escape}");
  expect(opener).toHaveFocus();
  await user.click(opener);
  await user.click(within(await row.findByRole("region", {name:"Delete A run r?"})).getByRole("button", {name:"Confirm deletion"}));
  await waitFor(() => expect(sent).toEqual([{ token: "1.r" }]));
});

it.each([false, true])("holds Archive and Restore while a run's deletion question is open (archived %s)", async (archived) => {
  // From the review of 225503e1: both stayed enabled, so a transfer could start under the question.
  fakeEventSource();
  const user = userEvent.setup();
  const preview = { items: [{ kind: "run", id: "r", name: "GPT run r", path: "runs/r", files: 4, bytes: 100_000, used_by: [] }], files: 4, bytes: 100_000,
    elsewhere: archived ? ["Its 1 checkpoint and 1 snapshot in the archive folder, 1.0 MB as recorded when it was archived"] : [],
    used_by: [], working: null, token: "1.r" };
  const requests = open({ "/api/storage": { body: { ...storage, items: [{ ...run, archived, archived_bytes: archived ? 1e6 : 0 }] } },
    "/api/deletions/run/r": { body: preview } });
  const row = within(await screen.findByRole("group", { name: run.name }));
  const transfer = row.getByRole("button", { name: archived ? "Restore" : "Archive" });
  await waitFor(() => expect(transfer).toBeEnabled());
  await user.click(row.getByRole("button", { name: "Delete" }));
  const question = await row.findByRole("region", { name: "Delete A run r?" });
  expect(transfer).toBeDisabled();
  expect(row.getByText(`${archived ? "Restore" : "Archive"} waits while the deletion question is open.`)).toBeVisible();
  if (archived) expect(question).toHaveTextContent("1.0 MB as recorded when it was archived");
  await user.click(within(question).getByRole("button", { name: "Keep it" }));
  expect(transfer).toBeEnabled();
  expect(row.queryByText(/waits while the deletion question is open/)).toBeNull();
  expect(requests.mock.calls.filter(([, init]) => init?.method === "POST")).toEqual([]);
});

it("keeps the Archive line under each run short and moves the privacy detail into its help panel", () => {
  const entry = explanationFor("storage.item.archive");
  if (entry?.kind !== "action") throw new Error("storage.item.archive must be an action");
  expect(entry.does).not.toMatch(/private/);
  expect(entry.does.split(". ").length).toBeLessThanOrEqual(2);
  expect(entry.technical).toMatch(/should not be a synced or shared drive/);
});
