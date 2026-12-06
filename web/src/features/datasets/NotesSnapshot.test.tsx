import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { NotesSnapshot, type NotesPage, type NotesSnapshotRecord } from "./NotesSnapshot";

const page = (path: string, title: string, extra: Partial<NotesPage> = {}): NotesPage => ({
  path, title, notion_id: null, parents: [], bytes: 30, sha256: "a".repeat(64), kind: "page",
  text_sha256: "b".repeat(64), chars: 30, rows: null, reason: null, ...extra,
});
const second: NotesSnapshotRecord = {
  collection_id: "c0ffee000000", collection: "Station notes", number: 2, previous: 1, made_at: "2026-12-06T07:00:00+00:00",
  zip_name: "notion-v2.zip", zip_sha256: "f".repeat(64), unchanged: false,
  pages: [page("Station.md", "Station"), page("diagram.png", "diagram", { kind: "attachment", text_sha256: null, reason: "An attachment" })],
  counts: { page: 1, database: 0, attachment: 1, unreadable: 0 },
  changes: [
    { status: "changed", title: "Station", path: "Station.md", kind: "page",
      lines: [{ op: "removed", text: "Falcon has 3 servers." }, { op: "added", text: "Falcon has 5 servers." }] },
    { status: "added", title: "Power", path: "Power.md", kind: "page", lines: [] },
    { status: "unchanged", title: "Loose", path: "Loose.md", kind: "page", lines: [] },
  ],
};

it("saves a snapshot, shows what changed with real lines, and adds pages from that snapshot", async () => {
  const onAdd = vi.fn(), onDone = vi.fn();
  const bodies: unknown[] = [];
  fakeFetch({
    "POST /api/notes/snapshots": init => { bodies.push(JSON.parse(String(init?.body))); return { status: 201, body: second }; },
    "POST /api/notes/c0ffee000000/snapshots/2/uploads": init => {
      bodies.push(JSON.parse(String(init?.body)));
      return { body: { uploads: [{ id: "u1", archive_name: "Station notes, snapshot 2", archive_path: "Station.md" }] } };
    },
  });
  renderWithApp(<NotesSnapshot uploadId="abc" zipName="Station notes.zip" selected={new Set(["Station.md", "diagram.png"])} column="" onAdd={onAdd} onDone={onDone} />);
  expect(screen.getByRole("textbox", { name: "Notes collection" })).toHaveValue("Station notes");
  await userEvent.click(screen.getByRole("button", { name: "Save snapshot" }));
  const status = await screen.findByText(/Saved as snapshot 2 of Station notes/);
  await waitFor(() => expect(status).toHaveFocus());
  expect(bodies[0]).toEqual({ upload_id: "abc", collection: "Station notes" });
  const counts = screen.getByRole("list", { name: "Changes by kind" });
  expect(within(counts).getAllByRole("listitem").map(item => item.textContent)).toEqual(["1 changed", "0 renamed", "1 added", "0 removed", "1 unchanged"]);
  expect(screen.queryByText("Loose")).not.toBeInTheDocument();  // unchanged files are only counted
  await userEvent.click(screen.getByText("Show the 2 lines that differ"));
  expect(screen.getByRole("cell", { name: "Falcon has 5 servers." })).toBeVisible();
  expectEveryControlExplained();
  await userEvent.click(screen.getByRole("button", { name: "Add selected pages from this snapshot" }));
  await waitFor(() => expect(onDone).toHaveBeenCalledOnce());
  expect(bodies[1]).toEqual({ paths: ["Station.md"] });  // the attachment has no text and is left out
  expect(onAdd).toHaveBeenCalledWith({ type: "upload", id: "u1" }, "Station notes, snapshot 2 / Station.md");
});

it("says plainly when an import matches the latest snapshot", async () => {
  fakeFetch({ "POST /api/notes/snapshots": { body: { ...second, number: 1, previous: null, unchanged: true, changes: null } } });
  renderWithApp(<NotesSnapshot uploadId="abc" zipName="a.zip" selected={new Set()} column="" onAdd={vi.fn()} onDone={vi.fn()} />);
  await userEvent.click(screen.getByRole("button", { name: "Save snapshot" }));
  expect(await screen.findByText(/no new snapshot was made/)).toBeVisible();
  expect(screen.getByRole("button", { name: "Add selected pages from this snapshot" })).toBeDisabled();
});

it("explains the first snapshot has nothing to compare", async () => {
  fakeFetch({ "POST /api/notes/snapshots": { status: 201, body: { ...second, number: 1, previous: null, changes: null } } });
  renderWithApp(<NotesSnapshot uploadId="abc" zipName="a.zip" selected={new Set()} column="" onAdd={vi.fn()} onDone={vi.fn()} />);
  await userEvent.click(screen.getByRole("button", { name: "Save snapshot" }));
  expect(await screen.findByText(/first snapshot, so there is nothing to compare/)).toBeVisible();
});

it("shows the server's refusal and keeps the form usable", async () => {
  fakeFetch({ "POST /api/notes/snapshots": { status: 400, body: { error: { code: "invalid_notes_export", message: "The export could not be read.", hint: "Export the pages again." } } } });
  renderWithApp(<NotesSnapshot uploadId="abc" zipName="a.zip" selected={new Set()} column="" onAdd={vi.fn()} onDone={vi.fn()} />);
  await userEvent.click(screen.getByRole("button", { name: "Save snapshot" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("Export the pages again.");
  expect(screen.getByRole("button", { name: "Save snapshot" })).toBeEnabled();
});

it("cannot save without a collection name", async () => {
  fakeFetch({});
  renderWithApp(<NotesSnapshot uploadId="abc" zipName=".zip" selected={new Set()} column="" onAdd={vi.fn()} onDone={vi.fn()} />);
  expect(screen.getByRole("button", { name: "Save snapshot" })).toBeDisabled();
});
