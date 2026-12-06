import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { TemporaryUploads, type TemporaryUpload } from "./TemporaryUploads";

afterEach(() => vi.unstubAllGlobals());

const row: TemporaryUpload = { id: "0123456789ab", name: "notes.txt", bytes: 2500, created_at: "2026-12-06T10:00:00+00:00",
  last_used_at: "2026-12-06T10:00:00+00:00", keep_hours: 24, in_use: null };
const preview = { kind: "upload", id: row.id, noun: "temporary upload", files: 2, bytes: 2500, used_by: [], working: null, blocked: false,
  token: "1.u", expires_in: 600,
  items: [{ kind: "temporary upload", id: row.id, name: "Temporary upload “notes.txt”", path: `uploads/${row.id}`, files: 2, bytes: 2500, used_by: [] }] };

async function openList() {
  renderWithApp(<TemporaryUploads list />);
  await userEvent.click(screen.getByText("Temporary uploads on this computer"));
}

it("reads nothing until opened, then lists each waiting upload with its size", async () => {
  const net = fakeFetch({ "/api/deletions/upload": { body: [row] } });
  renderWithApp(<TemporaryUploads list />);
  expect(net).not.toHaveBeenCalled();
  await userEvent.click(screen.getByText("Temporary uploads on this computer"));
  expect(await screen.findByText("1 upload takes 2.5 kB, measured now.")).toBeVisible();
  expect(screen.getByText("notes.txt")).toBeVisible();
  expectEveryControlExplained();
});

it("deletes one upload after its preview and says what went", async () => {
  let listed = [row];
  const sent: unknown[] = [];
  fakeFetch({
    "/api/deletions/upload": () => ({ body: listed }),
    [`/api/deletions/upload/${row.id}`]: { body: preview },
    [`POST /api/deletions/upload/${row.id}`]: init => { sent.push(JSON.parse(String(init?.body))); listed = []; return { body: { files: 2, bytes: 2500, deleted: preview.items } }; },
  });
  await openList();
  await userEvent.click(await screen.findByRole("button", { name: "Delete the upload notes.txt" }));
  const question = await screen.findByRole("region", { name: "Delete the temporary upload “notes.txt”?" });
  expect(within(question).getByText(/Your original file is not touched/)).toBeVisible();
  await userEvent.click(within(question).getByRole("button", { name: "Delete what is listed" }));
  expect(sent).toEqual([{ token: "1.u" }]);
  const done = await screen.findByText("Deleted the temporary upload “notes.txt” (2.5 kB).");
  await waitFor(() => expect(done).toHaveFocus());
  expect(await screen.findByText("No temporary uploads")).toBeVisible();
});

it("does not offer to delete an upload a dataset is being made from", async () => {
  fakeFetch({ "/api/deletions/upload": { body: [{ ...row, in_use: "A dataset is being made from this upload" }] } });
  await openList();
  const opener = await screen.findByRole("button", { name: "Delete the upload notes.txt" });
  expect(opener).toBeDisabled();
  expect(opener).toHaveAccessibleDescription(/A dataset is being made from this upload, so it cannot be deleted now\./);
});

it("shows a loading line while the list is read", async () => {
  vi.stubGlobal("fetch", vi.fn(() => new Promise(() => {})));
  await openList();
  expect(await screen.findByText("Listing the temporary uploads…")).toBeVisible();
});

it("shows the error with Try again", async () => {
  fakeFetch({ "/api/deletions/upload": { status: 500, body: { error: { code: "boom", message: "The uploads could not be listed.", hint: null } } } });
  await openList();
  expect(await screen.findByRole("alert")).toHaveTextContent("The uploads could not be listed.");
});

it("says when nothing waits", async () => {
  fakeFetch({ "/api/deletions/upload": { body: [] } });
  await openList();
  expect(await screen.findByText("No temporary uploads")).toBeVisible();
});

it("draws only the policy where the list is not asked for", () => {
  fakeFetch({});
  renderWithApp(<TemporaryUploads />);
  expect(screen.queryByText("Temporary uploads on this computer")).toBeNull();
});
