import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import { ApiError } from "../api/client";
import { fakeFetch } from "../test/fakes";
import { expectEveryControlExplained } from "../test/explained";
import { renderWithApp } from "../test/render";
import { ConfirmDeletion, type DeletionPreview, serverDeletion } from "./ConfirmDeletion";

const preview: DeletionPreview = {
  items: [{ kind: "practice attempt", id: "a1", name: "Practice attempt a1", path: "knowledge_bases/practice/a1.json", files: 1, bytes: 2048, used_by: [] }],
  files: 1, bytes: 2048, working: null, token: "1.abc",
};

function draw(overrides: Partial<Parameters<typeof ConfirmDeletion>[0]> = {}) {
  const confirm = vi.fn(async () => ({ files: 1, bytes: 2048 }));
  const onDeleted = vi.fn();
  renderWithApp(<ConfirmDeletion label="Delete this attempt" title="Delete this practice attempt?" load={async () => preview}
    confirm={confirm} onDeleted={onDeleted} {...overrides} />);
  return { confirm, onDeleted };
}

it("lists what would go with its size, focused, and changes nothing until confirmed", async () => {
  const { confirm } = draw();
  await userEvent.click(screen.getByRole("button", { name: "Delete this attempt" }));
  const region = await screen.findByRole("region", { name: "Delete this practice attempt?" });
  expect(region).toHaveFocus();
  expect(screen.getByRole("rowheader", { name: /Practice attempt a1/ })).toBeVisible();
  expect(screen.getByRole("cell", { name: "1 file, 2.0 kB" })).toBeVisible();
  expect(screen.getByRole("cell", { name: "Nothing" })).toBeVisible();
  expect(confirm).not.toHaveBeenCalled();
  expectEveryControlExplained();
});

it("deletes exactly the preview it showed, then says what went and focuses that line", async () => {
  const { confirm, onDeleted } = draw();
  await userEvent.click(screen.getByRole("button", { name: "Delete this attempt" }));
  await userEvent.click(await screen.findByRole("button", { name: "Delete what is listed" }));
  expect(confirm).toHaveBeenCalledWith(preview);
  const done = await screen.findByRole("status");
  expect(done).toHaveTextContent("Deleted Practice attempt a1 (1 file, 2.0 kB).");
  expect(done).toHaveFocus();
  expect(onDeleted).toHaveBeenCalledOnce();
});

it("keeps the delete button out of reach while a saved record still uses an item, and says why", async () => {
  draw({ load: async () => ({ ...preview, items: [{ ...preview.items[0]!, used_by: ["run 0123456789ab"] }] }) });
  await userEvent.click(screen.getByRole("button", { name: "Delete this attempt" }));
  expect(await screen.findByText(/^Still used by run 0123456789ab\./)).toBeVisible();
  const button = screen.getByRole("button", { name: "Delete what is listed" });
  expect(button).toBeDisabled();
  expect(button).toHaveAccessibleDescription(/Still used by run 0123456789ab/);
  expect(screen.queryByText("It cannot be undone.")).not.toBeInTheDocument();
});

it("holds back while work runs on it", async () => {
  draw({ load: async () => ({ ...preview, working: "A search is reading it" }) });
  await userEvent.click(screen.getByRole("button", { name: "Delete this attempt" }));
  expect(await screen.findByText(/^A search is reading it, so this cannot be deleted now\./)).toBeVisible();
  expect(screen.getByRole("button", { name: "Delete what is listed" })).toBeDisabled();
});

it("Escape and Keep it close the question and give focus back to the opener", async () => {
  draw();
  const opener = screen.getByRole("button", { name: "Delete this attempt" });
  await userEvent.click(opener);
  await screen.findByRole("region", { name: "Delete this practice attempt?" });
  await userEvent.keyboard("{Escape}");
  expect(screen.queryByRole("region", { name: "Delete this practice attempt?" })).not.toBeInTheDocument();
  expect(opener).toHaveFocus();
  await userEvent.click(opener);
  await userEvent.click(await screen.findByRole("button", { name: "Keep it" }));
  expect(opener).toHaveFocus();
});

it("shows a loading line, then a failed preview with Try again", async () => {
  let fail = true;
  let release: () => void = () => {};
  draw({ load: () => new Promise<DeletionPreview>((resolve, reject) => {
    release = () => (fail ? reject(new ApiError({ status: 404, code: "deletion_not_found", message: "There is no practice attempt.", hint: "Refresh the page." })) : resolve(preview));
  }) });
  await userEvent.click(screen.getByRole("button", { name: "Delete this attempt" }));
  expect(screen.getByText("Listing what would be deleted…")).toBeVisible();
  release();
  expect(await screen.findByRole("alert")).toHaveTextContent("There is no practice attempt.");
  fail = false;
  await userEvent.click(screen.getByRole("button", { name: "Try again" }));
  release();
  expect(await screen.findByRole("region", { name: "Delete this practice attempt?" })).toBeVisible();
});

it("shows the server's refusal in place and keeps the listing", async () => {
  draw({ confirm: async () => { throw new ApiError({ status: 409, code: "deletion_preview_stale", message: "It has changed since the preview.", hint: "Preview the deletion again." }); } });
  await userEvent.click(screen.getByRole("button", { name: "Delete this attempt" }));
  await userEvent.click(await screen.findByRole("button", { name: "Delete what is listed" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("Preview the deletion again.");
  expect(screen.getByRole("region", { name: "Delete this practice attempt?" })).toBeVisible();
});

it("says when there is nothing left to delete and offers no delete button", async () => {
  draw({ load: async () => ({ ...preview, items: [], files: 0, bytes: 0 }) });
  await userEvent.click(screen.getByRole("button", { name: "Delete this attempt" }));
  expect(await screen.findByText(/Nothing to delete/)).toBeVisible();
  expect(screen.queryByRole("button", { name: "Delete what is listed" })).not.toBeInTheDocument();
});

it("names a reason when the opener is not offered", () => {
  draw({ unavailable: "A comparison is running." });
  const opener = screen.getByRole("button", { name: "Delete this attempt" });
  expect(opener).toBeDisabled();
  expect(opener).toHaveAccessibleDescription(/A comparison is running\./);
});

it("talks to the shared deletion routes with the preview's token", async () => {
  const sent: unknown[] = [];
  fakeFetch({ "/api/deletions/practice-attempt/a1": { body: preview },
    "POST /api/deletions/practice-attempt/a1": init => { sent.push(JSON.parse(String(init?.body))); return { body: { files: 1, bytes: 2048, deleted: [] } }; } });
  const route = serverDeletion("practice-attempt", "a1");
  const shown = await route.load();
  await route.confirm(shown);
  await waitFor(() => expect(sent).toEqual([{ token: "1.abc" }]));
});

it("names what goes outside the data folder, and deletes even when nothing inside is listed", async () => {
  // A run's copy in the archive folder or its weights on a named location (server: Kind.elsewhere).
  const outside = { ...preview, items: [], files: 0, bytes: 0, elsewhere: ["3 snapshot files on the named location “Disk A”"] };
  const { confirm } = draw({ load: async () => outside });
  await userEvent.click(screen.getByRole("button", { name: "Delete this attempt" }));
  const region = await screen.findByRole("region", { name: "Delete this practice attempt?" });
  expect(within(region).getByRole("list", { name: /^Also deleted, outside the lab's data folder/ })).toHaveTextContent("3 snapshot files on the named location “Disk A”");
  expect(region).not.toHaveTextContent("already gone");
  await userEvent.click(within(region).getByRole("button", { name: "Delete what is listed" }));
  expect(confirm).toHaveBeenCalledWith(outside);
  expect(await screen.findByRole("status")).toHaveTextContent("Deleted 3 snapshot files on the named location “Disk A”.");
});

it("says when the confirmation finished an earlier removal that had been cut short", async () => {
  // The preview changes nothing; a confirmation finishes such removals first (server: deletion.confirm).
  draw({ confirm: async () => ({ files: 1, bytes: 2048, finished: ["knowledge_bases/practice/.deleting-confirmed-" + "a".repeat(32)] }) });
  await userEvent.click(screen.getByRole("button", { name: "Delete this attempt" }));
  const region = await screen.findByRole("region", { name: "Delete this practice attempt?" });
  expect(region).not.toHaveTextContent("cut short");
  await userEvent.click(within(region).getByRole("button", { name: "Delete what is listed" }));
  expect(await screen.findByRole("status")).toHaveTextContent("First, the lab finished 1 earlier deletion that had been confirmed and then cut short.");
});
