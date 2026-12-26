import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { OwnedFolder } from "./OwnedFolder";
import type { LocationInfo } from "../../api/locationQueries";

const nas: LocationInfo = { id: "b".repeat(32), name: "Other folder", path: "/tmp/nas", connected: true, free_bytes: 10, total_bytes: 20,
  benchmark: null, measuring: false, error: null };
const preview = { id: nas.id, name: nas.name, folder: `/tmp/nas/.modellab-${nas.id}`, exists: true, files: 3, bytes: 3000,
  collections: [{ name: "tokens", files: 3, bytes: 3000 }], users: [] as string[] };
const base = `/api/storage/locations/${nas.id}/owned`;

it("previews only the lab folder, then removes it with the previewed totals", async () => {
  const sent: unknown[] = [];
  fakeFetch({ [base]: { body: preview }, [`POST ${base}/remove`]: init => { sent.push(JSON.parse(String(init?.body))); return { body: { removed: true, files: 3, bytes: 3000 } }; } });
  renderWithApp(<OwnedFolder location={nas} />);
  await userEvent.click(screen.getByRole("button", { name: "Preview removal of the lab folder on Other folder" }));
  const region = await screen.findByRole("region", { name: "The lab folder on Other folder" });
  await waitFor(() => expect(region).toHaveFocus());
  expect(screen.getByRole("rowheader", { name: /token files/ })).toBeVisible();
  expect(screen.getByText(/was not read/)).toBeVisible();
  expectEveryControlExplained();
  await userEvent.click(screen.getByRole("button", { name: "Remove the lab folder on Other folder" }));
  expect(await screen.findByText(/Removed 3 files/)).toBeVisible();
  expect(sent).toEqual([{ files: 3, bytes: 3000 }]);
});

it("names what still uses the location and will not remove it", async () => {
  fakeFetch({ [base]: { body: { ...preview, users: ["Run fce6919f4074"] } } });
  renderWithApp(<OwnedFolder location={nas} />);
  await userEvent.click(screen.getByRole("button", { name: "Preview removal of the lab folder on Other folder" }));
  expect(await screen.findByText(/Still used by Run fce6919f4074/)).toBeVisible();
  expect(screen.getByRole("button", { name: "Remove the lab folder on Other folder" })).toBeDisabled();
});

it("says when there is nothing to remove", async () => {
  fakeFetch({ [base]: { body: { ...preview, exists: false, files: 0, bytes: 0, collections: [] } } });
  renderWithApp(<OwnedFolder location={nas} />);
  await userEvent.click(screen.getByRole("button", { name: "Preview removal of the lab folder on Other folder" }));
  expect(await screen.findByText(/Nothing to remove/)).toBeVisible();
  expect(screen.queryByRole("button", { name: "Remove the lab folder on Other folder" })).not.toBeInTheDocument();
});

it("shows the server's refusal", async () => {
  fakeFetch({ [base]: { body: preview }, [`POST ${base}/remove`]: { status: 409, body: { error: { code: "location_changed", message: "The folder is not what the preview showed.", hint: "Preview it again, then confirm." } } } });
  renderWithApp(<OwnedFolder location={nas} />);
  await userEvent.click(screen.getByRole("button", { name: "Preview removal of the lab folder on Other folder" }));
  await userEvent.click(await screen.findByRole("button", { name: "Remove the lab folder on Other folder" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("Preview it again");
});

it("cannot preview a disconnected location", () => {
  fakeFetch({});
  renderWithApp(<OwnedFolder location={{ ...nas, connected: false }} />);
  expect(screen.getByRole("button", { name: "Preview removal of the lab folder on Other folder" })).toBeDisabled();
});
