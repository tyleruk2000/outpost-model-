import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { AccessPage } from "./AccessPage";
import { FolderPicker } from "./FolderPicker";

afterEach(() => vi.unstubAllGlobals());

it("explains the access token and the sign-in button without sending anything", async () => {
  const fetch = fakeFetch({});
  renderWithApp(<AccessPage />);
  expect(screen.getByLabelText("Access token")).toHaveAttribute("type", "password");
  expect(screen.getByRole("button", { name: "Open lab" })).toBeDisabled();
  expectEveryControlExplained();
  await userEvent.click(screen.getByRole("button", { name: "Help with Access token" }));
  expect(screen.getByText(/After 8 refused tries from one address/)).toBeVisible();
  expect(fetch).not.toHaveBeenCalledWith("/api/access", expect.anything());
});

it("shows a refused token as an error that says what to do, and keeps the field to correct it", async () => {
  fakeFetch({ "POST /api/access": { status: 401, body: { error: { code: "access_required", message: "The token was not accepted.",
    hint: "Copy the whole token. After several tries, wait 30 seconds." } } } });
  renderWithApp(<AccessPage />);
  await userEvent.type(screen.getByLabelText("Access token"), "wrong-token{Enter}");
  const alert = await screen.findByRole("alert");
  expect(alert).toHaveClass("state--error");
  expect(alert).toHaveTextContent("The token was not accepted.");
  expect(alert).toHaveTextContent("Copy the whole token. After several tries, wait 30 seconds.");
  expect(screen.getByLabelText("Access token")).toHaveFocus();
});

it("explains the shared folder and subfolder lists, and Up one folder only moves the listing", async () => {
  fakeFetch({
    "/api/browse?path=%2Fshare": { body: { path: "/share", folders: ["/share/books"] } },
    "/api/browse?path=%2Fshare%2Fbooks": { body: { path: "/share/books", folders: [] } },
  });
  renderWithApp(<FolderPicker roots={["/share"]} onReady={() => undefined} />);
  await userEvent.selectOptions(screen.getByRole("combobox", { name: "Shared folder" }), "/share");
  await screen.findByRole("combobox", { name: "Subfolder" });
  expectEveryControlExplained();
  await userEvent.selectOptions(screen.getByRole("combobox", { name: "Subfolder" }), "/share/books");
  expect(await screen.findByText("This folder has no subfolders.")).toBeVisible();
  await userEvent.click(screen.getByRole("button", { name: "Up one folder" }));
  await waitFor(() => expect(screen.getByRole("combobox", { name: "Subfolder" })).toBeVisible());
});
