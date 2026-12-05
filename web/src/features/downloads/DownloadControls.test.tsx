import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import type { Download } from "../../api/types";
import { fakeFetch } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { DownloadControls } from "./DownloadControls";

const download: Download = {
  id: "book", title: "A public book", url: "https://texts.example.org/book", host: "texts.example.org", state: "running",
  received_bytes: 1_000_000, total_bytes: null, bytes_per_second: null, eta_seconds: null, message: null, error: null,
  attempts: 0, attempts_allowed: 8, next_attempt_at: null, purpose: null, content_type: null, file_path: "downloads/files/book/book.txt",
  placed_at: null, placed: null, created_at: "2026-11-29T08:04:00+00:00", started_at: null, finished_at: null, updated_at: null, damaged: false,
};

it.each([
  ["queued", "Pause", "pause", "paused"],
  ["running", "Pause", "pause", "paused"],
  ["verifying", "Pause", "pause", "paused"],
  ["paused", "Resume", "resume", "queued"],
  ["needs_attention", "Retry", "retry", "queued"],
] as const)("allows %s downloads to use %s", async (state, label, action, result) => {
  const path = `/api/downloads/book/${action}`;
  const fetch = fakeFetch({ [`POST ${path}`]: { body: { download: { ...download, state: result } } } });
  renderWithApp(<DownloadControls download={{ ...download, state }} />);
  const button = screen.getByRole("button", { name: label });
  expectEveryControlExplained();
  await userEvent.click(button);
  await waitFor(() => expect(button).toBeEnabled());
  expect(fetch.mock.calls).toEqual([[path, expect.objectContaining({ method: "POST" })]]);
});

it("makes cancellation explicit and restores focus on Escape, without sending anything", async () => {
  const user = userEvent.setup();
  const fetch = fakeFetch({});
  renderWithApp(<DownloadControls download={download} />);
  const cancel = screen.getByRole("button", { name: "Cancel download…" });
  await user.click(cancel);
  const confirmation = screen.getByRole("group", { name: "Cancel this download?" });
  expect(within(confirmation).getByText(/removes the part already downloaded/i)).toBeVisible();
  expect(within(confirmation).getByRole("heading")).toHaveFocus();
  expect(fetch).not.toHaveBeenCalled();
  await user.keyboard("{Escape}");
  expect(confirmation).not.toBeInTheDocument();
  expect(cancel).toHaveFocus();
  expect(fetch).not.toHaveBeenCalled();
});

it("sends cancellation only on confirmation and preserves the server's refusal and hint", async () => {
  const path = "/api/downloads/book/cancel";
  const fetch = fakeFetch({
    [`POST ${path}`]: { status: 409, body: { error: { code: "download_conflict", message: "The download finished.", hint: "Open the history." } } },
  });
  renderWithApp(<DownloadControls download={download} />);
  await userEvent.click(screen.getByRole("button", { name: "Cancel download…" }));
  const confirm = within(screen.getByRole("group", { name: "Cancel this download?" })).getByRole("button", { name: "Cancel download" });
  expect(fetch).not.toHaveBeenCalled();
  await userEvent.click(confirm);
  expect(await screen.findByText("Open the history.")).toBeVisible();
  expect(screen.getByRole("alert")).toHaveTextContent("The download finished.");
  expect(fetch.mock.calls).toEqual([[path, expect.objectContaining({ method: "POST" })]]);
});

it("asks before removing an entry from history and calls onRemoved after the server confirms", async () => {
  const path = "/api/downloads/book";
  const fetch = fakeFetch({ [`DELETE ${path}`]: { body: { ok: true } } });
  const onRemoved = vi.fn();
  renderWithApp(<DownloadControls download={{ ...download, state: "completed" }} onRemoved={onRemoved} />);
  expect(screen.queryByRole("button", { name: "Cancel download…" })).toBeNull();
  await userEvent.click(screen.getByRole("button", { name: "Remove from history…" }));
  const confirmation = screen.getByRole("group", { name: "Remove this download from history?" });
  expect(within(confirmation).getByText(/deletes the file if it is still in the downloads folder/i)).toBeVisible();
  expectEveryControlExplained();
  expect(fetch).not.toHaveBeenCalled();
  await userEvent.click(within(confirmation).getByRole("button", { name: "Remove from history" }));
  await waitFor(() => expect(onRemoved).toHaveBeenCalledOnce());
  expect(fetch.mock.calls).toEqual([[path, expect.objectContaining({ method: "DELETE" })]]);
});
