import { act, render, screen, waitFor } from "@testing-library/react";
import { expectEveryControlExplained } from "../../test/explained";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { DatasetExport } from "./DatasetExport";

const dataset = { id: "aaaaaaaaaaaa", name: "Travel diary", private: false };
const path = `POST /api/datasets/${dataset.id}/export`;
afterEach(() => vi.restoreAllMocks());

it("shows the saved folder and any staging notice after an explicit request", async () => {
  const user = userEvent.setup();
  const post = vi.fn((_init?: RequestInit) => ({ body: { folder: "/tmp/new", notice: "Inspect /tmp/.modellab-export-123." } }));
  fakeFetch({ [path]: post });
  render(<DatasetExport dataset={dataset} />);
  const save = screen.getByRole("button", { name: "Save to folder" });
  expect(save).toBeDisabled();
  await user.type(screen.getByRole("textbox", { name: /new folder/i }), "/tmp/new");
  await user.click(save);
  expect(await screen.findByText(/Inspect \/tmp\/.modellab-export-123/)).toBeVisible();
  expect(screen.getByRole("status")).toHaveTextContent("/tmp/new");
  expect(JSON.parse(String(post.mock.calls[0]?.[0]?.body))).toEqual({ folder: "/tmp/new" });
});

it("shows the server's private refusal and disk hints, and starts a ZIP download only on success", async () => {
  const user = userEvent.setup();
  const requests: unknown[] = [];
  fakeFetch({ [path]: init => {
    requests.push(JSON.parse(String(init?.body)));
    if (requests.length === 1) return { status: 409, body: { error: { code: "private_dataset", message: "Travel diary is private.", hint: "Confirm its export." } } };
    if (requests.length === 2) return { status: 507, body: { error: { code: "disk_low", message: "Too little space.", hint: "Free disk space." } } };
    return new Response("zip", { headers: { "Content-Type": "application/zip" } });
  } });
  const create = vi.fn(() => "blob:dataset");
  vi.stubGlobal("URL", class extends URL { static createObjectURL = create; static revokeObjectURL = vi.fn(); });
  const downloads: string[] = [];
  vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (this: HTMLAnchorElement) { downloads.push(this.download); });
  render(<DatasetExport dataset={dataset} />);
  const download = screen.getByRole("button", { name: "Download ZIP" });
  expectEveryControlExplained();
  await user.click(download);
  expect(await screen.findByRole("alert")).toHaveTextContent("Confirm its export.");
  expect(download).toBeDisabled();
  await user.click(screen.getByRole("checkbox", { name: /export this private dataset/i }));
  await user.click(download);
  await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("Free disk space."));
  expect(downloads).toHaveLength(0);
  await user.click(download);
  await waitFor(() => expect(downloads).toEqual([`dataset-${dataset.id}.zip`]));
  expect(create).toHaveBeenCalledOnce();
  expect(requests).toEqual([{}, { confirm_private: true }, { confirm_private: true }]);
});

it("requires a fresh acknowledgement when the private dataset selection changes", async () => {
  const user = userEvent.setup();
  const { rerender } = render(<DatasetExport dataset={{ ...dataset, private: true }} />);
  const zip = screen.getByRole("button", { name: "Download ZIP" });
  expect(zip).toBeDisabled();
  await user.click(screen.getByRole("checkbox", { name: /export this private dataset/i }));
  expect(zip).toBeEnabled();
  rerender(<DatasetExport dataset={{ ...dataset, id: "bbbbbbbbbbbb", private: true }} />);
  expect(screen.getByRole("button", { name: "Download ZIP" })).toBeDisabled();
});

it("discards an old ZIP response after opening another dataset", async () => {
  const user = userEvent.setup();
  let finish!: (result: Response) => void;
  let signal: AbortSignal | null | undefined;
  fakeFetch({ [path]: init => { signal = init?.signal; return new Promise(resolve => { finish = resolve; }); } });
  const create = vi.fn();
  vi.stubGlobal("URL", class extends URL { static createObjectURL = create; });
  const { rerender } = render(<DatasetExport dataset={dataset} />);
  await user.click(screen.getByRole("button", { name: "Download ZIP" }));
  expect(screen.getByRole("status")).toHaveTextContent("Preparing");
  rerender(<DatasetExport dataset={{ ...dataset, id: "bbbbbbbbbbbb" }} />);
  expect(signal?.aborted).toBe(true);
  await act(async () => { finish(new Response("old dataset")); });
  expect(screen.queryByRole("status")).toBeNull();
  expect(create).not.toHaveBeenCalled();
});

it("keeps keyboard focus on the pending folder export and ignores repeat submissions", async () => {
  const user = userEvent.setup();
  let finish!: (result: { body: unknown }) => void;
  const post = vi.fn(() => new Promise<{ body: unknown }>(resolve => { finish = resolve; }));
  fakeFetch({ [path]: post });
  render(<DatasetExport dataset={dataset} />);
  await user.type(screen.getByRole("textbox", { name: /new folder/i }), "/tmp/new");
  const save = screen.getByRole("button", { name: "Save to folder" });
  save.focus();
  await user.keyboard("{Enter}");
  expect(save).toHaveFocus();
  expect(save).toBeEnabled();
  expect(save).toHaveAttribute("aria-disabled", "true");
  await user.keyboard("{Enter}");
  expect(post).toHaveBeenCalledTimes(1);
  finish({ body: { folder: "/tmp/new" } });
  await screen.findByText("Saved to /tmp/new.");
  expect(save).toHaveFocus();
});
