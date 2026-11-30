import { onlineManager } from "@tanstack/react-query";
import { act, fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { fakeFetch, type Route, type Routes } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { NewDatasetForm } from "./NewDatasetForm";

function open(routes: Routes = {}) {
  const requests: unknown[] = [];
  const fetch = fakeFetch({
    "/api/system": { body: { network: false, roots: [] } },
    "/api/source/dataset_reader": { body: { name: "dataset_reader", file: "extract.py", start_line: 1, code: "read_text()" } },
    "/api/datasets/default-source": { body: { path: "/home/me/outpost/docs", exists: true } },
    "POST /api/datasets": init => {
      requests.push(JSON.parse(String(init?.body)));
      return { body: { id: "made" } };
    }, ...routes,
  });
  renderWithApp(<NewDatasetForm onCreated={() => {}} onCancel={() => {}} />);
  return { requests, fetch };
}

const choose = (value: string) => userEvent.selectOptions(screen.getByLabelText("Source type"), value);
const button = (name: string) => screen.getByRole("button", { name });
const add = () => userEvent.click(button("Add source"));
const type = (label: string, value: string) => userEvent.type(screen.getByLabelText(label), value);
async function make() {
  await type("Name", "Collected");
  await userEvent.click(button("Make dataset"));
}

describe("New dataset sources", () => {
  it("posts only added sources in order, their options, the private mark and selected cleaning", async () => {
    const { requests } = open();
    await screen.findByDisplayValue("/home/me/outpost/docs");
    await type("Extra extension", "py");
    await userEvent.click(button("Add extension"));
    await add();
    await choose("sample");
    await add();
    await choose("text");
    await type("Title", "Journal");
    await type("Text", "My writing");
    await add();
    await choose("outpost");
    await type("Outpost data folder", "/books");
    await type("Notes export inside the folder (optional)", "notes.json");
    await add();
    await userEvent.click(button("Remove Built-in sample"));
    await userEvent.click(screen.getByLabelText("Mark this dataset private"));
    expect(screen.getByText(/word for word/)).toBeVisible();
    await userEvent.click(screen.getByText("Cleaning steps", { selector: "summary" }));
    await userEvent.click(screen.getByLabelText(/Drop exact duplicate passages/));
    await make();
    expect(requests).toEqual([{ name: "Collected", sources: [
      { type: "folder", path: "/home/me/outpost/docs", extensions: [".py"] },
      { type: "text", title: "Journal", text: "My writing" },
      { type: "outpost", path: "/books", notes_export: "notes.json" },
    ], private: true, cleaning: [{ name: "exact_duplicates" }] }]);
  });

  it("checks the address only on request, blocks a disk refusal and invalidates consent on edit", async () => {
    const checked: string[] = [];
    const { requests } = open({ "POST /api/downloads/check": init => {
      checked.push(JSON.parse(String(init?.body)).url);
      return { body: { bytes: 80000000, fits: checked.length > 1, over_cap: false, needs_download: true,
        cap_bytes: 20000000000, free_bytes: 1090000000, pending_bytes: 20000000, reserve_bytes: 1000000000 } };
    } });
    await choose("url");
    await type("Web address", "https://example.org/book");
    expect(checked).toHaveLength(0);
    await userEvent.click(button("Check download size"));
    expect(await screen.findByText(/too little free disk space/i)).toBeVisible();
    expect(button("Add source")).toBeDisabled();
    await userEvent.click(button("Check download size"));
    await userEvent.click(await screen.findByLabelText(/allow this download/i));
    await type("Web address", "2");
    expect(button("Add source")).toBeDisabled();
    await userEvent.click(button("Check download size"));
    await userEvent.click(await screen.findByLabelText(/allow this download/i));
    await add();
    await make();
    expect(requests).toEqual([{ name: "Collected", sources: [{ type: "url", url: "https://example.org/book2", confirmed_bytes: 80000000 }] }]);
  });

  it("adds bounded website and archive selections beside an exported folder", async () => {
    const { requests, fetch } = open();
    await choose("site");
    await type("Starting web address", "https://example.org/docs/");
    await userEvent.clear(screen.getByLabelText("Path prefix"));
    await type("Path prefix", "/docs/");
    expect(screen.getByText(/terms and copyright/)).toBeVisible();
    await add();
    await choose("zim");
    await type("ZIM archive path", "/archive.zim");
    const picker = screen.getByLabelText("Choose articles by");
    await userEvent.selectOptions(picker, "title_prefix");
    await type("Title prefix", "B");
    await add();
    await userEvent.selectOptions(picker, "titles");
    await type("Article titles, one per line", "A{Enter}B");
    await add();
    await userEvent.selectOptions(picker, "article_count");
    await add();
    await choose("export");
    await type("Exported dataset folder", "/kept");
    await add();
    expect(fetch.mock.calls.every(([url]) => !String(url).includes("example.org"))).toBe(true);
    await make();
    expect(requests).toEqual([{ name: "Collected", sources: [
      { type: "site", start_url: "https://example.org/docs/", path_prefix: "/docs/", max_pages: 200, same_host_only: true },
      { type: "zim", path: "/archive.zim", title_prefix: "B" },
      { type: "zim", path: "/archive.zim", titles: ["A", "B"] },
      { type: "zim", path: "/archive.zim", article_count: 100 }, { type: "export", path: "/kept" },
    ] }]);
  });

  it("shows the local public catalogue's licence and confirms a large file before adding", async () => {
    const text = { id: "book", url: "https://example.org/book", title: "Book", licence: "CC0", about: "A novel.",
      bytes: 1_500_000_000, needs_download: true };
    const { requests, fetch } = open({
      "/api/datasets/public-texts": { body: [text] },
      "POST /api/downloads/check": { body: { bytes: text.bytes, fits: true, over_cap: false,
        needs_download: true, cap_bytes: 2e9, free_bytes: 6e9, pending_bytes: 0, reserve_bytes: 1e9 } },
    });
    await choose("public");
    expect(await screen.findByText(/1,500,000,000 bytes.*CC0/)).toBeVisible();
    expect(fetch.mock.calls.some(([url]) => url === "/api/downloads/check")).toBe(false);
    expect(button("Add source")).toBeDisabled();
    await userEvent.click(button("Check download size"));
    await userEvent.click(await screen.findByLabelText(/allow this download/i));
    await add();
    await make();
    expect(requests).toEqual([{ name: "Collected", sources: [{ type: "public", id: text.id, confirmed_bytes: text.bytes }] }]);
  });

  it("requires express consent to the reported cap for a URL of unknown size", async () => {
    const { requests } = open({
      "POST /api/downloads/check": { body: { bytes: null, needs_download: true, cap_bytes: 2_000_012_345,
        over_cap: false, free_bytes: null, reserve_bytes: 1e9, pending_bytes: 0, fits: null } },
    });
    await choose("url");
    await type("Web address", "https://example.org/novel");
    await userEvent.click(button("Check download size"));
    expect(await screen.findByText(/free disk space is unknown/i)).toBeVisible();
    expect(button("Add source")).toBeDisabled();
    await userEvent.click(screen.getByLabelText(/unknown size, up to 2,000,012,345 bytes/));
    await add();
    expect(screen.getByRole("list")).toHaveTextContent("up to 2,000,012,345 bytes");
    await make();
    expect(requests).toEqual([{ name: "Collected", sources: [{ type: "url", url: "https://example.org/novel", confirmed_bytes: "unknown", confirmed_limit_bytes: 2_000_012_345 }] }]);
  });

  it("refuses an unknown-size download when the browser cannot represent the cap exactly", async () => {
    open({ "POST /api/downloads/check": { body: { bytes: null, needs_download: true, cap_bytes: 2 ** 53,
      over_cap: false, free_bytes: null, reserve_bytes: 1e9, pending_bytes: 0, fits: null } } });
    await choose("url");
    await type("Web address", "https://example.org/novel");
    await userEvent.click(button("Check download size"));
    expect(await screen.findByRole("alert")).toHaveTextContent("cannot represent this byte limit exactly");
    expect(screen.queryByLabelText(/allow this download/i)).toBeNull();
    expect(button("Add source")).toBeDisabled();
  });

  it("applies cleaning options only to their step and in the order displayed", async () => {
    const { requests } = open();
    await choose("sample");
    await add();
    await userEvent.click(screen.getByText("Cleaning steps", { selector: "summary" }));
    await userEvent.click(screen.getByLabelText("Filter passages by writing system"));
    await userEvent.selectOptions(screen.getByLabelText("Writing system"), "greek");
    await userEvent.click(screen.getByLabelText("Drop near-duplicate passages"));
    await userEvent.click(screen.getByLabelText("Drop short passages"));
    await make();
    expect(requests).toEqual([{ name: "Collected", sources: [{ type: "sample" }], cleaning: [
      { name: "min_length", min_chars: 20 }, { name: "near_duplicates", threshold: 0.8 },
      { name: "language", script: "greek", min_share: 0.5 },
    ] }]);
  });

  it("only probes in response to the size button, even when the browser reports offline", async () => {
    const { fetch } = open({ "POST /api/downloads/check": { status: 400, body: {
      error: { code: "fetch_failed", message: "The host did not answer." },
    } } });
    await choose("url");
    await type("Web address", "https://example.org/file");
    try {
      act(() => onlineManager.setOnline(false));
      await userEvent.click(button("Check download size"));
      expect(await screen.findByText("The host did not answer.")).toBeVisible();
      act(() => onlineManager.setOnline(true));
      expect(fetch.mock.calls.filter(([url]) => url === "/api/downloads/check")).toHaveLength(1);
    } finally {
      act(() => onlineManager.setOnline(true));
    }
  });

  it("switches source tabs with the arrow keys without searching the Hub", async () => {
    const { fetch } = open();
    const local = screen.getByRole("tab", { name: "Files, text and websites" });
    local.focus();
    await userEvent.keyboard("{ArrowRight}");
    const hub = screen.getByRole("tab", { name: "From Hugging Face" });
    expect(hub).toHaveFocus();
    expect(hub).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tabpanel", { name: "From Hugging Face" })).toBeVisible();
    await userEvent.keyboard("{Home}");
    expect(local).toHaveFocus();
    expect(fetch.mock.calls.some(([url]) => String(url).includes("/api/hub"))).toBe(false);
  });

  it("uploads multipart files, reports progress and refusals, and posts the returned id", async () => {
    const transfers: Transfer[] = [];
    class Transfer {
      upload = { onprogress: (_event: unknown) => {} };
      open = vi.fn();
      setRequestHeader = vi.fn();
      abort = vi.fn();
      onload = () => {};
      status = 200;
      responseText = "";
      body?: FormData;
      send(body: FormData) { this.body = body; transfers.push(this); }
      finish(status: number, body: unknown) { this.status = status; this.responseText = JSON.stringify(body); this.onload(); }
    }
    vi.stubGlobal("XMLHttpRequest", Transfer);
    const { requests } = open();
    await choose("upload");
    const one = new File(["hello"], "one.txt");
    const two = new File(["two"], "two.csv");
    await userEvent.upload(screen.getByLabelText("Choose files"), one);
    fireEvent.drop(screen.getByText(/drop files here/i), { dataTransfer: { files: [two] } });
    expect(transfers.map(t => t.body?.get("file"))).toEqual([one, two]);
    expect(transfers[0]?.open).toHaveBeenCalledWith("POST", "/api/uploads");
    act(() => transfers[0]?.upload.onprogress({ lengthComputable: true, loaded: 2, total: 4 }));
    expect(screen.getByRole("progressbar", { name: /one.txt/ })).toHaveAttribute("value", "50");
    act(() => {
      transfers[1]?.finish(200, { id: "csv-id", name: "two.csv", bytes: 3 });
      transfers[0]?.finish(413, { error: { code: "upload_too_large", message: "Larger than the limit of 50 MB.", hint: "Split it first." } });
    });
    expect(await screen.findByRole("alert")).toHaveTextContent("Split it first.");
    expect(screen.getByRole("alert")).toHaveTextContent("50 MB");
    await userEvent.click(button("Remove one.txt"));
    await type("CSV column or JSON-lines field (optional)", "content");
    await add();
    await make();
    await waitFor(() => expect(requests).toEqual([{ name: "Collected", sources: [{ type: "upload", id: "csv-id", text_column: "content" }] }]));
  });
});

it("adds the selected registered folder and explains where training reads its files", async () => {
  const id = "bc".repeat(16);
  const { requests } = open({ "/api/storage/locations": { body: { locations: [
    { id: "local", name: "Lab data folder", connected: true },
    { id, name: "Reading room", connected: true },
  ] } } });
  await screen.findByRole("option", { name: "Reading room" });
  await userEvent.selectOptions(screen.getByLabelText("Source location"), id);
  await type("Folder within the location", "books");
  expect(screen.getByText(/originals must stay connected/i)).toBeVisible();
  await add();
  await make();
  expect(requests).toEqual([{ name: "Collected", sources: [
    { type: "folder", path: "books", location_id: id, storage_mode: "in_place" },
  ] }]);
});

it("chooses a shared folder and submits its full path on the server", async () => {
  const { requests } = open({
    "/api/system": { body: { network: true, roots: ["/books"] } },
    "/api/browse?path=%2Fbooks": { body: { path: "/books", folders: ["/books/stories"] } },
    "/api/browse?path=%2Fbooks%2Fstories": { body: { path: "/books/stories", folders: [] } },
  });
  await userEvent.selectOptions(await screen.findByLabelText("Shared folder"), "/books");
  await userEvent.selectOptions(await screen.findByLabelText("Subfolder"), "/books/stories");
  await screen.findByText("This folder has no subfolders.");
  await add();
  await make();
  expect(requests).toEqual([{ name: "Collected", sources: [{ type: "folder", path: "/books/stories" }] }]);
});

it("keeps keyboard focus inside the picker when descending and returning to the root", async () => {
  const user = userEvent.setup();
  open({
    "/api/system": { body: { network: true, roots: ["/books"] } },
    "/api/browse?path=%2Fbooks": { body: { path: "/books", folders: ["/books/stories"] } },
    "/api/browse?path=%2Fbooks%2Fstories": { body: { path: "/books/stories", folders: [] } },
  });
  await user.selectOptions(await screen.findByLabelText("Shared folder"), "/books");
  await user.selectOptions(await screen.findByLabelText("Subfolder"), "/books/stories");
  expect(screen.getByText("Current folder", { exact: false })).toHaveFocus();
  await screen.findByText("This folder has no subfolders.");
  await user.tab();
  expect(button("Up one folder")).toHaveFocus();
  await user.keyboard("{Enter}");
  expect(screen.getByText("Current folder", { exact: false })).toHaveFocus();
  const subfolder = await screen.findByLabelText("Subfolder");
  await user.tab();
  expect(subfolder).toHaveFocus();
});

it("clears a cached selection while reopening a folder and after the drive is unavailable", async () => {
  let attempts = 0;
  let finish!: (route: Route) => void;
  open({
    "/api/system": { body: { network: true, roots: ["/books"] } },
    "/api/browse?path=%2Fbooks": () => ++attempts === 1
      ? { body: { path: "/books", folders: ["/books/stories"] } }
      : new Promise(resolve => { finish = resolve; }),
    "/api/browse?path=%2Fbooks%2Fstories": { body: { path: "/books/stories", folders: [] } },
  });
  await userEvent.selectOptions(await screen.findByLabelText("Shared folder"), "/books");
  await userEvent.selectOptions(await screen.findByLabelText("Subfolder"), "/books/stories");
  await screen.findByText("This folder has no subfolders.");
  const addSource = button("Add source");
  expect(addSource).toBeEnabled();
  await userEvent.click(button("Up one folder"));
  expect(addSource).toBeDisabled();
  expect(screen.getByText("Reading folders…")).toBeVisible();
  expect(screen.queryByLabelText("Subfolder")).toBeNull();
  expect(new FormData(addSource.closest("form")!).get("path")).toBe("");
  finish({ status: 409, body: { error: { code: "folder_unavailable", message: "This folder is unavailable.",
    hint: "Reconnect the drive or choose another folder." } } });
  expect(await screen.findByRole("alert")).toHaveTextContent("Reconnect the drive or choose another folder.");
  expect(addSource).toBeDisabled();
  expect(screen.queryByLabelText("Subfolder")).toBeNull();
  expect(new FormData(addSource.closest("form")!).get("path")).toBe("");
});

it.each([false, true])("preserves a server-selected folder with a trailing space (registered %s)", async registered => {
  const id = "bc".repeat(16);
  const { requests } = open({
    "/api/system": { body: { network: true, roots: ["/books"] } },
    "/api/storage/locations": { body: { locations: [{ id, name: "Reading room", connected: true, path: "/books" }] } },
    "/api/browse?path=%2Fbooks": { body: { path: "/books", folders: ["/books/stories", "/books/stories "] } },
    "/api/browse?path=%2Fbooks%2Fstories%20": { body: { path: "/books/stories ", folders: [] } },
  });
  if (registered) {
    await screen.findByRole("option", { name: "Reading room" });
    await userEvent.selectOptions(screen.getByLabelText("Source location"), id);
  } else {
    await userEvent.selectOptions(await screen.findByLabelText("Shared folder"), "/books");
  }
  await userEvent.selectOptions(await screen.findByLabelText("Subfolder"), "/books/stories ");
  await screen.findByText("This folder has no subfolders.");
  await add();
  await make();
  expect(requests).toEqual([{ name: "Collected", sources: [registered
    ? { type: "folder", path: "stories ", location_id: id, storage_mode: "in_place" }
    : { type: "folder", path: "/books/stories " }] }]);
});

it("waits for the server's mode before showing a folder input or requesting a local suggestion", async () => {
  let attempts = 0;
  let finish!: (route: Route) => void;
  const { fetch } = open({
    "/api/system": () => ++attempts === 1 ? new Promise(resolve => { finish = resolve; })
      : { body: { network: true, roots: ["/books"] } },
  });
  expect(screen.getByText("Reading the server mode…")).toBeVisible();
  expect(screen.queryByRole("textbox", { name: "Folder" })).toBeNull();
  expect(screen.queryByRole("button", { name: "Add source" })).toBeNull();
  finish({ status: 503, body: { error: { code: "unavailable", message: "Could not read the server mode." } } });
  expect(await screen.findByRole("alert")).toHaveTextContent("Could not read the server mode.");
  expect(screen.queryByRole("textbox", { name: "Folder" })).toBeNull();
  await userEvent.click(button("Try again"));
  expect(await screen.findByLabelText("Shared folder")).toBeVisible();
  expect(fetch.mock.calls.some(([path]) => path === "/api/datasets/default-source")).toBe(false);
});
