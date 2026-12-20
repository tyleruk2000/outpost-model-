import { onlineManager } from "@tanstack/react-query";
import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { fakeFetch, LIMITS, type Route, type Routes } from "../../test/fakes";
import { datasetsControls } from "../../content/controls/datasets";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp, testQueryClient } from "../../test/render";
import { limitsQuery } from "../../api/limits";
import { NewDatasetForm } from "./NewDatasetForm";

function open(routes: Routes = {}, client = testQueryClient()) {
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
  renderWithApp(<NewDatasetForm onCreated={() => {}} onCancel={() => {}} />, { client });
  return { requests, fetch };
}

const choose = (value: string) => userEvent.selectOptions(screen.getByLabelText("Source type"), value);
const button = (name: string) => screen.getByRole("button", { name });
/** The Make dataset button's own explanation, which comes first in its description. */
const makeDoes = datasetsControls["datasets.new.make"].does;
const add = () => userEvent.click(button("Add source"));
const type = (label: string, value: string) => userEvent.type(screen.getByLabelText(label), value);
async function make() {
  await type("Name", "Collected");
  await userEvent.click(button("Make dataset"));
}

describe("New dataset sources", () => {
  it("explains the selected source and cleaning without changing inputs or starting work", async () => {
    const user = userEvent.setup();
    const { fetch, requests } = open();
    await screen.findByDisplayValue("/home/me/outpost/docs");
    await choose("upload");
    expect(screen.getByText(/from the device running this browser/)).toBeVisible();
    await choose("export");
    expect(await screen.findByText(/unpacked Model lab dataset export/)).toBeVisible();
    await choose("url");
    expect(screen.getByText(/Check download size contacts the host/)).toBeVisible();
    expect(screen.queryByText(/unpacked Model lab dataset export/)).not.toBeInTheDocument();
    await user.click(screen.getByText("Cleaning steps", { selector: "summary" }));
    const repeat = screen.getByLabelText("Drop exact duplicate passages");
    expectEveryControlExplained();
    await user.click(repeat);
    const help = button("Help with cleaning steps");
    help.focus();
    await user.keyboard("{Enter}");
    const panel = screen.getByRole("region", { name: "About cleaning steps" });
    expect(within(panel).getByText(/Leave white space alone/)).toBeVisible();
    expect(within(panel).getByText(/A blank line separates the two passages/)).toBeVisible();
    expect(within(panel).getByLabelText("Text before and after cleaning").textContent)
      .toBe("Before\ncheck the valve\n\ncheck  the valve\n\nAfter both steps\ncheck the valve");
    expect(within(panel).getByRole("link", { name: "Read the cleaning guide" })).toHaveAttribute("href", "/guides/data-pipeline#2-cleaning");
    await user.keyboard("{Escape}");
    expect(help).toHaveFocus();
    expect(help).toHaveAttribute("aria-expanded", "false");
    expect(repeat).toBeChecked();
    expect(requests).toHaveLength(0);
    expect(fetch.mock.calls.some(([path, init]) => String(path).includes("outpost-mcp") || init?.method === "POST")).toBe(false);
  });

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
    await userEvent.selectOptions(screen.getByLabelText("Outpost source"), "folder");
    await type("Outpost data folder", "/books");
    await type("Notes export inside the folder (optional)", "notes.json");
    await add();
    await userEvent.click(button("Remove Built-in sample"));
    await userEvent.click(screen.getByLabelText("Mark this dataset private"));
    expect(screen.getByText(/word for word/)).toBeVisible();
    await userEvent.click(screen.getByText("Cleaning steps", { selector: "summary" }));
    await userEvent.click(screen.getByLabelText("Drop exact duplicate passages"));
    await make();
    expect(requests).toEqual([{ name: "Collected", sources: [
      { type: "folder", path: "/home/me/outpost/docs", extensions: [".py"] },
      { type: "text", title: "Journal", text: "My writing" },
      { type: "outpost", path: "/books", notes_export: "notes.json" },
    ], private: true, cleaning: [{ name: "exact_duplicates" }] }]);
  });

  it("previews and adds the exact Outpost passage with an offline receipt and visible privacy choice", async () => {
    const root = "POST /api/datasets/outpost-mcp/";
    const passage = "Document: Test guide\n<script>plain text only</script>\n(Cut short here: the rest is longer than can be sent.)";
    const { requests, fetch } = open({
      [root + "connect"]: { body: { endpoint: "http://127.0.0.1/mcp", available: true } },
      [root + "search"]: { body: { results: [{ passage_id: 42, kind: "document", label: "Test guide", excerpt: "A short excerpt." }], next_page: null } },
      [root + "read"]: { body: { endpoint: "http://127.0.0.1/mcp", receipt_id: "0123456789ab", text: passage, passage_id: 42, heading: "Document: Test guide" } },
    });
    const outbound = () => fetch.mock.calls.filter(([url]) => String(url).includes("outpost-mcp"));
    await choose("outpost");
    await type("Outpost address", "127.0.0.1");
    expect(outbound()).toHaveLength(0);
    await userEvent.click(button("Connect"));
    await type("Search words", "rain");
    expect(outbound()).toHaveLength(1);
    await userEvent.click(button("Search"));
    expect(screen.queryByText(/<script>/)).toBeNull();
    expect(outbound()).toHaveLength(2);
    const result = screen.getByRole("button", { name: /^Read this passage Passage 42/ });
    const row = within(result.closest("li")!);
    result.focus();
    await userEvent.keyboard("{Enter}");
    expect(screen.getByText(/<script>plain text only/).textContent).toBe(passage);
    const addPassage = row.getByRole("button", {name: "Add passage"});
    expect(addPassage.compareDocumentPosition(row.getByText(/<script>plain text only/)) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    await userEvent.click(addPassage);
    expect(row.getByRole("button", { name: "Added" })).toBeDisabled();
    expect(button("Make dataset")).toBeDisabled();
    expect(button("Make dataset")).toHaveAccessibleDescription(`${makeDoes} Enter a dataset name.`);
    expect(screen.getByText("Enter a dataset name.")).toBeVisible();
    await userEvent.click(button("Remove Passage 42 · Document: Test guide"));
    expect(button("Make dataset")).toHaveAccessibleDescription(`${makeDoes} Enter a dataset name and add a source.`);
    await userEvent.click(row.getByRole("button", { name: "Add passage" }));
    expect(screen.getByLabelText("Mark this dataset private")).toBeChecked();
    expectEveryControlExplained();
    await userEvent.click(button("Search"));
    await userEvent.click(screen.getByRole("button", { name: /^Read this passage Passage 42/ }));
    expect(screen.getByRole("button", { name: "Added" })).toBeDisabled();
    await type("Name", "Collected");
    expect(button("Make dataset")).toBeEnabled();
    // Only the button's own explanation remains: no missing field and no processor issue.
    expect(button("Make dataset")).toHaveAccessibleDescription(makeDoes);
    await userEvent.click(button("Make dataset"));
    expect(outbound()).toHaveLength(4);
    expect(requests).toEqual([{name: "Collected", private: true, sources: [{type: "outpost_mcp", receipt_id: "0123456789ab"}]}]);
  });

  it("shows canonical local destinations and disables unsupported addresses before contact", async () => {
    const { fetch } = open();
    await choose("outpost");
    const input = screen.getByLabelText("Outpost address");
    for (const [address, shown] of [
      ["https://10.4.5.6:443/mcp", "https://10.4.5.6/mcp"],
      ["[fdac:0:0:0:0:0:0:1]:80", "http://[fdac::1]/mcp"],
      ["::1", "http://[::1]/mcp"], ["localhost:8080/mcp/", "http://localhost:8080/mcp"],
    ]) {
      fireEvent.change(input, { target: { value: address } });
      expect(screen.getByText(`Connect checks the library tools at ${shown}.`)).toBeVisible();
      expect(button("Connect")).toBeEnabled();
    }
    for (const value of ["127.1", "127.0.0.1//", "127.0.0.1/foo/../mcp",
      "127.0.0.1:00080", "http://example.org", "https://[fe80::1]", "http://[fd::1]", "10.0.0.1?x"]) {
      fireEvent.change(input, { target: { value } });
      expect(button("Connect")).toBeDisabled();
      expect(screen.getByText(/Enter a supported local address/)).toBeVisible();
    }
    expect(fetch.mock.calls.filter(([url]) => String(url).includes("outpost-mcp"))).toHaveLength(0);
  });

  it("shows ambiguous search text intact and reads only its validated number", async () => {
    const line = "Passage 19 (document, Maps (revised): drainage): <b>Rain</b>.";
    const root = "POST /api/datasets/outpost-mcp/";
    const { fetch } = open({
      [root + "connect"]: {body: {endpoint: "http://127.0.0.1/mcp", available: true}},
      [root + "search"]: {body: {results: [{passage_id: 19, kind: "document", display_text: line, label: "", excerpt: ""}], next_page: null}},
      [root + "read"]: {body: {endpoint: "http://127.0.0.1/mcp", receipt_id: "123456789abc", passage_id: 19, heading: "Document: Maps", text: "Document: Maps\nVerified reply."}},
    });
    await choose("outpost");
    await type("Outpost address", "127.0.0.1{Enter}");
    await type("Search words", "rain{Enter}");
    expect(await screen.findByText(line)).toBeVisible();
    await userEvent.click(screen.getByRole("button", { name: /Maps \(revised\)/ }));
    const request = fetch.mock.calls.find(([url]) => String(url).endsWith("outpost-mcp/read"));
    expect(JSON.parse(String(request?.[1]?.body))).toEqual({address: "http://127.0.0.1/mcp", passage_id: 19});
    expect(await screen.findByText(/Verified reply/)).toBeVisible();
  });

  it("keeps pending, cancelled and failed reads with the chosen result, ignoring late replies", async () => {
    const root = "POST /api/datasets/outpost-mcp/";
    let finish!: (value: Route) => void;
    let signal: AbortSignal | undefined;
    let secondReads = 0;
    open({
      [root + "connect"]: {body: {endpoint: "http://127.0.0.1/mcp", available: true}},
      [root + "search"]: {body: {results: [
        {passage_id: 1, kind: "note", label: "First note", excerpt: "First excerpt"},
        {passage_id: 2, kind: "note", label: "Second note", excerpt: "Second excerpt"},
      ], next_page: null}},
      [root + "read"]: init => {
        if (JSON.parse(String(init?.body)).passage_id === 1) {
          signal = init?.signal ?? undefined;
          return new Promise(resolve => { finish = resolve; });
        }
        if (!secondReads++) return {status: 502, body: {error: {code: "read_failed", message: "Passage unavailable."}}};
        return {body: {endpoint: "http://127.0.0.1/mcp", receipt_id: "0123456789ab", passage_id: 2, heading: "Second note", text: "Second reply"}};
      },
    });
    await choose("outpost");
    await type("Outpost address", "127.0.0.1{Enter}");
    await type("Search words", "rain{Enter}");
    const first = await screen.findByRole("button", {name: /First note/});
    const second = screen.getByRole("button", {name: /Second note/});
    const firstRow = within(first.closest("li")!);
    const secondRow = within(second.closest("li")!);
    await userEvent.click(first);
    expect(firstRow.getByRole("status")).toHaveTextContent(/reading/i);
    await userEvent.click(firstRow.getByRole("button", {name: "Cancel request"}));
    expect(signal?.aborted).toBe(true);
    expect(first).toHaveAttribute("aria-expanded", "false");
    await userEvent.click(first);
    await userEvent.click(second);
    expect(signal?.aborted).toBe(true);
    await act(async () => finish({body: {endpoint: "http://127.0.0.1/mcp", receipt_id: "111111111111", passage_id: 1, heading: "First note", text: "Stale reply"}}));
    expect(screen.queryByText("Stale reply")).toBeNull();
    expect(secondRow.getByRole("alert")).toHaveTextContent("Passage unavailable.");
    await userEvent.click(secondRow.getByRole("button", {name: "Try again"}));
    expect(await secondRow.findByText("Second reply")).toBeVisible();
    expect(firstRow.queryByRole("button", {name: "Add passage"})).toBeNull();
  });

  it("cancels old Outpost searches on edits and never offers a result from the old address", async () => {
    const root = "POST /api/datasets/outpost-mcp/";
    let finish!: (value: Route) => void;
    let signal: AbortSignal | undefined;
    open({
      [root + "connect"]: { body: { endpoint: "http://127.0.0.1/mcp", available: true } },
      [root + "search"]: init => {
        signal = init?.signal ?? undefined;
        return new Promise(resolve => { finish = resolve; });
      },
    });
    await choose("outpost");
    await type("Outpost address", "127.0.0.1");
    await userEvent.click(button("Connect"));
    await type("Search words", "rain");
    await userEvent.click(button("Search"));
    expect(button("Cancel request")).toBeVisible();
    await userEvent.type(screen.getByLabelText("Outpost address"), ":8080");
    expect(signal?.aborted).toBe(true);
    await act(async () => finish({ body: { results: [{ passage_id: 42, kind: "note", label: "Old address", excerpt: "Old" }], next_page: null } }));
    expect(screen.queryByText("Old address")).toBeNull();
    expect(screen.queryByLabelText("Search words")).toBeNull();
  });

  it("explains missing tools and empty results after an explicit retry", async () => {
    const root = "POST /api/datasets/outpost-mcp/";
    let attempts = 0;
    open({
      [root + "connect"]: () => ({ body: { endpoint: "http://127.0.0.1/mcp", available: ++attempts > 1 } }),
      [root + "search"]: { body: { results: [], next_page: null } },
    });
    await choose("outpost");
    await type("Outpost address", "127.0.0.1{Enter}");
    expect(await screen.findByText(/library search and passage tools are unavailable/)).toBeVisible();
    await userEvent.click(button("Connect"));
    await type("Search words", "absent{Enter}");
    expect(await screen.findByText("No passages matched those words.")).toBeVisible();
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
    await userEvent.click(await screen.findByRole("checkbox", { name: "Allow this download" }));
    await type("Web address", "2");
    expect(button("Add source")).toBeDisabled();
    await userEvent.click(button("Check download size"));
    await userEvent.click(await screen.findByRole("checkbox", { name: "Allow this download" }));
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

  it("counts ZIM titles and pasted text as the server does, and adds nothing over a limit (lab-15p)", async () => {
    // Small limits from the server, so the test can type past each one.
    const text = { ...LIMITS.text, pasted_title: { bytes: 40, characters: 4 }, pasted_text: { bytes: 6, characters: null },
      zim_title: { bytes: 20, characters: 2 } };
    const datasets = { zim_article_count: { minimum: 1, maximum: 5, suggested: 3 }, zim_title_count: { minimum: 1, maximum: 2, suggested: null } };
    const client = testQueryClient({ limits: false });
    client.setQueryData(limitsQuery.queryKey, { ...LIMITS, text, datasets });
    const { requests } = open({}, client);
    await choose("zim");
    await type("ZIM archive path", "/archive.zim");
    const count = await screen.findByLabelText("Article count");
    expect(count).toHaveValue(3);
    expect(count).toHaveAttribute("max", "5");
    expect(count).toHaveAttribute("min", "1");
    expect(screen.getByText("1 to 5 articles.")).toBeVisible();
    const picker = screen.getByLabelText("Choose articles by");
    await userEvent.selectOptions(picker, "title_prefix");
    // Two characters of four bytes each fit; a third character does not.
    await type("Title prefix", "🙂🙂");
    expect(screen.getByText("8 of 20 bytes, 2 of 2 characters")).toBeVisible();
    await type("Title prefix", "é");
    expect(screen.getByRole("alert")).toHaveTextContent("Shorten it by 1 character: the server takes up to 2 characters.");
    expect(screen.getByLabelText("Title prefix")).toHaveAttribute("aria-invalid", "true");
    await add();
    await userEvent.selectOptions(picker, "titles");
    await type("Article titles, one per line", "A{Enter}{Enter}BCD");
    expect(screen.getByRole("alert")).toHaveTextContent("Title 2: Shorten it by 1 character");
    await userEvent.clear(screen.getByLabelText("Article titles, one per line"));
    await type("Article titles, one per line", "A{Enter}B{Enter}C");
    expect(screen.getByRole("alert")).toHaveTextContent("3 of 2 titles, each up to 2 characters. Remove 1 title: the server takes up to 2.");
    await add();
    await choose("text");
    await type("Title", "Notes");
    expect(screen.getByRole("alert")).toHaveTextContent("Shorten it by 1 character: the server takes up to 4 characters.");
    await userEvent.clear(screen.getByLabelText("Title"));
    await type("Title", "Note");
    await type("Text", "éééa");
    expect(screen.getByRole("alert")).toHaveTextContent("7 of 6 bytes. Shorten it by 1 byte");
    await add();
    expect(screen.queryByRole("list", { name: "Sources in reading order" })).not.toBeInTheDocument();
    await userEvent.type(screen.getByLabelText("Text"), "{Backspace}");
    expect(screen.getByText("6 of 6 bytes")).toBeVisible();
    await add();
    await make();
    expect(requests).toEqual([{ name: "Collected", sources: [{ type: "text", title: "Note", text: "ééé" }] }]);
  });

  it("waits for the server's limits before offering pasted text, and offers a retry when they cannot be read", async () => {
    let fail = true;
    open({ "/api/limits": () => fail ? { status: 500, body: { error: { code: "broken", message: "Limits unavailable", hint: null } } } : { body: LIMITS } },
      testQueryClient({ limits: false }));
    await choose("text");
    const failed = (await screen.findAllByText("Limits unavailable")).at(-1)!.closest<HTMLElement>("[role='alert']")!;
    expect(failed).toBeVisible();
    expect(screen.queryByLabelText("Text")).not.toBeInTheDocument();
    fail = false;
    await userEvent.click(within(failed).getByRole("button", { name: "Try again" }));
    expect(await screen.findByLabelText("Text")).toBeVisible();
    expect(screen.getByText("0 of 50,000,000 bytes")).toBeVisible();
  });

  it("measures pasted text once per change, and not when another field changes (lab-ebu)", async () => {
    const encode = vi.spyOn(TextEncoder.prototype, "encode");
    try {
      const { requests } = open();
      await choose("text");
      const pasted = "Café notes. ".repeat(20_000);
      const measured = () => encode.mock.calls.filter(([text]) => text === pasted).length;
      fireEvent.change(await screen.findByLabelText("Text"), { target: { value: pasted } });
      expect(await screen.findByText(`${(pasted.length + 20_000).toLocaleString("en-GB")} of 50,000,000 bytes`)).toBeVisible();
      expect(measured()).toBe(1);
      await type("Title", "Notes");
      expect(measured()).toBe(1);
      await add();
      await make();
      expect(requests).toEqual([{ name: "Collected", sources: [{ type: "text", title: "Notes", text: pasted }] }]);
      expect(measured()).toBe(1);
    } finally {
      encode.mockRestore();
    }
  });

  it("refuses a file over the server's upload limit before sending it, and says the limit (lab-ebu)", async () => {
    const transfers: unknown[] = [];
    vi.stubGlobal("XMLHttpRequest", class { upload = {}; open() {} setRequestHeader() {} abort() {} send() { transfers.push(this); } });
    const client = testQueryClient({ limits: false });
    client.setQueryData(limitsQuery.queryKey, { ...LIMITS, datasets: { ...LIMITS.datasets, upload_file_bytes: 20_000_000 } });
    open({}, client);
    await choose("upload");
    expect(screen.getByText(/Each file can be up to 20 MB\./)).toBeVisible();
    expect(screen.queryByText(/50 MB/)).not.toBeInTheDocument();
    const sized = (name: string, size: number) => Object.defineProperty(new File(["a"], name), "size", { value: size });
    await userEvent.upload(screen.getByLabelText("Choose files"), sized("big.txt", 20_000_001));
    expect(screen.getByRole("alert")).toHaveTextContent("This file exceeds the 20 MB upload limit.");
    expect(transfers).toHaveLength(0);
    await userEvent.upload(screen.getByLabelText("Choose files"), sized("fits.txt", 20_000_000));
    expect(transfers).toHaveLength(1);
    vi.unstubAllGlobals();
  });

  it("offers uploads while the upload limit is read, and a retry when it cannot be read (lab-ebu)", async () => {
    let answer: "wait" | "fail" | "ok" = "wait";
    let release = () => {};
    const transfers: unknown[] = [];
    vi.stubGlobal("XMLHttpRequest", class { upload = {}; open() {} setRequestHeader() {} abort() {} send() { transfers.push(this); } });
    open({ "/api/limits": () => answer === "wait"
      ? new Promise(resolve => { release = () => resolve({ status: 500, body: { error: { code: "broken", message: "Limits unavailable", hint: null } } }); })
      : answer === "fail" ? { status: 500, body: { error: { code: "broken", message: "Limits unavailable", hint: null } } } : { body: LIMITS } },
    testQueryClient({ limits: false }));
    await choose("upload");
    expect(screen.getByText(/Reading the upload limit/)).toBeVisible();
    // The server checks the size too, so a file can be sent before the figure is known.
    await userEvent.upload(screen.getByLabelText("Choose files"), new File(["hello"], "one.txt"));
    expect(transfers).toHaveLength(1);
    answer = "fail";
    act(() => release());
    const failed = (await screen.findAllByText("Limits unavailable")).at(-1)!.closest<HTMLElement>("[role='alert']")!;
    expect(failed).toBeVisible();
    expect(screen.getByLabelText("Choose files")).toBeEnabled();
    answer = "ok";
    await userEvent.click(within(failed).getByRole("button", { name: "Try again" }));
    expect(await screen.findByText(/Each file can be up to 50 MB\./)).toBeVisible();
    vi.unstubAllGlobals();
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
    await userEvent.click(await screen.findByRole("checkbox", { name: "Allow this download" }));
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
    const allow = screen.getByRole("checkbox", { name: "Allow this download" });
    expect(allow).toHaveAccessibleDescription(/Size allowed: unknown, up to 2,000,012,345 bytes\./);
    await userEvent.click(allow);
    expectEveryControlExplained();
    await add();
    expect(screen.getByRole("list", { name: "Sources in reading order" })).toHaveTextContent("up to 2,000,012,345 bytes");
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
    expect(screen.queryByRole("checkbox", { name: "Allow this download" })).toBeNull();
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
  expect(screen.getByText(/^Current folder/)).toHaveFocus();
  await screen.findByText("This folder has no subfolders.");
  await user.tab();
  expect(button("Up one folder")).toHaveFocus();
  await user.keyboard("{Enter}");
  expect(screen.getByText(/^Current folder/)).toHaveFocus();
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

it("keeps ordinary CSV options separate and waits for a selected ZIP import before creation", async () => {
  class Transfer {
    upload = { onprogress: (_event: unknown) => {} };
    open = vi.fn(); setRequestHeader = vi.fn(); abort = vi.fn(); onload = () => {};
    status = 200; responseText = "";
    send(body: FormData) {
      const file = body.get("file") as File;
      this.responseText = JSON.stringify({ id: file.name.endsWith("zip") ? "zip" : "csv", name: file.name, bytes: file.size });
      queueMicrotask(() => this.onload());
    }
  }
  vi.stubGlobal("XMLHttpRequest", Transfer);
  let finish!: (value: Route) => void;
  const pending = new Promise<Route>(resolve => { finish = resolve; });
  const { requests } = open({
    "/api/uploads/zip/archive": { body: { name: "Notes.zip", entries: [
      { path: "page.md", bytes: 20, selectable: true, reason: null },
      { path: "database.csv", bytes: 30, selectable: true, reason: null },
    ] } },
    "POST /api/uploads/zip/archive": () => pending,
  });
  await choose("upload");
  await userEvent.upload(screen.getByLabelText("Choose files"), [new File(["z"], "Notes.zip"), new File(["x"], "rows.csv")]);
  await screen.findByRole("rowheader", { name: "page.md" });
  await userEvent.click(within(screen.getByRole("rowheader", { name: "database.csv" }).closest("tr")!).getByRole("checkbox", { name: "Include database.csv" }));
  await type("Text column for selected ZIP files", "notes");
  await type("CSV column or JSON-lines field (optional)", "content");
  await add();
  await type("Name", "Collected");
  expect(button("Make dataset")).toBeEnabled();
  await userEvent.click(button("Add selected files"));
  expect(button("Make dataset")).toBeDisabled();
  expect(requests).toEqual([]);
  await act(async () => finish({ body: { uploads: [
    { id: "page", name: "page.md", archive_name: "Notes.zip", archive_path: "page.md" },
    { id: "database", name: "database.csv", archive_name: "Notes.zip", archive_path: "database.csv" },
  ] } }));
  await waitFor(() => expect(button("Make dataset")).toBeEnabled());
  await userEvent.click(button("Make dataset"));
  await waitFor(() => expect(requests).toEqual([{ name: "Collected", sources: [
    { type: "upload", id: "csv", text_column: "content" },
    { type: "upload", id: "page", text_column: "notes" },
    { type: "upload", id: "database", text_column: "notes" },
  ] }]));
});

it("recovers a missing upload without losing other draft sources or retrying the build", async () => {
  class Transfer {
    upload = {}; open = vi.fn(); setRequestHeader = vi.fn(); abort = vi.fn(); onload = () => {};
    status = 200; responseText = JSON.stringify({ id: "old-upload", name: "notes.txt", bytes: 5 });
    send() { queueMicrotask(() => this.onload()); }
  }
  vi.stubGlobal("XMLHttpRequest", Transfer);
  const { fetch } = open({ "POST /api/datasets": { status: 400, body: { error: {
    code: "upload_not_found", message: "The temporary upload is missing.", hint: "Upload the file again.",
  } } } });
  await choose("sample"); await add();
  await choose("upload");
  expect(screen.getByText(/more than 24 hours since their last use/i)).toBeVisible();
  await userEvent.upload(screen.getByLabelText("Choose files"), new File(["notes"], "notes.txt"));
  await waitFor(() => expect(button("Add source")).toBeEnabled());
  await add();
  await choose("text");
  await make();
  const steps = await screen.findByRole("list", { name: "Replace the missing upload" });
  const instructions = within(steps).getAllByRole("listitem");
  expect(instructions).toHaveLength(4);
  expect(instructions[0]).toHaveTextContent(/Match the temporary upload ID/);
  expect(instructions[1]).toHaveTextContent(/Remove only that source row/);
  expect(instructions[2]).toHaveTextContent(/Choose replacement files.*Add source/);
  expect(instructions[3]).toHaveTextContent(/Make dataset/);
  await userEvent.click(await screen.findByRole("button", { name: "Choose replacement files" }));
  expect(screen.getByLabelText("Choose files")).toHaveFocus();
  expect(screen.getByLabelText("Name")).toHaveValue("Collected");
  expect(screen.getByRole("list", { name: "Sources in reading order" })).toHaveTextContent("Built-in sample");
  expect(screen.getByRole("list", { name: "Sources in reading order" })).toHaveTextContent("notes.txt");
  expect(fetch.mock.calls.filter(([url, init]) => url === "/api/datasets" && init?.method === "POST")).toHaveLength(1);
});

it("identifies missing upload rows and retains recovery until a replacement is added", async () => {
  let uploadNumber = 0;
  class Transfer {
    upload = {}; open = vi.fn(); setRequestHeader = vi.fn(); abort = vi.fn(); onload = () => {};
    status = 200; responseText = "";
    send(body: FormData) {
      this.responseText = JSON.stringify({ id: `upload-${++uploadNumber}`, name: (body.get("file") as File).name, bytes: 5 });
      queueMicrotask(() => this.onload());
    }
  }
  vi.stubGlobal("XMLHttpRequest", Transfer);
  const submitted: unknown[] = [];
  open({ "POST /api/datasets": init => {
    submitted.push(JSON.parse(String(init?.body)));
    return submitted.length === 1 ? { status: 400, body: { error: {
      code: "upload_not_found", message: "There is no upload with the id 'upload-1'.",
    } } } : { body: { id: "made" } };
  } });
  await choose("upload");
  await userEvent.upload(screen.getByLabelText("Choose files"), [new File(["x"], "old.txt"), new File(["y"], "keep.txt")]);
  await waitFor(() => expect(button("Add source")).toBeEnabled()); await add();
  await make();
  const rows = screen.getByRole("list", { name: "Sources in reading order" });
  await waitFor(() => expect(rows).toHaveTextContent("upload-1"));
  expect(rows).toHaveTextContent("upload-2");
  await userEvent.click(button("Remove old.txt"));
  await userEvent.click(button("Choose replacement files"));
  expect(screen.getByLabelText("Choose files")).toHaveFocus();
  await userEvent.upload(screen.getByLabelText("Choose files"), new File(["x"], "replacement.txt"));
  await waitFor(() => expect(button("Add source")).toBeEnabled()); await add();
  await choose("text");
  const sourceType = screen.getByLabelText("Source type"); sourceType.focus();
  await choose("upload");
  expect(sourceType).toHaveFocus();
  await userEvent.click(button("Make dataset"));
  await waitFor(() => expect(submitted).toHaveLength(2));
  expect(submitted[1]).toEqual({ name: "Collected", sources: [
    { type: "upload", id: "upload-2" }, { type: "upload", id: "upload-3" },
  ] });
});

describe("The sources explanation fits the sources added", () => {
  const whereItFits = async () => (await screen.findByText("Where this fits")).closest("figure") as HTMLElement;

  it("talks about a file such as CSV only until plain-text sources are the whole draft", async () => {
    open();
    expect(await whereItFits()).toHaveTextContent("a document such as a CSV file");
    await choose("sample");
    await add();
    const figure = await whereItFits();
    expect(figure).toHaveTextContent("You make a dataset from the built-in sample.");
    expect(figure).toHaveTextContent("sample.txt, a plain-text file that comes with the lab");
    expect(figure).not.toHaveTextContent(/CSV|column/);
    // The worked example fits too: it reads plain text, not a CSV column.
    expect(screen.getByText(/the reader decodes the bytes as UTF-8/)).toBeInTheDocument();
    expect(screen.queryByText(/text_column = "caption"/)).toBeNull();
  });

  it("names every plain-text source in reading order, and falls back for a file", async () => {
    open();
    await choose("sample");
    await add();
    await choose("text");
    await type("Title", "Notes");
    await type("Text", "Some words.");
    await add();
    expect(await whereItFits()).toHaveTextContent("You make a dataset from the built-in sample and pasted text.");
    await userEvent.click(screen.getByRole("button", { name: "Remove Built-in sample" }));
    expect(await whereItFits()).toHaveTextContent("You make a dataset from pasted text.");
  });
});

describe("A compact new-dataset form (lab-12e item 8)", () => {
  it("groups the source kinds by where the text is now, keeping every kind", async () => {
    open();
    const sourceType = screen.getByLabelText("Source type");
    const groups = within(sourceType).getAllByRole("group");
    expect(groups.map(group => group.getAttribute("label"))).toEqual(["On this computer", "From Outpost", "From the web"]);
    const values = (group: HTMLElement) => within(group).getAllByRole("option").map(option => (option as HTMLOptionElement).value);
    expect(values(groups[0]!)).toEqual(["folder", "upload", "text", "sample", "export", "zim"]);
    expect(values(groups[1]!)).toEqual(["outpost"]);
    expect(values(groups[2]!)).toEqual(["url", "public", "site"]);
    // Source type's own line says where the text is now; the row below no longer repeats it.
    expect(screen.queryByText("Choose by where the text is now and how the lab can read it.")).toBeNull();
    expect(button("Help with choosing a source")).toBeInTheDocument();
  });

  it("keeps a folder's optional file types and table column one step away, still added and sent", async () => {
    const user = userEvent.setup();
    const { requests } = open();
    await screen.findByDisplayValue("/home/me/outpost/docs");
    const more = screen.getByText(/^More file types and a table column/, { selector: "summary" });
    const details = more.closest("details")!;
    expect(details).not.toHaveAttribute("open");
    expect(within(details).getByLabelText("Extra extension")).toBeInTheDocument();
    expect(within(details).getByLabelText("CSV column or JSON-lines field (optional)")).toBeInTheDocument();
    // jsdom toggles a summary on click only; the browser check covers Enter.
    await user.click(more);
    expect(details).toHaveAttribute("open");
    await user.type(screen.getByLabelText("Extra extension"), "py");
    await user.click(button("Add extension"));
    expect(more).toHaveTextContent("1 extra file type");
    await user.type(screen.getByLabelText("CSV column or JSON-lines field (optional)"), "body");
    await add();
    await make();
    expect(requests).toEqual([{ name: "Collected", sources: [
      { type: "folder", path: "/home/me/outpost/docs", extensions: [".py"], text_column: "body" },
    ] }]);
  });

  it("names in the closed summary a table column chosen and an extension typed but not added", async () => {
    const user = userEvent.setup();
    open();
    await screen.findByDisplayValue("/home/me/outpost/docs");
    const more = screen.getByText(/^More file types and a table column/, { selector: "summary" });
    await user.click(more);
    await user.type(screen.getByLabelText("CSV column or JSON-lines field (optional)"), "body");
    await user.type(screen.getByLabelText("Extra extension"), ".py");
    await user.click(more);
    expect(more.closest("details")).not.toHaveAttribute("open");
    expect(more).toHaveTextContent("More file types and a table column (column “body”; “.py” typed, not added)");
    await user.click(more);
    await user.click(button("Add extension"));
    expect(more).toHaveTextContent("More file types and a table column (1 extra file type; column “body”)");
  });

  it("shows the draft list before the name and settings, so what was added comes first", async () => {
    open();
    const draft = screen.getByRole("heading", { name: "Sources in reading order" });
    const name = screen.getByLabelText("Name");
    expect(draft.compareDocumentPosition(name) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(screen.getByText(/Nothing added yet/)).toBeInTheDocument();
    expect(screen.queryByText(/it does not balance the amount/)).toBeNull();
    await choose("sample");
    await add();
    expect(screen.getByText(/it does not balance the amount/)).toBeInTheDocument();
  });
});
