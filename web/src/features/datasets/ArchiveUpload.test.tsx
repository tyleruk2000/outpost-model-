import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import { fakeFetch, LIMITS } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp, testQueryClient } from "../../test/render";
import { limitsQuery } from "../../api/limits";
import { ArchiveUpload } from "./ArchiveUpload";

/** The Include checkbox in the row whose file is `path`: each row names its file in a row header. */
const include = (path: string) =>
  within(screen.getByRole("rowheader", { name: path }).closest("tr")!).getByRole("checkbox", { name: `Include ${path}` });
const findInclude = async (path: string) => {
  await screen.findByRole("rowheader", { name: path });
  return include(path);
};

const entries = [
  { path: "Notes/Radio.md", bytes: 40, selectable: true, reason: null },
  { path: "Other/Radio.md", bytes: 30, selectable: true, reason: null },
  { path: "Table.csv", bytes: 20, selectable: true, reason: null },
  { path: "photo.png", bytes: 15, selectable: false, reason: "Unsupported attachment" },
];
it("previews, selects and adds only chosen entries in archive order", async () => {
  const onAdd = vi.fn(), onDone = vi.fn();
  const requests: unknown[] = [];
  fakeFetch({ "/api/uploads/abc/archive": { body: { name: "Notion.zip", entries } },
    "POST /api/uploads/abc/archive": init => {
      requests.push(JSON.parse(String(init?.body)));
      return { body: { uploads: [{ id: "one", name: "Radio.md", bytes: 40, archive_name: "Notion.zip", archive_path: "Notes/Radio.md" }] } };
    } });
  renderWithApp(<ArchiveUpload id="abc" onAdd={onAdd} onDone={onDone} />);
  expect(await screen.findByText("Unsupported attachment")).toBeVisible();
  expect(screen.getByText(/70 expanded bytes selected/)).toBeVisible();
  expect(include("Table.csv")).not.toBeChecked();
  expectEveryControlExplained();
  await userEvent.click(include("Other/Radio.md"));
  expect(screen.getByText(/40 expanded bytes selected/)).toBeVisible();
  await userEvent.click(screen.getByRole("button", { name: "Add selected files" }));
  await waitFor(() => expect(onDone).toHaveBeenCalledOnce());
  expect(requests).toEqual([{ members: ["Notes/Radio.md"] }]);
  expect(onAdd).toHaveBeenCalledWith({ type: "upload", id: "one" }, "Notion.zip / Notes/Radio.md");
});
it("explains empty archives and disables adding", async () => {
  fakeFetch({ "/api/uploads/abc/archive": { body: { name: "Empty.zip", entries: [] } } });
  renderWithApp(<ArchiveUpload id="abc" onAdd={vi.fn()} onDone={vi.fn()} />);
  expect(await screen.findByText(/No readable files/)).toBeVisible();
  expect(screen.getByRole("button", { name: "Add selected files" })).toBeDisabled();
});
it("reports errors and retries preview without adding sources", async () => {
  let failed = true;
  const onAdd = vi.fn();
  fakeFetch({ "/api/uploads/abc/archive": () => failed
    ? { status: 400, body: { error: { code: "invalid_archive", message: "Damaged ZIP", hint: "Export again." } } }
    : { body: { name: "Notion.zip", entries } } });
  renderWithApp(<ArchiveUpload id="abc" onAdd={onAdd} onDone={vi.fn()} />);
  expect(await screen.findByRole("alert")).toHaveTextContent("Export again.");
  failed = false;
  await userEvent.click(screen.getByRole("button", { name: "Retry ZIP preview" }));
  expect(await findInclude("Notes/Radio.md")).toBeChecked();
  expect(onAdd).not.toHaveBeenCalled();
});
it("retains the selection after an import failure", async () => {
  fakeFetch({ "/api/uploads/abc/archive": { body: { name: "Notion.zip", entries } },
    "POST /api/uploads/abc/archive": { status: 400, body: { error: { code: "invalid_archive", message: "Checksum failed", hint: "Upload again." } } } });
  const onAdd = vi.fn();
  renderWithApp(<ArchiveUpload id="abc" onAdd={onAdd} onDone={vi.fn()} />);
  await findInclude("Notes/Radio.md");
  await userEvent.click(screen.getByRole("button", { name: "Add selected files" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("Checksum failed");
  expect(include("Notes/Radio.md")).toBeChecked();
  expect(onAdd).not.toHaveBeenCalled();
});

it("does not send a second import while the first is pending", async () => {
  let finish!: (value: Response) => void;
  const pending = new Promise<Response>(resolve => { finish = resolve; });
  const fetcher = vi.fn((_path: string, init?: RequestInit) => init?.method === "POST" ? pending :
    Promise.resolve(new Response(JSON.stringify({ name: "Notion.zip", entries }))));
  vi.stubGlobal("fetch", fetcher);
  renderWithApp(<ArchiveUpload id="abc" onAdd={vi.fn()} onDone={vi.fn()} />);
  const add = await screen.findByRole("button", { name: "Add selected files" });
  await userEvent.dblClick(add);
  expect(fetcher.mock.calls.filter(([, init]) => init?.method === "POST")).toHaveLength(1);
  finish(new Response(JSON.stringify({ uploads: [] })));
  await waitFor(() => expect(add).not.toBeDisabled());
});

it("requires an explicit field when selecting a structured export", async () => {
  fakeFetch({ "/api/uploads/abc/archive": { body: { name: "Notion.zip", entries } } });
  renderWithApp(<ArchiveUpload id="abc" onAdd={vi.fn()} onDone={vi.fn()} />);
  await findInclude("Table.csv");
  await userEvent.click(include("Table.csv"));
  expect(screen.getByRole("button", { name: "Add selected files" })).toBeDisabled();
  await userEvent.type(screen.getByLabelText("Text column for selected ZIP files"), "Notes");
  expect(screen.getByRole("button", { name: "Add selected files" })).toBeEnabled();
});
it("states the server's upload limit in the ZIP size limits, and none while it is unknown (lab-ebu review)", async () => {
  fakeFetch({ "/api/uploads/abc/archive": { body: { name: "Notion.zip", entries } } });
  const client = testQueryClient({ limits: false });
  client.setQueryData(limitsQuery.queryKey, { ...LIMITS, datasets: { ...LIMITS.datasets, upload_file_bytes: 20_000_000 } });
  const { unmount } = renderWithApp(<ArchiveUpload id="abc" onAdd={vi.fn()} onDone={vi.fn()} />, { client });
  expect(await screen.findByText(/^Up to 20 MB uploaded, 2,048 entries,/)).toBeInTheDocument();
  expect(screen.queryByText(/50 MB/)).not.toBeInTheDocument();
  unmount();
  fakeFetch({ "/api/uploads/abc/archive": { body: { name: "Notion.zip", entries } }, "/api/limits": () => new Promise(() => {}) });
  renderWithApp(<ArchiveUpload id="abc" onAdd={vi.fn()} onDone={vi.fn()} />, { client: testQueryClient({ limits: false }) });
  expect(await screen.findByText(/^Up to 2,048 entries, 16 MiB per file/)).toBeInTheDocument();
  expect(screen.queryByText(/MB uploaded/)).not.toBeInTheDocument();
});
