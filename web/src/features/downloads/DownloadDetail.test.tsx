import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { beforeEach, expect, it, vi } from "vitest";
import type { Download, DownloadDetailData } from "../../api/types";
import { eventSources, fakeEventSource, fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { DownloadDetail } from "./DownloadDetail";

const date = "2026-11-29T08:04:00+00:00";
const url = "https://texts.example.org/book.txt";
const download: Download = {
  id: "book", title: "A public book", url, host: "texts.example.org", state: "completed", received_bytes: 6_000_000,
  total_bytes: 6_000_000, bytes_per_second: null, eta_seconds: null, message: null, error: null, attempts: 0,
  attempts_allowed: 8, next_attempt_at: null, purpose: { kind: "dataset", dataset_id: "books", key: "1", source: 1 },
  content_type: "text/plain", file_path: "downloads/files/book/book.txt", placed_at: "datasets/books/sources/1-book.txt",
  placed: "moved", created_at: date, started_at: date, finished_at: date, updated_at: date, damaged: false,
};
const detail: DownloadDetailData = {
  download,
  source: { url, host: download.host, served_by: "mirror.example.org", final_url: "https://mirror.example.org/book.txt", content_type: "text/plain", etag: '"v2"', last_modified: null, resumed_at: 1_000_000 },
  integrity: { expected_bytes: 6_000_000, size_ok: true, sha256_expected: "a".repeat(64), sha256_actual: "a".repeat(64), verified: true },
  destination: { file_path: download.file_path, part_path: `${download.file_path}.part`, placed_at: download.placed_at, placed: "moved", data_dir: "/lab/data", free_bytes: 6_000_000_000, reserve_bytes: 1_000_000_000 },
  timing: { created_at: date, started_at: date, finished_at: date, average_bytes_per_second: 2_000_000, peak_bytes_per_second: 3_000_000 },
  speed_history: [{ t: 1795939442, bytes_per_second: 1_000_000 }, { t: 1795939444, bytes_per_second: 3_000_000 }],
  events: [{ at: date, state: "running" }, { at: date, state: "completed", detail: "Moved into datasets/books/sources/1-book.txt." }],
  attempts: { made: 0, allowed: 8, next_attempt_at: null },
  rate_limit_bytes_per_second: null,
};

const path = "/api/downloads/book";

function renderDetail() {
  return renderWithApp(
    <Routes>
      <Route path="/downloads/:id" element={<DownloadDetail />} />
      <Route path="/downloads" element={<h1>Downloads and tasks</h1>} />
    </Routes>,
    { path: "/downloads/book" },
  );
}

beforeEach(fakeEventSource);

it("reads a retained zero speed and keeps the current limit and unthinned peak distinct", async () => {
  fakeFetch({ [path]: { body: { ...detail, speed_history: [{ t: 1795939442, bytes_per_second: 0 }, detail.speed_history[1]],
    rate_limit_bytes_per_second: 2_000_000, timing: { ...detail.timing!, peak_bytes_per_second: 4_000_000 } } } });
  renderDetail();
  const speed = within(await screen.findByRole("region", { name: "Speed over time" }));
  expect(speed.getByText(/2 plotted intervals.*2.*4 seconds/)).toBeVisible();
  expect(speed.getByText(/highest plotted reading.*3.0 MB\/s.*4 seconds/)).toBeVisible();
  expect(speed.getByText(/A zero can mean.*received byte count restarted/)).toBeVisible();
  expect(speed.getByText("4.0 MB/s")).toBeVisible();
  expect(speed.getByText(/current shared limit.*saved earlier/)).toBeVisible();
});

it("explains resume, file integrity and the dataset hand-off without making a request", async () => {
  const fetch = fakeFetch({
    [path]: { body: detail },
    "/api/source/download_plan": { body: { file: "downloads/plan.py", start_line: 25, code: "clock += soonest / each" } },
  });
  renderDetail();
  await screen.findByRole("heading", { name: download.title });
  await screen.findByText("downloads/plan.py");
  const user = userEvent.setup();
  const help = screen.getByRole("button", { name: "Help with download stages" });
  help.focus();
  const calls = fetch.mock.calls.length;
  await user.keyboard("{Enter}");
  const explanation = within(screen.getByRole("region", { name: "About download stages" }));
  expect(explanation.getByText(/version tag.*resume/i)).toBeVisible();
  expect(explanation.getByText(/checksum.*bytes/i)).toBeVisible();
  expect(explanation.getByRole("link", { name: "Tasks" })).toHaveAttribute("href", "/downloads");
  expect(explanation.getByRole("link", { name: /how a download keeps going/i })).toHaveAttribute("href", "/guides/downloads-and-tasks#how-a-download-keeps-going");
  await user.keyboard("{Escape}");
  expect(help).toHaveFocus();
  expect(fetch.mock.calls).toHaveLength(calls);
});

it("shows source, destination, integrity and ordered history, and reads both speed samples by keyboard", async () => {
  fakeFetch({ [path]: { body: detail } });
  renderDetail();

  expect(await screen.findByRole("heading", { name: "A public book" })).toBeVisible();
  expect(screen.getByRole("link", { name: "All downloads and tasks" })).toHaveAttribute("href", "/downloads");
  const source = screen.getByRole("region", { name: "Source" });
  expect(within(source).getByText(url)).toBeVisible();
  expect(within(source).getByText("mirror.example.org")).toBeVisible();
  expect(within(source).getByText("1.0 MB")).toBeVisible();
  expect(within(source).queryByRole("link")).toBeNull();
  const integrity = screen.getByRole("region", { name: "File checks" });
  expect(within(integrity).getByText("Matches the published checksum")).toBeVisible();
  expect(within(integrity).getAllByText("a".repeat(64))).toHaveLength(2);
  const destination = screen.getByRole("region", { name: "Destination" });
  expect(within(destination).getByText("datasets/books/sources/1-book.txt")).toBeVisible();
  expect(within(destination).queryByText(`${download.file_path}.part`)).toBeNull();
  const history = screen.getByRole("region", { name: "Status history" });
  const events = within(history).getAllByRole("listitem");
  expect(events[0]).toHaveTextContent("Downloading");
  expect(events[1]).toHaveTextContent("Moved into datasets/books/sources/1-book.txt.");

  const chart = screen.getByRole("group", { name: /speed.*use the arrow keys/i });
  act(() => chart.focus());
  fireEvent.keyDown(chart, { key: "Home" });
  expect(screen.getByTestId("chart-readout")).toHaveTextContent("Speed 1");
  fireEvent.keyDown(chart, { key: "ArrowRight" });
  expect(screen.getByTestId("chart-readout")).toHaveTextContent("Speed 3");
  expect(within(screen.getByRole("list", { name: "Latest values" })).getByText("3")).toBeVisible();
});

it("shows loading and a missing download state", async () => {
  fakeFetch({ [path]: { status: 404, body: { error: { code: "download_not_found", message: "It was removed.", hint: null } } } });
  renderDetail();
  expect(screen.getByText("Loading the download…")).toBeVisible();
  expect(await screen.findByRole("heading", { name: "Download not found" })).toBeVisible();
  expect(screen.getByText("It was removed.")).toBeVisible();
});

it("shows a download API refusal with its hint and retries the failed read", async () => {
  let available = false;
  fakeFetch({
    [path]: () => available ? { body: detail } : { status: 503, body: { error: { code: "downloads_unavailable", message: "Downloads are unavailable.", hint: "Check the downloads folder." } } },
  });
  renderDetail();
  expect(await screen.findByText("Check the downloads folder.")).toBeVisible();
  available = true;
  await userEvent.click(screen.getByRole("button", { name: "Try again" }));
  expect(await screen.findByRole("heading", { name: "A public book" })).toBeVisible();
});

it("handles a damaged download with null detail fields and still offers cancellation", async () => {
  fakeFetch({
    [path]: { body: {
      ...detail,
      download: { ...download, state: "paused", damaged: true, error: { code: "record_damaged", message: "This record is damaged.", hint: "Cancel it, or remove it from the history." } },
      source: null, integrity: null, destination: null, timing: null, attempts: null, speed_history: [], events: [],
    } },
  });
  renderDetail();
  expect(await screen.findByText("This record is damaged.")).toBeVisible();
  expect(screen.queryByRole("region", { name: "Source" })).toBeNull();
  expect(screen.queryByRole("button", { name: "Resume" })).toBeNull();
  expect(screen.getByRole("button", { name: "Cancel download…" })).toBeVisible();
});

it("updates current progress from events and reads durable history when the state changes", async () => {
  const running: Download = { ...download, state: "running", received_bytes: 1_000_000, placed: null, placed_at: null, finished_at: null };
  let response: DownloadDetailData = { ...detail, download: running, speed_history: [], events: [{ at: date, state: "running" }] };
  const fetch = fakeFetch({ [path]: () => ({ body: response }) });
  renderDetail();
  expect(await screen.findByText("No speed readings yet")).toBeVisible();

  act(() => eventSources[0]?.emit({ type: "download.updated", download_id: "book", download: { ...running, received_bytes: 2_000_000 } }));
  await waitFor(() => expect(screen.getByRole("progressbar", { name: "Download progress" })).toHaveValue(2_000_000));
  expect(fetch.mock.calls.filter(([url]) => url === path)).toHaveLength(1);

  response = detail;
  act(() => eventSources[0]?.emit({ type: "download.updated", download_id: "book", download }));
  expect(await screen.findByText("Moved into datasets/books/sources/1-book.txt.")).toBeVisible();
  expect(fetch.mock.calls.filter(([url]) => url === path)).toHaveLength(2);
});

it("refreshes saved speed readings even while progress events keep arriving", async () => {
  vi.useFakeTimers();
  try {
    const running: Download = { ...download, state: "running", received_bytes: 0 };
    const fetch = fakeFetch({ [path]: { body: { ...detail, download: running } } });
    renderDetail();
    await act(async () => { await vi.advanceTimersByTimeAsync(10); });
    expect(screen.getByRole("heading", { name: "A public book" })).toBeVisible();

    for (let i = 1; i <= 5; i++) {
      await act(async () => {
        await vi.advanceTimersByTimeAsync(1000);
        eventSources[0]?.emit({ type: "download.updated", download_id: "book", download: { ...running, received_bytes: i } });
      });
    }
    expect(fetch.mock.calls.filter(([url]) => url === path)).toHaveLength(2);
  } finally {
    vi.useRealTimers();
  }
});

it("shows the missing state if another view removes the download", async () => {
  let removed = false;
  fakeFetch({ [path]: () => removed ? { status: 404, body: { error: { code: "download_not_found", message: "It was removed.", hint: null } } } : { body: detail } });
  renderDetail();
  expect(await screen.findByRole("heading", { name: "A public book" })).toBeVisible();
  removed = true;
  act(() => eventSources[0]?.emit({ type: "download.removed", download_id: "book" }));
  expect(await screen.findByRole("heading", { name: "Download not found" })).toBeVisible();
  await waitFor(() => expect(screen.queryByRole("region", { name: "File checks" })).toBeNull());
});
