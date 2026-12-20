import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it } from "vitest";
import { eventSources, fakeEventSource, fakeFetch, type Routes } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { holdFrames } from "../../test/frames";
import { renderWithApp } from "../../test/render";
import { DownloadsOverview } from "./DownloadsOverview";

const measured = { id: "one", title: "A public text", state: "running", received_bytes: 1_000_000, total_bytes: 2_000_000,
  bytes_per_second: 20_000, eta_seconds: 50, host: "example.org", damaged: false, message: null, error: null };
const lists = { in_progress: [measured], history: [], history_total: 0, needs_attention: [], set_aside: [] };
const settings = { concurrency: 2, rate_limit_bytes_per_second: null };
const plan = { ...settings, counts: { active: 1, waiting: 0, paused: 0, attention: 0 }, basis: "measured",
  bytes_per_second: 20_000, assumed_bytes_per_second: 20_000, remaining_bytes: 1_000_000, unknown_sizes: 0, finishes_in_seconds: 50,
  queue: [{ ...measured, phase: "active", remaining_bytes: 1_000_000, starts_in_seconds: 0, finishes_in_seconds: 50 }],
  disk: { free_bytes: 3e9, reserve_bytes: 1e9, pending_bytes: 1e6, free_after_bytes: 3e9 - 1e6, enough: true } };
const task = { id: "training:x", kind: "training", title: "Training run x", state: "running", subject: { run_id: "x" },
  stage: "train", label: null, done: 50, total: 100, unit: "steps", rate_per_second: 2, eta_seconds: 25 };

function open(routes: Routes = {}) {
  const requests = fakeFetch({ "/api/downloads": { body: lists }, "/api/downloads/plan": { body: plan },
    "/api/downloads/settings": { body: settings }, "/api/tasks": { body: { tasks: [task] } },
    "/api/source/download_plan": { body: { file: "downloads/plan.py", start_line: 25, code: "clock += soonest / each" } }, ...routes });
  renderWithApp(<DownloadsOverview />);
  return requests;
}

describe("Downloads and tasks", () => {
  beforeEach(fakeEventSource);
  it("shows the measured plan and separate running task, and applies progress events without a list request", async () => {
    const requests = open();
    const queue = await screen.findByRole("region", { name: "In progress" });
    expect(within(queue).getByRole("link", { name: "A public text" })).toHaveAttribute("href", "/downloads/one");
    expect(within(queue).getByText(/1.0 MB of 2.0 MB/)).toBeVisible();
    const forecast = screen.getByRole("region", { name: "Download plan" });
    expect(await within(forecast).findByText(/20 kB\/s/)).toBeVisible();
    const table = within(forecast).getByRole("table", { name: "Transfer forecast by file" });
    const file = within(table).getByRole("row", { name: /A public text/ });
    expect(within(file).getByRole("cell", { name: "50 s" })).toBeVisible();
    expect(within(file).getByRole("cell", { name: "1,000,000" })).toBeVisible();
    expect(within(forecast).getByText(/From now to 50 s.*bar starts.*its length/i)).toBeVisible();
    expect(await screen.findByRole("link", { name: "Training run x" })).toHaveAttribute("href", "/runs/x");
    expect(screen.getByText(/50 of 100 steps/)).toBeVisible();
    expect(screen.getByRole("progressbar", { name: "Progress of Training run x" })).toHaveAccessibleDescription(/steps completed in this stage/i);
    act(() => eventSources[0]?.emit({ type: "download.updated", download_id: "one", download: { ...measured, received_bytes: 1.5e6 } }));
    expect(await within(queue).findByText(/1.5 MB of 2.0 MB/)).toBeVisible();
    expect(requests.mock.calls.filter(([url]) => url === "/api/downloads")).toHaveLength(1);
  });
  it("selects a forecast row from the keyboard and keeps excluded and unknown times distinct from zero", async () => {
    const wait = { ...plan.queue[0]!, id: "wait", title: "Waiting file", state: "queued", phase: "waiting",
      remaining_bytes: 126_101, starts_in_seconds: 50, finishes_in_seconds: 113 };
    const blind = { ...wait, id: "blind", title: "Unknown size", remaining_bytes: null,
      starts_in_seconds: 113, finishes_in_seconds: null };
    const paused = { ...wait, id: "pause", title: "Paused file", state: "paused", phase: "paused",
      starts_in_seconds: null, finishes_in_seconds: null };
    const verifying = { ...wait, id: "check", title: "Checking file", state: "verifying", phase: "active",
      starts_in_seconds: 0, finishes_in_seconds: 0, remaining_bytes: 0 };
    const requests = open({ "/api/downloads/plan": { body: { ...plan, basis: "limit", assumed_bytes_per_second: 2000,
      queue: [...plan.queue, wait, blind, paused, verifying] } } });
    const panel = await screen.findByRole("region", { name: "Download plan" });
    expect(await within(panel).findByText("Configured speed limit used for estimates")).toBeVisible();
    const table = within(panel).getByRole("table", { name: "Transfer forecast by file" });
    const waiting = within(table).getByRole("row", { name: /Waiting file/ });
    const select = within(waiting).getByRole("button", { name: "Select Waiting file" });
    expect(select).toHaveAttribute("aria-pressed", "false");
    select.focus();
    await userEvent.keyboard("{Enter}");
    expect(select).toHaveFocus();
    expect(select).toHaveAttribute("aria-pressed", "true");
    expect(waiting).toHaveAttribute("aria-current", "true");
    expect(within(waiting).getByRole("cell", { name: "50 s" })).toBeVisible();
    expect(within(waiting).getByRole("cell", { name: "113 s" })).toBeVisible();
    expect(within(waiting).getByRole("cell", { name: "126,101" })).toBeVisible();
    expect(within(waiting).getByRole("link", { name: "Open details for Waiting file" })).toHaveAttribute("href", "/downloads/wait");
    expect(waiting.querySelector(".dl-timeline")).not.toBeNull();

    const unknown = within(table).getByRole("row", { name: /Unknown size/ });
    expect(within(unknown).getAllByRole("cell", { name: "Unknown" })).toHaveLength(2);
    expect(unknown.querySelector(".dl-timeline")).toBeNull();
    const outside = within(table).getByRole("row", { name: /Paused file/ });
    expect(within(outside).getAllByRole("cell", { name: "Outside forecast" })).toHaveLength(2);
    expect(outside.querySelector(".dl-timeline")).toBeNull();
    const checking = within(table).getByRole("row", { name: /Checking file/ });
    expect(within(checking).getByRole("cell", { name: "Transfer finished" })).toBeVisible();
    expect(within(checking).getByRole("cell", { name: "0" })).toBeVisible();
    expect(checking.querySelector(".dl-timeline")).toBeNull();
    expect(requests.mock.calls.every(([, options]) => !options?.method || options.method === "GET")).toBe(true);
  });

  it("shows pending, error and empty states independently when downloads are unavailable", async () => {
    open({ "/api/downloads": { status: 503, body: { error: { code: "downloads_unavailable", message: "Cannot read the downloads folder", hint: "Check its permissions." } } },
      "/api/tasks": { body: { tasks: [] } } });
    expect(screen.getByText(/Loading downloads/)).toBeVisible();
    const guide = screen.getByRole("heading", { name: "See where incoming data has got to" });
    expect(screen.getByText(/Loading downloads/).compareDocumentPosition(guide) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(await screen.findByText("Check its permissions.")).toBeVisible();
    expect(screen.getByText("Check its permissions.").compareDocumentPosition(guide) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(await screen.findByText("No tasks under way")).toBeVisible();
  });

  it("says, when nothing is downloading, exactly when a download would start and where to start one", async () => {
    open({ "/api/downloads": { body: { ...lists, in_progress: [] } } });
    const queue = await screen.findByRole("region", { name: "In progress" });
    // Scoped to this queue: the recorder's Prepare and model download fetch files without it.
    expect(within(queue).getByText("No dataset file is downloading or waiting to download.")).toBeVisible();
    expect(within(queue).getByText(/A file joins this queue only\s+when a dataset needs a file larger than the 50 MB the lab fetches in one go/)).toBeVisible();
    expect(within(queue).getByText(/The recorder’s model download and its Prepare connect out without this queue; they show under Tasks while they run/)).toBeVisible();
    expect(within(queue).getByRole("link", { name: "Datasets" })).toHaveAttribute("href", "/datasets");
  });
  it("says before saving that fewer slots stop none of the downloads already running", async () => {
    const two = { in_progress: [measured, { ...measured, id: "two", title: "Another text" }], history: [], history_total: 0, needs_attention: [], set_aside: [] };
    open({ "/api/downloads": { body: two } });
    const user = userEvent.setup();
    await user.selectOptions(await screen.findByLabelText("Downloads at once"), "1");
    expect(await screen.findByText("2 downloads are running now. Saving 1 stops none of them: each finishes, and a waiting download starts only when fewer than 1 is running.")).toBeVisible();
    await user.selectOptions(screen.getByLabelText("Downloads at once"), "3");
    expect(screen.queryByText(/stops none of them/)).toBeNull();
  });

  it("explains transfer slots, the shared cap and dataset preparation without saving a draft", async () => {
    const requests = open();
    const user = userEvent.setup();
    const slots = await screen.findByLabelText("Downloads at once");
    const rate = screen.getByLabelText("Shared speed limit (kB/s)");
    expect(slots).toHaveAccessibleDescription(/transfer slots.*starts the next waiting download/i);
    expect(rate).toHaveAccessibleDescription(/cap on the combined rate of every running download/i);
    // Each control's own help says what it does once; no second sentence repeats it.
    expect(screen.queryByText(/This sets the number of transfer slots|The limit caps the combined rate|write their partial and checked files here/)).toBeNull();
    // Blank means no limit: the empty field says so.
    expect(rate).toHaveAttribute("placeholder", "No limit");
    expect(screen.getByRole("link", { name: "Storage" })).toHaveAttribute("href", "/storage");
    expectEveryControlExplained();
    await user.selectOptions(slots, "3");
    await user.type(rate, "32");
    const help = screen.getByRole("button", { name: "Help with downloads and tasks" });
    help.focus();
    await user.keyboard("{Enter}");
    expect(screen.getByRole("region", { name: "About downloads and tasks" })).toHaveTextContent(/file checks.*building the dataset/i);
    const guide = screen.getByRole("link", { name: /read the download queue from a terminal/i });
    expect(guide).toHaveAttribute("href", "/guides/downloads-and-tasks#read-the-download-queue-from-a-terminal");
    guide.focus();
    await user.keyboard("{Escape}");
    expect(help).toHaveFocus();
    expect(rate).toHaveValue(32);
    expect(slots).toHaveValue("3");
    expect(requests.mock.calls.every(([, init]) => !init?.method || init.method === "GET")).toBe(true);
  });
  it("shows the Spark stage label without reusing file progress from the reader", async () => {
    const sparkTask = { ...task, id: "dataset_build:d", kind: "dataset_build", title: "Making a Spark sample",
      subject: { dataset_id: "d" }, stage: "spark", label: "Splitting documents with Spark", done: 0, total: 3 };
    open({ "/api/tasks": { body: { tasks: [sparkTask] } } });
    const board = screen.getByRole("region", { name: "Tasks" });
    expect(await within(board).findByRole("link", { name: "Making a Spark sample" })).toHaveAttribute("href", "/datasets/d");
    expect(within(board).getByText("Running · Splitting documents with Spark")).toBeVisible();
    expect(within(board).queryByRole("progressbar")).toBeNull();
    expect(within(board).queryByText(/0 of 3|steps\/s|left/)).toBeNull();
  });
  it("names the recorder's stages in words rather than their internal names", async () => {
    // Seen in a browser on 20 December 2026: a running Prepare read "Running · prepare".
    const prepare = { ...task, id: "recorder:op", kind: "recorder", title: "Prepare recorder images", subject: {},
      stage: "prepare", label: null, done: null, total: null, unit: null, rate_per_second: null, eta_seconds: null };
    open({ "/api/tasks": { body: { tasks: [prepare] } } });
    const board = screen.getByRole("region", { name: "Tasks" });
    expect(await within(board).findByText("Running · Building Docker images")).toBeVisible();
    expect(within(board).queryByText(/· prepare$/)).toBeNull();
  });
  it("loads older history only when asked and confirms before removing a set-aside record", async () => {
    const history = Array.from({ length: 20 }, (_, i) => ({ ...measured, state: "completed", id: String(i), title: "History " + i }));
    const older = { ...history[0], id: "older", title: "An older text" };
    const requests = open({ "/api/downloads": { body: { ...lists, in_progress: [], history, history_total: 21, set_aside: [{ id: "broken", reason: "Unrecognised record" }] } },
      "/api/downloads/history?offset=20&limit=20": { body: { downloads: [older], offset: 20, total: 21 } },
      "DELETE /api/downloads/set-aside/broken": { body: { ok: true } } });
    await screen.findByText("Unrecognised record");
    expect(requests.mock.calls.some(([url]) => String(url).includes("history?"))).toBe(false);
    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "Older downloads" }));
    expect(await screen.findByRole("link", { name: "An older text" })).toBeVisible();
    await user.click(screen.getByRole("button", { name: "Remove set-aside record" }));
    expect(requests.mock.calls.some(([, init]) => init?.method === "DELETE")).toBe(false);
    expectEveryControlExplained();
    await user.click(screen.getByRole("button", { name: "Confirm removal" }));
    await waitFor(() => expect(requests.mock.calls.some(([url, init]) => url === "/api/downloads/set-aside/broken" && init?.method === "DELETE")).toBe(true));
  });
  it("returns focus to the removal button when the person keeps a set-aside record, without waiting for a frame", async () => {
    // A focus move that waits for the next frame can race the redraw on a slow machine; this
    // holds every frame, so focus must return as soon as the question has gone.
    open({ "/api/downloads": { body: { ...lists, set_aside: [{ id: "broken", reason: "Unrecognised record" }] } } });
    await screen.findByText("Unrecognised record");
    const user = userEvent.setup();
    const opener = screen.getByRole("button", { name: "Remove set-aside record" });
    await user.click(opener);
    expect(screen.getByRole("button", { name: "Keep record" })).toHaveFocus();
    const frames = holdFrames();
    try {
      await user.keyboard("{Enter}");
      expect(screen.queryByRole("group", { name: "Remove broken?" })).toBeNull();
      await waitFor(() => expect(opener).toHaveFocus());
      frames.run();
      expect(opener).toHaveFocus();
    } finally { frames.release(); }
  });
  it("refreshes the groups on a change of state and reads the board again after a lost connection", async () => {
    let active = true;
    const failed = { ...measured, state: "needs_attention", error: { message: "The source changed.", hint: "Check the file again." } };
    const requests = open({ "/api/downloads": () => ({ body: active ? lists : { ...lists, in_progress: [], needs_attention: [failed] } }) });
    const inProgress = await screen.findByRole("region", { name: "In progress" });
    await within(inProgress).findByText("A public text");
    active = false;
    act(() => eventSources[0]?.emit({ type: "download.updated", download_id: "one", download: failed }));
    const attention = screen.getByRole("region", { name: "Needs attention" });
    expect(await within(attention).findByText("The source changed. Check the file again.")).toBeVisible();
    expect(within(attention).getByRole("button", { name: "Retry" })).toBeVisible();
    expect(within(inProgress).queryByText("A public text")).toBeNull();
    const boardReads = () => requests.mock.calls.filter(([url]) => url === "/api/tasks").length;
    const before = boardReads();
    act(() => { eventSources[0]?.fail({ retrying: true }); eventSources[0]?.open(); });
    await waitFor(() => expect(boardReads()).toBeGreaterThan(before));
  });

  it("shows an unknown total without a finish time and distinguishes the configured limit from measured speed", async () => {
    open({
      "/api/downloads": { body: { ...lists, in_progress: [{ ...measured, total_bytes: null, bytes_per_second: null, eta_seconds: null }] } },
      "/api/downloads/plan": { body: { ...plan, basis: "limit", bytes_per_second: null, assumed_bytes_per_second: 16000,
        unknown_sizes: 1, remaining_bytes: 0, finishes_in_seconds: null,
        queue: [{ ...plan.queue[0], remaining_bytes: null, starts_in_seconds: null, finishes_in_seconds: null }], disk: { ...plan.disk, free_bytes: null, free_after_bytes: null } } },
    });
    expect(await screen.findByText("Configured speed limit used for estimates")).toBeVisible();
    expect(screen.getByText("0 bytes + 1 of unknown size")).toBeVisible();
    const table = screen.getByRole("table", { name: "Transfer forecast by file" });
    const row = within(table).getByRole("row", { name: /A public text/ });
    expect(within(row).getAllByRole("cell", { name: "Unknown" })).toHaveLength(3);
    expect(row.querySelector(".dl-timeline")).toBeNull();
    expect(screen.getByText(/Free disk space is unknown/)).toBeVisible();
    expect(screen.getByText(/1.0 MB received · total unknown/)).toBeVisible();
  });

  it("shows the work holding up a dataset, all task kinds and queue positions, and patches live task counts", async () => {
    const tasks = [
      { ...task, id: "dataset_build:d", subject: { dataset_id: "d" }, title: "Making the dataset prose", kind: "dataset_build", state: "waiting", stage: "download",
        done: 120, total: null, unit: "bytes", rate_per_second: null, eta_seconds: null, waiting_for: { kind: "download", download_id: "one", state: "paused" } },
      { ...task, id: "dataset_conversion:d", title: "Converting prose to records", subject: { dataset_id: "d" }, kind: "dataset_conversion", stage: "convert", unit: "documents" },
      { ...task, id: "tokeniser_training:t", title: "Training a byte-pair tokeniser", subject: { tokeniser_id: "t" }, kind: "tokeniser_training", stage: "merges", unit: "merges" },
      { ...task, id: "encoding:d/t/train", title: "Encoding the training split", subject: { dataset_id: "d", tokeniser_id: "t", split: "train" }, kind: "encoding", stage: "encode", unit: "characters" },
      { ...task, id: "neuron_index:x/7", title: "Building the neuron index", subject: { run_id: "x", step: 7 }, kind: "neuron_index", stage: "scanning", unit: "windows" },
      { ...task, state: "queued", queue_position: 2, done: null, total: null, rate_per_second: null, eta_seconds: null, stage: null },
    ];
    const requests = open({ "/api/tasks": { body: { tasks } } });
    const board = await screen.findByRole("region", { name: "Tasks" });
    expect(await within(board).findByRole("link", { name: "the download" })).toHaveAttribute("href", "/downloads/one");
    expect(within(board).getAllByRole("listitem")).toHaveLength(6);
    expect(within(board).getByText("Queued · position 2")).toBeVisible();
    act(() => eventSources[0]?.emit({ type: "dataset.progress", dataset_id: "d", stage: "rows", done: 9, total: 72, label: "prose" }));
    expect(await within(board).findByText(/9 of 72 rows/)).toBeVisible();
    act(() => eventSources[0]?.emit({ type: "encoding.progress", dataset_id: "d", tokeniser_id: "t", split: "train", done: 71, total: 100 }));
    expect(await within(board).findByText(/71 of 100 characters/)).toBeVisible();
    expect(requests.mock.calls.filter(([url]) => url === "/api/tasks")).toHaveLength(1);
  });

  it("saves the shared speed limit in bytes per second, clears the limit, and sends bulk controls", async () => {
    const user = userEvent.setup();
    const bodies: unknown[] = [];
    const requests = open({ "PUT /api/downloads/settings": (init) => {
      const change = JSON.parse(String(init?.body));
      bodies.push(change);
      return { body: { ...settings, ...change } };
    }, "POST /api/downloads/pause-all": { body: { paused: 1 } } });
    const rate = await screen.findByLabelText("Shared speed limit (kB/s)");
    await user.type(rate, "15");
    await user.click(screen.getByRole("button", { name: "Save settings" }));
    expect(bodies).toHaveLength(0);
    await user.clear(rate);
    await user.type(rate, "16.5");
    await user.selectOptions(screen.getByLabelText("Downloads at once"), "8");
    await user.click(screen.getByRole("button", { name: "Save settings" }));
    await waitFor(() => expect(bodies[0]).toEqual({ concurrency: 8, rate_limit_bytes_per_second: 16500 }));
    await user.clear(rate);
    await user.click(screen.getByRole("button", { name: "Save settings" }));
    await waitFor(() => expect(bodies[1]).toMatchObject({ rate_limit_bytes_per_second: null }));
    await user.click(screen.getByRole("button", { name: "Pause all" }));
    expect(requests.mock.calls.some(([url, init]) => url === "/api/downloads/pause-all" && init?.method === "POST")).toBe(true);
  });
  it("explains exactly why the known queue would leave one byte too little", async () => {
    open({ "/api/downloads/plan": { body: { ...plan, disk: {
      free_bytes: 1_000_000_009, pending_bytes: 10, free_after_bytes: 999_999_999,
      reserve_bytes: 1_000_000_000, enough: false,
    } } } });
    const warning = await screen.findByText(/1 byte short/);
    for (const quantity of ["1,000,000,009", "10", "999,999,999", "1,000,000,000"]) {
      expect(warning).toHaveTextContent(quantity);
    }
  });

  it("returns focus to a remaining section when a keyboard action moves or removes its row", async () => {
    const user = userEvent.setup();
    let phase: "running" | "cancelled" | "removed" = "running";
    open({
      "/api/downloads": () => ({ body: { ...lists, in_progress: phase === "running" ? [measured] : [],
        history: phase === "cancelled" ? [{ ...measured, state: phase }] : [], history_total: phase === "cancelled" ? 1 : 0 } }),
      "POST /api/downloads/one/cancel": () => { phase = "cancelled"; return { body: {} }; },
      "DELETE /api/downloads/one": () => { phase = "removed"; return { body: {} }; },
    });
    const progress = await screen.findByRole("region", { name: "In progress" });
    const history = screen.getByRole("region", { name: "History" });
    for (const [group, label] of [[progress, "Cancel download…"], [history, "Remove from history…"]] as const) {
      const button = await within(group).findByRole("button", { name: label });
      button.focus();
      await user.keyboard("{Enter}");
      await user.tab();
      await user.keyboard("{Enter}");
      await waitFor(() => expect(within(group).getByRole("heading", { level: 2 })).toHaveFocus());
      await waitFor(() => expect(within(group).queryByRole("link", { name: measured.title })).toBeNull());
    }
  });

});

it("saves the chosen location for new downloads and identifies an offline file", async () => {
  fakeEventSource();
  const lid = "ab".repeat(16);
  const requests = open({ "/api/storage/locations": { body: { locations: [
    { id: "local", name: "Lab data folder", connected: true }, { id: lid, name: "Books", connected: true },
  ] } }, "/api/downloads": { body: { ...lists, in_progress: [{ ...measured, location_name: "Old drive", location_connected: false }] } },
  "PUT /api/downloads/settings": { body: { ...settings, download_location_id: lid } } });
  expect(await screen.findByText(/Old drive.*disconnected/)).toBeVisible();
  await screen.findByRole("option", { name: "Books" });
  await userEvent.selectOptions(screen.getByLabelText("Location for new downloads"), lid);
  await userEvent.click(screen.getByRole("button", { name: "Save settings" }));
  await waitFor(() => expect(requests.mock.calls.some(([, init]) => init?.method === "PUT" &&
    JSON.parse(String(init.body)).download_location_id === lid)).toBe(true));
});

it("links recorder operations by session and turn, then drops a settled row on its event", async () => {
  fakeEventSource();
  let active = true;
  const row = { ...task, id: "recorder:fixture-operation", kind: "recorder", stage: "turn", subject: { session_id: "fixture", turn_id: "one" },
    title: "Recording fixture turn", done: null, total: null, unit: null, rate_per_second: null, eta_seconds: null };
  open({ "/api/tasks": () => ({ body: { tasks: active ? [row] : [] } }) });
  const link = await screen.findByRole("link", { name: "Recording fixture turn" });
  expect(link).toHaveAttribute("href", "/recorder?session=fixture&turn=one");
  active = false;
  act(() => eventSources[0]?.emit({ type: "recorder.operation", id: "fixture-operation", kind: "turn", state: "succeeded", session_id: "fixture", turn_id: "one" }));
  await waitFor(() => expect(screen.queryByRole("link", { name: "Recording fixture turn" })).toBeNull());
});
