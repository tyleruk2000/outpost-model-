import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it } from "vitest";
import { Route, Routes } from "react-router";
import type { DatasetInfo } from "../../api/types";
import { formatReading } from "../../components/format";
import { renderWithApp } from "../../test/render";
import { eventSources, fakeEventSource, fakeFetch } from "../../test/fakes";
import { BuildReport } from "./BuildReport";
import { DatasetDetail } from "./DatasetDetail";
import flowFixture from "./buildFlowFixture.json";
import { stageMeaning } from "./buildStages";

const dataset: DatasetInfo = { id: "report-example", name: "Notes", source_dir: null,
  created_at: "2026-12-02T20:00:00Z", preview: "", files: [], skipped: [], train_chars: 90, val_chars: 10 };
const report = {
  version: 1 as const, attempt_id: "attempt-one", processor: "python" as const,
  outcome: "ready" as const, started_at: dataset.created_at, ended_at: "2026-12-02T20:00:02Z",
  wall_ms: 2000, observed_ms: 2000, cpu_ms: 3000, orchestration_cpu_ms: 100, child_cpu_ms: 2900,
  peak_sampled_rss_bytes: 2 * 1024 ** 2, gpu: "not_used" as const, minimum_sample_interval_ms: 200,
  samples_dropped: 0, stages: [{ stage: "read" as const, start_ms: 0, end_ms: 2000 }],
  samples: [{ elapsed_ms: 1000, cpu_percent: 150, rss_bytes: 2 * 1024 ** 2, process_count: 2 },
    { elapsed_ms: 2000, cpu_percent: null, rss_bytes: null, process_count: 0 }],
  coverage: { cpu: "partial" as const, memory: "partial" as const, children_started: 2,
    children_observed: 2, children_completed: 1, descendants_observed: 0,
    descendants_may_be_unobserved: true, download_worker_excluded: false },
  output: { record_files: 2, record_bytes: 1024 },
};

it("does not invent historical resource measurements for older datasets", () => {
  renderWithApp(<BuildReport dataset={dataset} />);
  expect(screen.getByText(/No build measurements were recorded/)).toBeVisible();
  // No drawing of its stages, and the page says why in words.
  expect(screen.getByText(/so there are no stage times to draw/)).toBeVisible();
  expect(screen.queryByRole("group", { name: /^The stages of this build: / })).not.toBeInTheDocument();
  expect(screen.queryByRole("table", { name: "Recorded resource samples" })).not.toBeInTheDocument();
});

it("keeps processor time separate from elapsed time and missing samples separate from zero", async () => {
  renderWithApp(<BuildReport dataset={{ ...dataset, build_report: report }} />);
  const totals = screen.getByRole("table", { name: "What this build used" });
  expect(within(totals).getByRole("row", { name: /Elapsed time/ })).toHaveTextContent("2 s");
  expect(within(totals).getByRole("row", { name: /Observed processor time/ })).toHaveTextContent("3 s");
  expect(screen.getByText(/does not include the shared server’s memory/)).toBeVisible();
  await userEvent.click(screen.getByText("Exact recorded samples"));
  const samples = screen.getByRole("table", { name: "Recorded resource samples" });
  expect(within(samples).getByRole("row", { name: /1 s 150%/ })).toHaveTextContent("2 MiB");
  expect(within(samples).getByRole("row", { name: /2 s Unavailable Unavailable/ })).toBeVisible();
  expect(screen.getByText(/100% means one logical CPU/)).toBeVisible();
});

it("shows the last observation without making an interrupted build look complete", () => {
  renderWithApp(<BuildReport dataset={{ ...dataset, status: "failed", build_report: {
    ...report, outcome: "interrupted", ended_at: null, wall_ms: null, observed_ms: 1800,
    output: null, gpu: "unavailable", stages: [{ stage: "read", start_ms: 0, end_ms: null }],
  } }} />);
  expect(screen.getByText(/The lab stopped before a completed report was saved/)).toBeVisible();
  expect(screen.getByText(/Last observation: 1.8 s/)).toBeVisible();
  const totals = screen.getByRole("table", { name: "What this build used" });
  expect(within(totals).getByRole("row", { name: /Elapsed time/ })).toHaveTextContent("Unavailable");
  expect(within(totals).getByRole("row", { name: /Saved record files/ })).toHaveTextContent("Unavailable");
});

it("opens the report from a ready dataset without making or changing anything", async () => {
  const calls = fakeFetch({ [`/api/datasets/${dataset.id}`]: { body: { ...dataset, build_report: report } } });
  renderWithApp(<Routes><Route path="/datasets/:id" element={<DatasetDetail />} /></Routes>, { path: `/datasets/${dataset.id}` });
  const link = await screen.findByRole("link", { name: "Build report" });
  expect(link).toHaveAttribute("href", `/datasets/${dataset.id}?view=report`);
  await userEvent.click(link);
  expect(screen.getByRole("table", { name: "What this build used" })).toBeVisible();
  expect(calls.mock.calls.every(([, init]) => !init?.method || init.method === "GET")).toBe(true);
});

it("keeps the cancelled attempt report visible beside recovery actions", async () => {
  fakeFetch({ [`/api/datasets/${dataset.id}`]: { body: { ...dataset, status: "failed",
    error: { code: "dataset_cancelled", message: "Build cancelled.", hint: "Retry when ready." },
    build_report: { ...report, outcome: "cancelled", output: null } } } });
  renderWithApp(<Routes><Route path="/datasets/:id" element={<DatasetDetail />} /></Routes>, { path: `/datasets/${dataset.id}` });
  expect(await screen.findByRole("button", { name: "Retry build" })).toBeVisible();
  expect(screen.getByRole("heading", { name: "Build report" })).toBeVisible();
  expect(screen.getByText("Preparation cancelled")).toBeVisible();
});

it("shows only what is true of a failed build: no split explanation and no diagram of saving the result", async () => {
  fakeFetch({ [`/api/datasets/${dataset.id}`]: { body: { ...dataset, status: "failed", train_chars: 0, val_chars: 0,
    error: { code: "dataset_unreadable", message: "No readable text.", hint: "Choose another folder." },
    build_report: { ...report, outcome: "failed", output: null } } } });
  renderWithApp(<Routes><Route path="/datasets/:id" element={<DatasetDetail />} /></Routes>, { path: `/datasets/${dataset.id}` });
  expect(await screen.findByText("Preparation failed")).toBeVisible();
  // The measured stages stay; the drawing of reading, holding and saving prepared records does not.
  expect(screen.getByRole("table", { name: "Recorded preparation stages" })).toBeVisible();
  expect(screen.queryByText("Why preparing text uses resources")).toBeNull();
  expect(screen.queryByLabelText("Why preparing text uses resources")).toBeNull();
  // Nothing was split, so the panel about training text and the part held back is not shown.
  expect(screen.queryByText("What you are looking at")).toBeNull();
});

it("keeps the split explanation and the resource drawing for a ready build", async () => {
  fakeFetch({ [`/api/datasets/${dataset.id}`]: { body: { ...dataset, build_report: report } } });
  renderWithApp(<Routes><Route path="/datasets/:id" element={<DatasetDetail />} /></Routes>, { path: `/datasets/${dataset.id}?view=report` });
  expect(await screen.findByText("Preparation complete")).toBeVisible();
  expect(screen.getByText("What you are looking at")).toBeInTheDocument();
  expect(screen.getAllByText(/Why preparing text uses resources/).length + screen.queryAllByLabelText("Why preparing text uses resources").length).toBeGreaterThan(0);
});

it("writes the build's totals to three significant figures; the exact samples keep six", async () => {
  renderWithApp(<BuildReport dataset={{ ...dataset, build_report: { ...report, wall_ms: 238.953, peak_sampled_rss_bytes: 52.0781 * 1024 ** 2,
    samples: [{ elapsed_ms: 238.953, cpu_percent: 150, rss_bytes: 52.0781 * 1024 ** 2, process_count: 2 }] } }} />);
  const totals = screen.getByRole("table", { name: "What this build used" });
  expect(within(totals).getByRole("row", { name: /Elapsed time/ })).toHaveTextContent("0.239 s");
  expect(within(totals).getByRole("row", { name: /Peak sampled worker memory/ })).toHaveTextContent("52.1 MiB");
  await userEvent.click(screen.getByText("Exact recorded samples"));
  const samples = screen.getByRole("table", { name: "Recorded resource samples" });
  expect(within(samples).getByRole("row", { name: /0.238953 s/ })).toHaveTextContent("52.0781 MiB");
});

// buildFlowFixture.json: datasets the lab's build code made in the background (server/tests/test_dataset_build_flow_fixture.py).
const flowLive = flowFixture.live as unknown as DatasetInfo[];
const detail = (id: string, search = "") => renderWithApp(<Routes><Route path="/datasets/:id" element={<DatasetDetail />} /></Routes>,
  { path: `/datasets/${id}${search}` });

it("draws a finished build's stages as a flow, each with its measured time, beside the table it came from", async () => {
  const ready = flowLive.at(-1)!;
  fakeFetch({ [`/api/datasets/${ready.id}`]: { body: ready } });
  detail(ready.id, "?view=report");
  const flow = await screen.findByRole("group", { name: /^The stages of this build: / });
  const stages = ready.build_report!.stages;
  // The figure is the stage's end less its start, in seconds to two places.
  const time = ((stages[1]!.end_ms! - stages[1]!.start_ms) / 1000).toFixed(2).replace(".", "\\.");
  const read = within(flow).getByRole("button", { name: new RegExp(`^Code\\. Extract, clean and split\\. Done\\. time: ${time} s\\.`) });
  expect(within(flow).getAllByRole("button")).toHaveLength(3);
  await userEvent.click(read);
  expect(screen.getByText(stageMeaning.read, { selector: ".pf-detail p" })).toBeVisible();
  // The table stays, with the same three stages.
  expect(within(screen.getByRole("table", { name: "Recorded preparation stages" })).getAllByRole("row")).toHaveLength(4);
});

it("draws a refused build's failed stage with the server's words, and saving not reached", async () => {
  const failed = flowFixture.failed as unknown as DatasetInfo;
  fakeFetch({ [`/api/datasets/${failed.id}`]: { body: failed } });
  detail(failed.id);
  const flow = await screen.findByRole("group", { name: /^The stages of this build: / });
  const read = within(flow).getByRole("button", { name: /^Code\. Extract, clean and split\. Failed\. The fixture's reader refused the input\./ });
  expect(read).toHaveAttribute("aria-pressed", "true");
  expect(within(flow).getByRole("button", { name: /^Code\. Save records\. Not reached\./ })).toBeVisible();
});

it("a cancelled build's stopped stage: no end was recorded (not \"yet\"), its offsets in ms below a second", async () => {
  const cancelled = flowFixture.cancelled as unknown as DatasetInfo;
  fakeFetch({ [`/api/datasets/${cancelled.id}`]: { body: cancelled } });
  detail(cancelled.id);
  const flow = await screen.findByRole("group", { name: /^The stages of this build: / });
  expect(within(flow).getByRole("button", { name: /^Code\. Extract, clean and split\. Stopped\. Cancel was pressed while it ran\./ })).toHaveAttribute("aria-pressed", "true");
  const start = cancelled.build_report!.stages[1]!.start_ms;
  expect(start).toBeLessThan(1000);
  expect(screen.getByText(new RegExp(`^Started ${formatReading(start).replace(".", "\\.")} ms after the build began; no end was recorded\\.$`))).toBeVisible();
});

it("follows a build going now: each move of its progress to another stage reads the dataset again, and the boxes stay put", async () => {
  fakeEventSource();
  let read = 0;
  const id = flowLive[0]!.id;
  fakeFetch({ [`/api/datasets/${id}`]: () => ({ body: flowLive[Math.min(read++, flowLive.length - 2)] }) });
  detail(id);
  const flow = await screen.findByRole("group", { name: /^The stages of this build: / });
  const sources = within(flow).getByRole("button", { name: /^Code\. Collect sources\. Running\./ });
  sources.focus();
  const reads = read;
  // Progress within one stage reads nothing; a new stage reads the dataset once.
  act(() => eventSources[0]?.emit({ type: "dataset.progress", dataset_id: id, stage: "decode", label: "Station log", done: 1, total: 2 }));
  await waitFor(() => expect(within(flow).getByRole("button", { name: /^Code\. Extract, clean and split\. Running\./ })).toBeVisible());
  act(() => eventSources[0]?.emit({ type: "dataset.progress", dataset_id: id, stage: "decode", label: "Station log", done: 2, total: 2 }));
  act(() => eventSources[0]?.emit({ type: "dataset.progress", dataset_id: "elsewhere", stage: "read", label: "Other", done: 1, total: 2 }));
  expect(read).toBe(reads + 1);
  act(() => eventSources[0]?.emit({ type: "dataset.progress", dataset_id: id, stage: "read", label: "Station log", done: 1, total: 1 }));
  await waitFor(() => expect(within(flow).getByRole("button", { name: /^Code\. Save records\. Running\./ })).toBeVisible());
  expect(within(flow).getByRole("button", { name: /^Code\. Collect sources\. Done\. time: / })).toBe(sources);
  expect(sources).toHaveFocus();
});
