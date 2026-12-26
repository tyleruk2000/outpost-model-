import { act, screen, waitFor, within } from "@testing-library/react";
import { Route, Routes } from "react-router";
import { beforeEach, describe, expect, it } from "vitest";
import type { GpuSample, RunHardwareRow, RunInfo, RunStepRow } from "../../api/types";
import { eventSources, fakeEventSource, fakeFetch, type Routes as FakeRoutes } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { mergeHardware, summariseSoFar, trainingSeconds } from "./hardwareHelpers";
import { processorNote } from "./Hardware";
import { RunsScreen } from "./RunsScreen";

const RUN_ID = "123456789abc";
const GB = 1e9;

function run(overrides: Partial<RunInfo> = {}): RunInfo {
  return {
    id: RUN_ID,
    kind: "gpt",
    config: { steps: 500, eval_interval: 100, checkpoint_interval: 250, device: "auto" },
    status: "running",
    step: 20,
    total_steps: 500,
    error: null,
    created_at: "2026-11-28T12:00:00+00:00",
    checkpoints: [],
    last_train_loss: null,
    last_val_loss: null,
    hardware_summary: null,
    warning: null,
    ...overrides,
  };
}

function reading(step: number, t: number, overrides: Partial<RunHardwareRow> = {}): RunHardwareRow {
  return {
    type: "run.hardware",
    run_id: RUN_ID,
    step,
    t,
    cpu_percent: 40 + step,
    threads: 9,
    torch_threads: 4,
    logical_cores: 8,
    physical_cores: 4,
    rss_bytes: 0.5 * GB + step * 1e6,
    system_free_bytes: 10 * GB,
    system_total_bytes: 16 * GB,
    gpu: null,
    disk_free_bytes: 200 * GB,
    ...overrides,
  };
}

function stepRow(n: number, tokensPerS = 20_000): RunStepRow {
  return { type: "run.step", run_id: RUN_ID, step: n, loss: 3, lr: 0.001, grad_norm: 1, tokens_per_s: tokensPerS };
}

const mps: GpuSample = {
  kind: "mps",
  allocated_bytes: 0.3 * GB,
  reserved_bytes: 0.6 * GB,
  utilisation: null,
  temperature_c: null,
  total_bytes: 12 * GB,
  note: "PyTorch has no way to ask how busy Apple's GPU is, or how hot, so on a Mac neither is measured. The lab reads the GPU's memory only, from PyTorch's torch.mps counters: the bytes the lab's tensors occupy, the bytes the Metal driver has allocated for the lab (cached blocks included) and Metal's recommended limit. macOS shows how busy the GPU is in Activity Monitor: Window, then GPU History.",
};

function routes(rows: RunHardwareRow[] | FakeRoutes[string], info: RunInfo = run()): FakeRoutes {
  return {
    "/api/runs": { body: [info] },
    [`/api/runs/${RUN_ID}`]: { body: info },
    [`/api/runs/${RUN_ID}/metrics`]: { body: { steps: [stepRow(1), stepRow(10), stepRow(20)], evals: [] } },
    [`/api/runs/${RUN_ID}/hardware`]: Array.isArray(rows) ? { body: rows } : rows,
    "/api/source/hardware_sample": { body: { name: "hardware_sample", file: "server/modellab/hardware.py", start_line: 1, code: "# sample" } },
  };
}

function renderRun() {
  return renderWithApp(
    <Routes>
      <Route path="/runs/*" element={<RunsScreen />} />
    </Routes>,
    // The hardware is one tile of the run page; the address opens it.
    { path: `/runs/${RUN_ID}#hardware` },
  );
}

async function hardwareSection() {
  return within(await screen.findByRole("region", { name: "Hardware" }));
}

describe("mergeHardware", () => {
  it("appends new readings, skips ones held already, and drops readings after a step carried on from", () => {
    const rows = [reading(0, 1), reading(5, 3), reading(9, 5)];
    expect(mergeHardware(rows, [])).toBe(rows);
    expect(mergeHardware(rows, [reading(9, 5)])).toBe(rows);
    expect(mergeHardware(rows, [reading(12, 7)]).map((row) => row.step)).toEqual([0, 5, 9, 12]);
    // Carried on from step 5: the reading at step 9 goes.
    expect(mergeHardware(rows, [reading(5, 20)]).map((row) => [row.step, row.t])).toEqual([
      [0, 1],
      [5, 3],
      [5, 20],
    ]);
  });

  it("keeps a reading whose wall-clock time stepped back, and knows a held one by its step and time", () => {
    const rows = [reading(0, 100), reading(5, 102)];
    // The clock was set back between two readings: still a new reading.
    expect(mergeHardware(rows, [reading(6, 50)]).map((row) => row.step)).toEqual([0, 5, 6]);
    expect(mergeHardware(rows, [reading(5, 102)])).toBe(rows);
    expect(mergeHardware(rows, [reading(5, 104)]).map((row) => row.t)).toEqual([100, 102, 104]);
  });

  it("counts training time over sessions without the time a run sat stopped", () => {
    const day = 86_400;
    // Session one: 10 s, kept by the server as the earlier sessions' time when it ended.
    const earlier = [reading(0, 1000, { elapsed_s: 0, session: "one" }), reading(5, 1010, { elapsed_s: 10, session: "one" })];
    // Just carried on, before the new session's first reading: only the stored time.
    expect(trainingSeconds(earlier, 10, "one")).toBe(10);
    // Carried on a day later: 4 s so far.
    const later = [reading(5, 1000 + day, { elapsed_s: 0, session: "two" }), reading(8, 1004 + day, { elapsed_s: 4, session: "two" })];
    expect(trainingSeconds([...earlier, ...later], 10, "one")).toBe(14);
    // Old wall-clock readings cannot separate elapsed session time from downtime.
    const old = [reading(0, 1000), reading(5, 1002), reading(5, 1002 + day), reading(8, 1004 + day)];
    expect(trainingSeconds(old, 0)).toBe(0);
    expect(summariseSoFar(old, [], "cpu", 9)).toMatchObject({ duration_s: 9, duration_incomplete: true });
  });

  it("says what 100% of the processor is on this machine", () => {
    expect(processorNote(16, 8, 8)).toBe(
      "100% is all 16 of this machine's hardware threads busy all the time (8 cores, each running 2 threads). PyTorch computes with 8 threads, so a run that keeps them all busy shows about 50%.",
    );
    expect(processorNote(4, 4, null)).toBe("100% is all 4 of this machine's hardware threads busy all the time.");
    expect(processorNote(null, null, 2)).toBe("100% is every one of the machine's hardware threads busy all the time.");
    expect(processorNote(12, 12, 1)).toBe(
      "100% is all 12 of this machine's hardware threads busy all the time. PyTorch computes with 1 thread, so a run that keeps it busy shows about 8%.",
    );
  });

  it("works out the summary so far like the server does", () => {
    const summary = summariseSoFar([reading(0, 10, { elapsed_s: 0 }), reading(4, 14, { gpu: mps, elapsed_s: 4 })], [stepRow(1, 100), stepRow(2, 300)], "mps");
    expect(summary).toEqual({ peak_rss_bytes: 0.5 * GB + 4e6, peak_gpu_bytes: 0.3 * GB, mean_tokens_per_s: 150, duration_s: 4, device: "mps" });
    const carriedOn = summariseSoFar([reading(4, 100, { elapsed_s: 0 }), reading(9, 103, { elapsed_s: 3 })], [], "cpu", 60);
    expect(carriedOn).toMatchObject({ duration_s: 60, duration_incomplete: true });
  });
});

describe("Hardware section", () => {
  beforeEach(() => {
    fakeEventSource();
  });

  it("says it is loading", async () => {
    fakeFetch(routes(() => new Promise<Response>(() => undefined)));
    renderRun();
    expect(await (await hardwareSection()).findByText("Loading the hardware readings…")).toBeInTheDocument();
  });

  it("says when a live run has no readings yet, and when an old run never had any", async () => {
    fakeFetch(routes([]));
    const { unmount } = renderRun();
    expect(await (await hardwareSection()).findByRole("heading", { name: "No readings yet" })).toBeInTheDocument();
    expect((await hardwareSection()).getByRole("link", { name: "TensorBoard Profiler" })).toBeInTheDocument();
    unmount();
    fakeFetch(routes([], run({ status: "finished", step: 500 })));
    renderRun();
    const section = await hardwareSection();
    expect(await section.findByRole("heading", { name: "No hardware readings" })).toBeInTheDocument();
    expect(section.getByText(/did not record any hardware samples/)).toBeInTheDocument();
  });

  it("shows the server's error", async () => {
    fakeFetch(routes({ status: 500, body: { error: { code: "metrics_unreadable", message: "Line 3 of run 123456789abc's hardware.jsonl is not a whole row.", hint: null } } }));
    renderRun();
    expect(await (await hardwareSection()).findByRole("alert")).toHaveTextContent("hardware.jsonl is not a whole row");
  });

  it("names the checkpoint drive separately from the combined run size", async () => {
    const info = run({ config: { checkpoint_location_id: "a".repeat(32), checkpoint_location_name: "Studio drive" } });
    fakeFetch(routes([reading(2, 100, { run_bytes: 2e6 })], info));
    renderRun();
    const section = await hardwareSection();
    await section.findByRole("figure", { name: "Run files (MB) against step" });
    expect(section.getByText(/includes the local run records/i)).toHaveTextContent("Studio drive");
    expect(section.getByText(/free space on/i)).toHaveTextContent("Studio drive");
  });

  it("draws memory against the machine's total, processor use and the disk, with figures, and appends live readings", async () => {
    fakeFetch(routes([reading(0, 100, { run_bytes: 2e6 }), reading(10, 102), reading(20, 104)]));
    renderRun();
    const section = await hardwareSection();
    const memory = await section.findByRole("figure", { name: "Memory (GB) against step" });
    // Against its total: the dashed line is the machine's memory.
    expect(memory).toHaveTextContent("the machine's memory, 16.0 GB");
    expect(within(memory).getByRole("list", { name: "Latest values" })).toHaveTextContent("This process 0.52 at step 20");
    expect(section.getByRole("figure", { name: "Processor use (% of the whole machine) against step" })).toHaveTextContent("Processor use 60 at step 20");
    expect(section.getByRole("figure", { name: "Run folder (MB) against step" })).toHaveTextContent("Run folder 2 at step 0");
    expect(section.getByRole("figure", { name: "Free disk (GB) against step" })).toBeInTheDocument();
    expect(section.getByRole("figure", { name: "Tokens per second against step" })).toHaveTextContent("Tokens per second 20,000 at step 20");
    expect(section.getByText("Process memory, peak so far").nextSibling).toHaveTextContent("520 MB");
    expect(section.getByText("Mean speed").nextSibling).toHaveTextContent("20,000 tokens/s");
    expect(section.getByText("GPU memory readings are unavailable for this run.")).toBeInTheDocument();
    expect(section.getByText("PyTorch compute threads").nextSibling).toHaveTextContent("4");
    expect(section.getByText("Process threads, all told").nextSibling).toHaveTextContent("9");
    expect(section.getByText(/100% is all 8 of this machine's hardware threads/)).toHaveTextContent("shows about 50%");

    act(() => {
      eventSources[0]?.open();
      eventSources[0]?.emit(reading(30, 106));
      eventSources[0]?.emit({ ...reading(31, 108), run_id: "someoneelse0" });
    });
    const latest = within(memory).getByRole("list", { name: "Latest values" });
    await waitFor(() => expect(latest).toHaveTextContent("This process 0.53 at step 30"));
    // Another run's reading is not this run's.
    expect(latest).not.toHaveTextContent("step 31");
  });

  it("for a run shorter than two seconds, draws its one processor reading and says why the start has none", async () => {
    // The start sample has no processor share (it is measured since the reading before);
    // the end sample, taken when the run ends, has one, and its folder size.
    fakeFetch(routes([reading(0, 100, { run_bytes: 2e6, cpu_percent: null }), reading(24, 101, { run_bytes: 3e6 })],
      run({ status: "finished", step: 24 })));
    renderRun();
    const section = await hardwareSection();
    const processor = await section.findByRole("figure", { name: "Processor use (% of the whole machine) against step" });
    expect(processor.querySelectorAll("circle.chart__dot")).toHaveLength(1);
    expect(section.getByText(/A run shorter than two seconds/)).toHaveTextContent(
      "A run shorter than two seconds has two samples: its start and its end. Processor use is measured since the sample before, so the first sample normally has none.");
    expect(section.getByRole("figure", { name: "Run folder (MB) against step" })).toHaveTextContent("Run folder 3 at step 24");
  });

  it("for a finished run with no processor figure, says why the processor chart is empty", async () => {
    // A share measured over less than a tenth of a second is not given, so a run that short
    // has none at its end either.
    fakeFetch(routes([reading(0, 100, { cpu_percent: null }), reading(3, 100.07, { cpu_percent: null })],
      run({ status: "finished", step: 3 })));
    renderRun();
    const section = await hardwareSection();
    const chart = (await section.findByRole("heading", { name: /^Processor$/ })).closest(".run-chart")!;
    expect(chart.querySelector(".chart__empty")).toHaveTextContent(
      "No processor use was recorded for this run. It is measured since the sample before, and the lab records none over less than a tenth of a second, so a very short run can have none.");
    expect(chart).not.toHaveTextContent("No points yet.");
  });

  it("while a run trains with no processor figure yet, the chart says it has no points yet", async () => {
    fakeFetch(routes([reading(0, 100, { cpu_percent: null })]));
    renderRun();
    const section = await hardwareSection();
    const chart = (await section.findByRole("heading", { name: /^Processor$/ })).closest(".run-chart")!;
    expect(chart.querySelector(".chart__empty")).toHaveTextContent("No points yet.");
  });

  it("on Apple's GPU, draws its memory and says why how busy it was is not shown", async () => {
    fakeFetch(routes([reading(0, 100, { gpu: mps }), reading(10, 102, { gpu: { ...mps, allocated_bytes: 0.4 * GB } })]));
    renderRun();
    const section = await hardwareSection();
    const gpu = await section.findByRole("figure", { name: "GPU memory (GB) against step" });
    expect(gpu).toHaveTextContent("Metal's recommended most, 12.0 GB");
    expect(gpu).toHaveTextContent("Held by tensors 0.4 at step 10");
    expect(section.getByRole("note")).toHaveTextContent("no way to ask how busy Apple's GPU is");
    expect(section.getByRole("note")).toHaveTextContent("Activity Monitor");
    expect(section.queryByRole("figure", { name: "Whole GPU busy (%) against step" })).not.toBeInTheDocument();
    expect(section.getByText("GPU memory, peak so far").nextSibling).toHaveTextContent("400 MB");
  });

  it("names successful whole-GPU readings and leaves the reason neutral when a probe is missing", async () => {
    const cuda: GpuSample = { kind: "cuda", allocated_bytes: GB, reserved_bytes: 2 * GB, utilisation: 37, temperature_c: 64, total_bytes: 24 * GB };
    fakeFetch(routes([reading(0, 100, { gpu: cuda }), reading(10, 102, { gpu: cuda })]));
    const { unmount } = renderRun();
    let section = await hardwareSection();
    expect(await section.findByRole("figure", { name: "Whole GPU busy (%) against step" })).toHaveTextContent("Whole GPU busy 37 at step 10");
    expect(section.getByText("GPU temperature").nextSibling).toHaveTextContent("64 °C");
    unmount();

    fakeFetch(routes([reading(0, 100, { gpu: { ...cuda, utilisation: null, temperature_c: null, total_bytes: null } })]));
    renderRun();
    section = await hardwareSection();
    expect(await section.findByRole("note")).toHaveTextContent("GPU utilisation is unavailable for these readings.");
    expect(section.getByText("GPU memory capacity was unavailable.")).toBeVisible();
    expect(section.queryByText(/dashed line is all the card's memory/)).not.toBeInTheDocument();
  });

  it("shows unavailable time for legacy readings without a session clock", async () => {
    fakeFetch(routes([reading(0, 10), reading(1, 86410)]));
    renderRun();
    expect(await (await hardwareSection()).findByText("Time unavailable")).toBeInTheDocument();
  });

  it.each([
    [75, "At least 75 seconds recorded"],
    [0.25, "At least 250 milliseconds recorded"],
    [1, "At least 1 second recorded"],
    [0.0001, "Under 1 millisecond recorded"],
  ])("labels an interrupted duration of %s as a lower bound", async (seconds, label) => {
    const stopped = run({ status: "interrupted", hardware_summary: {
      device: "cpu", peak_gpu_bytes: null, peak_rss_bytes: null, mean_tokens_per_s: null,
      duration_s: Number(seconds), duration_incomplete: true,
    } });
    fakeFetch(routes([reading(0, 10)], stopped));
    renderRun();
    const section = await hardwareSection();
    expect(await section.findByText(String(label))).toBeInTheDocument();
  });

  it("shows the summary kept with a finished run", async () => {
    const finished = run({
      status: "finished",
      step: 500,
      hardware_summary: { peak_rss_bytes: 1.5 * GB, peak_gpu_bytes: null, mean_tokens_per_s: 12_345, duration_s: 75, device: "cpu" },
    });
    fakeFetch(routes([reading(0, 100), reading(500, 175)], finished));
    renderRun();
    const section = await hardwareSection();
    expect(await section.findByText("Peak process memory")).toBeInTheDocument();
    expect(section.getByText("Peak process memory").nextSibling).toHaveTextContent("1.5 GB");
    expect(section.getByText("Mean speed").nextSibling).toHaveTextContent("12,345 tokens/s");
    expect(section.getByText("Device").nextSibling).toHaveTextContent("the CPU");
    expect(section.getByText("Peak GPU memory").nextSibling).toHaveTextContent("no GPU used");
  });
});

describe("Run header and the disk", () => {
  beforeEach(() => {
    fakeEventSource();
  });

  it("shows the low-disk warning while the run trains", async () => {
    const warned = run({
      warning: { code: "disk_low", message: "Only 300 MB is free on the disk that holds this run's folder.", hint: "Free some space." },
    });
    fakeFetch(routes([], warned));
    renderRun();
    const warning = (await screen.findByText("The disk is running low")).closest("[role=status]");
    expect(warning).not.toBeNull();
    expect(warning).toHaveTextContent("Only 300 MB is free");
  });

  it("says why the lab stopped a run for low disk", async () => {
    const stopped = run({
      status: "stopped",
      step: 40,
      checkpoints: [40],
      error: {
        code: "disk_low",
        message: "Training stopped: only 10 MB is free.",
        hint: "Free some space, then carry the run on.",
        detail: "RuntimeError: [enforce fail at inline_container.cc:671] . unexpected pos 704 vs 598",
      },
    });
    fakeFetch(routes([], stopped));
    renderRun();
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("The lab stopped the run after step 40");
    expect(alert).toHaveTextContent("only 10 MB is free");
    expect(alert).toHaveTextContent("disk_low");
    expect(alert).toHaveTextContent("What failed: RuntimeError: [enforce fail at inline_container.cc:671]");
  });

  it("does not say the lab stopped a failed run that the person stopped while it waited to carry on", async () => {
    // The server keeps the old failure on show when a queued continuation is stopped (worker.py stop).
    const stopped = run({
      status: "stopped", step: 12, checkpoints: [10],
      error: { code: "loss_not_finite", message: "The loss became NaN at step 12.", hint: "Lower the learning rate." },
    });
    fakeFetch(routes([], stopped));
    renderRun();
    const header = await screen.findByRole("region", { name: "Run status" });
    expect(header).not.toHaveTextContent("The lab stopped the run");
    expect(header).toHaveTextContent("It failed earlier, after step 12: The loss became NaN at step 12. It was then stopped while it waited in the queue to carry on.");
  });

  it("puts the reason before Continue and links to Storage, where the space can be freed", async () => {
    const stopped = run({
      status: "stopped", step: 40, checkpoints: [40],
      error: { code: "disk_low", message: "Training stopped: only 10 MB is free.", hint: "Free some space, then carry the run on." },
    });
    fakeFetch(routes([], stopped));
    renderRun();
    const alert = await screen.findByRole("alert");
    const storage = within(alert).getByRole("link", { name: "Open Storage" });
    expect(storage).toHaveAttribute("href", "/storage");
    expect(alert).toHaveTextContent("Open Storage to see what each run and saved step takes up, and delete what you no longer need.");
    const carryOn = screen.getByRole("button", { name: "Continue from step 40" });
    expect(alert.compareDocumentPosition(carryOn) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("links the low-disk warning to Storage too", async () => {
    fakeFetch(routes([], run({ warning: { code: "disk_low", message: "Only 300 MB is free.", hint: "Free some space." } })));
    renderRun();
    const warning = (await screen.findByText("The disk is running low")).closest("[role=status]") as HTMLElement;
    expect(within(warning).getByRole("link", { name: "Open Storage" })).toHaveAttribute("href", "/storage");
  });
});
