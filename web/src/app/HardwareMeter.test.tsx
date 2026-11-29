import { act, screen, waitFor, within } from "@testing-library/react";
import { Route, Routes } from "react-router";
import { beforeEach, describe, expect, it } from "vitest";
import type { LiveHardware, RunHardwareRow, RunInfo } from "../api/types";
import { eventSources, fakeEventSource, fakeFetch } from "../test/fakes";
import { renderWithApp } from "../test/render";
import { describeReading } from "./HardwareMeter";
import { Layout } from "./Layout";

const GB = 1e9;
const system = { device: "mps", devices: ["mps", "cpu"], torch_version: "2.9.0", data_dir: "/tmp/data", threads: 4 };

function run(status: RunInfo["status"]): RunInfo {
  return {
    id: "a1b2c3d4e5f6",
    kind: "gpt",
    config: {},
    status,
    step: 10,
    total_steps: 500,
    error: null,
    created_at: "2026-11-28T10:00:00+00:00",
    checkpoints: [],
    last_train_loss: null,
    last_val_loss: null,
  };
}

const live: LiveHardware = {
  run_id: "a1b2c3d4e5f6",
  device: "mps",
  step: 10,
  t: 100,
  cpu_percent: 42,
  threads: 9,
  rss_bytes: 1.2 * GB,
  system_free_bytes: 8 * GB,
  system_total_bytes: 16 * GB,
  gpu: { kind: "mps", allocated_bytes: 0.8 * GB, reserved_bytes: GB, utilisation: null, temperature_c: null, total_bytes: 12 * GB },
  disk_free_bytes: 100 * GB,
};

function renderLayout() {
  return renderWithApp(
    <Routes>
      <Route element={<Layout />}>
        <Route path="/datasets" element={<p>Datasets page</p>} />
      </Route>
    </Routes>,
    { path: "/datasets" },
  );
}

describe("Hardware meter", () => {
  beforeEach(() => {
    fakeEventSource();
    localStorage.clear();
  });

  it("is hidden while nothing trains, and does not ask for a reading", async () => {
    const fetch = fakeFetch({ "/api/system": { body: system }, "/api/runs": { body: [run("finished")] }, "/api/hardware": { body: live } });
    renderLayout();
    expect(await screen.findByText("No run training")).toBeInTheDocument();
    expect(screen.queryByRole("group", { name: "Hardware now" })).not.toBeInTheDocument();
    expect(fetch.mock.calls.some(([input]) => String(input).includes("/api/hardware"))).toBe(false);
  });

  it("shows processor, memory and GPU memory while a run trains, in words too, and follows live readings", async () => {
    fakeFetch({ "/api/system": { body: system }, "/api/runs": { body: [run("running")] }, "/api/hardware": { body: live } });
    renderLayout();
    const meter = await screen.findByRole("group", { name: "Hardware now" });
    await waitFor(() => expect(meter).toHaveTextContent("CPU42%"));
    expect(meter).toHaveTextContent("RAM1.2 GB");
    expect(meter).toHaveTextContent("GPU800 MB");
    expect(meter).toHaveTextContent("The lab is using 42% of the processor, 1.2 GB of memory of 16.0 GB and 800 MB of GPU memory of 12.0 GB.");

    const row: RunHardwareRow = { ...live, type: "run.hardware", run_id: "a1b2c3d4e5f6", step: 12, t: 102, cpu_percent: 77, run_bytes: 5e6 };
    act(() => {
      eventSources[0]?.open();
      eventSources[0]?.emit(row);
    });
    await waitFor(() => expect(meter).toHaveTextContent("CPU77%"));
  });

  it("leaves out the GPU on the CPU, and goes when the run ends", async () => {
    let status: RunInfo["status"] = "running";
    fakeFetch({ "/api/system": { body: system }, "/api/runs": () => ({ body: [run(status)] }), "/api/hardware": { body: { ...live, gpu: null } } });
    renderLayout();
    const meter = await screen.findByRole("group", { name: "Hardware now" });
    await waitFor(() => expect(meter).toHaveTextContent("RAM1.2 GB"));
    expect(within(meter).queryByText("GPU")).not.toBeInTheDocument();
    status = "finished";
    act(() => {
      eventSources[0]?.open();
      eventSources[0]?.emit({ type: "run.status", run_id: "a1b2c3d4e5f6", status: "finished", error: null });
    });
    await waitFor(() => expect(screen.queryByRole("group", { name: "Hardware now" })).not.toBeInTheDocument());
  });

  it("says so when the reading cannot be had", async () => {
    fakeFetch({
      "/api/system": { body: system },
      "/api/runs": { body: [run("paused")] },
      "/api/hardware": { status: 500, body: { error: { code: "internal_error", message: "Broken.", hint: null } } },
    });
    renderLayout();
    const meter = await screen.findByRole("group", { name: "Hardware now" });
    expect(await within(meter).findByText("Hardware not read")).toBeInTheDocument();
  });

  it("describes a reading with missing figures without inventing them", () => {
    expect(describeReading({ ...live, cpu_percent: null, gpu: null })).toBe("The lab is using 1.2 GB of memory of 16.0 GB.");
    expect(describeReading({ ...live, cpu_percent: null, rss_bytes: null, gpu: null })).toBe("The lab cannot read what the machine is doing.");
  });
});
