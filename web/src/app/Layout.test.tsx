import { act, screen, waitFor, within } from "@testing-library/react";
import { Route, Routes } from "react-router";
import { beforeEach, describe, expect, it } from "vitest";
import type { RunInfo } from "../api/types";
import { eventSources, fakeEventSource, fakeFetch } from "../test/fakes";
import { renderWithApp } from "../test/render";
import { Layout } from "./Layout";

const system = { device: "mps", devices: ["mps", "cpu"], torch_version: "2.9.0", data_dir: "/tmp/data" };

function run(overrides: Partial<RunInfo>): RunInfo {
  return {
    id: "a1b2c3d4e5f6",
    kind: "gpt",
    config: {},
    status: "finished",
    step: 500,
    total_steps: 500,
    error: null,
    created_at: "2026-11-28T10:00:00+00:00",
    checkpoints: [250, 500],
    ...overrides,
  };
}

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

describe("Layout", () => {
  beforeEach(() => {
    fakeEventSource();
    localStorage.clear();
  });

  it("shows the device and all six navigation links", async () => {
    fakeFetch({ "/api/system": { body: system }, "/api/runs": { body: [] } });
    renderLayout();
    expect(await screen.findByText("mps")).toBeInTheDocument();
    const nav = screen.getByRole("navigation", { name: "Main" });
    const links = within(nav).getAllByRole("link");
    expect(links.map((link) => link.textContent?.replace(/^\d/, ""))).toEqual(["Datasets", "Tokenisers", "Train", "Runs", "Explore", "Chat"]);
    for (const [name, path] of [["Datasets", "/datasets"], ["Tokenisers", "/tokenisers"], ["Train", "/train"], ["Runs", "/runs"], ["Explore", "/explore"], ["Chat", "/chat"]] as const) {
      expect(within(nav).getByRole("link", { name })).toHaveAttribute("href", path);
    }
    expect(within(nav).getByRole("link", { name: "Datasets" })).toHaveAttribute("aria-current", "page");
    expect(screen.getByText("Datasets page")).toBeInTheDocument();
  });

  it("says when no run is training", async () => {
    fakeFetch({ "/api/system": { body: system }, "/api/runs": { body: [run({})] } });
    renderLayout();
    expect(await screen.findByText("No run training")).toBeInTheDocument();
  });

  it("shows the active run with its step, and follows its run.step events", async () => {
    const active = run({ id: "0123456789ab", status: "running", step: 120, total_steps: 500 });
    fakeFetch({ "/api/system": { body: system }, "/api/runs": { body: [active, run({})] } });
    renderLayout();
    const indicator = await screen.findByRole("link", { name: /Run 012345/ });
    expect(indicator).toHaveAttribute("href", "/runs/0123456789ab");
    expect(indicator).toHaveTextContent("120 / 500");
    expect(indicator).toHaveTextContent("Running");

    const source = eventSources[0];
    expect(source?.url).toBe("/api/events");
    act(() => source?.emit({ type: "run.step", run_id: "0123456789ab", step: 121, loss: 3.2, lr: 0.003, grad_norm: 1.1, tokens_per_s: 9000 }));
    // Query updates reach components on the next tick.
    await waitFor(() => expect(indicator).toHaveTextContent("121 / 500"));
  });

  it("opens one event stream however many components listen", async () => {
    fakeFetch({ "/api/system": { body: system }, "/api/runs": { body: [] } });
    renderLayout();
    await screen.findByText("mps");
    expect(eventSources.filter((source) => !source.closed)).toHaveLength(1);
  });
});
