import { QueryClientProvider, useQuery } from "@tanstack/react-query";
import { act, render, screen, waitFor, within } from "@testing-library/react";
import { createMemoryRouter, Route, RouterProvider, Routes } from "react-router";
import { beforeEach, describe, expect, it } from "vitest";
import type { RunInfo } from "../api/types";
import { eventSources, fakeEventSource, fakeFetch } from "../test/fakes";
import { expectEveryControlExplained } from "../test/explained";
import { renderWithApp, testQueryClient } from "../test/render";
import { readFileSync } from "node:fs";
import { Layout } from "./Layout";
import { appRoutes } from "./routes";

const system = { device: "mps", devices: ["mps", "cpu"], torch_version: "2.9.0", data_dir: "/tmp/data", threads: 4 };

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
    last_train_loss: null,
    last_val_loss: null,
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

/** Stands in for a run's screen: its info and its metrics, each fetched under its own key. */
function RunPage() {
  useQuery({ queryKey: ["runs", "0123456789ab"], queryFn: () => fetch("/api/runs/0123456789ab").then((response) => response.json()) });
  useQuery({ queryKey: ["runs", "0123456789ab", "metrics"], queryFn: () => fetch("/api/runs/0123456789ab/metrics").then((response) => response.json()) });
  return <p>Run page</p>;
}

describe("Layout refreshing runs", () => {
  beforeEach(() => {
    fakeEventSource();
    localStorage.clear();
  });

  it("refetches the list and the run on a checkpoint, but not its metrics; a status change refetches all three", async () => {
    const fetched: Record<string, number> = { list: 0, run: 0, metrics: 0 };
    const active = run({ id: "0123456789ab", status: "running", step: 100 });
    fakeFetch({
      "/api/system": { body: system },
      "/api/runs": () => {
        fetched.list = (fetched.list ?? 0) + 1;
        return { body: [active] };
      },
      "/api/runs/0123456789ab": () => {
        fetched.run = (fetched.run ?? 0) + 1;
        return { body: active };
      },
      "/api/runs/0123456789ab/metrics": () => {
        fetched.metrics = (fetched.metrics ?? 0) + 1;
        return { body: { steps: [], evals: [] } };
      },
    });
    renderWithApp(
      <Routes>
        <Route element={<Layout />}>
          <Route path="/runs/x" element={<RunPage />} />
        </Route>
      </Routes>,
      { path: "/runs/x" },
    );
    await waitFor(() => expect(fetched).toEqual({ list: 1, run: 1, metrics: 1 }));
    act(() => eventSources[0]?.emit({ type: "run.checkpoint", run_id: "0123456789ab", step: 100 }));
    await waitFor(() => expect(fetched).toEqual({ list: 2, run: 2, metrics: 1 }));
    act(() => eventSources[0]?.emit({ type: "run.status", run_id: "0123456789ab", status: "finished", error: null }));
    await waitFor(() => expect(fetched).toEqual({ list: 3, run: 3, metrics: 2 }));
  });

  it("keeps the list's latest losses current from run.eval events", async () => {
    const client = testQueryClient();
    fakeFetch({ "/api/system": { body: system }, "/api/runs": { body: [run({ id: "0123456789ab", status: "running", step: 100 })] } });
    renderWithApp(
      <Routes>
        <Route element={<Layout />}>
          <Route path="/datasets" element={<p>Datasets page</p>} />
        </Route>
      </Routes>,
      { path: "/datasets", client },
    );
    await screen.findByText(/step 100/);
    act(() =>
      eventSources[0]?.emit({ type: "run.eval", run_id: "0123456789ab", step: 100, train_loss: 2.5, val_loss: 2.75, sample: "", layers: [] }),
    );
    const runs = client.getQueryData<RunInfo[]>(["runs"]);
    expect(runs?.[0]).toMatchObject({ last_train_loss: 2.5, last_val_loss: 2.75 });
  });
});

describe("Layout", () => {
  beforeEach(() => {
    fakeEventSource();
    localStorage.clear();
  });

  it("shows the device, the six numbered steps and the utility pages", async () => {
    fakeFetch({ "/api/system": { body: system }, "/api/runs": { body: [] } });
    renderLayout();
    expect(await screen.findByText("mps")).toBeInTheDocument();
    const nav = screen.getByRole("navigation", { name: "Main" });
    const links = within(nav).getAllByRole("link");
    // Changed on purpose: the menu is grouped for learning, with Start first and the six
    // numbered steps together.
    expect(within(nav).getAllByRole("list").map(list => list.getAttribute("aria-labelledby"))).toEqual(
      ["nav-group-start", "nav-group-make", "nav-group-closer", "nav-group-build", "nav-group-practise", "nav-group-lab"]);
    expect(within(nav).getByRole("list", { name: "Make a model, step by step" }).tagName).toBe("OL");
    expect(links.map((link) => link.textContent)).toEqual(["Start here", "Courses", "Learning path", "Tiny laboratory", "Guides", "1Datasets", "2Tokenisers", "3Train", "4Runs", "5Explore", "6Chat", "Model microscope", "Swap one activation", "Inside a reply", "N-gram lab", "Classic models", "Model tree", "Evaluation lab", "Teach a small model", "A narrow model for a search box", "Use a model from the Hub", "Embeddings", "Knowledge-base lab", "Agents lab", "Speed, size and quality", "Outpost recorder", "Coding laboratory", "Map", "Resources", "Downloads and tasks", "Storage", "Machines", "Settings"]);
    for (const [name, path] of [["Start here", "/start"], ["Courses", "/courses"], ["Datasets", "/datasets"], ["Tokenisers", "/tokenisers"], ["Train", "/train/lesson"], ["Runs", "/runs"], ["Explore", "/explore"], ["Model microscope", "/microscope"], ["Swap one activation", "/intervene"], ["Inside a reply", "/inference"], ["Chat", "/chat"], ["N-gram lab", "/ngram"], ["Classic models", "/classic"], ["Model tree", "/model-tree"], ["Evaluation lab", "/evaluation"], ["Teach a small model", "/distil"], ["A narrow model for a search box", "/narrow"], ["Use a model from the Hub", "/hub-model"], ["Embeddings", "/embeddings"], ["Knowledge-base lab", "/knowledge"], ["Agents lab", "/agents"], ["Speed, size and quality", "/edge"], ["Learning path", "/learn"], ["Tiny laboratory", "/tiny-laboratory"], ["Coding laboratory", "/coding-laboratory"], ["Guides", "/guides"], ["Outpost recorder", "/recorder"], ["Downloads and tasks", "/downloads"], ["Storage", "/storage"], ["Machines", "/machines"], ["Map", "/map"], ["Resources", "/resources"], ["Settings", "/settings"]] as const) {
      expect(within(nav).getByRole("link", { name })).toHaveAttribute("href", path);
    }
    expect(within(nav).getByRole("link", { name: "Datasets" })).toHaveAttribute("aria-current", "page");
    expect(screen.getByText("Datasets page")).toBeInTheDocument();
    expectEveryControlExplained();
  });

  it("chooses the shell's layouts by the frame's width in the page's own text size, not the window's", async () => {
    fakeFetch({ "/api/system": { body: system }, "/api/runs": { body: [] } });
    renderLayout();
    await screen.findByText("mps");
    // The frame holds the shell; its container queries measure in the page's rem, which grows
    // with the reader's text, where a media query's stays the browser's default (lab-tmd).
    const frame = document.querySelector(".shell-frame");
    expect(frame?.firstElementChild).toHaveClass("shell");
    expect(frame).toContainElement(screen.getByRole("banner"));
    const css = readFileSync("src/app/Layout.css", "utf8").replace(/\/\*[\s\S]*?\*\//g, "");
    expect(css).toMatch(/\.shell-frame \{\s*container: shell \/ inline-size;/);
    expect(css).not.toMatch(/@media/);
    expect([...css.matchAll(/@container ([^{]*)\{/g)].map(match => match[1]!.trim())).toEqual([
      "shell (width <= 48rem)", "shell (width <= 48rem)", "shell (width <= 48rem)", "shell (width <= 48rem)",
      "shell (width > 48rem)", "shell (48rem < width <= 75rem)", "shell (width > 75rem)", "shell (48rem < width <= 59rem)",
    ]);
  });

  it("carries each step's accent from its navigation link to the current screen", async () => {
    const { default: userEvent } = await import("@testing-library/user-event");
    fakeFetch({ "/api/system": { body: system }, "/api/runs": { body: [] } });
    renderWithApp(
      <Routes>
        <Route element={<Layout />}>
          <Route path="*" element={<p>Example screen</p>} />
        </Route>
      </Routes>,
      { path: "/datasets/detail" },
    );
    await screen.findByText("mps");
    const nav = screen.getByRole("navigation", { name: "Main" });
    const main = screen.getByRole("main");
    const links = ["Datasets", "Tokenisers", "Train", "Runs", "Explore", "Chat"]
      .map(name => within(nav).getByRole("link", { name }));
    const accents = links.map(link => link.dataset.sectionAccent);
    expect(new Set(accents).size).toBe(6);
    expect(accents).not.toContain(undefined);
    expect(links[0]).toHaveAttribute("aria-current", "page");
    expect(main.dataset.sectionAccent).toBe(accents[0]);
    for (const link of links.slice(1)) {
      await userEvent.click(link);
      expect(link).toHaveAttribute("aria-current", "page");
      expect(main.dataset.sectionAccent).toBe(link.dataset.sectionAccent);
    }
  });

  it.each([
    ["/experiments/one", "Runs"],
    ["/runs/one/timeline", "Runs"],
    ["/downloads/one", "Downloads and tasks"],
    ["/guides/source/server/modellab/model/gpt.py", "Guides"],
    ["/RECORDER/", "Outpost recorder"],
  ])("keeps the section's accent on %s", (path, name) => {
    fakeFetch({ "/api/system": { body: system }, "/api/runs": { body: [] } });
    renderWithApp(
      <Routes>
        <Route element={<Layout />}>
          <Route path="*" element={<p>Example screen</p>} />
        </Route>
      </Routes>,
      { path },
    );
    const nav = screen.getByRole("navigation", { name: "Main" });
    const link = within(nav).getByRole("link", { name, current: "page" });
    expect(link.dataset.sectionAccent).toBeTruthy();
    expect(screen.getByRole("main").dataset.sectionAccent).toBe(link.dataset.sectionAccent);
  });

  it.each(["/datasets-extra", "/experiments", "/experiments/example/extra", "/recorder/extra", "/guides/one/extra"])(
    "uses the shared utility accent for the unmatched route %s", async path => {
      fakeFetch({ "/api/system": { body: system }, "/api/runs": { body: [] } });
      const router = createMemoryRouter(appRoutes, { initialEntries: [path] });
      render(<QueryClientProvider client={testQueryClient()}><RouterProvider router={router} /></QueryClientProvider>);
      expect(await screen.findByRole("heading", { name: "Not found" })).toBeVisible();
      const nav = screen.getByRole("navigation", { name: "Main" });
      expect(within(nav).queryByRole("link", { current: "page" })).toBeNull();
      expect(screen.getByRole("main")).toHaveAttribute("data-section-accent", "utility");
    },
  );

  it("names the PyTorch version, the devices and the CPU threads in the device's tooltip", async () => {
    fakeFetch({ "/api/system": { body: system }, "/api/runs": { body: [] } });
    renderLayout();
    const device = (await screen.findByText("mps")).closest("[title]");
    expect(device).toHaveAttribute("title", "PyTorch 2.9.0; available: mps, cpu; 4 CPU threads");
  });

  it("links the device to its glossary entry, says what it is in words, and explains the numbered menu", async () => {
    fakeFetch({ "/api/system": { body: { ...system, machine: "learning-machine" } }, "/api/runs": { body: [] } });
    renderLayout();
    const link = (await screen.findByText("mps")).closest("a") as HTMLElement;
    expect(link).toHaveAttribute("href", "/guides/glossary#device-device");
    // Changed on purpose: the badge names the fastest device and says that small runs use the CPU.
    expect(link).toHaveAccessibleName("Fastest device mps: the fastest processor PyTorch found on this computer, a Mac's graphics processor. A run set to Auto uses it for a model of 1,000,000 parameters or more and the CPU for a smaller one; each run says which it used. Opens the glossary entry.");
    const { glossaryAnchor } = await import("../content/guideGlossary");
    expect(glossaryAnchor("Device")).toBe("device-device");
    expect(screen.getByText("Computer")).toBeVisible();
    expect(screen.getByText("Numbered: the six steps of making and using a model, in order.")).toBeVisible();
  });

  it("folds the computer and device behind one button that a phone shows, so every screen's purpose comes first", async () => {
    const { default: userEvent } = await import("@testing-library/user-event");
    fakeFetch({ "/api/system": { body: { ...system, machine: "learning-machine" } }, "/api/runs": { body: [] } });
    renderWithApp(
      <Routes>
        <Route element={<Layout />}>
          <Route path="*" element={<p>Example screen</p>} />
        </Route>
      </Routes>,
      { path: "/learn" },
    );
    await screen.findByText("mps");
    const header = screen.getByRole("banner");
    const toggle = within(header).getByRole("button", { name: "Computer and device" });
    // One short visible word, so the lab's name, this button and the theme switch share one row
    // at 390 px (measured: the longer words pushed the theme switch to a second row, 103 px tall).
    expect(toggle).toHaveTextContent(/^Device$/);
    const status = document.getElementById(toggle.getAttribute("aria-controls") ?? "");
    expect(status).not.toBeNull();
    expect(status).toContainElement(screen.getByText("learning-machine"));
    expect(status).toContainElement(screen.getByText("mps").closest("a"));
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(status).toHaveAttribute("data-open", "false");
    await userEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect(status).toHaveAttribute("data-open", "true");
    // The fold is a phone's (Layout.css): the same rule now applies to every screen, not only a lesson.
    const css = readFileSync("src/app/Layout.css", "utf8");
    expect(css).toMatch(/\.shell__status\[data-open="false"\] \.header-item/);
    expect(css).not.toMatch(/\.shell\[data-compact-header="true"\] \.shell__status/);
  });

  it("cuts a computer name too long for the row short with an ellipsis, drawn whole on focus or hover, instead of folding it (owner, 29 December 2026)", () => {
    // jsdom lays nothing out, so the name always fits here; e2e/header-text-range.spec.ts measures it.
    const css = readFileSync("src/app/Layout.css", "utf8");
    expect(css).not.toMatch(/data-name-fits/);
    expect(css).toMatch(/\.shell__header\[data-name-cut="true"\] \.machine-name::after \{\s*content: attr\(data-name\);/);
    expect(css).toMatch(/\.shell__header\[data-name-cut="true"\] \.machine-name:is\(:hover, :focus-visible\)::after/);
    expect(readFileSync("src/features/access/AccessPage.css", "utf8")).toMatch(/\.machine-name \{[^}]*text-overflow: ellipsis;/);
  });

  it("shuts the Device fold with Escape from its button as from inside it, and keeps a server not answering in view on a wide window with large text", async () => {
    const { default: userEvent } = await import("@testing-library/user-event");
    fakeFetch({ "/api/system": { body: { ...system, machine: "learning-machine" } }, "/api/runs": { body: [] } });
    renderWithApp(
      <Routes>
        <Route element={<Layout />}>
          <Route path="*" element={<p>Example screen</p>} />
        </Route>
      </Routes>,
      { path: "/learn" },
    );
    await screen.findByText("mps");
    const toggle = within(screen.getByRole("banner")).getByRole("button", { name: "Computer and device" });
    await userEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect(toggle).toHaveFocus();
    await userEvent.keyboard("{Escape}");
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(toggle).toHaveFocus();
    // Review of lab-97v: the wide window's fold at large text hid the whole fold, the device
    // badge's "Server not answering" with it; it hides the fold only when it holds no warning.
    const css = readFileSync("src/app/Layout.css", "utf8");
    expect(css).toMatch(/\.shell__status\[data-open="false"\] \.shell__fold:not\(:has\(\.shell__warning\)\)/);
    expect(css).not.toMatch(/\.shell__status\[data-open="false"\] \.shell__fold \{/);
  });

  it("closes the phone's Device fold when the person moves to another screen, as the menu does", async () => {
    const { default: userEvent } = await import("@testing-library/user-event");
    fakeFetch({ "/api/system": { body: { ...system, machine: "learning-machine" } }, "/api/runs": { body: [] } });
    renderWithApp(
      <Routes>
        <Route element={<Layout />}>
          <Route path="*" element={<p>Example screen</p>} />
        </Route>
      </Routes>,
      { path: "/learn" },
    );
    await screen.findByText("mps");
    const toggle = within(screen.getByRole("banner")).getByRole("button", { name: "Computer and device" });
    await userEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    // The device badge inside the fold opens its glossary entry: a new screen.
    await userEvent.click(screen.getByText("mps").closest("a") as HTMLElement);
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(document.getElementById("shell-status")).toHaveAttribute("data-open", "false");
  });

  it("keeps network mode and a server that is not answering in view on a phone, outside the closed fold", async () => {
    fakeFetch({ "/api/system": { body: { ...system, network: true, machine: "learning-machine" } }, "/api/runs": { body: [] } });
    renderWithApp(
      <Routes>
        <Route element={<Layout />}>
          <Route path="*" element={<p>Example screen</p>} />
        </Route>
      </Routes>,
      { path: "/datasets" },
    );
    const network = await screen.findByText("Network mode");
    // A warning is marked, and the phone's fold (Layout.css) neither hides a marked warning nor
    // the row that holds one: the lab being reachable from other devices is never folded away.
    expect(network).toHaveClass("shell__warning");
    const css = readFileSync("src/app/Layout.css", "utf8");
    expect(css).toMatch(/\.shell__status\[data-open="false"\] \.header-item:not\(\.shell__warning\)/);
    expect(css).toMatch(/\.shell__status\[data-open="false"\]:not\(:has\([^)]*\.shell__warning[^)]*\)\)/);
  });

  it("marks a server that is not answering as a warning, so a phone's fold keeps it in view", async () => {
    fakeFetch({ "/api/system": { status: 500, body: { error: { code: "internal", message: "Down.", hint: null } } }, "/api/runs": { body: [] } });
    renderWithApp(
      <Routes>
        <Route element={<Layout />}>
          <Route path="*" element={<p>Example screen</p>} />
        </Route>
      </Routes>,
      { path: "/datasets" },
    );
    const value = await screen.findByText("not answering", {}, { timeout: 5_000 });
    expect(value.closest(".header-item")).toHaveClass("shell__warning");
  });

  it("folds the menu behind a button that a phone shows, closing it on Escape or on choosing a screen", async () => {
    const { default: userEvent } = await import("@testing-library/user-event");
    fakeFetch({ "/api/system": { body: system }, "/api/runs": { body: [] } });
    renderWithApp(
      <Routes>
        <Route element={<Layout />}>
          <Route path="*" element={<p>Example screen</p>} />
        </Route>
      </Routes>,
      { path: "/datasets" },
    );
    await screen.findByText("mps");
    const nav = screen.getByRole("navigation", { name: "Main" });
    const toggle = within(nav).getByRole("button", { name: "Menu" });
    const panel = document.getElementById(toggle.getAttribute("aria-controls") ?? "");
    expect(panel).not.toBeNull();
    expect(panel).toContainElement(within(nav).getByRole("link", { name: "Datasets" }));
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(panel).toHaveAttribute("data-open", "false");
    // The screen's name shows beside the word, so the closed menu still says where you are.
    expect(toggle.querySelector("[data-current]")).toHaveAttribute("data-current", "Datasets");

    await userEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect(panel).toHaveAttribute("data-open", "true");
    const train = within(nav).getByRole("link", { name: "Train" });
    train.focus();
    await userEvent.keyboard("{Escape}");
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(toggle).toHaveFocus();

    await userEvent.click(toggle);
    await userEvent.click(within(nav).getByRole("link", { name: "Runs" }));
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    expect(toggle.querySelector("[data-current]")).toHaveAttribute("data-current", "Runs");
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

  it("names the run training, not a newer one queued behind it", async () => {
    const training = run({ id: "0123456789ab", status: "running", step: 120, total_steps: 500 });
    const waiting = run({ id: "fedcba987654", status: "queued", step: 0, queue_position: 1 });
    fakeFetch({ "/api/system": { body: system }, "/api/runs": { body: [waiting, training] } });
    renderLayout();
    const indicator = await screen.findByRole("link", { name: /Run 012345/ });
    expect(indicator).toHaveTextContent("Running");
    expect(screen.queryByRole("link", { name: /Run fedcba/ })).not.toBeInTheDocument();
  });

  it("names the next queued run, as queued, while none trains", async () => {
    const second = run({ id: "fedcba987654", status: "queued", step: 0, queue_position: 2 });
    const first = run({ id: "0123456789ab", status: "queued", step: 0, queue_position: 1 });
    fakeFetch({ "/api/system": { body: system }, "/api/runs": { body: [second, first] } });
    renderLayout();
    expect(await screen.findByRole("link", { name: /Run 012345/ })).toHaveTextContent("Queued");
  });

  it("opens one event stream however many components listen", async () => {
    fakeFetch({ "/api/system": { body: system }, "/api/runs": { body: [] } });
    renderLayout();
    await screen.findByText("mps");
    expect(eventSources.filter((source) => !source.closed)).toHaveLength(1);
  });

  it("says it cannot tell which run is training when the run list fails", async () => {
    fakeFetch({ "/api/system": { body: system }, "/api/runs": { status: 500, text: "Internal Server Error" } });
    renderLayout();
    expect(await screen.findByText("Cannot tell which run is training")).toBeInTheDocument();
    expect(screen.queryByText("No run training")).not.toBeInTheDocument();
  });

  it("shows that live updates are reconnecting, and refetches what may have changed once they are back", async () => {
    let runs: RunInfo[] = [run({ id: "0123456789ab", status: "running", step: 10, total_steps: 500 })];
    let systemAnswer: { status?: number; body?: unknown; text?: string } = { status: 502, text: "Bad gateway" };
    const fetch = fakeFetch({ "/api/system": () => systemAnswer, "/api/runs": () => ({ body: runs }) });
    renderLayout();
    await screen.findByRole("link", { name: /Run 012345/ });
    // The server was not up when the page asked what device it computes on.
    expect(await screen.findByText("not answering")).toBeInTheDocument();
    systemAnswer = { body: system };
    const source = eventSources[0];
    act(() => source?.open());
    expect(screen.queryByText(/Reconnecting/)).not.toBeInTheDocument();

    // The server goes away; the run finishes while nobody is listening.
    act(() => source?.fail({ retrying: true }));
    expect(screen.getByRole("status")).toHaveTextContent("Reconnecting");
    runs = [run({ id: "0123456789ab", status: "finished", step: 500, total_steps: 500 })];
    const before = fetch.mock.calls.filter(([url]) => url === "/api/runs").length;

    act(() => source?.open());
    expect(await screen.findByText("No run training")).toBeInTheDocument();
    expect(await screen.findByText("mps")).toBeInTheDocument();
    expect(fetch.mock.calls.filter(([url]) => url === "/api/runs").length).toBeGreaterThan(before);
    expect(screen.queryByText(/Reconnecting/)).not.toBeInTheDocument();
  });
});

it("signs in from a protected deep link and returns to the requested screen", async () => {
  const { default: userEvent } = await import("@testing-library/user-event");
  fakeEventSource();
  let signed = false;
  const refused = { status: 401, body: { error: { code: "access_required", message: "Enter your token." } } };
  fakeFetch({
    "/api/system": () => signed ? { body: { ...system, network: true, machine: "learning-machine" } } : refused,
    "/api/runs": () => signed ? { body: [] } : refused,
    "POST /api/access": init => {
      signed = JSON.parse(String(init?.body)).token === "test-token";
      return signed ? { body: { signed_in: true } } : refused;
    },
  });
  renderLayout();
  const field = await screen.findByLabelText("Access token");
  await userEvent.type(field, "wrong{Enter}");
  expect(await screen.findByRole("alert")).toHaveTextContent("Enter your token");
  await userEvent.clear(field);
  await userEvent.type(field, "test-token{Enter}");
  expect(await screen.findByText("Datasets page")).toBeVisible();
  expect(await screen.findByText("learning-machine")).toBeVisible();
  expect(screen.getByText("Network mode")).toBeVisible();
});

it("ignores an old sign-in refusal that arrives after the new session starts", async () => {
  const { api } = await import("../api/client");
  const { requireAccess } = await import("../api/accessSession");
  let finish!: (res: Response) => void;
  fakeEventSource();
  fakeFetch({
    "/api/old-request": () => new Promise<Response>(resolve => { finish = resolve; }),
    "/api/system": { body: system }, "/api/runs": { body: [] },
  });
  const pending = api.get("/api/old-request").catch(() => undefined);
  requireAccess(true);
  requireAccess(false);
  finish(new Response(JSON.stringify({ error: { code: "access_required", message: "Old refusal" } }), { status: 401 }));
  await pending;
  renderLayout();
  try { expect(await screen.findByText("Datasets page")).toBeVisible(); }
  finally { requireAccess(false); }
});

it("returns to a protected deep link after re-signing in when the event stream closes", async () => {
  const { default: userEvent } = await import("@testing-library/user-event");
  const { requireAccess } = await import("../api/accessSession");
  fakeEventSource();
  let signed = true;
  const refused = { status: 401, body: { error: { code: "access_required", message: "Enter your token." } } };
  fakeFetch({
    "/api/system": () => signed ? { body: { ...system, network: true, machine: "learning-machine" } } : refused,
    "/api/runs": { body: [] },
    "POST /api/access": init => {
      signed = JSON.parse(String(init?.body)).token === "test-token";
      return signed ? { body: { signed_in: true } } : refused;
    },
  });
  renderLayout();
  try {
    expect(await screen.findByText("learning-machine")).toBeVisible();
    const original = eventSources[0]!;
    act(() => original.open());
    signed = false;
    act(() => original.fail());
    const field = await screen.findByLabelText("Access token");
    expect(original.closed).toBe(true);
    expect(screen.queryByText("Datasets page")).toBeNull();
    await userEvent.type(field, "test-token{Enter}");
    expect(await screen.findByText("Datasets page")).toBeVisible();
    expect(eventSources.filter(source => !source.closed)).toHaveLength(1);
  } finally {
    requireAccess(false);
  }
});
