import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { KindInfo, RunInfo, TimelineAttention, TimelineSurprise, TimelineVocabMap } from "../../api/types";
import { runsControls } from "../../content/controls/runs";
import { fakeEventSource, jsonResponse } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { RunsScreen } from "./RunsScreen";
import { FRAME_MS } from "./Scrubber";
import { snapshotAddress } from "./Timeline";
import { candidateName } from "./TimelineChances";
import { thin } from "./timelineHelpers";

const RUN = "abcdef123456";
const STEPS = Array.from({ length: 15 }, (_, index) => (index + 1) * 10); // 15 steps: a dozen, then three
const TOKENS = [
  { id: 1, text: "T" },
  { id: 2, text: "o" },
  { id: 3, text: " " },
  { id: 4, text: "b" },
];

function makeRun(steps: number[], extra: Partial<RunInfo> = {}): RunInfo {
  return {
    id: RUN,
    kind: "gpt",
    config: { dataset_id: "ds", tokeniser_id: "tk", n_layer: 2, n_head: 2, n_embd: 16, block_size: 32, steps: 500, checkpoint_interval: 500, snapshot_interval: 10, sample_prompt: "To b" },
    status: "finished",
    step: 500,
    total_steps: 500,
    error: null,
    created_at: "2026-11-28T10:00:00Z",
    checkpoints: steps.slice(-1),
    last_train_loss: 2,
    last_val_loss: 2.1,
    snapshots: steps.slice(0, -1),
    steps_available: steps,
    ...extra,
  };
}

const gpt = { id: "gpt", name: "Text generator (GPT)", capabilities: ["generate"], explore_panels: [], abilities: ["timeline"], settings: { presets: {}, fields: [] } } as unknown as KindInfo;

/** Each step's numbers, worked out from the step so a test can tell which step a view shows. */
const entropyAt = (step: number) => step / 100;
const meanAt = (step: number) => 4 - step / 100;
const fitAt = (step: number) => (step === 150 ? 0 : 1 / step);

interface Server {
  runReads: number;
  snippets: { name: string; body: Record<string, unknown> }[];
  attention: { body: Record<string, unknown> }[];
  map: URLSearchParams[];
  surprise: { body: Record<string, unknown> }[];
  chances?: { body: Record<string, unknown> }[];
}

interface Options {
  run?: RunInfo | (() => RunInfo);
  kinds?: KindInfo[];
  /** Steps the server reports missing when asked for them. */
  gone?: number[];
  /** The timeline's steps as each answer gives them (`asked`: the steps the request named, null for none). */
  covered?: (asked: number[] | null) => number[];
  /** Refuse map requests naming a reference step with `bad_reference_step`, as the server does once that step's file is gone. */
  referenceGone?: () => boolean;
  /** Holds every timeline answer until the promise resolves. */
  hold?: Promise<void>;
  /** Holds the answers to requests after each view's first. */
  holdLater?: Promise<void>;
  /** Holds responses for the second attention head. */
  holdHead?: Promise<void>;
  /** Holds the run response while the person is reading updated steps. */
  holdRunRefresh?: Promise<void>;
  /** Answer the first attention request with this error. */
  attentionError?: { status: number; code: string; message: string };
  /** Answer the first map request with this error. */
  mapError?: { status: number; code: string; message: string };
}

function fakeServer({ run = makeRun(STEPS), kinds = [gpt], gone = [], covered = () => STEPS, hold, holdLater, holdHead, holdRunRefresh, attentionError, mapError, referenceGone }: Options = {}): Server {
  const seen: Server = { runReads: 0, attention: [], map: [], surprise: [], snippets: [] };
  const currentRun = () => typeof run === "function" ? run() : run;
  const answer = (steps: number[] | null) => {
    const all = covered(steps);
    const wanted = steps ?? all.slice(0, 12);
    return { steps: wanted.filter((step) => !gone.includes(step)), all_steps: all, missing: wanted.filter((step) => gone.includes(step)), unreadable: [] };
  };
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(typeof input === "string" ? input : input instanceof URL ? input.href : input.url, "http://lab");
      const method = (init?.method ?? "GET").toUpperCase();
      const path = url.pathname;
      const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : {};
      if (path.startsWith("/api/snippets/") && method === "POST") {
        const name = path.slice("/api/snippets/".length);
        seen.snippets.push({ name, body });
        return jsonResponse(200, { name, code: "print(1)", expects: "The selected frame's numbers." });
      }
      if (path === `/api/runs/${RUN}`) {
        seen.runReads++;
        if (seen.runReads > 1) await holdRunRefresh;
        return jsonResponse(200, currentRun());
      }
      if (path === "/api/kinds") return jsonResponse(200, kinds);
      if (path === "/api/datasets/ds") return jsonResponse(200, { id: "ds", preview: "To be or not" });
      if (path === `/api/runs/${RUN}/losses`) {
        return jsonResponse(200, { steps: [], evals: [100, 500].map((step) => ({ step, train_loss: 2, val_loss: 2, sample: `sample at ${step}` })), tokens_per_step: 1 });
      }
      if (path.startsWith("/api/source/")) return jsonResponse(200, { name: "x", file: "server/modellab/model/gpt.py", start_line: 1, code: "x = 1" });
      if (path === `/api/runs/${RUN}/timeline/attention` && method === "POST") {
        seen.attention.push({ body });
        await hold;
        if (seen.attention.length > 1) await holdLater;
        if (body.head === 1) await holdHead;
        if (attentionError && seen.attention.length === 1) return jsonResponse(attentionError.status, { error: { ...attentionError, hint: "Choose another." } });
        const steps = answer((body.steps as number[] | null) ?? null);
        const position = typeof body.position === "number" ? body.position : TOKENS.length - 1;
        const visible = currentRun().config.use_causal_mask === false ? TOKENS.length : position + 1;
        const reply: TimelineAttention = {
          ...steps,
          tokens: TOKENS,
          position,
          truncated: false,
          unknown: [],
          layer: body.layer as number,
          head: body.head as number,
          rows: steps.steps.map(() => TOKENS.map((_, index) => (index < visible ? 1 / visible : 0))),
          entropy: steps.steps.map(entropyAt),
          uniform_entropy: Math.log(visible),
          visible_positions: visible,
        };
        return jsonResponse(200, reply);
      }
      if (path === `/api/runs/${RUN}/timeline/vocab-map`) {
        seen.map.push(url.searchParams);
        await hold;
        if (mapError && seen.map.length === 1) return jsonResponse(mapError.status, { error: { ...mapError, hint: "Try reading the map again." } });
        if (seen.map.length > 1) await holdLater;
        if (url.searchParams.has("reference_step") && referenceGone?.()) {
          return jsonResponse(400, { error: { code: "bad_reference_step", message: "The run has no saved step 150 to turn the map's frames to match.", hint: null } });
        }
        const asked = url.searchParams.getAll("steps").map(Number);
        const steps = answer(asked.length > 0 ? asked : null);
        const reply: TimelineVocabMap = {
          ...steps,
          frames: steps.steps.map((step) => [0, 1, 2, 3, 4].map((id) => ({ id, x: id * step, y: -id }))),
          explained: steps.steps.map(() => 0.5),
          fit: steps.steps.map(fitAt),
          tokens: [0, 1, 2, 3, 4].map((id) => ({ id, text: String(id) })),
          shown: 5,
          of: 5,
          chosen_by: "all",
          reference_step: Number(url.searchParams.get("reference_step") ?? steps.all_steps.at(-1)),
        };
        return jsonResponse(200, reply);
      }
      if (path === `/api/runs/${RUN}/timeline/surprise` && method === "POST") {
        seen.surprise.push({ body });
        await hold;
        if (seen.surprise.length > 1) await holdLater;
        const steps = answer((body.steps as number[] | null) ?? null);
        const reply: TimelineSurprise = {
          ...steps,
          tokens: TOKENS,
          unknown: [],
          uniform_loss: Math.log(5),
          mean_loss: steps.steps.map(meanAt),
          losses: steps.steps.map((step) => [null, meanAt(step), meanAt(step), meanAt(step)]),
        };
        return jsonResponse(200, reply);
      }
      if (path === `/api/runs/${RUN}/timeline/chances` && method === "POST") {
        (seen.chances ??= []).push({ body });
        const steps = answer((body.steps as number[] | null) ?? null);
        if (steps.steps.length === 0) {
          // As the server does when none of the steps asked for could be opened.
          return jsonResponse(404, { error: { code: "checkpoint_not_found", message: `None of the steps asked for (${steps.missing.join(", ")}) could be opened.`, hint: null } });
        }
        const candidates = (body.candidates as number[] | null | undefined) ?? [3, 1];
        return jsonResponse(200, {
          ...steps, tokens: TOKENS, position: TOKENS.length - 1, truncated: false, unknown: [], candidates,
          candidate_tokens: candidates.map((id) => ({ id, text: id === 1 ? " " : `t${id}` })),
          chances: steps.steps.map((step) => [step / 1000, 0.1]), others: steps.steps.map((step) => 0.9 - step / 1000),
        });
      }
      return jsonResponse(404, { error: { code: "not_in_test", message: `No fake for ${method} ${path}`, hint: null } });
    }),
  );
  return seen;
}

/** The screen inside a main area that takes focus, as the app's layout has (its skip link focuses it). */
function renderAt(path = `/runs/${RUN}/timeline`) {
  return renderWithApp(
    <main id="main" tabIndex={-1}>
      <Routes>
        <Route path="/runs/*" element={<RunsScreen />} />
      </Routes>
    </main>,
    { path },
  );
}

/** The step the scrubber shows, as it reads it out. */
function shownStep(): string {
  return screen.getByRole("slider", { name: "Step" }).getAttribute("aria-valuetext") ?? "";
}

async function loaded() {
  await waitFor(() => expect(screen.queryByText(/Read \d+ of \d+ steps/)).not.toBeInTheDocument());
  await waitFor(() => expect(shownStep()).toMatch(/of 15/));
}

beforeEach(() => fakeEventSource());
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("Timeline", () => {
  it("follows the same candidate IDs' chances across the steps only when asked, chosen at the last step", async () => {
    const seen = fakeServer();
    renderAt();
    await loaded();
    expect(seen.chances).toBeUndefined();
    const panel = within(screen.getByRole("region", { name: "Next-token chances" }));
    await userEvent.click(panel.getByRole("button", { name: "Follow the next-token chances" }));
    await waitFor(() => expect(seen.chances?.length).toBe(3));
    const ids = TOKENS.map((token) => token.id);
    expect(seen.chances?.[0]?.body).toEqual({ text: expect.any(String), position: null, steps: [150] });
    expect(seen.chances?.[1]?.body).toEqual({ ids, position: TOKENS.length - 1, candidates: [3, 1], steps: STEPS.slice(0, 12) });
    expect(seen.chances?.[2]?.body).toMatchObject({ candidates: [3, 1], steps: STEPS.slice(12) });
    fireEvent.change(screen.getByRole("slider", { name: "Step" }), { target: { value: "14" } });
    const table = await panel.findByRole("table", { name: "Step 150" });
    expect(within(table).getByRole("row", { name: /"t3" 3 15\.0%/ })).toBeInTheDocument();
    expect(within(table).getByRole("row", { name: /Every other token 75\.0%/ })).toBeInTheDocument();
    expect(within(table).getByRole("row", { name: /^space 1 10\.0%/ })).toBeInTheDocument();
    expectEveryControlExplained();
  });

  it("chooses the candidates at the latest step that opens when the last ones cannot be read", async () => {
    const seen = fakeServer({ gone: [150, 140] });
    renderAt();
    await waitFor(() => expect(shownStep()).toMatch(/of 13/)); // the two gone steps have no frames
    const panel = within(screen.getByRole("region", { name: "Next-token chances" }));
    await userEvent.click(panel.getByRole("button", { name: "Follow the next-token chances" }));
    expect(await panel.findByText(/the five tokens likeliest at step 130/)).toBeInTheDocument();
    expect(panel.getByText(/Steps 140 and 150 could not be opened/)).toBeInTheDocument();
    expect(panel.queryByRole("alert")).not.toBeInTheDocument();
    expect(seen.chances?.slice(0, 3).map(({ body }) => body.steps)).toEqual([[150], [140], [130]]);
    expect(seen.chances?.[3]?.body).toMatchObject({ candidates: [3, 1], steps: STEPS.slice(0, 12) });
  });

  it("reads the open next-token chances again too when the timeline is read again with the same steps", async () => {
    const seen = fakeServer({ gone: [140] });
    renderAt();
    await waitFor(() => expect(shownStep()).toMatch(/of 14/));
    const panel = within(screen.getByRole("region", { name: "Next-token chances" }));
    await userEvent.click(panel.getByRole("button", { name: "Follow the next-token chances" }));
    expect(await panel.findByText(/the five tokens likeliest at step 150/)).toBeInTheDocument();
    await waitFor(() => expect(seen.chances).toHaveLength(3));
    await userEvent.click(screen.getByRole("button", { name: "Read the timeline again" }));
    await waitFor(() => expect(seen.chances).toHaveLength(6));
    expect(await panel.findByText(/the five tokens likeliest at step 150/)).toBeInTheDocument();
    expect(panel.queryByText("Reading the chances at each step")).not.toBeInTheDocument();
    expect(runsControls["runs.timeline.read_again"].does).toMatch(/the surprise and, once you follow them, the next-token chances/);
  });

  it("says in the step's help that it moves the next-token chances too", () => {
    expect(runsControls["runs.timeline.step"].short).toMatch(/the next-token chances/);
    expect(runsControls["runs.timeline.chances"].does).toMatch(/if it cannot be opened, the latest step before it that can/);
  });

  it("names a candidate as every other screen names a token, the unknown token included", () => {
    expect(candidateName({ id: 0, text: "\uFFFD" })).toBe("unknown token");
    expect(candidateName({ id: 4, text: "\n" })).toBe("line break");
    expect(candidateName({ id: 9, text: "a" })).toBe('"a"');
  });


  it("reproduces the chosen attention and surprise frames with their tokens", async () => {
    const seen = fakeServer();
    renderAt();
    await loaded();
    const attention = within(screen.getByRole("region", { name: "Attention" }));
    fireEvent.change(attention.getByRole("combobox", { name: "Head" }), { target: { value: "1" } });
    await userEvent.click(within(await attention.findByRole("listbox")).getAllByRole("option")[1] as HTMLElement);
    fireEvent.change(screen.getByRole("slider", { name: "Step" }), { target: { value: "14" } });
    expect(seen.snippets).toEqual([]);
    const map = within(screen.getByRole("region", { name: "The vocabulary map" }));
    await userEvent.click(await map.findByRole("button", { name: "Reproduce this in Python" }));
    const sample = within(screen.getByRole("region", { name: "The sample" }));
    const sampleToggle = sample.getByRole("button", { name: "Reproduce this in Python" });
    sampleToggle.focus();
    await userEvent.keyboard("{Enter}");
    expect(sampleToggle).toHaveFocus();
    await waitFor(() => expect(seen.snippets).toContainEqual({ name: "saved_sample", body: { run_id: RUN, step: 100 } }));
    await userEvent.click(await attention.findByRole("button", { name: "Reproduce this in Python" }));
    const ids = TOKENS.map((token) => token.id);
    await waitFor(() => expect(seen.snippets).toContainEqual({
      name: "timeline", body: { run_id: RUN, step: 150, steps: [150], ids, layer: 0, head: 1, position: 1 },
    }));
    const surprise = within(screen.getByRole("region", { name: "Surprise" }));
    await userEvent.click(surprise.getByRole("button", { name: "Reproduce this in Python" }));
    await waitFor(() => expect(seen.snippets).toContainEqual({ name: "surprise", body: { run_id: RUN, step: 150, ids } }));
    fireEvent.change(screen.getByRole("slider", { name: "Step" }), { target: { value: "12" } });
    await waitFor(() => expect(seen.snippets).toContainEqual({ name: "surprise", body: { run_id: RUN, step: 130, ids } }));
    await waitFor(() => expect(seen.snippets).toContainEqual({
      name: "timeline_map", body: { run_id: RUN, step: 130, reference_step: 150 },
    }));
  });

  it("reads each view a dozen steps at a time, then the rest with the first answer's tokens and reference", async () => {
    const seen = fakeServer();
    renderAt();
    await loaded();
    expect(seen.attention.map((one) => one.body.steps)).toEqual([STEPS.slice(0, 12), [130, 140, 150]]);
    expect(seen.attention[0]?.body).toMatchObject({ text: "To b", position: null, layer: 0, head: 0 });
    // Later requests send the token ids the first answer read, and the token it chose.
    expect(seen.attention[1]?.body).toMatchObject({ ids: [1, 2, 3, 4], position: 3 });
    expect(seen.map.map((params) => params.getAll("steps").map(Number))).toEqual([STEPS.slice(0, 12), [130, 140, 150]]);
    expect(seen.map[0]?.has("reference_step")).toBe(false);
    expect(seen.map[1]?.get("reference_step")).toBe("150");
    expect(seen.surprise[0]?.body).toMatchObject({ text: "To be or not", steps: STEPS.slice(0, 12) });
    expect(seen.surprise[1]?.body).toMatchObject({ ids: [1, 2, 3, 4], steps: [130, 140, 150] });
  });

  it("shows how many steps have arrived, and lets the scrubber move through them meanwhile", async () => {
    let release = () => undefined as void;
    const hold = new Promise<void>((resolve) => {
      release = resolve;
    });
    fakeServer({ hold });
    renderAt();
    expect(await screen.findByText(/Reading the map at each step/)).toBeInTheDocument();
    act(() => release());
    await waitFor(() => expect(shownStep()).toMatch(/of (12|15)/));
    await userEvent.click(screen.getByRole("button", { name: "Next step" }));
    expect(shownStep()).toBe("Step 20, 2 of 15");
  });

  it("counts the steps read while the rest are on their way", async () => {
    let release = () => undefined as void;
    const holdLater = new Promise<void>((resolve) => {
      release = resolve;
    });
    fakeServer({ holdLater });
    renderAt();
    expect(await screen.findByText("Read 12 of 15 steps; move through those here while the rest arrive.")).toBeInTheDocument();
    expect(shownStep()).toBe("Step 10, 1 of 12");
    act(() => release());
    await waitFor(() => expect(screen.queryByText(/Read \d+ of 15 steps/)).not.toBeInTheDocument());
    expect(shownStep()).toBe("Step 10, 1 of 15");
  });

  it("explains why a view is still loading when the scrubber already has every step", async () => {
    let release = () => undefined as void;
    const holdHead = new Promise<void>((resolve) => { release = resolve; });
    fakeServer({ holdHead });
    renderAt();
    await loaded();
    fireEvent.change(screen.getByRole("combobox", { name: "Head" }), { target: { value: "1" } });
    const waiting = "All 15 steps are on the scrubber. Waiting for the remaining views.";
    expect(await screen.findByText(waiting)).toBeVisible();
    act(() => release());
    await waitFor(() => expect(screen.queryByText(waiting)).not.toBeInTheDocument());
  });

  it("keeps a missing step out of the ready count while another view loads", async () => {
    fakeServer({ gone: [140], holdHead: new Promise<void>(() => undefined) });
    renderAt();
    await waitFor(() => expect(shownStep()).toMatch(/of 14/));
    fireEvent.change(screen.getByRole("combobox", { name: "Head" }), { target: { value: "1" } });
    expect(await screen.findByText("14 steps are on the scrubber. Waiting for the remaining views.")).toBeVisible();
  });

  it.each([true, false])("uses the measured weights and uniform reference when the causal mask is %s", async (masked) => {
    const run = makeRun(STEPS);
    fakeServer({ run: { ...run, config: { ...run.config, use_causal_mask: masked } } });
    renderAt();
    await loaded();
    const region = within(screen.getByRole("region", { name: "Attention" }));
    const strip = region.getByRole("listbox", { name: /whose attention to follow/ });
    await userEvent.click(within(strip).getAllByRole("option")[0] as HTMLElement);
    const visible = masked ? 1 : TOKENS.length;
    await waitFor(() => expect(region.getByText(/looks most at/)).toHaveTextContent(`token 0`)); // positions count from 0 (DESIGN.md)
    expect(region.getByText(/looks most at/)).toHaveTextContent(`spread evenly over all ${visible} is ${Math.log(visible).toFixed(2)}`);
    const current = region.getByRole("listbox", { name: /whose attention to follow/ });
    for (const [i, token] of within(current).getAllByRole("option").entries()) {
      const tip = document.getElementById(token.getAttribute("aria-describedby") ?? "");
      expect(tip).toHaveTextContent(i < visible ? `${(100 / visible).toFixed(1)}% of the attention` : "cannot look here");
    }
    const grid = region.getByRole("group", { name: /Attention from token 0 at every step read/ });
    expect(grid).toHaveAccessibleName(new RegExp(`by ${visible};`));
  });

  it("shows each view's frame for the step on the scrubber", async () => {
    fakeServer();
    renderAt();
    await loaded();
    const figures = () => screen.getAllByText((_, element) => element?.classList.contains("timeline__figures") ?? false).map((element) => element.textContent);
    expect(figures().join(" ")).toContain("Entropy 0.10 nats");
    expect(figures().join(" ")).toContain("mean surprise 3.90 nats");
    expect(figures().join(" ")).toContain("fit to step 150 0.10");
    expectEveryControlExplained();
    fireEvent.change(screen.getByRole("slider", { name: "Step" }), { target: { value: "4" } });
    expect(shownStep()).toBe("Step 50, 5 of 15");
    expect(figures().join(" ")).toContain("Entropy 0.50 nats");
    expect(figures().join(" ")).toContain("mean surprise 3.50 nats");
    expect(figures().join(" ")).toContain("fit to step 150 0.02");
    // The sample of the evaluation nearest step 50 is step 100's.
    expect(screen.getByText("sample at 100")).toBeInTheDocument();
    // The table holds every step's figures.
    const table = screen.getByRole("table");
    const row = within(table).getByRole("button", { name: "Show step 150" }).closest("tr") as HTMLElement;
    expect(within(row).getAllByRole("cell").map((cell) => cell.textContent)).toEqual(["2.50", "1.50", "0.00", "50.0%"]);
  });

  it("steps with the arrow keys anywhere but in a box, and plays on a timer to the end", async () => {
    fakeServer();
    renderAt();
    await loaded();
    fireEvent.keyDown(document.body, { key: "ArrowRight" });
    expect(shownStep()).toBe("Step 20, 2 of 15");
    fireEvent.keyDown(screen.getByRole("textbox", { name: "Prompt" }), { key: "ArrowRight" });
    expect(shownStep()).toBe("Step 20, 2 of 15");
    fireEvent.keyDown(document.body, { key: "End" });
    expect(shownStep()).toBe("Step 150, 15 of 15");

    vi.useFakeTimers();
    fireEvent.keyDown(document.body, { key: "Home" });
    fireEvent.click(screen.getByRole("button", { name: "Play" }));
    act(() => vi.advanceTimersByTime(FRAME_MS));
    expect(shownStep()).toBe("Step 20, 2 of 15");
    act(() => vi.advanceTimersByTime(FRAME_MS));
    expect(shownStep()).toBe("Step 30, 3 of 15");
    // Faster: half the time a step.
    fireEvent.change(screen.getByRole("combobox", { name: "Speed" }), { target: { value: "2" } });
    act(() => vi.advanceTimersByTime(FRAME_MS / 2));
    expect(shownStep()).toBe("Step 40, 4 of 15");
    fireEvent.click(screen.getByRole("button", { name: "Pause" }));
    act(() => vi.advanceTimersByTime(FRAME_MS * 4));
    expect(shownStep()).toBe("Step 40, 4 of 15");
    fireEvent.keyDown(document.body, { key: "End" });
    fireEvent.click(screen.getByRole("button", { name: "Play" }));
    // From the last step, Play starts again from the first, and stops at the end.
    expect(shownStep()).toBe("Step 10, 1 of 15");
    // Each step is a timer of its own, set once the step before is shown.
    for (let tick = 0; tick < 20; tick++) act(() => vi.advanceTimersByTime(FRAME_MS / 2));
    expect(shownStep()).toBe("Step 150, 15 of 15");
    expect(screen.getByRole("button", { name: "Play" })).toBeInTheDocument();
  });

  it("asks for the attention again for another head, and for another token", async () => {
    const seen = fakeServer();
    renderAt();
    await loaded();
    fireEvent.change(screen.getByRole("combobox", { name: "Head" }), { target: { value: "1" } });
    await waitFor(() => expect(seen.attention.at(-1)?.body).toMatchObject({ layer: 0, head: 1, steps: [130, 140, 150] }));
    expect(seen.attention.at(-2)?.body).toMatchObject({ head: 1, steps: STEPS.slice(0, 12) });
    fireEvent.change(screen.getByRole("combobox", { name: "Layer" }), { target: { value: "1" } });
    await waitFor(() => expect(seen.attention.at(-1)?.body).toMatchObject({ layer: 1, head: 1, steps: [130, 140, 150] }));
    // Choosing a token sends the prompt's ids with it.
    await userEvent.click(within(await screen.findByRole("listbox", { name: /choose the token/ })).getAllByRole("option")[1] as HTMLElement);
    await waitFor(() => expect(seen.attention.at(-2)?.body).toMatchObject({ ids: [1, 2, 3, 4], position: 1, steps: STEPS.slice(0, 12) }));
    // The map and surprise were read once only.
    expect(seen.map).toHaveLength(2);
    expect(seen.surprise).toHaveLength(2);
  });

  it("lists a step whose file had gone, and passes over it", async () => {
    fakeServer({ gone: [140] });
    renderAt();
    await waitFor(() => expect(shownStep()).toMatch(/of 14/));
    expect(screen.getByText(/step 140 could not be opened/)).toBeInTheDocument();
    fireEvent.keyDown(document.body, { key: "End" });
    fireEvent.keyDown(document.body, { key: "ArrowLeft" });
    expect(shownStep()).toBe("Step 130, 13 of 14");
  });

  it("keeps its steps while the run saves more, and reads the new ones when asked", async () => {
    // The second batch sees a new save before the run's live list has caught up.
    let listed = STEPS;
    const seen = fakeServer({ run: () => makeRun(listed), covered: (asked) => asked?.includes(130) ? [...STEPS, 160] : listed });
    renderAt();
    await loaded();
    const notice = screen.getByText(/The new list includes 1 step outside this timeline/);
    expect(notice).not.toHaveTextContent("more than 60 saves");
    listed = [...STEPS, 160];
    await userEvent.click(screen.getByRole("button", { name: "Read the new steps" }));
    await waitFor(() => expect(shownStep()).toMatch(/of 16/));
    // Still turned to match the first answer's reference.
    expect(seen.map.at(-1)?.toString()).toContain("reference_step=150");
    expect(seen.map.at(-1)?.getAll("steps")).toEqual(["160"]);
    expect(screen.getByText(/Every frame is turned/)).not.toHaveTextContent("150, the last");
    expect(screen.queryByText(/more than 60 saves/)).not.toBeInTheDocument();
  });

  it("uses one list for all views when added snapshots would change thinning, even after head and token changes", async () => {
    const initial = Array.from({ length: 65 }, (_, index) => index + 1);
    const newer = Array.from({ length: 78 }, (_, index) => index + 1);
    let listed = initial;
    const seen = fakeServer({ run: () => makeRun(listed), covered: () => thin(listed) });
    renderAt();
    await waitFor(() => expect(shownStep()).toMatch(/of 60/));
    listed = newer;
    fireEvent.change(screen.getByRole("combobox", { name: "Head" }), { target: { value: "1" } });
    await waitFor(() => expect(seen.attention.filter(({ body }) => body.head === 1)).toHaveLength(5));
    const asks = (where: (body: Record<string, unknown>) => boolean) => seen.attention.filter(({ body }) => where(body)).flatMap(({ body }) => body.steps);
    expect(asks((body) => body.head === 1)).toEqual(thin(initial));
    const strip = screen.getByRole("listbox", { name: /choose the token/ });
    await userEvent.click(within(strip).getAllByRole("option")[1]!);
    await waitFor(() => expect(seen.attention.filter(({ body }) => body.position === 1)).toHaveLength(5));
    expect(asks((body) => body.position === 1)).toEqual(thin(initial));
    expect(shownStep()).toMatch(/of 60/);
    await userEvent.click(await screen.findByRole("button", { name: "Read the new steps" }));
    const table = screen.getByRole("table");
    await waitFor(() => {
      const row = within(table).getByRole("button", { name: "Show step 78" }).closest("tr")!;
      expect(within(row).getAllByRole("cell").map((cell) => cell.textContent)).toEqual(["3.22", "0.78", "0.01", "50.0%"]);
    });
    expect(shownStep()).toMatch(/of 60/);
  });

  it("clears the old missing-step notice when the person adopts the newly listed steps", async () => {
    const gone = [140];
    let listed = STEPS;
    fakeServer({ run: () => makeRun(listed), gone, covered: () => listed });
    renderAt();
    expect(await screen.findByText(/step 140 could not be opened/)).toBeVisible();
    listed = STEPS.filter((step) => step !== 140).concat(160);
    fireEvent.change(screen.getByRole("combobox", { name: "Head" }), { target: { value: "1" } });
    await userEvent.click(await screen.findByRole("button", { name: "Read the new steps" }));
    await waitFor(() => expect(screen.queryByText(/step 140 could not be opened/)).not.toBeInTheDocument());
    expect(await screen.findByRole("button", { name: "Show step 160" })).toBeVisible();
  });

  it.each([
    { removed: 140, action: "Read the timeline again" },
    { removed: 150, action: "Read the timeline again" },
    { removed: 150, action: "Read the updated steps" },
  ])("rereads the authoritative list after removing step $removed and choosing $action", async ({ removed, action }) => {
    let listed = STEPS;
    const gone: number[] = [];
    const seen = fakeServer({ run: () => makeRun(listed), gone, covered: () => listed });
    renderAt();
    await loaded();
    listed = STEPS.filter((step) => step !== removed);
    gone.push(removed);
    fireEvent.change(screen.getByRole("combobox", { name: "Head" }), { target: { value: "1" } });
    const notice = `step ${removed} could not be opened`;
    expect(await screen.findByText(new RegExp(notice))).toBeVisible();
    expect(screen.getByRole("button", { name: "Read the updated steps" })).toBeInTheDocument();
    expect(seen.runReads).toBe(1);
    await userEvent.click(screen.getByRole("button", { name: action }));
    await waitFor(() => expect(shownStep()).toMatch(/of 14/));
    expect(seen.runReads).toBe(2);
    expect(screen.queryByText(new RegExp(notice))).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: `Show step ${removed}` })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Read the updated steps" })).not.toBeInTheDocument();
    await waitFor(() => expect(seen.map.slice(-2).flatMap((params) => params.getAll("steps").map(Number))).toEqual(listed));
    expect(seen.map.at(-1)?.get("reference_step")).toBe(String(listed.at(-1)));
  });

  it("rereads a missing frame that returns before reading the updated steps", async () => {
    let listed = STEPS;
    const gone: number[] = [];
    let release = () => undefined as void;
    const holdLater = new Promise<void>((resolve) => { release = resolve; });
    const seen = fakeServer({ run: () => makeRun(listed), gone, covered: () => listed, holdLater });
    renderAt();
    await waitFor(() => {
      expect(seen.attention).toHaveLength(2);
      expect(seen.map).toHaveLength(2);
      expect(seen.surprise).toHaveLength(2);
    });
    listed = STEPS.filter((step) => step !== 140);
    gone.push(140);
    act(() => release());
    const missing = /step 140 could not be opened/;
    expect(await screen.findByText(missing)).toBeVisible();
    const refresh = screen.getByRole("button", { name: "Read the updated steps" });
    const table = screen.getByRole("table");
    await waitFor(() => expect(shownStep()).toMatch(/of 14/));
    expect(within(table).queryByRole("button", { name: "Show step 140" })).not.toBeInTheDocument();

    listed = STEPS;
    gone.length = 0;
    await userEvent.click(refresh);
    expect(seen.runReads).toBe(2);
    await waitFor(() => {
      const row = within(table).getByRole("button", { name: "Show step 140" }).closest("tr")!;
      expect(within(row).getAllByRole("cell").map((cell) => cell.textContent)).toEqual(["2.60", "1.40", "0.01", "50.0%"]);
    });
    expect(shownStep()).toMatch(/of 15/);
    expect(screen.queryByText(missing)).not.toBeInTheDocument();
    expect(screen.queryByText(/The available steps have changed/)).not.toBeInTheDocument();
    expect(seen.attention.at(-1)?.body.steps).toEqual([140]);
    expect(seen.map.at(-1)?.getAll("steps")).toEqual(["140"]);
    expect(seen.surprise.at(-1)?.body.steps).toEqual([140]);
  });

  it("finishes reading a head chosen while the run's step list is being refreshed", async () => {
    const gone = [140];
    let releaseRun = () => undefined as void;
    let releaseHead = () => undefined as void;
    const holdRunRefresh = new Promise<void>((resolve) => { releaseRun = resolve; });
    const holdHead = new Promise<void>((resolve) => { releaseHead = resolve; });
    const seen = fakeServer({ gone, covered: () => STEPS.filter((step) => !gone.includes(step)), holdRunRefresh, holdHead });
    renderAt();
    const refresh = await screen.findByRole("button", { name: "Read the updated steps" });
    await waitFor(() => expect(shownStep()).toMatch(/of 14/));
    await userEvent.click(refresh);
    expect(seen.runReads).toBe(2);
    const attention = within(screen.getByRole("region", { name: "Attention" }));
    fireEvent.change(attention.getByRole("combobox", { name: "Head" }), { target: { value: "1" } });
    const headRequests = () => seen.attention.filter(({ body }) => body.head === 1).map(({ body }) => body.steps);
    await waitFor(() => expect(headRequests()).toEqual([STEPS.slice(0, 12)]));
    expect(attention.getByText(/Reading the head's attention/)).toBeVisible();

    gone.length = 0;
    act(() => releaseRun());
    await waitFor(() => expect(seen.map.at(-1)?.getAll("steps")).toEqual(["140"]));
    act(() => releaseHead());
    await waitFor(() => expect(headRequests()).toEqual([STEPS.slice(0, 12), [130, 140, 150]]));
    const table = screen.getByRole("table");
    await waitFor(() => {
      const row = within(table).getByRole("button", { name: "Show step 140" }).closest("tr")!;
      expect(within(row).getAllByRole("cell")[1]).toHaveTextContent("1.40");
    });
    expect(attention.queryByText(/Reading the head's attention/)).not.toBeInTheDocument();
  });

  it.each([
    { status: 400, code: "bad_reference_step", message: "The map could not find the requested reference." },
    { status: 404, code: "timeline_reference_unavailable", message: "The last five saved steps could not be opened as a reference." },
    { status: 503, code: "checkpoint_read_failed", message: "The server could not read from the disk." },
  ])("preserves a first-request $code error without assuming a previous reference or missing frames", async (mapError) => {
    fakeServer({ mapError });
    renderAt();
    const map = await screen.findByRole("region", { name: "The vocabulary map" });
    expect(await within(map).findByRole("alert")).toHaveTextContent(mapError.message);
    expect(within(map).getByRole("button", { name: "Try again" })).toBeVisible();
    expect(screen.queryByText(/is no longer saved|files were removed|file was removed/)).not.toBeInTheDocument();
  });

  it("says when the map's reference step has gone, and reads the map again with a new reference", async () => {
    let gone = true;
    const seen = fakeServer({ referenceGone: () => gone });
    renderAt();
    expect(await screen.findByText(/The frames read so far still use reference step 150/)).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("The run has no saved step 150");
    expect(screen.queryByText(/Each view shows the steps it could open/)).not.toBeInTheDocument();
    gone = false;
    await userEvent.click(screen.getByRole("button", { name: "Read the map again with a new reference" }));
    await waitFor(() => expect(seen.map.at(-1)?.toString()).toBe("steps=130&steps=140&steps=150&reference_step=150"));
    expect(seen.map.filter((params) => !params.has("reference_step"))).toHaveLength(2);
  });

  it("takes the step keys with a button or the main area focused, and leaves them to boxes and the slider", async () => {
    fakeServer();
    renderAt();
    await loaded();
    const play = screen.getByRole("button", { name: "Play" });
    play.focus();
    fireEvent.keyDown(play, { key: "ArrowRight" });
    expect(shownStep()).toBe("Step 20, 2 of 15");
    const main = screen.getByRole("main");
    main.focus();
    fireEvent.keyDown(main, { key: "End" });
    expect(shownStep()).toBe("Step 150, 15 of 15");
    fireEvent.keyDown(main, { key: "Home" });
    fireEvent.keyDown(main, { key: " " });
    expect(screen.getByRole("button", { name: "Pause" })).toBeInTheDocument();
    fireEvent.keyDown(main, { key: " " });
    expect(screen.getByRole("button", { name: "Play" })).toBeInTheDocument();
    // Space on a button presses the button, not the scrubber's play.
    fireEvent.keyDown(screen.getByRole("button", { name: "Next step" }), { key: " " });
    expect(screen.getByRole("button", { name: "Play" })).toBeInTheDocument();
    // The slider and the prompt box keep their keys.
    fireEvent.keyDown(screen.getByRole("slider", { name: "Step" }), { key: "ArrowRight" });
    fireEvent.keyDown(screen.getByRole("textbox", { name: "Prompt" }), { key: "ArrowRight" });
    expect(shownStep()).toBe("Step 10, 1 of 15");
    const nested = document.createElement("button");
    const owner = document.createElement("div");
    owner.dataset.ownArrows = "";
    owner.append(nested);
    main.append(owner);
    nested.focus();
    for (const key of ["ArrowRight", "End"]) fireEvent.keyDown(nested, { key });
    expect(shownStep()).toBe("Step 10, 1 of 15");
    owner.remove();
  });

  it("explains how to save more steps when a run has fewer than three, with the Train form filled in", async () => {
    fakeServer({ run: makeRun([500], { snapshots: [] }) });
    renderAt();
    expect(await screen.findByText("Too few saved steps to watch")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "TensorBoard" })).toBeInTheDocument();
    const link = screen.getByRole("link", { name: "Train again with a snapshot every 25 steps" });
    const address = new URL(link.getAttribute("href") ?? "", "http://lab");
    expect(address.pathname).toBe("/train");
    expect(address.searchParams.get("snapshot_interval")).toBe("25");
    expect(address.searchParams.get("n_layer")).toBe("2");
    expect(address.hash).toBe("#train-field-snapshot_interval");
    expect(screen.getByRole("link", { name: "How snapshots work" })).toHaveAttribute("href", "#explain-snapshots");
    expect(snapshotAddress(makeRun([500]))).toContain("snapshot_interval=25");
  });

  it("says so for a kind without the timeline", async () => {
    fakeServer({ kinds: [{ ...gpt, abilities: [] }] });
    renderAt();
    expect(await screen.findByText("Not for this kind of model")).toBeInTheDocument();
  });

  it("links an encoder Timeline address to evaluation without opening GPT analytics", async () => {
    const seen = fakeServer({ run: makeRun([0, 24], { kind: "embedding", checkpoints: [0, 24] }) });
    renderAt();
    expect(await screen.findByRole("link", { name: "Evaluate this encoder" }))
      .toHaveAttribute("href", `/embeddings/evaluate?run=${RUN}&step=24`);
    expect(seen.attention.concat(seen.surprise)).toHaveLength(0);
    expect(seen.map).toHaveLength(0);
    expect(vi.mocked(fetch).mock.calls.every(([input]) => !/\/losses$|\/api\/datasets\//.test(String(input)))).toBe(true);
  });

  it("shows the loading state, and an error with a way to try again", async () => {
    fakeServer({ attentionError: { status: 400, code: "bad_layer", message: "There is no layer 0." } });
    renderAt();
    expect(await screen.findByText(/Loading the run/)).toBeInTheDocument();
    expect(await screen.findByText("There is no layer 0.")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    await waitFor(() => expect(screen.queryByText("There is no layer 0.")).not.toBeInTheDocument());
  });
});
