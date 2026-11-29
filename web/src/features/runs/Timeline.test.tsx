import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { KindInfo, RunInfo, TimelineAttention, TimelineSurprise, TimelineVocabMap } from "../../api/types";
import { fakeEventSource, jsonResponse } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { RunsScreen } from "./RunsScreen";
import { FRAME_MS } from "./Scrubber";
import { snapshotAddress } from "./Timeline";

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
  snippets: { name: string; body: Record<string, unknown> }[];
  attention: { body: Record<string, unknown> }[];
  map: URLSearchParams[];
  surprise: { body: Record<string, unknown> }[];
}

interface Options {
  run?: RunInfo;
  kinds?: KindInfo[];
  /** Steps the server reports missing when asked for them. */
  gone?: number[];
  /** The timeline's steps as each answer gives them (`asked`: the steps the request named, null for none). */
  covered?: (asked: number[] | null) => number[];
  /** Refuse map requests naming a reference step with `bad_reference_step`, as the server does once that step's file is gone. */
  referenceGone?: () => boolean;
  /** Holds every timeline answer until the promise resolves. */
  hold?: Promise<void>;
  /** Holds the answers to requests for particular steps (all but each view's first). */
  holdLater?: Promise<void>;
  /** Answer the first attention request with this error. */
  attentionError?: { status: number; code: string; message: string };
}

function fakeServer({ run = makeRun(STEPS), kinds = [gpt], gone = [], covered = () => STEPS, hold, holdLater, attentionError, referenceGone }: Options = {}): Server {
  const seen: Server = { attention: [], map: [], surprise: [], snippets: [] };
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
      if (path === `/api/runs/${RUN}`) return jsonResponse(200, run);
      if (path === "/api/kinds") return jsonResponse(200, kinds);
      if (path === "/api/datasets/ds") return jsonResponse(200, { id: "ds", preview: "To be or not" });
      if (path === `/api/runs/${RUN}/losses`) {
        return jsonResponse(200, { steps: [], evals: [100, 500].map((step) => ({ step, train_loss: 2, val_loss: 2, sample: `sample at ${step}` })), tokens_per_step: 1 });
      }
      if (path.startsWith("/api/source/")) return jsonResponse(200, { name: "x", file: "server/modellab/model/gpt.py", start_line: 1, code: "x = 1" });
      if (path === `/api/runs/${RUN}/timeline/attention` && method === "POST") {
        seen.attention.push({ body });
        await hold;
        if (body.steps) await holdLater;
        if (attentionError && seen.attention.length === 1) return jsonResponse(attentionError.status, { error: { ...attentionError, hint: "Choose another." } });
        const steps = answer((body.steps as number[] | null) ?? null);
        const position = typeof body.position === "number" ? body.position : TOKENS.length - 1;
        const visible = run.config.use_causal_mask === false ? TOKENS.length : position + 1;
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
        if (url.searchParams.has("steps")) await holdLater;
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
          reference_step: Number(url.searchParams.get("reference_step") ?? 150),
        };
        return jsonResponse(200, reply);
      }
      if (path === `/api/runs/${RUN}/timeline/surprise` && method === "POST") {
        seen.surprise.push({ body });
        await hold;
        if (body.steps) await holdLater;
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
    expect(seen.attention.map((one) => one.body.steps)).toEqual([null, [130, 140, 150]]);
    expect(seen.attention[0]?.body).toMatchObject({ text: "To b", position: null, layer: 0, head: 0 });
    // Later requests send the token ids the first answer read, and the token it chose.
    expect(seen.attention[1]?.body).toMatchObject({ ids: [1, 2, 3, 4], position: 3 });
    expect(seen.map.map((params) => params.toString())).toEqual(["", "steps=130&steps=140&steps=150&reference_step=150"]);
    expect(seen.surprise[0]?.body).toMatchObject({ text: "To be or not", steps: null });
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

  it.each([true, false])("uses the measured weights and uniform reference when the causal mask is %s", async (masked) => {
    const run = makeRun(STEPS);
    fakeServer({ run: { ...run, config: { ...run.config, use_causal_mask: masked } } });
    renderAt();
    await loaded();
    const region = within(screen.getByRole("region", { name: "Attention" }));
    const strip = region.getByRole("listbox", { name: /whose attention to follow/ });
    await userEvent.click(within(strip).getAllByRole("option")[0] as HTMLElement);
    const visible = masked ? 1 : TOKENS.length;
    await waitFor(() => expect(region.getByText(/looks most at/)).toHaveTextContent(`token 1`));
    expect(region.getByText(/looks most at/)).toHaveTextContent(`spread evenly over all ${visible} is ${Math.log(visible).toFixed(2)}`);
    const current = region.getByRole("listbox", { name: /whose attention to follow/ });
    for (const [i, token] of within(current).getAllByRole("option").entries()) {
      const tip = document.getElementById(token.getAttribute("aria-describedby") ?? "");
      expect(tip).toHaveTextContent(i < visible ? `${(100 / visible).toFixed(1)}% of the attention` : "cannot look here");
    }
    const grid = region.getByRole("group", { name: /Attention from token 1 at every step read/ });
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
    expect(seen.attention.at(-2)?.body).toMatchObject({ head: 1, steps: null });
    fireEvent.change(screen.getByRole("combobox", { name: "Layer" }), { target: { value: "1" } });
    await waitFor(() => expect(seen.attention.at(-1)?.body).toMatchObject({ layer: 1, head: 1, steps: [130, 140, 150] }));
    // Choosing a token sends the prompt's ids with it.
    await userEvent.click(within(await screen.findByRole("listbox", { name: /choose the token/ })).getAllByRole("option")[1] as HTMLElement);
    await waitFor(() => expect(seen.attention.at(-2)?.body).toMatchObject({ ids: [1, 2, 3, 4], position: 1, steps: null }));
    // The map and surprise were read once only.
    expect(seen.map).toHaveLength(2);
    expect(seen.surprise).toHaveLength(2);
  });

  it("lists a step whose file had gone, and passes over it", async () => {
    fakeServer({ gone: [140] });
    renderAt();
    await waitFor(() => expect(shownStep()).toMatch(/of 14/));
    expect(screen.getByText(/step 140 could not be opened: its file was removed/)).toBeInTheDocument();
    fireEvent.keyDown(document.body, { key: "End" });
    fireEvent.keyDown(document.body, { key: "ArrowLeft" });
    expect(shownStep()).toBe("Step 130, 13 of 14");
  });

  it("keeps its steps while the run saves more, and reads the new ones when asked", async () => {
    // The first answer lists 15 steps; every later one, 16.
    const seen = fakeServer({ covered: (asked) => (asked === null ? STEPS : [...STEPS, 160]) });
    renderAt();
    await loaded();
    expect(screen.getByText(/reading them would change 1 of its 15 steps/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Read the new steps" }));
    await waitFor(() => expect(shownStep()).toMatch(/of 16/));
    // Still turned to match the first answer's reference.
    expect(seen.map.at(-1)?.toString()).toContain("reference_step=150");
    expect(seen.map.at(-1)?.getAll("steps")).toEqual(["160"]);
  });

  it("says when the map's reference step has gone, and reads the map again against the latest", async () => {
    let gone = true;
    const seen = fakeServer({ referenceGone: () => gone });
    renderAt();
    expect(await screen.findByText(/The step every frame of the map is turned to match \(step 150\) is no longer saved/)).toBeInTheDocument();
    expect(screen.queryByText(/removed after the timeline listed/)).not.toBeInTheDocument();
    gone = false;
    await userEvent.click(screen.getByRole("button", { name: "Read the map again against the latest step" }));
    await waitFor(() => expect(seen.map.at(-1)?.toString()).toBe("steps=130&steps=140&steps=150&reference_step=150"));
    expect(seen.map.filter((params) => params.toString() === "")).toHaveLength(2);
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
    expect(screen.getByRole("link", { name: "How snapshots work" })).toHaveAttribute("href", "#explain-snapshots");
    expect(snapshotAddress(makeRun([500]))).toContain("snapshot_interval=25");
  });

  it("says so for a kind without the timeline", async () => {
    fakeServer({ kinds: [{ ...gpt, abilities: [] }] });
    renderAt();
    expect(await screen.findByText("Not for this kind of model")).toBeInTheDocument();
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
