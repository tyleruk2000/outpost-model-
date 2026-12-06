import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { beforeEach, describe, expect, it } from "vitest";
import type { GenerateRequest, GenStep, InspectRequest, KindInfo, RunInfo, TokeniserInfo } from "../../api/types";
import { fakeEventSource, fakeFetch, type Routes as FakeRoutes, streamResponse } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { ExploreScreen } from "./ExploreScreen";

const NEW = "aaaaaaaaaaaa";
const OTHER = "bbbbbbbbbbbb";
const BLOCK = 8;

/**
 * A tokeniser in miniature: x, y and z are ids 1 to 3, H and i are 11 and 12, and
 * "ab" is one token (9) when encoded, though a model may write "a" (6) and "b" (7)
 * apart, as a byte-pair model can.
 */
const VOCAB: Record<number, string> = { 1: "x", 2: "y", 3: "z", 5: "?", 6: "a", 7: "b", 9: "ab", 11: "H", 12: "i" };
const BY_TEXT = Object.fromEntries(Object.entries(VOCAB).map(([id, text]) => [text, Number(id)]));

function encode(text: string): number[] {
  const ids: number[] = [];
  for (let at = 0; at < text.length; ) {
    if (text.startsWith("ab", at)) {
      ids.push(9);
      at += 2;
    } else {
      ids.push(BY_TEXT[text[at] as string] ?? 5);
      at += 1;
    }
  }
  return ids;
}

const decode = (ids: number[]) => ids.map((id) => VOCAB[id] ?? "?").join("");
const promptIdsOf = (body: { text?: string; ids?: number[] }) => body.ids ?? encode(body.text ?? "");

function run(id: string, overrides: Partial<RunInfo> = {}, tokeniser = "cccccccccccc"): RunInfo {
  return {
    id,
    kind: "gpt",
    config: { dataset_id: "dddddddddddd", tokeniser_id: tokeniser, n_layer: 1, n_head: 1, n_embd: 4, block_size: BLOCK, sample_prompt: "Hi" },
    status: "finished",
    step: 200,
    total_steps: 200,
    error: null,
    created_at: "2026-11-28T12:00:00+00:00",
    checkpoints: [100, 200],
    last_train_loss: null,
    last_val_loss: null,
    ...overrides,
  };
}

const kind: KindInfo = {
  id: "gpt",
  name: "Text generator (GPT)",
  capabilities: ["generate"],
  explore_panels: ["tokens", "step", "compare"],
  abilities: [],
  settings: { presets: {}, fields: [] },
};

const tokeniser: TokeniserInfo = { id: "cccccccccccc", type: "bpe", dataset_id: "dddddddddddd", vocab_size: 13, status: "ready", created_at: "", error: null };
const ARCH = { kind: "gpt", n_layer: 1, n_head: 1, n_embd: 4, block_size: BLOCK, vocab_size: 13, parameters: 100 };
const CANDIDATES = [1, 2, 3].map((id, at) => ({ id, text: VOCAB[id] as string, logit: 2 - at, prob: [0.6, 0.3, 0.1][at] as number }));

/** A run with the same tokeniser as NEW but a context of 4 tokens, half NEW's. */
const SHORT = "999999999999";
const SHORT_BLOCK = 4;

/**
 * Answers `/api/inspect` by the fake tokeniser, or with the ids as they are, cut to the
 * run's context. OTHER's tokeniser ("eeeeeeeeeeee") gives every token other ids.
 */
function inspectRoute(requests: InspectRequest[], arch = ARCH) {
  return (init: RequestInit | undefined) => {
    const body = JSON.parse(String(init?.body)) as InspectRequest;
    requests.push(body);
    const all = promptIdsOf(body);
    const block = body.run_id === SHORT ? SHORT_BLOCK : BLOCK;
    const ids = all.slice(-block);
    const parts = body.parts ?? [];
    const position = body.position ?? ids.length - 1;
    const offset = body.run_id === OTHER ? 100 : 0;
    const result: Record<string, unknown> = {
      tokens: ids.map((id) => ({ id: id + offset, text: VOCAB[id] ?? "?" })),
      arch: { ...arch, block_size: block },
      truncated: all.length > block,
      unknown: [],
      position,
    };
    if (parts.includes("attention_row")) result.attention_row = [[ids.map((_, j) => (j <= position ? 1 / (position + 1) : 0))]];
    if (parts.includes("layers")) {
      result.layers = {
        resid_norm: [ids.map(() => 1), ids.map(() => 2)],
        lens: [CANDIDATES, CANDIDATES],
        answer: { token: { id: 1, text: "x" }, trace: [{ rank: 2, prob: 0.2 }, { rank: 1, prob: 0.5 }] },
      };
    }
    if (parts.includes("odds")) result.odds = { raw: CANDIDATES, adjusted: CANDIDATES };
    return { body: result };
  };
}

interface FakeGeneration {
  /** The token drawn at step `index` of a request seeded `seed`; x, y, z in turn by default. */
  draw?: (seed: number, index: number, cache: boolean) => number;
  /** Stop sending after this many steps, leaving the stream open (a slow model). */
  hangAfter?: number;
  canCache?: boolean;
}

/**
 * Answers `/api/generate` as the server would, in miniature: a forced token is taken
 * instead of the draw, and the cache is used while the text fits the context.
 */
function generateRoute(requests: GenerateRequest[], { draw = (seed, index) => ((seed + index) % 3) + 1, hangAfter, canCache = true }: FakeGeneration = {}) {
  return (init: RequestInit | undefined) => {
    const body = JSON.parse(String(init?.body)) as GenerateRequest;
    requests.push(body);
    const ids = promptIdsOf(body);
    const cache = canCache && body.use_cache !== false;
    const events: string[] = [];
    const written: number[] = [];
    for (let index = 0; index < (body.max_new_tokens ?? 100); index++) {
      const length = ids.length + written.length;
      const id = body.forced?.[index] ?? draw(body.seed ?? 0, index, cache);
      const fits = length <= BLOCK;
      const step: GenStep = {
        index,
        token: { id, text: VOCAB[id] ?? "?" },
        candidates: CANDIDATES,
        ms: cache ? 1 : 3,
        cache_used: cache && fits,
        computed_positions: cache && fits ? (index === 0 ? length : 1) : Math.min(length, BLOCK),
        reused_positions: cache && fits && index > 0 ? length - 1 : 0,
      };
      events.push(`data: ${JSON.stringify(step)}\n\n`);
      written.push(id);
    }
    const text = body.ids ? decode([...ids, ...written]) : (body.text ?? "") + decode(written);
    events.push(`data: ${JSON.stringify({ done: true, text, total_ms: 1 })}\n\n`);
    if (hangAfter === undefined) return streamResponse(events);
    // Sends the first steps, then holds the stream open until the browser cancels it.
    const encoder = new TextEncoder();
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        for (const event of events.slice(0, hangAfter)) controller.enqueue(encoder.encode(event));
      },
    });
    return new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } });
  };
}

const excerpts: FakeRoutes = Object.fromEntries(
  ["bpe_encode", "char_tokeniser", "generate_loop", "sample", "kv_cache"].map((name) => [
    `/api/source/${name}`,
    { body: { name, file: "server/modellab/model/sampling.py", start_line: 1, code: `# ${name}` } },
  ]),
);

function routes(inspects: InspectRequest[], generates: GenerateRequest[], overrides: FakeRoutes = {}): FakeRoutes {
  return {
    ...excerpts,
    "/api/runs": {
      body: [
        run(NEW),
        run(OTHER, { checkpoints: [50] }, "eeeeeeeeeeee"),
        run("ffffffffffff", { checkpoints: [], status: "running" }),
        { ...run(SHORT, { checkpoints: [50] }), config: { ...run(SHORT).config, block_size: SHORT_BLOCK } },
      ],
    },
    "/api/kinds": { body: [kind] },
    "/api/tokenisers/cccccccccccc": { body: tokeniser },
    "/api/tokenisers/cccccccccccc/vocab": { body: [] },
    "/api/tokenisers/cccccccccccc/merges": { body: [] },
    "POST /api/inspect": inspectRoute(inspects),
    "POST /api/generate": generateRoute(generates),
    ...overrides,
  };
}

/** Explore shows one panel at a time: this file's panel, unless the address names another. */
function withPanel(path: string): string {
  // An address with a second checkpoint opens Compare by itself.
  return path.includes("panel=") || path.includes("run2=") ? path : `${path}${path.includes("?") ? "&" : "?"}panel=step`;
}

/** Shows another panel from the index, as a person would. */
async function showPanel(name: string) {
  await userEvent.click(within(screen.getByRole("navigation", { name: "Panels on this page" })).getByRole("link", { name }));
}

function renderAt(path: string) {
  return renderWithApp(
    <Routes>
      <Route path="/explore/*" element={<ExploreScreen />} />
    </Routes>,
    { path: withPanel(path) },
  );
}

async function stepThrough() {
  return screen.findByRole("region", { name: "Step through" });
}

/** The Step through panel once its text is there (a long prompt is encoded whole first). */
async function stepThroughReady() {
  const strip = await screen.findByRole("listbox", { name: "The text so far" });
  return strip.closest("section") as HTMLElement;
}

function options(region: HTMLElement): HTMLElement[] {
  return within(within(region).getByRole("listbox", { name: "The text so far" })).getAllByRole("option");
}

function stripTexts(region: HTMLElement): string[] {
  return options(region).map((option) => option.querySelector(".token__text")?.textContent ?? "");
}

describe("Step through", () => {
  beforeEach(() => {
    fakeEventSource();
  });

  it("asks for one token at a time by ids, each with its own seed, and shows its candidates", async () => {
    const generates: GenerateRequest[] = [];
    fakeFetch(routes([], generates));
    renderAt(`/explore?run=${NEW}`);
    const region = await stepThrough();
    await userEvent.click(within(region).getByRole("button", { name: "Next token" }));
    await waitFor(() => expect(stripTexts(region)).toEqual(["H", "i", "x"]));
    expect(generates[0]).toMatchObject({ run_id: NEW, step: 200, ids: [11, 12], max_new_tokens: 1, seed: 0, use_cache: true });
    expect(generates[0]?.text).toBeUndefined();
    expect(generates[0]?.confirm_private).toBeUndefined();
    expect(generates[0]?.forced).toBeUndefined();

    await userEvent.click(within(region).getByRole("button", { name: "Next token" }));
    await waitFor(() => expect(stripTexts(region)).toEqual(["H", "i", "x", "y"]));
    expect(generates[1]).toMatchObject({ ids: [11, 12, 1], max_new_tokens: 1, seed: 1 });
    const candidates = within(region).getByRole("list", { name: /Candidates at step 2/ });
    expect(within(candidates).getAllByRole("button")).toHaveLength(3);
    expectEveryControlExplained();
  });

  it("keeps the written tokens while another panel is shown, and shows them again on coming back", async () => {
    const generates: GenerateRequest[] = [];
    fakeFetch(routes([], generates));
    renderAt(`/explore?run=${NEW}`);
    const region = await stepThrough();
    await userEvent.click(within(region).getByRole("button", { name: "Next token" }));
    await waitFor(() => expect(stripTexts(region)).toEqual(["H", "i", "x"]));
    await showPanel("Tokens");
    expect(screen.queryByRole("region", { name: "Step through" })).not.toBeInTheDocument();
    await showPanel("Step through");
    const again = await stepThrough();
    expect(stripTexts(again)).toEqual(["H", "i", "x"]);
    expect(generates).toHaveLength(1);
  });

  it("keeps tokens the text would merge apart, from step to step, in Run 20 and in every panel", async () => {
    const inspects: InspectRequest[] = [];
    const generates: GenerateRequest[] = [];
    // The model writes "a" then "b": two tokens, though "ab" encodes as one.
    const draw = (seed: number, index: number) => [6, 7][seed + index] ?? 1;
    fakeFetch(routes(inspects, generates, { "POST /api/generate": generateRoute(generates, { draw }) }));
    renderAt(`/explore?run=${NEW}`);
    const region = await stepThrough();
    const next = within(region).getByRole("button", { name: "Next token" });
    await userEvent.click(next);
    await waitFor(() => expect(stripTexts(region)).toHaveLength(3));
    await userEvent.click(next);
    await waitFor(() => expect(stripTexts(region)).toEqual(["H", "i", "a", "b"]));
    await userEvent.click(next);
    await waitFor(() => expect(stripTexts(region)).toEqual(["H", "i", "a", "b", "x"]));
    expect(generates[2]?.ids).toEqual([11, 12, 6, 7]);

    await userEvent.click(within(region).getByRole("button", { name: "Run 20" }));
    await waitFor(() => expect(stripTexts(region)).toHaveLength(25));
    expect(generates[3]?.ids).toEqual([11, 12, 6, 7, 1]);
    expect(stripTexts(region).slice(0, 5)).toEqual(["H", "i", "a", "b", "x"]);

    // Choosing "b" shows every panel at that point, by the same ids, marks and all.
    await userEvent.click(options(region)[3] as HTMLElement);
    await waitFor(() => expect(inspects.some((request) => request.ids?.join(",") === "11,12,6,7")).toBe(true));
    const top = await screen.findByRole("listbox", { name: "Tokens of the prompt" });
    await waitFor(() => expect(within(top).getAllByRole("option")).toHaveLength(4));
    expect(within(top).getAllByRole("option")[2]).toHaveClass("token--generated");
    expect(within(top).getAllByRole("option")[3]).toHaveClass("token--generated");
    expect(within(top).getAllByRole("option")[3]).toHaveAttribute("aria-selected", "true");
  });

  it("scores and reproduces a selected generated moment with its exact unmerged token ids", async () => {
    const scores: unknown[] = [];
    const snippets: unknown[] = [];
    const inspect = inspectRoute([]);
    fakeFetch(routes([], [], {
      "POST /api/inspect": init => {
        const result = inspect(init);
        result.body.arch = { ...ARCH, abilities: ["surprise"], unavailable: {} };
        return result;
      },
      "POST /api/generate": generateRoute([], { draw: (seed, index) => [6, 7][seed + index] ?? 1 }),
      "POST /api/inspect/surprise": init => {
        const body = JSON.parse(String(init?.body));
        scores.push(body);
        const tokens = promptIdsOf(body).map((id, index) => ({ token: { id, text: VOCAB[id] }, loss: index ? 1 : null,
          prob: index ? 0.4 : null, rank: null, expected: null, context: index }));
        return { body: { tokens, unknown: [], mean_loss: 1, perplexity: Math.E, uniform_loss: 2, windows: 1,
          stride: 4, second: null, difference_mean: null } };
      },
      "POST /api/snippets/surprise": init => {
        snippets.push(JSON.parse(String(init?.body)));
        return { body: { name: "surprise", code: "print(1)", expects: "Prints the score." } };
      },
    }));
    renderAt(`/explore?run=${NEW}&ssrc=prompt&panel=step`);
    const stage = await stepThrough();
    const next = within(stage).getByRole("button", { name: "Next token" });
    await userEvent.click(next);
    await waitFor(() => expect(stripTexts(stage)).toHaveLength(3));
    await userEvent.click(next);
    await waitFor(() => expect(stripTexts(stage)).toEqual(["H", "i", "a", "b"]));
    await userEvent.click(options(stage)[3] as HTMLElement);
    await showPanel("Surprise");
    await waitFor(() => expect(scores.at(-1)).toMatchObject({ ids: [11, 12, 6, 7] }));
    const view = within(screen.getByRole("region", { name: "Surprise" }));
    expect(view.getByLabelText("Text to score")).toHaveValue("Hiab");
    await userEvent.click(view.getByRole("button", { name: "Reproduce this in Python" }));
    await waitFor(() => expect(snippets.at(-1)).toMatchObject({ ids: [11, 12, 6, 7] }));
  });

  it("reproduces the draw with the settings used at the time, including after undoing a branch", async () => {
    const snippets: unknown[] = [];
    fakeFetch(routes([], [], {
      "POST /api/snippets/generate": (init) => {
        snippets.push(JSON.parse(String(init?.body)));
        return { body: { name: "generate", code: "print(1)", expects: "Prints the generated ids." } };
      },
    }));
    renderAt(`/explore?run=${NEW}`);
    const region = await stepThrough();
    await userEvent.click(within(region).getByRole("button", { name: "Run 20" }));
    await waitFor(() => expect(stripTexts(region)).toHaveLength(22));
    const seed = within(region).getByRole("spinbutton", { name: "Seed" });
    await userEvent.clear(seed);
    await userEvent.type(seed, "7");
    await userEvent.click(options(region)[3] as HTMLElement);
    await userEvent.click(within(region).getByRole("button", { name: "Reproduce this in Python" }));
    const original = { run_id: NEW, step: 200, ids: [11, 12], temperature: 1, top_k: null, seed: 0, use_cache: true };
    await waitFor(() => expect(snippets.at(-1)).toEqual({ ...original, new_tokens: 2 }));
    const candidates = within(region).getByRole("list", { name: "Candidates at step 2" });
    await userEvent.click(within(candidates).getByRole("button", { name: /z/ }));
    await waitFor(() => expect(snippets.at(-1)).toEqual({
      ...original, ids: [11, 12, 1], seed: 8, new_tokens: 1, forced: { 0: 3 },
    }));
    await userEvent.click(within(region).getByRole("button", { name: "Undo the branch" }));
    await waitFor(() => expect(snippets.at(-1)).toEqual({ ...original, new_tokens: 20 }));
  });

  it("reproduces each Compare grid, lens and odds for that checkpoint's actual ids and position", async () => {
    const snippets: unknown[] = [];
    const names = ["attention_grid", "logit_lens", "odds"];
    fakeFetch(routes([], [], Object.fromEntries(names.map((name) => [
      `POST /api/snippets/${name}`, (init?: RequestInit) => {
        snippets.push({ name, ...JSON.parse(String(init?.body)) });
        return { body: { name, code: "print(1)", expects: "Prints the displayed values." } };
      },
    ]))));
    renderAt(`/explore?run=${NEW}&run2=${OTHER}&text=xyz&pos=0&pos2=1`);
    const compare = within(await screen.findByRole("region", { name: "Compare" }));
    await waitFor(() => expect(compare.getAllByRole("button", { name: /Reproduce/ })).toHaveLength(6));
    expect(compare.getByText(/each side its own temporary practice folder/)).toBeVisible();
    for (const side of ["A", "B"]) {
      const panel = within(compare.getByRole("region", { name: new RegExp(`^${side} ·`) }));
      for (const analysis of ["attention grid", "logit lens", "odds"]) {
        await userEvent.click(panel.getByRole("button", { name: `Reproduce ${side}'s ${analysis} in Python` }));
      }
    }
    await waitFor(() => expect(snippets).toEqual([
      ...names.map((name) => ({ name, run_id: NEW, step: 200, ids: [1, 2, 3], position: 0 })),
      ...names.map((name) => ({ name, run_id: OTHER, step: 50, ids: [101, 102, 103], position: 1 })),
    ]));
  });

  it("branches when another candidate is clicked, and Undo puts back the tokens and the marks", async () => {
    const generates: GenerateRequest[] = [];
    fakeFetch(routes([], generates));
    renderAt(`/explore?run=${NEW}`);
    const region = await stepThrough();
    await userEvent.click(within(region).getByRole("button", { name: "Run 20" }));
    await waitFor(() => expect(stripTexts(region)).toHaveLength(22));
    expect(generates[0]).toMatchObject({ ids: [11, 12], max_new_tokens: 20, seed: 0 });
    const before = stripTexts(region);

    await userEvent.click(options(region)[3] as HTMLElement);
    const candidates = within(region).getByRole("list", { name: /Candidates at step 2/ });
    await userEvent.click(within(candidates).getByRole("button", { name: /z/ }));
    await waitFor(() => expect(generates).toHaveLength(2));
    expect(generates[1]).toMatchObject({ ids: [11, 12, 1], max_new_tokens: 1, seed: 1, forced: { 0: 3 } });
    await waitFor(() => expect(stripTexts(region)).toEqual(["H", "i", "x", "z"]));
    expect(options(region)[2]).toHaveClass("token--generated");
    expect(options(region)[3]).toHaveClass("token--forced");

    await userEvent.click(within(region).getByRole("button", { name: "Undo the branch" }));
    expect(stripTexts(region)).toEqual(before);
    expect(region.querySelectorAll(".token--forced")).toHaveLength(0);
    expect(region.querySelectorAll(".token--generated")).toHaveLength(20);
  });

  it("stops a run part-way, keeps what came, and offers no branch while it runs", async () => {
    const generates: GenerateRequest[] = [];
    fakeFetch(routes([], generates, { "POST /api/generate": generateRoute(generates, { hangAfter: 3 }) }));
    renderAt(`/explore?run=${NEW}`);
    const region = await stepThrough();
    await userEvent.click(within(region).getByRole("button", { name: "Run 20" }));
    await waitFor(() => expect(stripTexts(region)).toHaveLength(5));
    const candidates = within(region).getByRole("list", { name: /Candidates at step 3/ });
    expect(within(candidates).queryAllByRole("button")).toHaveLength(0);
    expect(region).toHaveTextContent("Branching waits until the text has finished arriving.");
    expect(within(region).getByRole("button", { name: "Next token" })).toBeDisabled();
    expect(within(region).getByRole("button", { name: "Race: cache on against cache off" })).toBeDisabled();

    await userEvent.click(within(region).getByRole("button", { name: "Stop" }));
    await waitFor(() => expect(within(region).getByRole("button", { name: "Next token" })).toBeEnabled());
    expect(stripTexts(region)).toEqual(["H", "i", "x", "y", "z"]);
    expect(within(within(region).getByRole("list", { name: /Candidates at step 3/ })).getAllByRole("button")).toHaveLength(3);
  });

  it("sends use_cache false when the cache is switched off, and says a step past the context had no cache to drop", async () => {
    const generates: GenerateRequest[] = [];
    fakeFetch(routes([], generates));
    renderAt(`/explore?run=${NEW}`);
    const region = await stepThrough();
    await userEvent.click(within(region).getByRole("checkbox", { name: "Use the key-value cache" }));
    await userEvent.click(within(region).getByRole("button", { name: "Run 20" }));
    await waitFor(() => expect(stripTexts(region)).toHaveLength(22));
    expect(generates[0]?.use_cache).toBe(false);
    await userEvent.click(options(region)[9] as HTMLElement);
    expect(region).toHaveTextContent("The cache is off, and this step is past the context");
    expect(region).not.toHaveTextContent("So the cache was dropped");
  });

  it("shows which positions were computed and which reused, and how many were dropped", async () => {
    fakeFetch(routes([], []));
    renderAt(`/explore?run=${NEW}`);
    const region = await stepThrough();
    await userEvent.click(within(region).getByRole("button", { name: "Run 20" }));
    await waitFor(() => expect(stripTexts(region)).toHaveLength(22));
    // Step 3 reads 4 tokens: 3 from the cache, 1 computed.
    await userEvent.click(options(region)[4] as HTMLElement);
    expect(within(region).getByRole("img", { name: /Step 3: 1 position computed, 3 reused from the cache/ })).toBeInTheDocument();
    // Step 8 reads the last 8 of 9 tokens: the cache is dropped.
    await userEvent.click(options(region)[9] as HTMLElement);
    expect(within(region).getByRole("img", { name: /Step 8: 8 positions computed, none reused/ })).toBeInTheDocument();
    expect(region).toHaveTextContent("past the context");
    expect(region).toHaveTextContent("So the cache was dropped");
    expect(region).toHaveTextContent("1 earlier dropped");
  });

  it("starts from every token of a prompt longer than the context, and counts from them", async () => {
    const generates: GenerateRequest[] = [];
    const prompt = "xyzxyzxyzx"; // 10 tokens, context 8
    fakeFetch(
      routes([], generates, {
        [`POST /api/runs/${NEW}/encode`]: (init) => {
          const { text, step } = JSON.parse(String(init?.body)) as { text: string; step: number };
          expect(step).toBe(200);
          return { body: { tokens: encode(text).map((id) => ({ id, text: VOCAB[id] })), unknown: [] } };
        },
      }),
    );
    renderAt(`/explore?run=${NEW}&text=${prompt}`);
    const region = await stepThroughReady();
    expect(stripTexts(region)).toHaveLength(10);
    expect(region).toHaveTextContent("the prompt has 10, so every step is past the context");
    await userEvent.click(within(region).getByRole("button", { name: "Next token" }));
    await waitFor(() => expect(stripTexts(region)).toHaveLength(11));
    expect(generates[0]?.ids).toHaveLength(10);
    expect(region).toHaveTextContent("2 earlier dropped");
    // One Next token is a request of its own: it built no cache, so none was dropped.
    expect(region).toHaveTextContent("It was the first step of its request, so there was no cache yet");
    expect(region).not.toHaveTextContent("So the cache was dropped");
  });

  it("says it is reading a long prompt whole, and why it cannot start if that fails", async () => {
    let answer: (response: Response) => void = () => undefined;
    fakeFetch(routes([], [], { [`POST /api/runs/${NEW}/encode`]: () => new Promise<Response>((resolve) => (answer = resolve)) }));
    renderAt(`/explore?run=${NEW}&text=xyzxyzxyzx`);
    const region = await stepThrough();
    expect(await within(region).findByText(/Reading the whole prompt/)).toBeInTheDocument();
    answer(
      new Response(JSON.stringify({ error: { code: "checkpoint_unreadable", message: "The checkpoint step_200.pt cannot be read.", hint: "Open another checkpoint" } }), {
        status: 400,
        headers: { "Content-Type": "application/json" },
      }),
    );
    expect(await within(region).findByRole("alert")).toHaveTextContent("The checkpoint step_200.pt cannot be read.");
  });

  it("works for a run with no lab tokeniser, through the run's own encode", async () => {
    const encodes: string[] = [];
    const own = { ...run(NEW), config: { ...run(NEW).config, tokeniser_id: undefined } };
    fakeFetch(
      routes([], [], {
        "/api/runs": { body: [own] },
        [`POST /api/runs/${NEW}/encode`]: (init) => {
          const { text } = JSON.parse(String(init?.body)) as { text: string };
          encodes.push(text);
          return { body: { tokens: encode(text).map((id) => ({ id, text: VOCAB[id] })), unknown: [] } };
        },
      }),
    );
    renderAt(`/explore?run=${NEW}&text=xyzxyzxyzx`);
    const region = await stepThroughReady();
    expect(stripTexts(region)).toHaveLength(10);
    expect(encodes).toEqual(["xyzxyzxyzx"]);
  });

  it("opens on the token ids in the address, as they are, not the text cut again", async () => {
    const inspects: InspectRequest[] = [];
    const generates: GenerateRequest[] = [];
    fakeFetch(routes(inspects, generates));
    // "ab" as the model wrote it, two tokens (6, 7); the text would encode to one (9).
    renderAt(`/explore?run=${NEW}&text=Hiab&ids=11,12,6,7&panel=step`);
    const region = await stepThroughReady();
    expect(stripTexts(region)).toEqual(["H", "i", "a", "b"]);
    expect(inspects.every((request) => request.ids?.join(",") === "11,12,6,7" && request.text === undefined)).toBe(true);
    expect(screen.getByText(/token ids the link gave, read exactly as they are/)).toBeInTheDocument();
    await userEvent.click(within(region).getByRole("button", { name: "Next token" }));
    await waitFor(() => expect(generates[0]?.ids).toEqual([11, 12, 6, 7]));
  });

  it("names ids longer than the context from the run's vocabulary", async () => {
    const vocab = Array.from({ length: 13 }, (_, id) => ({ id, text: VOCAB[id] ?? "?" }));
    fakeFetch(routes([], [], { [`/api/runs/${NEW}/vocab?step=200`]: { body: vocab } }));
    renderAt(`/explore?run=${NEW}&text=xyzxyzxyzx&ids=1,2,3,1,2,3,1,2,3,1`);
    const region = await stepThroughReady();
    expect(stripTexts(region)).toEqual([..."xyzxyzxyzx"]);
  });

  it("drops the ids when a prompt is typed", async () => {
    const inspects: InspectRequest[] = [];
    fakeFetch(routes(inspects, []));
    renderAt(`/explore?run=${NEW}&text=Hiab&ids=11,12,6,7`);
    await stepThroughReady();
    const box = screen.getByRole("textbox", { name: /prompt/i });
    await userEvent.clear(box);
    await userEvent.type(box, "xy");
    await userEvent.click(screen.getByRole("button", { name: "Run the prompt" }));
    await waitFor(() => expect(inspects.some((request) => request.text === "xy" && request.ids === undefined)).toBe(true));
  });

  it("races the cache against recomputing by ids, and says when the two wrote the same tokens", async () => {
    const generates: GenerateRequest[] = [];
    fakeFetch(routes([], generates));
    renderAt(`/explore?run=${NEW}`);
    const region = await stepThrough();
    await userEvent.click(within(region).getByRole("button", { name: "Race: cache on against cache off" }));
    await waitFor(() => expect(region).toHaveTextContent("Identical"));
    expect(generates.map((request) => request.use_cache)).toEqual([true, false]);
    expect(generates.every((request) => request.ids?.join(",") === "11,12" && request.seed === 0 && request.max_new_tokens === 20)).toBe(true);
    expect(region).toHaveTextContent("3 times as fast");
    expect(region).not.toHaveTextContent("This race was run with other settings");

    await userEvent.clear(within(region).getByRole("spinbutton", { name: "Seed" }));
    await userEvent.type(within(region).getByRole("spinbutton", { name: "Seed" }), "4");
    expect(region).toHaveTextContent("This race was run with other settings");
  });

  it("explains recomputation when the checkpoint has no causal mask", async () => {
    const inspect = { ...ARCH, has_causal_mask: false, has_position_embeddings: false };
    const generates: GenerateRequest[] = [];
    fakeFetch(routes([], [], {
      "POST /api/inspect": inspectRoute([], inspect),
      "POST /api/generate": generateRoute(generates, { canCache: false }),
    }));
    renderAt(`/explore?run=${NEW}`);
    const region = await stepThrough();
    expect(within(region).getByRole("checkbox", { name: "Use the key-value cache" })).toBeDisabled();
    await userEvent.click(within(region).getByRole("button", { name: "Time both runs" }));
    await waitFor(() => expect(region).toHaveTextContent("Neither lap used the cache"));
    await userEvent.click(within(region).getByRole("button", { name: "Next token" }));
    await waitFor(() => expect(region).toHaveTextContent("Adding a token can change earlier attention outputs"));
    expect(generates.map((request) => request.use_cache)).toEqual([false, false, false]);
  });

  it("explains the sliding window for a model trained without position embeddings", async () => {
    const inspect = { ...ARCH, has_causal_mask: true, has_position_embeddings: false };
    fakeFetch(routes([], [], { "POST /api/inspect": inspectRoute([], inspect) }));
    renderAt(`/explore?run=${NEW}`);
    const region = await stepThrough();
    await userEvent.click(within(region).getByRole("button", { name: "Run 20" }));
    await waitFor(() => expect(stripTexts(region)).toHaveLength(22));
    await userEvent.click(options(region)[9] as HTMLElement);
    expect(region).toHaveTextContent("This checkpoint has no position embeddings.");
    expect(region).toHaveTextContent("Dropping the earliest token can still change what later layers receive.");
  });

  it("reports measured work when requesting a cache produced two uncached laps", async () => {
    fakeFetch(routes([], [], { "POST /api/generate": generateRoute([], { canCache: false }) }));
    renderAt(`/explore?run=${NEW}`);
    const region = await stepThrough();
    await userEvent.click(within(region).getByRole("button", { name: "Race: cache on against cache off" }));
    await waitFor(() => expect(region).toHaveTextContent("Neither lap used the cache"));
    expect(region).toHaveTextContent("139 positions computed, 0 reused");
    expect(region).not.toHaveTextContent("times as fast");
  });

  it("says when the two runs of the race wrote different tokens", async () => {
    const generates: GenerateRequest[] = [];
    const draw = (seed: number, index: number, cache: boolean) => ((seed + index + (cache ? 0 : 1)) % 3) + 1;
    fakeFetch(routes([], generates, { "POST /api/generate": generateRoute(generates, { draw }) }));
    renderAt(`/explore?run=${NEW}`);
    const region = await stepThrough();
    await userEvent.click(within(region).getByRole("button", { name: "Race: cache on against cache off" }));
    await waitFor(() => expect(region).toHaveTextContent("Different"));
    expect(region).toHaveTextContent("part from step 1");
    expect(region).not.toHaveTextContent("Identical");
  });
});

describe("Compare", () => {
  beforeEach(() => {
    fakeEventSource();
  });

  it("runs the prompt through both checkpoints, and notes when their tokenisers differ", async () => {
    const inspects: InspectRequest[] = [];
    fakeFetch(routes(inspects, [], { "/api/tokenisers/eeeeeeeeeeee": { body: { ...tokeniser, id: "eeeeeeeeeeee" } } }));
    renderAt(`/explore?run=${NEW}&run2=${OTHER}`);
    const region = await screen.findByRole("region", { name: "Compare" });
    await waitFor(() => expect(inspects.some((request) => request.run_id === OTHER && request.step === 50 && request.text === "Hi")).toBe(true));
    expect(region).toHaveTextContent("not aligned token for token");
    expect(await within(region).findAllByRole("listbox")).toHaveLength(2);
  });

  it("gives the second side the generated ids when it shares the tokeniser, and the text when it does not", async () => {
    const inspects: InspectRequest[] = [];
    const draw = (seed: number, index: number) => [6, 7][seed + index] ?? 1;
    fakeFetch(routes(inspects, [], { "POST /api/generate": generateRoute([], { draw }) }));
    renderAt(`/explore?run=${NEW}&run2=${OTHER}&panel=step`);
    const region = await stepThrough();
    await userEvent.click(within(region).getByRole("button", { name: "Next token" }));
    await waitFor(() => expect(stripTexts(region)).toHaveLength(3));
    await userEvent.click(within(region).getByRole("button", { name: "Next token" }));
    await waitFor(() => expect(stripTexts(region)).toHaveLength(4));
    await userEvent.click(options(region)[3] as HTMLElement);
    await showPanel("Compare");
    // Another tokeniser: the decoded text, which it cuts its own way.
    await waitFor(() => expect(inspects.some((request) => request.run_id === OTHER && request.text === "Hiab" && request.ids === undefined)).toBe(true));
    expect(await screen.findByText(/reads the text: the prompt followed by each generated token's text, joined/)).toBeInTheDocument();

    // The same tokeniser: the very ids.
    const compare = screen.getByRole("region", { name: "Compare" });
    await userEvent.selectOptions(within(compare).getByRole("combobox", { name: "Second run" }), NEW);
    await waitFor(() => expect(inspects.some((request) => request.run_id === NEW && request.step === 200 && request.ids?.join(",") === "11,12,6,7")).toBe(true));
  });

  it("lines the two up when they share a tokeniser, and offers the run's first checkpoint against its last", async () => {
    fakeFetch(routes([], []));
    renderAt(`/explore?run=${NEW}&panel=compare`);
    const before = await screen.findByRole("region", { name: "Compare" });
    await userEvent.click(within(before).getByRole("button", { name: "First checkpoint against the last of this run" }));
    // The first checkpoint changed too, so the panels (Compare among them) are shown again once it has run.
    await waitFor(() => expect(within(screen.getByRole("region", { name: "Compare" })).getAllByRole("listbox")).toHaveLength(2));
    const region = screen.getByRole("region", { name: "Compare" });
    expect(within(region).getByRole("combobox", { name: "Second checkpoint" })).toHaveValue("200");
    expect(screen.getAllByRole("combobox", { name: "Checkpoint" })[0]).toHaveValue("100");
    expect(region).not.toHaveTextContent("not aligned token for token");
  });

  it("keeps the second side's own token when the first side's checkpoint changes", async () => {
    fakeFetch(routes([], [], { "/api/tokenisers/eeeeeeeeeeee": { body: { ...tokeniser, id: "eeeeeeeeeeee" } } }));
    renderAt(`/explore?run=${NEW}&run2=${OTHER}&pos2=0`);
    const region = await screen.findByRole("region", { name: "Compare" });
    await waitFor(() => expect(within(region).getAllByRole("listbox")).toHaveLength(2));
    const second = () => within(screen.getByRole("region", { name: "Compare" })).getAllByRole("listbox")[1] as HTMLElement;
    expect(within(second()).getAllByRole("option")[0]).toHaveAttribute("aria-selected", "true");
    await userEvent.selectOptions(within(region).getByRole("combobox", { name: "First checkpoint" }), "100");
    await waitFor(() => expect(within(screen.getByRole("region", { name: "Compare" })).getAllByRole("listbox")).toHaveLength(2));
    expect(within(second()).getAllByRole("option")[0]).toHaveAttribute("aria-selected", "true");
  });

  it("lines up two contexts of different lengths from the end, not by index", async () => {
    const record = { tokeniser_sha256: "c".repeat(64) };
    const withVocabulary = { tokeniser_id: tokeniser.id, trained_on: record };
    fakeFetch(routes([], [], { "/api/runs": { body: [
      run(NEW, { config: withVocabulary }), run(SHORT, { config: withVocabulary }),
    ] } }));
    // NEW reads all six tokens; SHORT, with the same tokeniser, only the last four: "zxyz".
    renderAt(`/explore?run=${NEW}&run2=${SHORT}&text=xyzxyz&pos=2`);
    const region = await screen.findByRole("region", { name: "Compare" });
    await waitFor(() => expect(within(region).getAllByRole("listbox")).toHaveLength(2));
    const sides = () => within(screen.getByRole("region", { name: "Compare" })).getAllByRole("listbox") as HTMLElement[];
    const selected = (listbox: HTMLElement) => within(listbox).getAllByRole("option").findIndex((option) => option.getAttribute("aria-selected") === "true");
    expect(region).toHaveTextContent("lined up from the end");
    expect(region).not.toHaveTextContent("not aligned token for token");
    // Token 3 of the first side ("z") is token 1 of the second, not its token 3 ("y").
    expect(selected(sides()[0] as HTMLElement)).toBe(2);
    expect(selected(sides()[1] as HTMLElement)).toBe(0);
    // Choosing on the second side moves the first side to the same text.
    await userEvent.click(within(sides()[1] as HTMLElement).getAllByRole("option")[1] as HTMLElement);
    await waitFor(() => expect(selected(sides()[0] as HTMLElement)).toBe(3));
    expect(selected(sides()[1] as HTMLElement)).toBe(1);
    await userEvent.click(within(sides()[0] as HTMLElement).getAllByRole("option")[0] as HTMLElement);
    expect(await within(region).findByRole("heading", { name: "This occurrence is outside model B’s input" })).toBeVisible();
    expect(within(region).getAllByRole("listbox")).toHaveLength(1);
  });

  it("does not line up two checkpoints that read different tokens", async () => {
    fakeFetch(routes([], [], { "/api/tokenisers/eeeeeeeeeeee": { body: { ...tokeniser, id: "eeeeeeeeeeee" } } }));
    renderAt(`/explore?run=${NEW}&run2=${OTHER}&text=xyz&pos=0`);
    const region = await screen.findByRole("region", { name: "Compare" });
    await waitFor(() => expect(within(region).getAllByRole("listbox")).toHaveLength(2));
    expect(region).toHaveTextContent("not aligned token for token");
    // The second side keeps its own token: the last, until one is chosen there.
    const second = within(region).getAllByRole("listbox")[1] as HTMLElement;
    expect(within(second).getAllByRole("option")[2]).toHaveAttribute("aria-selected", "true");
  });

  it("says when the second run has no checkpoint yet", async () => {
    fakeFetch(routes([], []));
    renderAt(`/explore?run=${NEW}&run2=ffffffffffff`);
    const region = await screen.findByRole("region", { name: "Compare" });
    expect(within(region).getByRole("heading", { name: "No checkpoint yet" })).toBeInTheDocument();
  });
});

it("gates private generation, including both laps of the cache race", async () => {
  const generates: GenerateRequest[] = [];
  const user = userEvent.setup();
  const info = run(NEW);
  fakeFetch(routes([], generates, { "/api/runs": { body: [{ ...info, config: { ...info.config, trained_on: {
    dataset_id: "dddddddddddd", dataset_name: "Travel diary", dataset_private: true,
  } } }] } }));
  fakeEventSource();
  renderAt(`/explore?run=${NEW}`);
  const region = within(await stepThroughReady());
  const next = region.getByRole("button", { name: "Next token" });
  const race = region.getByRole("button", { name: "Race: cache on against cache off" });
  expect(region.getByText(/Travel diary.*word for word/)).toBeVisible();
  expect(next).toBeDisabled();
  expect(region.getByRole("button", { name: "Run 20" })).toBeDisabled();
  expect(race).toBeDisabled();
  const confirm = region.getByRole("checkbox", { name: /use this private model/i });
  confirm.focus();
  await user.keyboard("[Space]");
  await user.click(next);
  await user.click(race);
  await waitFor(() => expect(generates).toHaveLength(3));
  expect(generates.every(body => body.run_id === NEW && body.confirm_private === true)).toBe(true);
  await user.click(confirm);
  expect(next).toBeDisabled();
  expect(race).toBeDisabled();
});

it("stops the private cache race before its second request when consent is withdrawn", async () => {
  const user = userEvent.setup();
  const info = run(NEW);
  let firstSignal: AbortSignal | null | undefined;
  const generates: GenerateRequest[] = [];
  const firstLap = generateRoute(generates, { hangAfter: 1 });
  fakeFetch(routes([], generates, {
    "/api/runs": { body: [{ ...info, config: { ...info.config, trained_on: {
      dataset_private: true, dataset_id: "dddddddddddd", dataset_name: "Diary",
    } } }] },
    "POST /api/generate": init => { firstSignal = init?.signal; return firstLap(init); },
  }));
  fakeEventSource();
  renderAt(`/explore?run=${NEW}`);
  const region = within(await stepThroughReady());
  const consent = region.getByRole("checkbox", { name: /use this private model/i });
  await user.click(consent);
  await user.click(region.getByRole("button", { name: "Race: cache on against cache off" }));
  await region.findByRole("button", { name: "Stop the race" });
  await user.click(consent);
  await waitFor(() => expect(firstSignal?.aborted).toBe(true));
  expect(generates).toHaveLength(1);
});
