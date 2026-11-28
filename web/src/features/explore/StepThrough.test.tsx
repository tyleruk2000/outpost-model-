import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { beforeEach, describe, expect, it } from "vitest";
import type { GenerateRequest, GenStep, InspectRequest, KindInfo, RunInfo, TokeniserInfo } from "../../api/types";
import { fakeEventSource, fakeFetch, type Routes as FakeRoutes, streamResponse } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { ExploreScreen } from "./ExploreScreen";

const NEW = "aaaaaaaaaaaa";
const OTHER = "bbbbbbbbbbbb";
const BLOCK = 8;
const LETTERS = ["x", "y", "z"];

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
  settings: { presets: {}, fields: [] },
};

const tokeniser: TokeniserInfo = { id: "cccccccccccc", type: "char", dataset_id: "dddddddddddd", vocab_size: 10, status: "ready", created_at: "", error: null };
const ARCH = { kind: "gpt", n_layer: 1, n_head: 1, n_embd: 4, block_size: BLOCK, vocab_size: 10, parameters: 100 };

/** One token per character; ids 1 to 3 are x, y and z. */
function inspectRoute(requests: InspectRequest[]) {
  return (init: RequestInit | undefined) => {
    const body = JSON.parse(String(init?.body)) as InspectRequest;
    requests.push(body);
    const chars = [...body.text];
    const parts = body.parts ?? [];
    const position = body.position ?? chars.length - 1;
    const result: Record<string, unknown> = {
      tokens: chars.map((char) => ({ id: LETTERS.indexOf(char) + 1 || 5, text: char })),
      arch: ARCH,
      truncated: false,
      unknown: [],
      position,
    };
    const guesses = LETTERS.map((text, index) => ({ id: index + 1, text, logit: 1 - index, prob: 0.5 - index * 0.2 }));
    if (parts.includes("attention_row")) result.attention_row = [[chars.map((_, j) => (j <= position ? 1 / (position + 1) : 0))]];
    if (parts.includes("layers")) {
      result.layers = {
        resid_norm: [chars.map(() => 1), chars.map(() => 2)],
        lens: [guesses, guesses],
        answer: { token: { id: 1, text: "x" }, trace: [{ rank: 2, prob: 0.2 }, { rank: 1, prob: 0.5 }] },
      };
    }
    if (parts.includes("odds")) result.odds = { raw: guesses, adjusted: guesses };
    return { body: result };
  };
}

/**
 * Answers `/api/generate` as the server would, in miniature: the token drawn is
 * set by the seed (x, y, z in turn), a forced token is taken instead, and the
 * cache is used while the text fits the context.
 */
function generateRoute(requests: GenerateRequest[], { differWithoutCache = false } = {}) {
  return (init: RequestInit | undefined) => {
    const body = JSON.parse(String(init?.body)) as GenerateRequest;
    requests.push(body);
    let length = [...body.text].length;
    const cache = body.use_cache !== false;
    const events: string[] = [];
    let written = "";
    for (let index = 0; index < (body.max_new_tokens ?? 100); index++) {
      const drawn = ((body.seed ?? 0) + index + (differWithoutCache && !cache ? 1 : 0)) % 3;
      const forced = body.forced?.[index];
      const id = forced ?? drawn + 1;
      const text = LETTERS[id - 1] ?? "?";
      const fits = length <= BLOCK;
      const step: GenStep = {
        index,
        token: { id, text },
        candidates: LETTERS.map((letter, at) => ({ id: at + 1, text: letter, logit: 2 - at, prob: [0.6, 0.3, 0.1][at] as number })),
        ms: cache ? 1 : 3,
        cache_used: cache && fits,
        computed_positions: cache && fits ? (index === 0 ? length : 1) : Math.min(length, BLOCK),
        reused_positions: cache && fits && index > 0 ? length - 1 : 0,
      };
      events.push(`data: ${JSON.stringify(step)}\n\n`);
      written += text;
      length += 1;
    }
    events.push(`data: ${JSON.stringify({ done: true, text: body.text + written, total_ms: 1 })}\n\n`);
    return streamResponse(events);
  };
}

const excerpts: FakeRoutes = Object.fromEntries(
  ["char_tokeniser", "generate_loop", "sample", "kv_cache"].map((name) => [
    `/api/source/${name}`,
    { body: { name, file: "server/modellab/model/sampling.py", start_line: 1, code: `# ${name}` } },
  ]),
);

function routes(inspects: InspectRequest[], generates: GenerateRequest[], overrides: FakeRoutes = {}): FakeRoutes {
  return {
    ...excerpts,
    "/api/runs": { body: [run(NEW), run(OTHER, { checkpoints: [50] }, "eeeeeeeeeeee")] },
    "/api/kinds": { body: [kind] },
    "/api/tokenisers/cccccccccccc": { body: tokeniser },
    "POST /api/inspect": inspectRoute(inspects),
    "POST /api/generate": generateRoute(generates),
    ...overrides,
  };
}

function renderAt(path: string) {
  return renderWithApp(
    <Routes>
      <Route path="/explore/*" element={<ExploreScreen />} />
    </Routes>,
    { path },
  );
}

async function stepThrough() {
  return screen.findByRole("region", { name: "Step through" });
}

function stripTexts(region: HTMLElement): string[] {
  const strip = within(region).getByRole("listbox", { name: "The text so far" });
  return within(strip)
    .getAllByRole("option")
    .map((option) => option.querySelector(".token__text")?.textContent ?? "");
}

describe("Step through", () => {
  beforeEach(() => {
    fakeEventSource();
  });

  it("asks for one token at a time, each with its own seed, and shows its candidates", async () => {
    const generates: GenerateRequest[] = [];
    fakeFetch(routes([], generates));
    renderAt(`/explore?run=${NEW}`);
    const region = await stepThrough();
    await userEvent.click(within(region).getByRole("button", { name: "Next token" }));
    await waitFor(() => expect(stripTexts(region)).toEqual(["H", "i", "x"]));
    expect(generates[0]).toMatchObject({ run_id: NEW, step: 200, text: "Hi", max_new_tokens: 1, seed: 0, use_cache: true });
    expect(generates[0]?.forced).toBeUndefined();

    await userEvent.click(within(region).getByRole("button", { name: "Next token" }));
    await waitFor(() => expect(stripTexts(region)).toEqual(["H", "i", "x", "y"]));
    expect(generates[1]).toMatchObject({ text: "Hix", max_new_tokens: 1, seed: 1 });
    const candidates = within(region).getByRole("list", { name: /Candidates at step 2/ });
    expect(within(candidates).getAllByRole("button")).toHaveLength(3);
  });

  it("branches when another candidate is clicked: the step is asked for again with that token forced, and later tokens go", async () => {
    const generates: GenerateRequest[] = [];
    fakeFetch(routes([], generates));
    renderAt(`/explore?run=${NEW}`);
    const region = await stepThrough();
    await userEvent.click(within(region).getByRole("button", { name: "Run 20" }));
    await waitFor(() => expect(stripTexts(region)).toHaveLength(22));
    expect(generates[0]).toMatchObject({ text: "Hi", max_new_tokens: 20, seed: 0 });

    // Choose the second token, then branch it to z.
    const strip = within(region).getByRole("listbox", { name: "The text so far" });
    await userEvent.click(within(strip).getAllByRole("option")[3] as HTMLElement);
    const candidates = within(region).getByRole("list", { name: /Candidates at step 2/ });
    await userEvent.click(within(candidates).getByRole("button", { name: /z/ }));
    await waitFor(() => expect(generates).toHaveLength(2));
    expect(generates[1]).toMatchObject({ text: "Hix", max_new_tokens: 1, seed: 1, forced: { 0: 3 } });
    await waitFor(() => expect(stripTexts(region)).toEqual(["H", "i", "x", "z"]));
    const tokens = within(within(region).getByRole("listbox", { name: "The text so far" })).getAllByRole("option");
    expect(tokens[2]).toHaveClass("token--generated");
    expect(tokens[3]).toHaveClass("token--forced");

    await userEvent.click(within(region).getByRole("button", { name: "Undo the branch" }));
    expect(stripTexts(region)).toHaveLength(22);
  });

  it("sends use_cache false when the cache is switched off", async () => {
    const generates: GenerateRequest[] = [];
    fakeFetch(routes([], generates));
    renderAt(`/explore?run=${NEW}`);
    const region = await stepThrough();
    await userEvent.click(within(region).getByRole("checkbox", { name: "Use the key-value cache" }));
    await userEvent.click(within(region).getByRole("button", { name: "Next token" }));
    await waitFor(() => expect(generates).toHaveLength(1));
    expect(generates[0]?.use_cache).toBe(false);
  });

  it("shows which positions were computed and which reused", async () => {
    fakeFetch(routes([], []));
    renderAt(`/explore?run=${NEW}`);
    const region = await stepThrough();
    await userEvent.click(within(region).getByRole("button", { name: "Run 20" }));
    await waitFor(() => expect(stripTexts(region)).toHaveLength(22));
    const strip = within(region).getByRole("listbox", { name: "The text so far" });
    // Step 3 reads 4 tokens: 3 from the cache, 1 computed.
    await userEvent.click(within(strip).getAllByRole("option")[4] as HTMLElement);
    expect(within(region).getByRole("img", { name: /Step 3: 1 position computed, 3 reused from the cache/ })).toBeInTheDocument();
    // Step 8 reads 9 tokens, more than the context of 8: the cache is dropped.
    await userEvent.click(within(strip).getAllByRole("option")[9] as HTMLElement);
    expect(within(region).getByRole("img", { name: /Step 8: 8 positions computed, none reused/ })).toBeInTheDocument();
    expect(region).toHaveTextContent("past the context");
  });

  it("shows every panel at a generated token when it is chosen", async () => {
    const inspects: InspectRequest[] = [];
    fakeFetch(routes(inspects, []));
    renderAt(`/explore?run=${NEW}`);
    const region = await stepThrough();
    await userEvent.click(within(region).getByRole("button", { name: "Next token" }));
    await waitFor(() => expect(stripTexts(region)).toHaveLength(3));
    const strip = within(region).getByRole("listbox", { name: "The text so far" });
    await userEvent.click(within(strip).getAllByRole("option")[2] as HTMLElement);
    await waitFor(() => expect(inspects.some((request) => request.text === "Hix")).toBe(true));
    const top = await screen.findByRole("listbox", { name: "Tokens of the prompt" });
    await waitFor(() => expect(within(top).getAllByRole("option")).toHaveLength(3));
    expect(within(top).getAllByRole("option")[2]).toHaveClass("token--generated");
    expect(within(top).getAllByRole("option")[2]).toHaveAttribute("aria-selected", "true");
  });

  it("races the cache against recomputing, and says when the two wrote the same text", async () => {
    const generates: GenerateRequest[] = [];
    fakeFetch(routes([], generates));
    renderAt(`/explore?run=${NEW}`);
    const region = await stepThrough();
    await userEvent.click(within(region).getByRole("button", { name: "Race: cache on against cache off" }));
    await waitFor(() => expect(region).toHaveTextContent("Identical"));
    expect(generates.map((request) => request.use_cache)).toEqual([true, false]);
    expect(generates.every((request) => request.text === "Hi" && request.seed === 0 && request.max_new_tokens === 20)).toBe(true);
    expect(region).toHaveTextContent("3 times as fast");
  });

  it("says when the two runs of the race wrote different text", async () => {
    const generates: GenerateRequest[] = [];
    fakeFetch(routes([], generates, { "POST /api/generate": generateRoute(generates, { differWithoutCache: true }) }));
    renderAt(`/explore?run=${NEW}`);
    const region = await stepThrough();
    await userEvent.click(within(region).getByRole("button", { name: "Race: cache on against cache off" }));
    await waitFor(() => expect(region).toHaveTextContent("Different"));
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

  it("lines the two up when they share a tokeniser, and offers the run's first checkpoint against its last", async () => {
    fakeFetch(routes([], []));
    renderAt(`/explore?run=${NEW}`);
    const before = await screen.findByRole("region", { name: "Compare" });
    await userEvent.click(within(before).getByRole("button", { name: "First checkpoint against the last of this run" }));
    // The first checkpoint changed too, so the panels (Compare among them) are shown again once it has run.
    await waitFor(() => expect(within(screen.getByRole("region", { name: "Compare" })).getAllByRole("listbox")).toHaveLength(2));
    const region = screen.getByRole("region", { name: "Compare" });
    expect(within(region).getByRole("combobox", { name: "Second checkpoint" })).toHaveValue("200");
    expect(screen.getAllByRole("combobox", { name: "Checkpoint" })[0]).toHaveValue("100");
    expect(region).not.toHaveTextContent("not aligned token for token");
  });
});
