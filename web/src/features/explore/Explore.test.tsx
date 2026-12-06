import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import userEvent from "@testing-library/user-event";
import { Route, Routes, useLocation } from "react-router";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import type { InspectRequest, KindInfo, RunInfo, TokeniserInfo, TraceRequest } from "../../api/types";
import { fakeEventSource, fakeFetch, type Routes as FakeRoutes } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { ExploreScreen } from "./ExploreScreen";
import { NO_WALKTHROUGH } from "./ExploreView";
import { fakeTrace } from "./traceFixture";
import { privateModelConsentScope } from "../../components/PrivateModelConsent";
import { clearChatHandoff, openChatHandoff } from "../chat/chatHandoff";

const NEW = "aaaaaaaaaaaa";
const OLD = "bbbbbbbbbbbb";
const ENCODER = "eeeeeeeeeeee";

function run(id: string, overrides: Partial<RunInfo> = {}): RunInfo {
  return {
    id,
    kind: "gpt",
    config: { dataset_id: "dddddddddddd", tokeniser_id: "cccccccccccc", n_layer: 2, n_head: 2, n_embd: 4, block_size: 8, sample_prompt: "Hi!" },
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

function kind(panels: string[]): KindInfo {
  return { id: "gpt", name: "Text generator (GPT)", capabilities: ["generate"], explore_panels: panels, abilities: [], settings: { presets: {}, fields: [] } };
}

const ALL_PANELS = ["tokens", "embeddings", "attention", "layers", "odds", "step", "compare"];

const tokeniser: TokeniserInfo = { id: "cccccccccccc", type: "char", dataset_id: "dddddddddddd", vocab_size: 10, status: "ready", created_at: "", error: null };

const ARCH = { kind: "gpt", n_layer: 2, n_head: 2, n_embd: 4, block_size: 8, vocab_size: 10, parameters: 1234 };

const candidates = (shift = 0) =>
  [0.5, 0.3, 0.2].map((prob, index) => ({ id: index + 1, text: ["a", "b", "c"][index] as string, logit: 3 - index, prob: index === 0 ? prob + shift : prob - shift / 2 }));

/** Answers `/api/inspect` the way the server would, one token per character, and records each request. */
function inspectRoute(requests: InspectRequest[], overrides: Record<string, unknown> = {}) {
  return (init: RequestInit | undefined) => {
    const body = JSON.parse(String(init?.body)) as InspectRequest;
    requests.push(body);
    const chars = [...(body.text ?? "")];
    const T = chars.length;
    const position = body.position ?? T - 1;
    const parts = body.parts ?? [];
    const result: Record<string, unknown> = {
      tokens: chars.map((char, index) => ({ id: index + 1, text: char })),
      arch: ARCH,
      truncated: false,
      unknown: [],
      position,
      ...overrides,
    };
    const vectors = chars.map((_, t) => [0.1 * t, -0.2, 0.3, 0]);
    if (parts.includes("embeddings")) result.embeddings = { token: vectors, position: vectors, sum: vectors.map((row) => row.map((value) => value * 2)) };
    const row = Array.from({ length: T }, (_, j) => (j <= position ? 1 / (position + 1) : 0));
    if (parts.includes("attention_row")) result.attention_row = [[row, row], [row, row]];
    if (parts.includes("attention_layer")) result.attention_layer = chars.map((_, i) => chars.map((__, j) => (j <= i ? 1 / (i + 1) : 0)));
    if (parts.includes("layers")) {
      result.layers = {
        resid_norm: [chars.map(() => 1), chars.map(() => 2), chars.map(() => 3)],
        lens: [candidates(), candidates(), candidates()],
        answer: { token: { id: 1, text: "a" }, trace: [{ rank: 7, prob: 0.02 }, { rank: 2, prob: 0.3 }, { rank: 1, prob: 0.5 }] },
      };
    }
    if (parts.includes("odds")) {
      const t = body.temperature ?? 1;
      result.odds = { raw: candidates(), adjusted: candidates(t < 1 ? 0.2 : 0) };
    }
    return { body: result };
  };
}

const excerpts: FakeRoutes = Object.fromEntries(
  ["char_tokeniser", "bpe_encode", "embeddings", "attention", "block", "unembed", "sample", "temperature", "top_k"].map((name) => [
    `/api/source/${name}`,
    { body: { name, file: "server/modellab/model/gpt.py", start_line: 1, code: `# ${name}` } },
  ]),
);

function routes(requests: InspectRequest[], overrides: FakeRoutes = {}): FakeRoutes {
  return {
    ...excerpts,
    "/api/runs": { body: [run(NEW), run(OLD, { checkpoints: [50] })] },
    "/api/kinds": { body: [kind(ALL_PANELS)] },
    "/api/tokenisers/cccccccccccc": { body: tokeniser },
    "POST /api/inspect": inspectRoute(requests),
    [`/api/runs/${NEW}/vocab-map?step=200`]: { body: [{ id: 1, text: "H", x: 0, y: 0 }, { id: 2, text: "i", x: 1, y: 1 }, { id: 3, text: "!", x: -1, y: 0.5 }] },
    [`POST /api/runs/${NEW}/neighbours`]: { body: [{ id: 2, text: "i", similarity: 0.5 }] },
    ...overrides,
  };
}

function renderAt(path: string) {
  return renderWithApp(
    <Routes>
      <Route path="/explore/*" element={<ExploreScreen />} />
      <Route path="/embeddings/inspect" element={<EncoderDestination />} />
    </Routes>,
    { path },
  );
}

function EncoderDestination() {
  const location = useLocation();
  return <p aria-label="Encoder destination">{location.pathname + location.search}</p>;
}

const never = () => new Promise<Response>(() => undefined);

afterEach(clearChatHandoff);

it("retains the original reply when recorded Explore is refused by the saved revision check", async () => {
  const revision = "a".repeat(64);
  const opening = openChatHandoff({ runId: NEW, step: 200, destination: "explore", selected: { turn: 1, step: 1 },
    consent: { scope: privateModelConsentScope(NEW, undefined), confirmed: false },
    turns: [{ role: "you", text: "  Which one?\n  " }, { role: "model", reply: {
      status: "stopped", prompt: "You:   Which one?   \nModel:", promptIds: [1, 2, 3],
      context: { segments: [], window: 3, total: 3, dropped: 0 },
      steps: [7, 8].map((id, index) => ({ index, token: { id, text: "�" }, candidates: [],
        ms: 1, cache_used: true, computed_positions: 3, reused_positions: 0 })),
      generation: { run_id: NEW, step: 200, revision, max_new_tokens: 10, seed: 1, temperature: 1, top_k: null, use_cache: true, forced: {} },
      text: "é  ", canonicalPrefix: true, ids: null, seed: 1, maxNewTokens: 10, error: null,
    } }],
  });
  expect(opening).toHaveProperty("key");
  if (!("key" in opening)) throw new Error(opening.error);
  const ordinary: InspectRequest[] = [];
  const traced: unknown[] = [];
  const net = fakeFetch(routes(ordinary, {
    "/api/runs?read_only=true": { body: [run(NEW)] },
    "POST /api/chat/inspect-token": init => {
      traced.push(JSON.parse(String(init?.body)));
      return { status: 409, body: { error: { code: "chat_checkpoint_changed", message: "The original saved step changed.", hint: null } } };
    },
  }));
  renderAt(`/explore?reply=${opening.key}`);
  expect((await screen.findByLabelText("Exact reply text")).textContent).toBe("é  ");
  expect(screen.getByLabelText("Exact original message").textContent).toBe("  Which one?\n  ");
  expect(traced).toHaveLength(0);
  await userEvent.click(await screen.findByRole("button", { name: "Calculate this token’s path" }));
  expect(await screen.findByText("The original saved step changed.")).toBeVisible();
  expect(traced).toEqual([{ run_id: NEW, step: 200, revision, ids: [2, 3, 7] }]);
  expect(screen.getByLabelText("Exact reply text").textContent).toBe("é  ");
  expect(ordinary).toHaveLength(0);
  expect(net.mock.calls.some(([url]) => String(url).includes("/api/generate"))).toBe(false);
});

function partsOf(requests: InspectRequest[], part: string): InspectRequest[] {
  return requests.filter((request) => (request.parts ?? []).includes(part as never));
}

describe("Explore", () => {
  beforeEach(() => {
    fakeEventSource();
  });

  it.each([
    ["&step=12", "12"],
    ["&step=-1", "-1"],
    ["&step=", ""],
    ["&step=9007199254740993", "9007199254740993"],
    ["", "24"],
  ])("opens the shared encoder inspector with step suffix %j and sends no GPT request", async (suffix, step) => {
    const requests: InspectRequest[] = [];
    fakeFetch(routes(requests, { "/api/runs": { body: [run(NEW), run(ENCODER, { kind: "embedding", checkpoints: [0, 24] })] } }));
    renderAt(`/explore?run=${ENCODER}${suffix}&text=legacy+prompt&ids=1,2&panel=odds`);
    expect((await screen.findByLabelText("Encoder destination")).textContent)
      .toBe(`/embeddings/inspect?run=${ENCODER}&step=${step}`);
    expect(requests).toHaveLength(0);
  });

  it("keeps encoders out of the GPT default, its picker and direct second-run input", async () => {
    const requests: InspectRequest[] = [];
    fakeFetch(routes(requests, { "/api/runs": { body: [run(ENCODER, { kind: "embedding" }), run(NEW), run(OLD)] } }));
    renderAt(`/explore?panel=compare&run2=${ENCODER}`);
    expect(await screen.findByRole("combobox", { name: "Run" })).toHaveValue(NEW);
    const picker = await screen.findByRole("combobox", { name: "Second run" });
    expect(within(picker).queryByRole("option", { name: /eeeeee/ })).not.toBeInTheDocument();
    expect(requests.length).toBeGreaterThan(0);
    expect(requests.every((request) => request.run_id !== ENCODER)).toBe(true);
  });

  it.each([
    ["/explore", 70],
    [`/explore?run=${NEW}&step=25`, 25],
  ] as const)("opens a connected archive containing only snapshots at %s", async (path, expectedStep) => {
    const requests: InspectRequest[] = [];
    fakeFetch(routes(requests, { "/api/runs": { body: [run(NEW, {
      checkpoints: [], snapshots: [25, 70], steps_available: [25, 70], archived: true, archive_connected: true,
    })] } }));
    renderAt(path);
    expect(await screen.findByText("Archived run.")).toBeVisible();
    const picker = screen.getByRole("combobox", { name: "Checkpoint or snapshot" });
    expect(picker).toHaveValue(String(expectedStep));
    expect(within(picker).getByRole("option", { name: /25.*snapshot/ })).toBeInTheDocument();
    await waitFor(() => expect(requests.some((request) => request.run_id === NEW && request.step === expectedStep)).toBe(true));
  });
  it("links its guide from the header, before the panels, as well as from the lesson below them", async () => {
    fakeFetch(routes([]));
    renderAt("/explore");
    const lede = await screen.findByText(/One checkpoint opened up/);
    expect(within(lede).getByRole("link", { name: "Read the guide to this screen" })).toHaveAttribute("href", expect.stringContaining("5-explore-inside-one-checkpoint"));
  });

  it("says it is loading", () => {
    fakeFetch(routes([], { "/api/runs": never }));
    renderAt("/explore");
    expect(screen.getByText("Loading runs…")).toBeInTheDocument();
  });

  it("says when there is nothing to explore yet, and offers to train a model", async () => {
    fakeFetch(routes([], { "/api/runs": { body: [run(NEW, { checkpoints: [], status: "running" })] } }));
    renderAt("/explore");
    expect(await screen.findByRole("heading", { name: "Nothing to explore yet" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Train a model" })).toHaveAttribute("href", "/train");
  });

  it("shows the server's error", async () => {
    fakeFetch(routes([], { "/api/runs": { status: 500, body: { error: { code: "server_error", message: "Could not list runs.", hint: "Look at the log." } } } }));
    renderAt("/explore");
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Could not list runs.");
    expect(alert).toHaveTextContent("Look at the log.");
  });

  it("shows why a prompt could not be run", async () => {
    fakeFetch(
      routes([], {
        "POST /api/inspect": { status: 404, body: { error: { code: "checkpoint_not_found", message: "There is no checkpoint at step 7.", hint: "Choose one of the run's checkpoints." } } },
      }),
    );
    renderAt(`/explore?run=${NEW}&step=7`);
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("There is no checkpoint at step 7.");
  });

  it("opens the newest run's latest checkpoint with its sample prompt, the last token chosen", async () => {
    const requests: InspectRequest[] = [];
    fakeFetch(routes(requests));
    renderAt("/explore");
    const strip = await screen.findByRole("listbox", { name: "Tokens of the prompt" });
    expect(within(strip).getAllByRole("option")).toHaveLength(3);
    expect(within(strip).getAllByRole("option")[2]).toHaveAttribute("aria-selected", "true");
    expect(requests[0]).toMatchObject({ run_id: NEW, step: 200, text: "Hi!" });
    expect(screen.getByRole("combobox", { name: "Checkpoint" })).toHaveValue("200");
    expect(screen.getByRole("textbox", { name: "Prompt" })).toHaveValue("Hi!");
    expectEveryControlExplained();
    await expectGlossaryAtFirstUseSoon();
  });

  it("shows one panel at a time, the next-token odds first, and shows and focuses the one chosen from the index", async () => {
    const requests: InspectRequest[] = [];
    fakeFetch(routes(requests));
    renderAt("/explore");
    const index = await screen.findByRole("navigation", { name: "Panels on this page" });
    expect(await screen.findByRole("region", { name: "Next-token odds" })).toBeVisible();
    expect(within(index).getByRole("button", { name: "Panel 1 of 11: Next-token odds" })).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByRole("region", { name: "Layers" })).not.toBeInTheDocument();
    expect(requests.flatMap((request) => request.parts ?? [])).not.toContain("layers");
    await userEvent.click(within(index).getByRole("link", { name: "Layers" }));
    const layers = await screen.findByRole("region", { name: "Layers" });
    expect(layers).toHaveFocus();
    expect(screen.queryByRole("region", { name: "Next-token odds" })).not.toBeInTheDocument();
    expect(within(index).getByRole("link", { name: "Layers" })).toHaveAttribute("aria-current", "page");
    expect(within(index).getByRole("button", { name: "Panel 6 of 11: Layers" })).toBeInTheDocument();
    // Its neighbours are one action away, under it and by the arrow keys in the index.
    const neighbours = screen.getByRole("navigation", { name: "Neighbouring panels" });
    expect(within(neighbours).getByRole("link", { name: /Previous: Attention/ })).toBeInTheDocument();
    await userEvent.click(within(neighbours).getByRole("link", { name: /Next: Which parts made the answer/ }));
    expect(await screen.findByText(/No attribution or switching off for this model/)).toHaveFocus();
    within(index).getByRole("link", { name: "Which parts made the answer" }).focus();
    await userEvent.keyboard("{ArrowUp}");
    expect(await screen.findByRole("region", { name: "Layers" })).toBeVisible();
    expect(within(index).getByRole("link", { name: "Layers" })).toHaveFocus();
    // The chosen token stays in reach beside the index.
    expect(within(screen.getByRole("group", { name: "Chosen token" })).getByText("of", { exact: false })).toHaveTextContent("Token 2 of 0–2");
  });

  it("opens the run, checkpoint, prompt and token named in the address", async () => {
    const requests: InspectRequest[] = [];
    fakeFetch(routes(requests, { [`/api/runs/${OLD}/vocab-map?step=50`]: { body: [] }, [`POST /api/runs/${OLD}/neighbours`]: { body: [] } }));
    renderAt(`/explore?run=${OLD}&step=50&text=abcd&pos=1`);
    const strip = await screen.findByRole("listbox", { name: "Tokens of the prompt" });
    expect(within(strip).getAllByRole("option")[1]).toHaveAttribute("aria-selected", "true");
    await waitFor(() => expect(partsOf(requests, "odds")[0]).toMatchObject({ run_id: OLD, step: 50, text: "abcd", position: 1 }));
  });

  it("re-requests the token's views with its position when another token is chosen, but not the embeddings", async () => {
    const requests: InspectRequest[] = [];
    fakeFetch(routes(requests));
    renderAt("/explore");
    const strip = await screen.findByRole("listbox", { name: "Tokens of the prompt" });
    // Each panel asks for its parts when first shown; show the embeddings, attention and layers.
    const index = await screen.findByRole("navigation", { name: "Panels on this page" });
    for (const name of ["Embeddings", "Attention", "Layers"]) await userEvent.click(within(index).getByRole("link", { name }));
    await waitFor(() => expect(partsOf(requests, "odds")).toHaveLength(1));
    await waitFor(() => expect(partsOf(requests, "embeddings")).toHaveLength(1));
    expect(partsOf(requests, "odds")[0]?.position).toBe(2);

    await userEvent.click(within(strip).getAllByRole("option")[0] as HTMLElement);
    await waitFor(() => expect(partsOf(requests, "odds").at(-1)?.position).toBe(0));
    await waitFor(() => expect(partsOf(requests, "attention_row").at(-1)?.position).toBe(0));
    await waitFor(() => expect(partsOf(requests, "layers").at(-1)?.position).toBe(0));
    expect(within(strip).getAllByRole("option")[0]).toHaveAttribute("aria-selected", "true");
    expect(partsOf(requests, "embeddings")).toHaveLength(1);
  });

  it("keeps odds while sampling settings update, but waits for odds belonging to a newly chosen token", async () => {
    const requests: InspectRequest[] = [];
    const inspect = inspectRoute(requests);
    let release = () => undefined as void;
    const hold = new Promise<void>((resolve) => { release = resolve; });
    fakeFetch(routes(requests, {
      "POST /api/inspect": async (init) => {
        const response = inspect(init);
        const body = JSON.parse(String(init?.body)) as InspectRequest;
        if (body.parts?.includes("odds") && (body.position === 0 || body.temperature === 0.5)) await hold;
        return response;
      },
    }));
    renderAt("/explore");
    const odds = within(await screen.findByRole("region", { name: "Next-token odds" }));
    const previous = /The likeliest next tokens after "!"/;
    const next = /The likeliest next tokens after "H"/;
    await odds.findByRole("list", { name: previous });
    fireEvent.change(odds.getByRole("spinbutton", { name: "Temperature value" }), { target: { value: "0.5" } });
    await waitFor(() => expect(partsOf(requests, "odds").at(-1)).toMatchObject({ position: 2, temperature: 0.5 }));
    expect(odds.getByRole("list", { name: previous })).toBeVisible();
    const tokens = await screen.findByRole("listbox", { name: "Tokens of the prompt" });
    await userEvent.click(within(tokens).getAllByRole("option")[0]!);
    await waitFor(() => expect(partsOf(requests, "odds").at(-1)).toMatchObject({ position: 0, temperature: 0.5 }));
    expect(odds.getByText(/Working out the odds/)).toBeVisible();
    expect(odds.queryByRole("list", { name: previous })).not.toBeInTheDocument();
    expect(odds.queryByRole("list", { name: next })).not.toBeInTheDocument();
    act(() => release());
    expect(await odds.findByRole("list", { name: next })).toBeVisible();
  });

  it("explains the stream and visible tokens for models with those switches off", async () => {
    const initial = run(NEW);
    fakeFetch(routes([], { "/api/runs": { body: [{ ...initial, config: { ...initial.config, use_residual: false, use_causal_mask: false } }] } }));
    renderAt("/explore?panel=layers");
    const title = await screen.findByRole("heading", { name: "The residual stream, block by block" });
    const help = title.closest("aside")!;
    expect(help).toHaveTextContent("With residual connections off, the attention output replaces the stream");
    expect(help).toHaveTextContent("With the causal mask on, the first token can attend only to itself.");
    expect(help).toHaveTextContent("With the mask off, it can also attend to later tokens.");
  });

  it("shows only the panels the model's kind lists, and asks only for their parts", async () => {
    const requests: InspectRequest[] = [];
    fakeFetch(routes(requests, { "/api/kinds": { body: [kind(["tokens", "attention"])] } }));
    renderAt("/explore");
    // With no odds, it opens on the first panel the model has.
    expect(await screen.findByRole("region", { name: "Tokens" })).toBeInTheDocument();
    const index = screen.getByRole("navigation", { name: "Panels on this page" });
    await userEvent.click(within(index).getByRole("link", { name: "Attention" }));
    expect(await screen.findByRole("region", { name: "Attention" })).toBeInTheDocument();
    await waitFor(() => expect(partsOf(requests, "attention_row")).toHaveLength(1));
    for (const name of ["Embeddings", "Layers", "Next-token odds", "Step through", "Compare"]) {
      expect(within(index).queryByRole("link", { name })).not.toBeInTheDocument();
      expect(screen.queryByRole("region", { name })).not.toBeInTheDocument();
    }
    expect(requests.flatMap((request) => request.parts ?? [])).not.toContain("odds");
    expect(requests.flatMap((request) => request.parts ?? [])).not.toContain("embeddings");
    expect(requests.flatMap((request) => request.parts ?? [])).not.toContain("layers");
  });

  it("notes a prompt cut to the context, and unknown tokens", async () => {
    fakeFetch(routes([], { "POST /api/inspect": inspectRoute([], { truncated: true, unknown: [1] }) }));
    renderAt("/explore?panel=tokens");
    const tokens = await screen.findByRole("region", { name: "Tokens" });
    await waitFor(() => expect(tokens).toHaveTextContent("longer than the model's context of 8 tokens"));
    expect(tokens).toHaveTextContent("1 token is the unknown token");
    const strip = screen.getByRole("listbox", { name: "Tokens of the prompt" });
    expect(within(strip).getAllByRole("option")[1]).toHaveClass("token--unknown");
  });

  it("re-requests only the odds when the temperature changes, and says what it did", async () => {
    const requests: InspectRequest[] = [];
    fakeFetch(routes(requests));
    renderAt("/explore");
    const index = await screen.findByRole("navigation", { name: "Panels on this page" });
    for (const name of ["Embeddings", "Attention", "Layers", "Next-token odds"]) await userEvent.click(within(index).getByRole("link", { name }));
    const odds = await screen.findByRole("region", { name: "Next-token odds" });
    await waitFor(() => expect(partsOf(requests, "odds")).toHaveLength(1));
    await waitFor(() => expect(partsOf(requests, "layers")).toHaveLength(1));
    await waitFor(() => expect(partsOf(requests, "attention_row")).toHaveLength(1));
    await waitFor(() => expect(partsOf(requests, "embeddings")).toHaveLength(1));
    const before = requests.length;

    const box = within(odds).getByRole("spinbutton", { name: "Temperature value" });
    fireEvent.change(box, { target: { value: "0.5" } });
    await waitFor(() => expect(partsOf(requests, "odds").at(-1)?.temperature).toBe(0.5));
    expect(requests.slice(before).every((request) => request.parts?.length === 1 && request.parts[0] === "odds")).toBe(true);
    await waitFor(() => expect(odds).toHaveTextContent('Temperature 0.5 sharpens the odds: the top token "a" went from 50% to 70%.'));
    expect(within(odds).getByRole("slider", { name: "Temperature" })).toHaveValue("0.5");
  });

  it("explains a model with no learned position table instead of failing", async () => {
    const requests: InspectRequest[] = [];
    const real = inspectRoute(requests);
    const withoutPositions = (init: RequestInit | undefined) => {
      const answer = real(init) as { body: Record<string, unknown> };
      const embeddings = answer.body.embeddings as { token: number[][] } | undefined;
      if (embeddings) answer.body.embeddings = { token: embeddings.token, position: null, sum: null };
      return answer;
    };
    fakeFetch(routes(requests, { "POST /api/inspect": withoutPositions }));
    renderAt("/explore?panel=embeddings");
    const panel = await screen.findByRole("region", { name: "Embeddings" });
    expect(await within(panel).findByText(/This model has no learned position table/)).toBeInTheDocument();
    expect(within(panel).queryByRole("alert")).toBeNull();
    expect(panel).not.toHaveTextContent("plus a row for where it stands");
    expect(within(panel).queryByText(/Position \d+ embedding/)).toBeNull();
  });

  it("explains the Python limit for the local dummy kind's working token and embedding panels", async () => {
    const base = run(NEW);
    const dummy = { ...kind(["tokens", "embeddings"]), id: "dummy" };
    const fetcher = fakeFetch(routes([], {
      "/api/runs": { body: [{ ...base, kind: dummy.id }] },
      "/api/kinds": { body: [dummy] },
      "POST /api/inspect": inspectRoute([], { arch: { ...ARCH, kind: dummy.id } }),
    }));
    renderAt(`/explore?run=${NEW}&panel=tokens`);
    for (const name of ["Tokens", "Embeddings"]) {
      if (name === "Embeddings") await userEvent.click(within(screen.getByRole("navigation", { name: "Panels on this page" })).getByRole("link", { name }));
      const region = within(await screen.findByRole("region", { name }));
      expect(await region.findByText(/Python program.*hand-written GPT/)).toBeInTheDocument();
      expect(region.queryByRole("button", { name: /Reproduce/ })).toBeNull();
    }
    expect(fetcher.mock.calls.some(([path]) => String(path).includes("/api/snippets/"))).toBe(false);
  });

  it("opens one head's whole pattern when its cell is clicked", async () => {
    const requests: InspectRequest[] = [];
    fakeFetch(routes(requests));
    renderAt("/explore?panel=attention");
    const attention = await screen.findByRole("region", { name: "Attention" });
    const head = await within(attention).findByRole("button", { name: /Layer 1, head 0/ });
    expect(within(attention).getByRole("link", { name: "Transformer Explainer" })).toBeInTheDocument();
    await userEvent.click(head);
    await waitFor(() => expect(partsOf(requests, "attention_layer")[0]).toMatchObject({ layer: 1, head: 0 }));
    expect(await within(attention).findByRole("group", { name: /Layer 1, head 0: every token's attention/ })).toBeInTheDocument();
  });

  it.each([
    { name: "legacy GPT", modelKind: "gpt", config: {}, weights: [1, 0, 0], later: "masked", last: "masked" },
    { name: "GPT with the mask on", modelKind: "gpt", config: { use_causal_mask: true }, weights: [1, 0, 0], later: "masked", last: "masked" },
    { name: "GPT with the mask off", modelKind: "gpt", config: { use_causal_mask: false }, weights: [0.25, 0.75, 0], later: "75%", last: "0%" },
    { name: "another model kind", modelKind: "other", config: { use_causal_mask: true }, weights: [1, 0, 0], later: "0%", last: "0%" },
  ])("shows the later tokens' attention for $name", async ({ modelKind, config, weights, later, last }) => {
    const selectedRun = run(NEW);
    const inspect = inspectRoute([], { arch: { ...ARCH, kind: modelKind } });
    fakeFetch(routes([], {
      "/api/runs": { body: [{ ...selectedRun, kind: modelKind, config: { ...selectedRun.config, ...config } }] },
      "/api/kinds": { body: [{ ...kind(["tokens", "attention"]), id: modelKind }] },
      "POST /api/inspect": (init) => {
        const response = inspect(init);
        if (response.body.attention_row) response.body.attention_row = [[weights, weights], [weights, weights]];
        if (response.body.attention_layer) response.body.attention_layer = [weights, [0.5, 0.5, 0], [0.25, 0.25, 0.5]];
        return response;
      },
    }));
    renderAt("/explore?text=Hi!&pos=0&panel=attention");
    const attention = await screen.findByRole("region", { name: "Attention" });
    const head = await within(attention).findByRole("button", { name: /Layer 0, head 0/ });
    const overlay = attention.querySelector(".attn-tokens");
    expect(overlay?.children[1]).toHaveTextContent(`i${later}`);
    expect(overlay?.children[1]).toHaveAttribute("title", later === "masked" ? expect.stringMatching(/causal mask/) : later);
    expect(head.querySelectorAll("rect")).toHaveLength(later === "masked" ? 1 : 3);
    if (later === "75%") {
      await userEvent.click(within(attention).getByRole("checkbox", { name: /Scale each strip/ }));
      expect(head).toHaveTextContent("largest 75%");
    }

    await userEvent.click(head);
    const map = await within(attention).findByRole("group", { name: /Layer 0, head 0: every token's attention/ });
    const figure = within(map.closest("figure")!);
    const legend = figure.getByRole("img", { name: /Colour scale/ });
    if (later === "masked") expect(legend).toHaveAccessibleName(/masked/);
    else expect(legend).not.toHaveAccessibleName(/masked/);
    act(() => map.focus());
    await userEvent.keyboard("{ArrowRight}");
    expect(figure.getByTestId("heatmap-readout")).toHaveTextContent(`H → i: ${later}`);
    await userEvent.keyboard("{End}");
    expect(figure.getByTestId("heatmap-readout")).toHaveTextContent(`H → !: ${last}`);
  });

  it("keeps later tokens in the unmasked side's attention strips when comparing runs", async () => {
    const unmasked = run(OLD, { checkpoints: [50] });
    unmasked.config.use_causal_mask = false;
    const inspect = inspectRoute([]);
    fakeFetch(routes([], {
      "/api/runs": { body: [run(NEW), unmasked] },
      "POST /api/inspect": (init) => {
        const response = inspect(init);
        const { run_id } = JSON.parse(String(init?.body)) as InspectRequest;
        if (run_id === OLD && response.body.attention_row) {
          const row = [0.25, 0.75, 0];
          response.body.attention_row = [[row, row], [row, row]];
        }
        return response;
      },
    }));
    renderAt(`/explore?run=${NEW}&run2=${OLD}&step2=50&text=Hi!&pos=0`);
    const compare = await screen.findByRole("region", { name: "Compare" });
    const strips = await waitFor(() => {
      const found = within(compare).getAllByRole("img", { name: /Layer 0, head 0/ });
      expect(found).toHaveLength(2);
      return found;
    });
    expect(strips[0]?.querySelectorAll("rect")).toHaveLength(1);
    expect(strips[1]?.querySelectorAll("rect")).toHaveLength(3);
    expect(strips[1]).toHaveAccessibleName(/token 1\) 75%/);
  });

  it("keeps everything above the heads the same when another head is hovered while one is open", async () => {
    // Were the text above the grid to change, the grid would move under the pointer,
    // the pointer would leave the head, and the page would flicker without end.
    fakeFetch(routes([]));
    renderAt("/explore?panel=attention");
    const attention = await screen.findByRole("region", { name: "Attention" });
    await userEvent.click(await within(attention).findByRole("button", { name: /Layer 1, head 0/ }));
    await within(attention).findByRole("group", { name: /Layer 1, head 0: every token's attention/ });
    const over = attention.querySelector(".attn-over") as HTMLElement;
    const shape = () => Array.from(over.children, (child) => `${child.tagName}.${child.className}`);
    const before = shape();
    const note = "Hover over a token to see what it looks at in this head.";
    expect(within(over).getByText(note)).toBeInTheDocument();

    await userEvent.hover(within(attention).getByRole("button", { name: /Layer 0, head 1/ }));
    expect(within(over).getByText(/^Layer 0, head 1$/)).toBeInTheDocument();
    // Cut to two lines on screen, the whole sentence is kept in the tooltip.
    expect(within(over).getByText(/^Layer 0, head 1$/).closest("p")).toHaveAttribute("title", expect.stringMatching(/^Layer 0, head 1: the chosen token .+ looks most at .+\.$/));
    expect(within(over).getByText(note)).toBeInTheDocument();
    expect(shape()).toEqual(before);
  });

  it("runs a new prompt when it is submitted, not while it is typed", async () => {
    const requests: InspectRequest[] = [];
    fakeFetch(routes(requests));
    renderAt("/explore");
    const box = await screen.findByRole("textbox", { name: "Prompt" });
    await userEvent.clear(box);
    await userEvent.type(box, "Ho");
    expect(requests.some((request) => request.text === "Ho")).toBe(false);
    await userEvent.keyboard("{Enter}");
    await waitFor(() => expect(requests.some((request) => request.text === "Ho")).toBe(true));
    const strip = await screen.findByRole("listbox", { name: "Tokens of the prompt" });
    await waitFor(() => expect(within(strip).getAllByRole("option")).toHaveLength(2));
  });

  it("says when the run asked for has no checkpoint yet", async () => {
    fakeFetch(routes([], { "/api/runs": { body: [run(NEW, { checkpoints: [], status: "running" }), run(OLD)] } }));
    renderAt(`/explore?run=${NEW}`);
    expect(await screen.findByRole("heading", { name: "No checkpoint yet" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Watch the run" })).toHaveAttribute("href", `/runs/${NEW}`);
  });

  it("asks for a head's whole pattern only once a head is opened", async () => {
    const requests: InspectRequest[] = [];
    fakeFetch(routes(requests));
    renderAt("/explore?panel=attention");
    const attention = await screen.findByRole("region", { name: "Attention" });
    const head = await within(attention).findByRole("button", { name: /Layer 0, head 1/ });
    await waitFor(() => expect(partsOf(requests, "attention_row")).toHaveLength(1));
    await userEvent.hover(head);
    expect(partsOf(requests, "attention_layer")).toHaveLength(0);
    await userEvent.click(head);
    await waitFor(() => expect(partsOf(requests, "attention_layer")).toHaveLength(1));
  });

  it("requests the opened attention head and selected token, using the token ids the checkpoint actually read", async () => {
    const requests: unknown[] = [];
    fakeFetch(routes([], {
      "POST /api/snippets/attention_row": (init) => {
        requests.push(JSON.parse(String(init?.body)));
        return { body: { name: "attention_row", code: "print(row)", expects: "Prints the attention weights." } };
      },
    }));
    renderAt(`/explore?run=${NEW}&text=Hi!&pos=1&panel=attention`);
    const region = await screen.findByRole("region", { name: "Attention" });
    await userEvent.click(await within(region).findByRole("button", { name: /Layer 1, head 1/ }));
    expect(requests).toHaveLength(0);
    await userEvent.click(within(region).getByRole("button", { name: "Reproduce this in Python" }));
    await waitFor(() => expect(requests).toEqual([{ run_id: NEW, step: 200, ids: [1, 2, 3], position: 1, layer: 1, head: 1 }]));
  });

  it("traces the final answer's rank and probability through every stage", async () => {
    fakeFetch(routes([]));
    renderAt("/explore?panel=layers");
    const layers = await screen.findByRole("region", { name: "Layers" });
    const table = await within(layers).findByRole("table");
    const rows = within(table).getAllByRole("row").slice(1);
    expect(rows[0]).toHaveTextContent("after embeddings");
    expect(rows[0]).toHaveTextContent("7 of 10");
    expect(rows[0]).toHaveTextContent("2%");
    expect(rows[2]).toHaveTextContent("1 of 10");
    expect(within(layers).getByRole("list", { name: 'The probability of "a" at each stage' })).toHaveTextContent("after block 0");
    expect(layers).toHaveTextContent("It becomes the top guess only after the last block.");
  });

  it("does not let a late answer for earlier settings replace the odds for the current ones", async () => {
    const requests: InspectRequest[] = [];
    let release: (() => void) | null = null;
    const answer = inspectRoute(requests);
    fakeFetch(
      routes(requests, {
        "POST /api/inspect": async (init) => {
          const body = JSON.parse(String(init?.body)) as InspectRequest;
          // The answer for temperature 0.5 is held back until after 0.8's has arrived.
          if (body.temperature === 0.5) await new Promise<void>((resolve) => (release = resolve));
          return answer(init);
        },
      }),
    );
    renderAt("/explore");
    const odds = await screen.findByRole("region", { name: "Next-token odds" });
    await waitFor(() => expect(partsOf(requests, "odds")).toHaveLength(1));
    const box = within(odds).getByRole("spinbutton", { name: "Temperature value" });
    fireEvent.change(box, { target: { value: "0.5" } });
    await waitFor(() => expect(release).not.toBeNull());
    fireEvent.change(box, { target: { value: "0.8" } });
    await waitFor(() => expect(odds).toHaveTextContent("Temperature 0.8 sharpens the odds"));
    act(() => release?.());
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(odds).toHaveTextContent("Temperature 0.8 sharpens the odds");
    expect(odds).not.toHaveTextContent("Temperature 0.5");
  });

  describe("the walkthrough", () => {
    const withWalkthrough = { ...kind(ALL_PANELS), abilities: ["walkthrough"] };
    const traceRoute: FakeRoutes = {
      "POST /api/inspect/trace": (init) => {
        const body = JSON.parse(String(init?.body)) as TraceRequest;
        const tokens = (body.ids ?? []).map((id) => ({ id, text: "Hi!"[id - 1] ?? "?" }));
        return { body: fakeTrace(tokens, body.position ?? tokens.length - 1, body.head ?? 0) };
      },
    };

    it("says why, in its place, for a kind without it", async () => {
      fakeFetch(routes([]));
      renderAt("/explore?panel=walkthrough");
      expect(await screen.findByText(`No walkthrough for this model: ${NO_WALKTHROUGH}`)).toHaveAttribute("data-section", "walkthrough");
      expect(screen.queryByRole("heading", { name: "Walkthrough" })).not.toBeInTheDocument();
    });

    it("follows the chosen token when the model offers it, asking with the prompt's ids", async () => {
      const traces: TraceRequest[] = [];
      fakeFetch(
        routes([], {
          "/api/kinds": { body: [withWalkthrough] },
          "POST /api/inspect": inspectRoute([], { arch: { ...ARCH, abilities: ["walkthrough"], unavailable: {}, has_mlp: true } }),
          "POST /api/inspect/trace": (init) => {
            traces.push(JSON.parse(String(init?.body)) as TraceRequest);
            return (traceRoute["POST /api/inspect/trace"] as (init: RequestInit | undefined) => { body: unknown })(init);
          },
        }),
      );
      renderAt("/explore?panel=walkthrough");
      expect(await screen.findByRole("heading", { name: "Walkthrough" })).toBeInTheDocument();
      expect(await screen.findByTestId("walk-current")).toHaveAttribute("data-step", "tok_emb");
      expect(traces).toEqual([{ run_id: NEW, step: 200, ids: [1, 2, 3], position: 2, head: 0 }]);
    });

    it("says why, in its place, when the model's build rules it out", async () => {
      fakeFetch(
        routes([], {
          "/api/kinds": { body: [withWalkthrough] },
          "POST /api/inspect": inspectRoute([], { arch: { ...ARCH, abilities: [], unavailable: { walkthrough: "This model cannot be followed step by step." }, has_mlp: true } }),
        }),
      );
      renderAt("/explore?panel=walkthrough");
      expect(await screen.findByText("No walkthrough for this model: This model cannot be followed step by step.")).toBeInTheDocument();
      expect(screen.queryByRole("heading", { name: "Walkthrough" })).not.toBeInTheDocument();
    });
  });
});
