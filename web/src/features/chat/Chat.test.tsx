import { expectEveryControlExplained } from "../../test/explained";
import { QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, Route, RouterProvider, Routes, useLocation, useNavigate } from "react-router";
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import type { ChatMeasurement, ChatRequest, DatasetInfo, GenStep, KindInfo, RunInfo } from "../../api/types";
import { privateModelConsentScope } from "../../components/PrivateModelConsent";
import { fakeEventSource, fakeFetch, type Routes as FakeRoutes, streamResponse } from "../../test/fakes";
import { renderWithApp, testQueryClient } from "../../test/render";
import { ChatScreen } from "./ChatScreen";
import { clearChatHandoff, exploreChatPath, getChatHandoff, openChatHandoff, playbackChatPath } from "./chatHandoff";
import { pendingReply, streamReply } from "./streamReply";
import { ExploreScreen } from "../explore/ExploreScreen";

// Glossary links load the glossary on demand. Under Vitest its first load transforms and
// evaluates the module graph in this worker, a stall of up to a few tenths of a second on a
// busy two-core runner, charged to whichever test the worker was running when it settled.
// Loading it once here keeps every test's wait for what the screen itself does.
beforeAll(async () => {
  await import("../../content/guideGlossary");
});

const NEW = "aaaaaaaaaaaa";
const OLD = "bbbbbbbbbbbb";
const DATASET = "dddddddddddd";
const ENCODER = "eeeeeeeeeeee";
const gpt: KindInfo = {
  id: "gpt", name: "Text generator (GPT)", capabilities: ["generate"],
  explore_panels: [], abilities: [], settings: { presets: {}, fields: [] },
};
const encoder: KindInfo = { ...gpt, id: "embedding", name: "Scratch encoder", capabilities: ["embed"] };

function run(id: string, overrides: Partial<RunInfo> = {}): RunInfo {
  return {
    id,
    kind: "gpt",
    config: { dataset_id: DATASET, tokeniser_id: "cccccccccccc", n_layer: 1, n_head: 1, n_embd: 4, block_size: 8 },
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

const dataset: DatasetInfo = {
  id: DATASET,
  name: "Outpost docs",
  source_dir: null,
  files: [],
  skipped: [],
  train_chars: 10,
  val_chars: 1,
  created_at: "",
  preview: "",
};

/** A step that drew `text`; the likeliest candidate is always "a" (id 90), then the token itself. */
function step(index: number, text: string, id = index + 1): GenStep {
  return {
    index,
    token: { id, text },
    candidates: [
      { id: 90, text: "a", logit: 2, prob: 0.6 },
      { id, text, logit: 1, prob: 0.3 },
      { id: 91, text: "b", logit: 0, prob: 0.1 },
    ],
    ms: 1,
    cache_used: true,
    computed_positions: 1,
    reused_positions: 0,
  };
}

function data(event: unknown): string {
  return `data: ${JSON.stringify(event)}\n\n`;
}

/** The server's layout of the script (`chat/routes.py` `chat_prompt`). */
function scriptOf(body: ChatRequest): string {
  return `${body.messages.map((message) => `${message.role === "you" ? "You" : "Model"}: ${message.text.replace(/\r\n|\r|\n/g, " ")}\n`).join("")}Model:`;
}

/** Answers every chat with " ok" then a newline. */
function cannedChat(requests: ChatRequest[]) {
  return (init: RequestInit | undefined) => {
    const body = JSON.parse(String(init?.body)) as ChatRequest;
    requests.push(body);
    const prompt = scriptOf(body);
    // The prompt's ids, in miniature: one per character, its code.
    const ids = [...prompt].map((char) => char.charCodeAt(0));
    return streamResponse([data({ prompt, ids }), data(step(0, " ok")), data(step(1, "\n")), data({ done: true, text: "ok", ids: [1], total_ms: 2 })]);
  };
}

/** A stream the test writes to one event at a time. */
function liveStream() {
  const encoder = new TextEncoder();
  let controller: ReadableStreamDefaultController<Uint8Array> | undefined;
  const body = new ReadableStream<Uint8Array>({
    start(control) {
      controller = control;
    },
  });
  return {
    response: new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } }),
    send(event: unknown) {
      controller?.enqueue(encoder.encode(data(event)));
    },
    close() {
      controller?.close();
    },
  };
}

function routes(overrides: FakeRoutes = {}): FakeRoutes {
  return {
    "/api/runs": { body: [run(NEW), run(OLD, { checkpoints: [50] })] },
    "/api/kinds": { body: [gpt] },
    [`/api/datasets/${DATASET}`]: { body: dataset },
    "/api/source/generate_loop": { body: { name: "generate_loop", file: "server/modellab/model/sampling.py", start_line: 1, code: "# loop" } },
    "/api/source/chat_context": { body: { name: "chat_context", file: "server/modellab/chat/routes.py", start_line: 1, code: "# context" } },
    ...overrides,
  };
}

function LocationReadout() {
  const { pathname, search } = useLocation();
  return <p data-testid="chat-location">{pathname + search}</p>;
}

function MicroscopeDestination() {
  const navigate = useNavigate();
  return <><LocationReadout /><button type="button" onClick={() => navigate(-1)}>Browser Back</button></>;
}

function renderAt(path: string, realExplore = false) {
  return renderWithApp(
    <Routes>
      <Route path="/chat/*" element={<><ChatScreen /><LocationReadout /></>} />
      <Route path="/microscope" element={<MicroscopeDestination />} />
      <Route path="/explore" element={<>{realExplore ? <ExploreScreen /> : <p>Explore opened</p>}<LocationReadout /></>} />
    </Routes>,
    { path },
  );
}

function playbackReply(init: RequestInit | undefined, native = true) {
  const request: ChatRequest = JSON.parse(String(init?.body));
  const first = firstDecision("�", 195, 0.5);
  const prompt = experimentPrompt(request, [14, 28, 9]);
  return streamResponse([
    data({ ...prompt, generation: { ...prompt.generation, native_gpt: native } }),
    data({ ...first, reply_prefix: "�", candidates: [{ ...first.token, logit: 1, prob: 0.5 }, { id: 90, text: "a", logit: 0.7, prob: 0.38 }],
      sampling_evidence: { ...first.sampling_evidence, base_omitted_mass: 0.217, omitted_mass: 0.12 } }),
    data({ ...step(1, "�", 169), reply_prefix: "é " }),
    data({ done: true, text: "é ", ids: [195, 169], total_ms: 2, stop_reason: "token_limit" }),
  ]);
}

async function openPlayback() {
  renderAt(`/chat?run=${NEW}&step=200`, true);
  await say("Save these actual tokens");
  await userEvent.click(await screen.findByRole("button", { name: "Explain this reply" }));
  await userEvent.click(screen.getByRole("button", { name: "Play back this reply" }));
  return within(await screen.findByRole("region", { name: "Reply playback" }));
}

it("plays only recorded phases, pauses on manual selection and keeps the selected exact IDs after browser Back", async () => {
  const nesting = vi.spyOn(console, "error");
  const net = fakeFetch(routes({ "/api/runs?read_only=true": { body: [run(NEW)] }, "POST /api/chat": playbackReply }));
  const view = await openPlayback();
  expect(view.getByRole("heading", { name: "Read the retained input" })).toBeVisible();
  expectEveryControlExplained();
  expect(screen.getByLabelText("Exact reply text").textContent).toBe("é ");
  await userEvent.click(view.getByRole("button", { name: "Lookup" }));
  expect(view.getByText("Token embedding row 9")).toBeVisible();
  await userEvent.click(view.getByRole("button", { name: "Scores and chances" }));
  await userEvent.click(view.getByText("Exact recorded candidate values"));
  expect(view.getByRole("table", { name: "Recorded candidate scores and chances" })).toHaveTextContent("0.12");
  expect(view.getByRole("table", { name: "Recorded candidate scores and chances" })).toHaveTextContent("0.217");
  vi.useFakeTimers();
  try {
    fireEvent.click(view.getByRole("button", { name: "Play" }));
    act(() => vi.advanceTimersByTime(2_000));
    expect(view.getByRole("heading", { name: "Replay the recorded draw" })).toBeVisible();
    fireEvent.click(view.getByRole("button", { name: "Next token" }));
    expect(view.getByRole("button", { name: "Play" })).toBeVisible();
    fireEvent.click(view.getByRole("button", { name: "Append" }));
    act(() => vi.advanceTimersByTime(6_000));
    expect(view.getByLabelText("Recorded reply prefix").textContent).toBe("é ");
    fireEvent.click(view.getByRole("button", { name: "Play" }));
    fireEvent.click(view.getByRole("button", { name: "Stop playback" }));
    expect(view.getByRole("heading", { name: "Read the retained input" })).toBeVisible();
    fireEvent.click(view.getByRole("button", { name: "Previous token" }));
    fireEvent.click(view.getByRole("button", { name: "Next decision" }));
    fireEvent.click(view.getByRole("button", { name: "Play" }));
    act(() => vi.advanceTimersByTime(2_000));
    expect(view.getByRole("combobox", { name: "Reply token" })).toHaveValue("1");
    expect(view.getByRole("heading", { name: "Read the retained input" })).toBeVisible();
    fireEvent.click(view.getByRole("button", { name: "Next decision" }));
    expect(view.getByRole("button", { name: "Play" })).toBeDisabled();
    expect(view.getByText("The reply reached its token limit.")).toBeVisible();
  } finally {
    vi.useRealTimers();
  }
  expect(getChatHandoff()?.point.window?.ids).toEqual([9, 195]);
  const key = getChatHandoff()?.key;
  await userEvent.click(screen.getByRole("link", { name: "Open this token in the model microscope" }));
  await userEvent.click(await screen.findByRole("button", { name: "Browser Back" }));
  expect(await screen.findByRole("region", { name: "Reply playback" })).toBeVisible();
  // A paragraph holds only text and inline elements: a reply's actions carry their help, which
  // is a paragraph inside a block, so the line that holds them must not be a paragraph.
  expect(nesting.mock.calls.flat().map(String).filter(text => /descendant of|cannot contain a nested/.test(text))).toEqual([]);
  expect(getChatHandoff()?.key).toBe(key);
  expect(getChatHandoff()?.point.window?.ids).toEqual([9, 195]);
  expect(net.mock.calls.filter(([, init]) => init?.method === "POST").map(([path]) => path)).toEqual(["/api/chat"]);
});

it("discards late reconstruction after moving to another decision and can explicitly recalculate that decision", async () => {
  let finishFirst: ((response: { body: unknown }) => void) | undefined;
  const reads: Array<{ body: unknown; signal: AbortSignal | null | undefined }> = [];
  fakeFetch(routes({ "/api/runs?read_only=true": { body: [run(NEW)] }, "POST /api/chat": playbackReply,
    "POST /api/chat/inspect-token": init => {
      reads.push({ body: JSON.parse(String(init?.body)), signal: init?.signal });
      if (reads.length === 1) return new Promise(resolve => { finishFirst = resolve; });
      return { body: { position: 1, tokens: [{ id: 9, text: "current" }, { id: 195, text: "�" }], steps: [], truncated: false } };
    },
  }));
  const view = await openPlayback();
  await userEvent.click(await screen.findByRole("button", { name: "Calculate this token’s path" }));
  await waitFor(() => expect(reads).toHaveLength(1));
  await userEvent.click(view.getByRole("button", { name: "Next token" }));
  expect(reads[0]?.signal?.aborted).toBe(true);
  await act(async () => finishFirst?.({ body: { position: 1, tokens: [{ id: 28, text: "prior" }, { id: 9, text: "stale response" }], steps: [], truncated: false } }));
  expect(screen.queryByRole("heading", { name: "Reconstructed from the saved weights" })).not.toBeInTheDocument();
  await userEvent.click(await screen.findByRole("button", { name: "Calculate this token’s path" }));
  expect(await screen.findByRole("heading", { name: "Reconstructed from the saved weights" })).toBeVisible();
  expect(reads.map(read => read.body)).toEqual([
    { run_id: NEW, step: 200, revision: EXPERIMENT_REVISION, ids: [28, 9] },
    { run_id: NEW, step: 200, revision: EXPERIMENT_REVISION, ids: [9, 195] },
  ]);
  expect(screen.queryByText("stale response")).not.toBeInTheDocument();
});

it("shows recorded IDs and counters without assigning native model stages to a plugin reply", async () => {
  const plugInRun = run(NEW, { kind: "plugin" });
  const plugIn = { ...gpt, id: "plugin", name: "Plugin generator" };
  fakeFetch(routes({ "/api/runs": { body: [plugInRun] }, "/api/kinds": { body: [plugIn] },
    "/api/runs?read_only=true": { body: [plugInRun] }, "POST /api/chat": init => playbackReply(init, false) }));
  const view = await openPlayback();
  await userEvent.click(view.getByRole("button", { name: "Lookup" }));
  expect(view.getByText("Last input ID 9")).toBeVisible();
  expect(view.queryByText(/Token embedding row/)).not.toBeInTheDocument();
  await userEvent.click(view.getByRole("button", { name: "Layers and cache" }));
  expect(view.getByText("1 positions calculated")).toBeVisible();
  expect(view.queryByText(/Attention combines information/)).not.toBeInTheDocument();
});

it.each(["inspect-token", "check-point"] as const)("revokes a recorded reply when %s reports changed privacy", async operation => {
  const request = { run_id: NEW, step: 200, seed: 1, max_new_tokens: 2, messages: [{ role: "you" as const, text: "Hi" }] };
  const prompt = experimentPrompt(request, [1, 2]);
  const receipt = openChatHandoff({ runId: NEW, step: 200, selected: { turn: 0, step: 0 }, consent: { scope: privateModelConsentScope(NEW), confirmed: false },
    turns: [{ role: "model", reply: { ...pendingReply(request), status: "done", text: "Captured private writing",
      prompt: prompt.prompt, promptIds: prompt.ids, generation: { ...prompt.generation, step: 200, seed: 1, max_new_tokens: 2,
        temperature: 1, top_k: null, use_cache: true },
      context: { segments: [], window: 2, total: 2, dropped: 0 }, steps: [step(0, "a")] } }] });
  if (!("key" in receipt)) throw Error(receipt.error);
  fakeFetch(routes({ "/api/runs?read_only=true": { body: [run(NEW)] },
    [`POST /api/chat/${operation}`]: { status: 403, body: { error: { code: "private_training_data", message: "The model now requires permission." } } },
  }));
  renderAt(exploreChatPath(receipt.key, operation === "check-point"), true);
  const button = operation === "check-point" ? "Check the starting input" : "Calculate this token’s path";
  await userEvent.click(await screen.findByRole("button", { name: button }));
  expect(await screen.findByRole("heading", { name: "Recorded reply unavailable" })).toBeVisible();
  expect(screen.queryByLabelText("Exact reply text")).not.toBeInTheDocument();
  expect(getChatHandoff()).toBeNull();
});

it("mounts the retained ID table only when opened and pages the exact rows of a long record", async () => {
  const ids = Array.from({ length: 140 }, (_, index) => 7000 + index);
  const request = { run_id: NEW, step: 200, seed: 1, max_new_tokens: 2, messages: [{ role: "you" as const, text: "Hi" }] };
  const receipt = openChatHandoff({ runId: NEW, step: 200, selected: { turn: 0, step: 0 }, imported: true, consent: { scope: "", confirmed: false },
    turns: [{ role: "model", reply: { ...pendingReply(request), status: "done", text: "Long record", promptIds: ids,
      context: { segments: [], window: ids.length, total: ids.length, dropped: 0 }, steps: [step(0, "end")] } }] });
  if (!("key" in receipt)) throw Error(receipt.error);
  fakeFetch(routes({ "/api/runs?read_only=true": { body: [] } }));
  renderAt(playbackChatPath(receipt.key), true);
  expect(screen.queryByRole("table", { name: "Exact retained input IDs", hidden: true })).not.toBeInTheDocument();
  await userEvent.click(await screen.findByText("Exact retained input IDs"));
  const table = await screen.findByRole("table", { name: "Exact retained input IDs" });
  expect(within(table).getAllByRole("row")).toHaveLength(129);
  expect(within(table).getByRole("cell", { name: "7127" })).toBeVisible();
  expect(within(table).queryByRole("cell", { name: "7139" })).not.toBeInTheDocument();
  await userEvent.click(screen.getByRole("button", { name: "Next input rows" }));
  expect(within(table).getAllByRole("row")).toHaveLength(13);
  expect(within(table).getByRole("cell", { name: "7139" })).toBeVisible();
});

async function say(text: string) {
  const input = await screen.findByRole("textbox", { name: "Your message" });
  // Pasted, not typed: Testing Library's events for each key cost about 2.7 ms a character on
  // an idle Mac (65 ms for 24), about a second of each test's five when eight copies ran at
  // once, and the first test ran out of time under load. Only the box is drawn again as a key
  // is pressed, not the conversation (ChatTyping.test.tsx).
  await userEvent.click(input);
  await userEvent.paste(text);
  await userEvent.click(screen.getByRole("button", { name: "Send" }));
}

/** Opt into the teaching views before exercising their existing interactions. */
async function openTeachingTools() {
  const inspect = await screen.findByRole("checkbox", { name: "Inspect reply tokens" });
  if (!(inspect as HTMLInputElement).checked) await userEvent.click(inspect);
  const disclosure = screen.getByText("Explore context", { exact: true });
  if (!disclosure.closest("details")?.open) await userEvent.click(disclosure);
}

/** The polite live region that reads out each reply once it has ended. */
function liveRegion(): HTMLElement {
  const found = screen.getAllByRole("status").find((element) => element.classList.contains("visually-hidden"));
  if (!found) throw new Error("No live region for replies");
  return found;
}

function replyTokens(number: number): string[] {
  const strip = screen.getByRole("listbox", { name: `Reply ${number}, token by token` });
  return within(strip)
    .getAllByRole("option")
    .map((option) => option.querySelector(".token__text")?.textContent ?? "");
}

describe("Chat", () => {
  beforeEach(() => {
    fakeEventSource();
  });
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("says at once when the address names a step the run no longer has, and how to go on", async () => {
    // A saved-file limit removed step 150; the address still names it.
    const net = fakeFetch(routes({ "/api/runs": { body: [run(NEW, { checkpoints: [100, 200] })] } }));
    renderAt(`/chat?run=${NEW}&step=150`);
    const note = await screen.findByRole("note", { name: "Step 150 is not saved" });
    expect(note).toHaveTextContent(/This run’s saved steps do not include step 150, so Chat cannot reply from it/);
    expect(within(note).getByRole("link", { name: "Open step 200, its latest saved step" }))
      .toHaveAttribute("href", `/chat?run=${NEW}&step=200`);
    expect(net.mock.calls.some(([address, init]) => String(address).includes("/api/chat") && init?.method === "POST")).toBe(false);
  });

  it("chooses only models that advertise generation for the default and picker", async () => {
    fakeFetch(routes({
      "/api/runs": { body: [run(ENCODER, { kind: "embedding" }), run(NEW), run(OLD, { kind: "other-generator" })] },
      "/api/kinds": { body: [encoder, { ...gpt, capabilities: [] }, { ...gpt, id: "other-generator" }] },
    }));
    renderAt("/chat");
    const picker = await screen.findByRole("combobox", { name: "Run" });
    expect(picker).toHaveValue(OLD);
    expect(within(picker).getAllByRole("option")).toHaveLength(1);
  });

  it.each([
    ["&step=12", "12"],
    ["&step=-1", "-1"],
    ["&step=", ""],
    ["&step=9007199254740993", "9007199254740993"],
    ["", "24"],
  ])("explains an explicitly linked encoder with step suffix %j without opening Chat", async (suffix, step) => {
    const fetch = fakeFetch(routes({
      "/api/runs": { body: [run(NEW), run(ENCODER, { kind: "embedding", checkpoints: [0, 24] })] },
      "/api/kinds": { body: [gpt, encoder] },
    }));
    renderAt(`/chat?run=${ENCODER}${suffix}`);
    expect(await screen.findByRole("link", { name: "Inspect encoder" }))
      .toHaveAttribute("href", `/embeddings/inspect?run=${ENCODER}&step=${step}`);
    expect(screen.queryByRole("textbox", { name: "Your message" })).not.toBeInTheDocument();
    expect(fetch.mock.calls.every(([, init]) => init?.method !== "POST")).toBe(true);
  });

  it("starts with a simple conversation and opens the first reply's first token's odds when it finishes", async () => {
    fakeFetch(routes({ "POST /api/chat": cannedChat([]) }));
    renderAt(`/chat?run=${NEW}`);
    const inspect = await screen.findByRole("checkbox", { name: "Inspect reply tokens" });
    expect(inspect).not.toBeChecked();
    expect(screen.getByRole("region", { name: "What you are talking to" })).not.toBeVisible();
    // Before the first reply, a newcomer is told why a short run's reply can be scrambled.
    expect(screen.getByText(/after a short run a reply can read as scrambled letters, not an answer/)).toBeVisible();
    expect(document.querySelector(".chat-side")).not.toBeInTheDocument();
    await say("hi");
    await waitFor(() => expect(liveRegion()).toHaveTextContent("Model: ok"));
    // The heading promises every token's odds: the first reply shows them without a setting.
    await waitFor(() => expect(inspect).toBeChecked());
    expect(replyTokens(1)).toEqual(["␣ok", "↵"]);
    const side = screen.getByRole("complementary", { name: "Candidates" });
    expect(within(side).getByRole("heading", { name: /Token 1 of reply 1/ })).toBeInTheDocument();
    // Opening the odds does not take focus from where the person was.
    expect(side).not.toContainElement(document.activeElement as HTMLElement);
    await userEvent.click(screen.getByText("How replies work", { exact: true }));
    expect(screen.getByRole("region", { name: "What you are talking to" })).toBeVisible();
    // The way on: retrieval, in the Knowledge-base lab, with this run as the answer model.
    const next = screen.getByRole("region", { name: "Next step: let the model read your documents" });
    expect(within(next).getByRole("link", { name: "Open the Knowledge-base lab" })).toHaveAttribute("href", "/knowledge");
    expect(next).toHaveTextContent(NEW.slice(0, 6));
  });

  it("says once, not under every button, that opening a reply elsewhere keeps a frozen copy for Back", async () => {
    fakeFetch(routes({ "POST /api/chat": cannedChat([]) }));
    renderAt(`/chat?run=${NEW}`);
    await say("hi");
    await screen.findByRole("button", { name: "Play back this reply" });
    expect(screen.getByRole("button", { name: "Open this point in Explore" })).toBeInTheDocument();
    expect(screen.getAllByText(/frozen copy of this conversation/)).toHaveLength(1);
    expect(screen.getByText(/frozen copy of this conversation/)).toHaveTextContent("for up to 15 minutes");
    expectEveryControlExplained();
  });

  it("opens the odds only once, and never after the person has set Inspect reply tokens", async () => {
    fakeFetch(routes({ "POST /api/chat": cannedChat([]) }));
    renderAt(`/chat?run=${NEW}`);
    const inspect = await screen.findByRole("checkbox", { name: "Inspect reply tokens" });
    await say("hi");
    await waitFor(() => expect(inspect).toBeChecked());
    await userEvent.click(inspect);
    await say("again");
    await waitFor(() => expect(liveRegion()).toHaveTextContent("Model: ok"));
    await waitFor(() => expect(screen.getAllByText("ok")).toHaveLength(2));
    expect(inspect).not.toBeChecked();
    expect(document.querySelector(".chat-side")).not.toBeInTheDocument();
  });

  it("leaves a plain first reply plain when the person cleared Inspect reply tokens before it", async () => {
    fakeFetch(routes({ "POST /api/chat": cannedChat([]) }));
    renderAt(`/chat?run=${NEW}`);
    const inspect = await screen.findByRole("checkbox", { name: "Inspect reply tokens" });
    await userEvent.click(inspect);
    await userEvent.click(inspect);
    await say("hi");
    await waitFor(() => expect(liveRegion()).toHaveTextContent("Model: ok"));
    expect(inspect).not.toBeChecked();
    expect(document.querySelector(".chat-side")).not.toBeInTheDocument();
  });

  it("offers an exact-token continuation when the work limit ends a reply", async () => {
    fakeFetch(routes({ "POST /api/chat": () => streamResponse([
      data({ prompt: "You: hi\nModel:", ids: [7, 8] }),
      data(step(0, " unfinished", 9)),
      data({ done: true, text: "unfinished", ids: [9], total_ms: 1 }),
    ]) }));
    renderAt(`/chat?run=${NEW}&step=100`);
    await userEvent.click(await screen.findByText("Reply settings (optional)"));
    const limit = screen.getByRole("spinbutton", { name: "Maximum new tokens" });
    fireEvent.change(limit, { target: { value: "1" } });
    expect(limit).toHaveValue(1);
    await openTeachingTools();
    await say("hi");
    const button = await screen.findByRole("button", { name: "Continue this text in Explore" });
    expect(screen.getByText(/This is a work limit/)).toBeInTheDocument();
    await userEvent.click(button);
    await screen.findByText("Explore opened");
    const params = new URL(screen.getByTestId("chat-location").textContent!, "http://localhost").searchParams;
    expect(params.has("ids") || params.has("text")).toBe(false);
    expect(params.get("panel")).toBe("step");
    expect(params.get("reply")).toMatch(/^[a-f0-9]{32}$/);
    expect(getChatHandoff()).toMatchObject({ point: { step: 100 }, turns: [expect.anything(), { role: "model",
      reply: { promptIds: [7, 8], ids: [9] } }], selected: { turn: 1, step: 0 } });
  });

  it("carries a long continuation in memory without putting its contents in the address", async () => {
    fakeFetch(routes({ "POST /api/chat": () => streamResponse([
      data({ prompt: "You: hi\nModel:", ids: Array(3001).fill(7) }),
      data(step(0, " unfinished", 9)),
      data({ done: true, text: "unfinished", ids: [9], total_ms: 1 }),
    ]) }));
    renderAt(`/chat?run=${NEW}&step=100`);
    await userEvent.click(await screen.findByText("Reply settings (optional)"));
    fireEvent.change(screen.getByRole("spinbutton", { name: "Maximum new tokens" }), { target: { value: "1" } });
    await openTeachingTools();
    await say("hi");
    const button = await screen.findByRole("button", { name: "Continue this text in Explore" });
    await userEvent.click(button);
    await screen.findByText("Explore opened");
    const params = new URL(screen.getByTestId("chat-location").textContent!, "http://localhost").searchParams;
    expect(params.has("ids")).toBe(false);
    expect(params.has("text")).toBe(false);
    const last = getChatHandoff()?.turns.at(-1);
    expect(last?.role === "model" && last.reply.promptIds).toHaveLength(3001);
  });

  it("refuses a reply length beyond the server's limit instead of clamping it, and waits to send", async () => {
    const requests: ChatRequest[] = [];
    fakeFetch(routes({ "POST /api/chat": cannedChat(requests) }));
    renderAt(`/chat?run=${NEW}&step=100`);
    await userEvent.click(await screen.findByText("Reply settings (optional)"));
    const length = screen.getByRole("spinbutton", { name: "Maximum new tokens" });
    expect(length).toHaveValue(100); // the server's default, read from GET /api/limits
    fireEvent.change(length, { target: { value: "501" } });
    expect(length).toHaveValue(501);
    expect(screen.getByRole("alert")).toHaveTextContent("The number of new tokens must be from 1 to 500; the server refuses 501.");
    fireEvent.change(screen.getByRole("textbox", { name: "Your message" }), { target: { value: "hi" } });
    expect(screen.getByRole("button", { name: "Send" })).toBeDisabled();
    expect(screen.getByText("Correct the reply settings above to send.")).toBeInTheDocument();
    fireEvent.change(length, { target: { value: "500" } });
    expect(screen.getByRole("button", { name: "Send" })).toBeEnabled();
    expect(requests).toEqual([]);
  });

  it("posts the whole conversation each time, with the settings and a seed per reply", async () => {
    const requests: ChatRequest[] = [];
    fakeFetch(routes({ "POST /api/chat": cannedChat(requests) }));
    renderAt(`/chat?run=${NEW}&step=100`);
    await userEvent.click(await screen.findByText("Reply settings (optional)"));
    await userEvent.clear(screen.getByRole("spinbutton", { name: "Seed" }));
    await userEvent.type(screen.getByRole("spinbutton", { name: "Seed" }), "5");
    await openTeachingTools();
    await say("hi");
    await waitFor(() => expect(replyTokens(1)).toEqual(["␣ok", "↵"]));
    expect(liveRegion()).toHaveTextContent("Model: ok");
    expect(requests[0]).toMatchObject({ run_id: NEW, step: 100, messages: [{ role: "you", text: "hi" }], max_new_tokens: 100, temperature: 1, top_k: null, seed: 5 });

    await openTeachingTools();
    await say("and you?");
    await waitFor(() => expect(requests).toHaveLength(2));
    // The finished reply goes back with its own token ids, as the done event gave them.
    expect(requests[1]?.messages).toEqual([
      { role: "you", text: "hi" },
      { role: "model", text: "ok", ids: [1] },
      { role: "you", text: "and you?" },
    ]);
    expect(requests[1]?.seed).toBe(6);
    expect(requests.every(body => body.confirm_private === undefined)).toBe(true);
    expect(screen.getByText(/Reply n is drawn with seed \+ n − 1/)).toBeInTheDocument();
    expectEveryControlExplained();
  });

  it("appends tokens as they arrive, and Stop keeps what arrived, marked incomplete", async () => {
    const stream = liveStream();
    fakeFetch(routes({ "POST /api/chat": () => stream.response }));
    renderAt(`/chat?run=${NEW}`);
    await openTeachingTools();
    await say("hi");
    stream.send({ prompt: "You: hi\nModel:" });
    stream.send(step(0, " He"));
    await waitFor(() => expect(replyTokens(1)).toEqual(["␣He"]));
    expect(screen.getByRole("textbox", { name: "Your message" })).toBeDisabled();
    expect(screen.getByRole("listbox", { name: "Reply 1, token by token" }).closest("li")).toHaveAttribute("aria-busy", "true");
    expect(liveRegion()).toHaveTextContent(/^$/);
    stream.send(step(1, "llo"));
    await waitFor(() => expect(replyTokens(1)).toEqual(["␣He", "llo"]));
    // The side panel follows the latest token.
    expect(screen.getByRole("heading", { name: /Token 2 of reply 1/ })).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Stop" }));
    await waitFor(() => expect(screen.getByText("Incomplete")).toBeInTheDocument());
    expect(replyTokens(1)).toEqual(["␣He", "llo"]);
    expect(screen.getByRole("button", { name: "Retry" })).toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: "Your message" })).toBeEnabled();
    expect(liveRegion()).toHaveTextContent("Model (incomplete): Hello");
    expect(screen.getByText(/This partial reply stays in the script/)).toBeInTheDocument();
  });

  it("sends a stopped reply's partial text with the next message, and leaves out a failed reply with no tokens", async () => {
    const requests: ChatRequest[] = [];
    const first = liveStream();
    let calls = 0;
    fakeFetch(
      routes({
        "POST /api/chat": (init) => {
          calls += 1;
          if (calls === 1) {
            requests.push(JSON.parse(String(init?.body)) as ChatRequest);
            return first.response;
          }
          if (calls === 2) {
            requests.push(JSON.parse(String(init?.body)) as ChatRequest);
            return { status: 404, body: { error: { code: "checkpoint_not_found", message: "No such checkpoint.", hint: null } } };
          }
          return cannedChat(requests)(init);
        },
      }),
    );
    renderAt(`/chat?run=${NEW}`);
    await openTeachingTools();
    await say("hi");
    first.send({ prompt: "You: hi\nModel:" });
    first.send(step(0, " He"));
    await waitFor(() => expect(replyTokens(1)).toEqual(["␣He"]));
    await userEvent.click(screen.getByRole("button", { name: "Stop" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Send" })).toBeInTheDocument());

    await openTeachingTools();
    await say("again");
    await screen.findByRole("alert");
    expect(screen.getByText(/It is left out of the script/)).toBeInTheDocument();
    await openTeachingTools();
    await say("more");
    await waitFor(() => expect(requests).toHaveLength(3));
    expect(requests[1]?.messages).toEqual([
      { role: "you", text: "hi" },
      { role: "model", text: "He" },
      { role: "you", text: "again" },
    ]);
    expect(requests[2]?.messages).toEqual([
      { role: "you", text: "hi" },
      { role: "model", text: "He" },
      { role: "you", text: "again" },
      { role: "you", text: "more" },
    ]);
  });

  it("marks a reply whose stream ends without its last event as incomplete", async () => {
    fakeFetch(routes({ "POST /api/chat": () => streamResponse([data({ prompt: "You: hi\nModel:" }), data(step(0, " ok"))]) }));
    renderAt(`/chat?run=${NEW}`);
    await openTeachingTools();
    await say("hi");
    expect(await screen.findByRole("alert")).toHaveTextContent("ended before the server finished it");
    expect(screen.getByText("Incomplete")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Retry" })).toBeInTheDocument();
  });

  it("shows the full script from the prompt event", async () => {
    fakeFetch(
      routes({
        "POST /api/chat": () =>
          streamResponse([data({ prompt: "You: hi  there\nModel:" }), data(step(0, "\n")), data({ done: true, text: "", total_ms: 1 })]),
      }),
    );
    renderAt(`/chat?run=${NEW}`);
    await openTeachingTools();
    await say("hi  there");
    await waitFor(() => expect(replyTokens(1)).toEqual(["↵"]));
    await userEvent.click(screen.getByRole("button", { name: "Show the full script" }));
    const block = screen.getByLabelText("Full script for reply 1");
    expect(block.textContent).toBe("You:␣hi␣␣there↵\nModel:");
  });

  it("shows the candidates of the token chosen, with its rank, and links it to Explore", async () => {
    fakeFetch(routes({ "POST /api/chat": cannedChat([]) }));
    renderAt(`/chat?run=${NEW}`);
    await openTeachingTools();
    await say("hi");
    await waitFor(() => expect(replyTokens(1)).toHaveLength(2));
    const strip = screen.getByRole("listbox", { name: "Reply 1, token by token" });
    await userEvent.click(within(strip).getAllByRole("option")[0] as HTMLElement);

    const side = screen.getByRole("complementary", { name: "Candidates" });
    expect(within(side).getByRole("heading", { name: /Token 1 of reply 1/ })).toBeInTheDocument();
    const list = within(side).getByRole("list", { name: "Candidates for token 1 of reply 1" });
    expect(within(list).getAllByRole("listitem").map((item) => item.textContent)).toEqual(["a60.0%", "␣ok30.0%", "b10.0%"]);
    expect(within(list).getAllByRole("listitem")[1]?.querySelector(".bar-list__row--selected")).not.toBeNull();
    expect(side).toHaveTextContent("the 2nd likeliest");
    expectEveryControlExplained();

    await userEvent.click(within(side).getByRole("button", { name: "Open this point in Explore" }));
    await screen.findByText("Explore opened");
    const url = new URL(screen.getByTestId("chat-location").textContent!, "http://lab");
    expect(url.pathname).toBe("/explore");
    expect(Object.fromEntries(url.searchParams)).toEqual({ reply: getChatHandoff()?.key });
    expect(getChatHandoff()?.point.event.token).toEqual({ text: " ok", id: 1 });
  });

  it("asks before opening a point elsewhere stops a reply still being written", async () => {
    const stream = liveStream();
    fakeFetch(routes({ "POST /api/chat": () => stream.response }));
    renderAt(`/chat?run=${NEW}`);
    await openTeachingTools();
    await say("hi");
    stream.send({ prompt: "You: hi\nModel:" });
    stream.send(step(0, " He"));
    await waitFor(() => expect(replyTokens(1)).toEqual(["␣He"]));
    const side = screen.getByRole("complementary", { name: "Candidates" });
    await userEvent.click(within(side).getByRole("button", { name: "Open this point in Explore" }));
    const question = screen.getByRole("group", { name: "Stop the reply being written?" });
    expect(question).toHaveTextContent("stays stopped at the 1 token written so far");
    expectEveryControlExplained();
    await userEvent.click(screen.getByRole("button", { name: "Keep it" }));
    // Keeping it leaves the reply running.
    stream.send(step(1, "llo"));
    await waitFor(() => expect(replyTokens(1)).toEqual(["␣He", "llo"]));
    await userEvent.click(within(side).getByRole("button", { name: "Open this point in Explore" }));
    await userEvent.click(screen.getByRole("button", { name: "Stop the reply and open" }));
    await screen.findByText("Explore opened");
  });

  it("shows a stream's error in place, keeps the conversation, and retries the reply", async () => {
    const requests: ChatRequest[] = [];
    let calls = 0;
    fakeFetch(
      routes({
        "POST /api/chat": (init) => {
          calls += 1;
          if (calls === 1) return cannedChat(requests)(init);
          if (calls === 2) {
            requests.push(JSON.parse(String(init?.body)) as ChatRequest);
            return streamResponse([
              data({ prompt: "You: hi\nModel: ok\nYou: again\nModel:" }),
              data(step(0, " so")),
              data({ error: { code: "generation_failed", message: "Generation stopped with an error: boom", hint: "Try again." } }),
            ]);
          }
          return cannedChat(requests)(init);
        },
      }),
    );
    renderAt(`/chat?run=${NEW}`);
    await openTeachingTools();
    await say("hi");
    await waitFor(() => expect(replyTokens(1)).toHaveLength(2));
    await openTeachingTools();
    await say("again");

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Generation stopped with an error: boom");
    const transcript = within(screen.getByRole("list", { name: "Messages" }));
    expect(transcript.getByText("hi")).toBeInTheDocument();
    expect(transcript.getByText("again")).toBeInTheDocument();
    expect(replyTokens(1)).toEqual(["␣ok", "↵"]);
    expect(replyTokens(2)).toEqual(["␣so"]);
    expect(screen.getByText("Incomplete")).toBeInTheDocument();
    expectEveryControlExplained();

    // The seed control changes, but the reply is asked for again with its own seed.
    await userEvent.click(screen.getByText("Reply settings (optional)"));
    await userEvent.clear(screen.getByRole("spinbutton", { name: "Seed" }));
    await userEvent.type(screen.getByRole("spinbutton", { name: "Seed" }), "9");
    await userEvent.click(screen.getByRole("button", { name: "Retry" }));
    await waitFor(() => expect(replyTokens(2)).toEqual(["␣ok", "↵"]));
    expect(requests[2]?.messages).toEqual(requests[1]?.messages);
    expect(requests[2]?.seed).toBe(requests[1]?.seed);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("starts a new conversation on another checkpoint only once the person agrees", async () => {
    fakeFetch(routes({ "POST /api/chat": cannedChat([]) }));
    const confirm = vi.spyOn(window, "confirm");
    renderAt(`/chat?run=${NEW}`);
    await openTeachingTools();
    await say("hi");
    await waitFor(() => expect(replyTokens(1)).toHaveLength(2));
    const checkpoint = screen.getByRole("combobox", { name: "Checkpoint" });
    await userEvent.selectOptions(checkpoint, "100");
    // Asked in the page, naming what goes; the browser's own dialog is never used.
    const question = screen.getByRole("group", { name: "Change the checkpoint?" });
    expect(question).toHaveTextContent("2 messages on screen will be cleared");
    expect(screen.getByRole("heading", { name: "Change the checkpoint?" })).toHaveFocus();
    expectEveryControlExplained();
    await userEvent.click(screen.getByRole("button", { name: "Keep it" }));
    expect(checkpoint).toHaveValue("200");
    expect(within(screen.getByRole("list", { name: "Messages" })).getByText("hi")).toBeInTheDocument();

    await userEvent.selectOptions(checkpoint, "100");
    await userEvent.click(screen.getByRole("button", { name: "Clear and change checkpoint" }));
    await waitFor(() => expect(checkpoint).toHaveValue("100"));
    expect(screen.queryByText("hi")).not.toBeInTheDocument();
    expect(confirm).not.toHaveBeenCalled();
  });

  it("asks before New conversation clears the messages on screen", async () => {
    fakeFetch(routes({ "POST /api/chat": cannedChat([]) }));
    renderAt(`/chat?run=${NEW}`);
    await openTeachingTools();
    await say("hi");
    await waitFor(() => expect(replyTokens(1)).toHaveLength(2));
    const opener = screen.getByRole("button", { name: "New conversation" });
    await userEvent.click(opener);
    const question = screen.getByRole("group", { name: "Start a new conversation?" });
    expect(question).toHaveTextContent("2 messages on screen will be cleared");
    expectEveryControlExplained();
    await userEvent.keyboard("{Escape}");
    expect(opener).toHaveFocus();
    expect(within(screen.getByRole("list", { name: "Messages" })).getByText("hi")).toBeInTheDocument();
    await userEvent.click(opener);
    await userEvent.click(screen.getByRole("button", { name: "Clear the conversation" }));
    expect(screen.queryByText("hi")).not.toBeInTheDocument();
  });

  it("identifies the run's training text and links to its local chat guide", async () => {
    fakeFetch(routes());
    renderAt(`/chat?run=${NEW}`);
    await openTeachingTools();
    const notice = await screen.findByRole("region", { name: "What you are talking to" });
    await waitFor(() => expect(notice).toHaveTextContent("Outpost docs"));
    expect(within(notice).getByRole("heading", { name: "A model continuing a script" })).toBeInTheDocument();
    expect(within(notice).getByRole("link", { name: "Read how Chat continues a script" }))
      .toHaveAttribute("href", "/guides/chat-and-generation");
  });

  it("shows the empty state, with a link to Train, when there is no model to talk to", async () => {
    fakeFetch(routes({ "/api/runs": { body: [run(NEW, { checkpoints: [], status: "running" })] } }));
    renderAt("/chat");
    expect(await screen.findByRole("heading", { name: "No model to talk to yet" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Train a model" })).toHaveAttribute("href", "/train");
  });
});

/** The prompt event's parts for `body`, one token per character as `cannedChat` gives ids (`chat/routes.py` `chat_prompt_ids`). */
function segmentsOf(body: ChatRequest) {
  let start = 0;
  const segments = body.messages.map((message, turn) => {
    const tokens = message.ids ? "Model:".length + message.ids.length + 1 : `${message.role === "you" ? "You" : "Model"}: ${message.text}\n`.length;
    const segment = { kind: message.role, turn, tokens, start };
    start += tokens;
    return segment;
  });
  return [...segments, { kind: "cue" as const, turn: body.messages.length, tokens: "Model:".length, start }];
}

/** Answers like `cannedChat`, with the parts of the script and a window of `window` tokens. */
function chatWithContext(window: number, requests: ChatRequest[] = []) {
  return (init: RequestInit | undefined) => {
    const body = JSON.parse(String(init?.body)) as ChatRequest;
    requests.push(body);
    const prompt = scriptOf(body);
    const segments = segmentsOf(body);
    const total = segments.reduce((sum, segment) => sum + segment.tokens, 0);
    const context = { segments, window, total, dropped: Math.max(0, total - window) };
    return streamResponse([
      data({ prompt, ids: [...prompt].map((char) => char.charCodeAt(0)), ...context }),
      data(stepReading(0, " ok", Math.min(total, window))),
      data(stepReading(1, "\n", Math.min(total + 1, window))),
      data({ done: true, text: "ok", ids: [1], total_ms: 2 }),
    ]);
  };
}

/** `step`, saying it read `read` positions as the server counts them (computed plus reused). */
function stepReading(index: number, text: string, read: number): GenStep {
  return { ...step(index, text), computed_positions: 1, reused_positions: read - 1 };
}

function contextBar(): HTMLElement {
  const found = screen.getByText(/^What the model reads for reply/).closest("figure");
  if (!found) throw new Error("No context bar");
  return found;
}

describe("Chat's context", () => {
  beforeEach(() => {
    fakeEventSource();
  });
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("offers context in the plain conversation without running a prediction or looking up tokens", async () => {
    const fetch = fakeFetch(routes({ "POST /api/chat": chatWithContext(20) }));
    renderAt(`/chat?run=${NEW}`);
    const conversation = await screen.findByRole("region", { name: "Conversation" });
    const disclosure = within(conversation).getByText("Explore context", { exact: true });
    await userEvent.click(disclosure);
    expect(within(conversation).getByRole("heading", { name: "What the model reads: its context" })).toBeVisible();
    expect(within(conversation).getByText(/Send a message to see/)).toBeVisible();
    expect(within(conversation).getByRole("checkbox", { name: "Inspect reply tokens" })).not.toBeChecked();
    expect(within(conversation).getByRole("link", { name: "Follow one question through saved inputs" })).toHaveAttribute(
      "href", "/guides/concepts-context#follow-one-question-through-saved-inputs",
    );
    expect(fetch.mock.calls.map(([input]) => String(input)).filter(url => /\/api\/chat|\/vocab/.test(url))).toEqual([]);

    await say("hi");
    expect(await within(conversation).findByText("Reply 1 · latest prediction")).toBeVisible();
    expect(within(conversation).getByRole("figure", { name: /^What the model reads for reply 1/ })).toBeVisible();
    expect(fetch.mock.calls.map(([input]) => String(input)).filter(url => /\/vocab/.test(url))).toEqual([]);
  });

  it("keeps the context on the latest prediction of an older selected reply", async () => {
    fakeFetch(routes({ "POST /api/chat": chatWithContext(20) }));
    renderAt(`/chat?run=${NEW}`);
    await openTeachingTools();
    await say("hi");
    await waitFor(() => expect(replyTokens(1)).toHaveLength(2));
    await say("more");
    await waitFor(() => expect(replyTokens(2)).toHaveLength(2));
    expect(screen.getByText("Reply 2 · latest prediction")).toBeVisible();

    const firstReply = screen.getByRole("listbox", { name: "Reply 1, token by token" });
    await userEvent.click(within(firstReply).getAllByRole("option")[0]!);
    expect(screen.getByText("Reply 1 · latest prediction")).toBeVisible();
    // The first token was selected, but the last prediction read 15 positions.
    expect(contextBar()).toHaveTextContent("What the model reads for reply 1: 15 tokens of its 20");
    await userEvent.click(screen.getByRole("button", { name: "Show the full script" }));
    expect(screen.getByLabelText("Full script for reply 1")).toHaveTextContent("You:␣hi↵ Model:");
  });

  it("says nothing has been sent before the first message, and waits for the first event", async () => {
    const stream = liveStream();
    fakeFetch(routes({ "POST /api/chat": () => stream.response }));
    renderAt(`/chat?run=${NEW}`);
    await openTeachingTools();
    expect(screen.getByText(/Send a message to see which tokens fit/)).toBeVisible();
    await say("hi");
    expect(await screen.findByText("Waiting for the server to say what it sent the model…")).toBeInTheDocument();
    stream.send({ prompt: "You: hi\nModel:", ids: [1, 2], segments: [{ kind: "you", turn: 0, tokens: 8, start: 0 }, { kind: "cue", turn: 1, tokens: 6, start: 8 }], window: 64, total: 14, dropped: 0 });
    await waitFor(() => expect(contextBar()).toHaveTextContent("What the model reads for reply 1: 14 tokens of its 64, 22% full. It grows as the reply is written."));
    // The parts' table scrolls sideways in its own frame, which the keyboard reaches, not the page
    // (390 px at twice the text size).
    const table = within(contextBar()).getByRole("table", { name: "The parts of the context of reply 1, in order" });
    expect(within(contextBar()).getByRole("region", { name: "The parts of the context of reply 1, in order" })).toContainElement(table);
  });

  it("shows a short conversation with nothing dropped, and grows the last part as the reply streams", async () => {
    const stream = liveStream();
    fakeFetch(routes({ "POST /api/chat": () => stream.response }));
    renderAt(`/chat?run=${NEW}`);
    await openTeachingTools();
    await say("hi");
    stream.send({ prompt: "You: hi\nModel:", ids: [1, 2], segments: [{ kind: "you", turn: 0, tokens: 8, start: 0 }, { kind: "cue", turn: 1, tokens: 6, start: 8 }], window: 16, total: 14, dropped: 0 });
    await waitFor(() => expect(screen.getByText(/so all of it is visible to it, with room for 2 more/)).toBeInTheDocument());
    expect(within(contextBar()).queryByRole("list", { name: /Dropped/ })).not.toBeInTheDocument();
    expect(within(contextBar()).getByRole("list", { name: "In the window: 14 tokens of 16" })).toBeInTheDocument();

    // Step 0 read the script's 14 and wrote " a", which no step has read yet.
    stream.send(stepReading(0, " a", 14));
    await waitFor(() => expect(within(contextBar()).getByRole("list", { name: "Written by this step: 1 token" })).toBeInTheDocument());
    expect(within(contextBar()).getByRole("list", { name: "In the window: 14 tokens of 16" })).toBeInTheDocument();
    expect(contextBar()).toHaveTextContent("The latest step wrote one more token. Another prediction can read it.");
    stream.send(stepReading(1, "b", 15));
    // Step 2 read 14 + 2 = 16: the window exactly, nothing dropped.
    stream.send(stepReading(2, "c", 16));
    await waitFor(() => expect(within(contextBar()).getByRole("list", { name: "In the window: 16 tokens of 16" })).toBeInTheDocument());
    expect(screen.getByText(/^The model can see 16 tokens. This conversation is 16, so it fills the window exactly./)).toBeInTheDocument();
    expect(within(contextBar()).queryByRole("list", { name: /Dropped/ })).not.toBeInTheDocument();
    // Step 3 read 17: one token pushed off the front.
    stream.send(stepReading(3, "d", 16));
    await waitFor(() => expect(within(contextBar()).getByRole("list", { name: "Dropped from the front: 1 token the model cannot see" })).toBeInTheDocument());
    expect(contextBar()).toHaveTextContent("the first token, the first of the 8 tokens of your 1st message, is outside this step’s input");
    expect(within(contextBar()).getByRole("img", { name: '2 Model, the cue "Model:" and reply 1: 9 tokens, at 8 to 16 of the 16 the model reads. The full segment contains "Model:" (6 tokens) and 3 tokens written earlier in this reply.' })).toBeInTheDocument();
    expect(within(contextBar()).getByRole("img", { name: '2 Model, the cue "Model:" and reply 1: the latest token written, available to the next prediction.' })).toBeInTheDocument();
  });

  it("marks what no longer fits, and names what was lost, part by part", async () => {
    fakeFetch(routes({ "POST /api/chat": chatWithContext(20) }));
    renderAt(`/chat?run=${NEW}`);
    await openTeachingTools();
    await say("hi");
    await waitFor(() => expect(replyTokens(1)).toHaveLength(2));
    await openTeachingTools();
    await say("more");
    await waitFor(() => expect(replyTokens(2)).toHaveLength(2));
    // You: hi↵ (8), Model: and the reply's ids and ↵ (6 + 1 + 1), You: more↵ (10), Model: (6): 32 tokens. The new reply's
    // last step read those and its first token, 33; the token it wrote (↵) was written by that step. In a window of 20, 13 are dropped.
    const bar = contextBar();
    expect(bar).toHaveTextContent("What the model reads for reply 2: 20 tokens of its 20, 100% full, 13 dropped (drawn shorter). +1 written by this step.");
    expect(within(bar).getByRole("list", { name: "Dropped from the front: 13 tokens the model cannot see" })).toBeInTheDocument();
    expect(
      within(bar).getByText(
        "The model can see 20 tokens. This conversation is 33, so the first 13, all of your 1st message and the first 5 of the 8 tokens of reply 1, are outside this step’s input. The last step wrote one more token after reading its input. A later turn can read that token if its script includes it and it fits.",
      ),
    ).toBeInTheDocument();
    // More is dropped than half the window, so that part is drawn shorter than to scale, and says so.
    const rows = within(within(bar).getByRole("table")).getAllByRole("row").map((row) => row.textContent);
    expect(rows).toEqual(["PartTokensThe model sees", "1 You: your 1st message8none", "2 Model: reply 18the last 3", "3 You: your 2nd message10all", '4 Model: the cue "Model:" and reply 27all', "In all3320 of a window of 20", "Token written by this step1outside this step’s input"]);
  });

  it("reads each part on focus, and the arrow keys move between them", async () => {
    fakeFetch(routes({ "POST /api/chat": chatWithContext(20) }));
    renderAt(`/chat?run=${NEW}`);
    await openTeachingTools();
    await say("hi");
    await waitFor(() => expect(replyTokens(1)).toHaveLength(2));
    const bar = contextBar();
    const parts = within(bar).getAllByRole("listitem").filter((item) => item.classList.contains("context-bar__part"));
    const first = parts[0]?.querySelector<HTMLElement>(".context-bar__box");
    expect(first).toHaveAttribute("tabindex", "0");
    expect(first).toHaveAccessibleName("1 You, your 1st message: 8 tokens, at 1 to 8 of the 20 the model reads.");
    act(() => first?.focus());
    expect(bar.querySelector(".context-bar__readout")).toHaveTextContent("1 You, your 1st message: 8 tokens, at 1 to 8 of the 20 the model reads.");
    await userEvent.keyboard("{ArrowRight}");
    expect(document.activeElement).toBe(parts[1]?.querySelector(".context-bar__box"));
    // "Model:" and the reply's first token, read by its last step; then the newline it wrote.
    expect(bar.querySelector(".context-bar__readout")).toHaveTextContent('2 Model, the cue "Model:" and reply 1: 7 tokens, at 9 to 15 of the 20 the model reads.');
    await userEvent.keyboard("{End}");
    expect(document.activeElement).toHaveAccessibleName('2 Model, the cue "Model:" and reply 1: the latest token written, written after the last prediction read its input.');
  });

  it("opens the exact tokens the model read, the dropped ones apart", async () => {
    const vocab = Array.from({ length: 128 }, (_, id) => ({ id, text: String.fromCharCode(id) }));
    fakeFetch(routes({ "POST /api/chat": chatWithContext(10), [`/api/runs/${NEW}/vocab?step=200`]: { body: vocab } }));
    renderAt(`/chat?run=${NEW}`);
    await openTeachingTools();
    await say("hi");
    await waitFor(() => expect(replyTokens(1)).toHaveLength(2));
    await userEvent.click(screen.getByRole("button", { name: "Show the tokens in the window" }));
    // "You: hi↵Model:" (14) and the reply's first token: the last step read 15, so the first 5 were dropped; the ↵ it wrote was written by that step.
    const gone = await screen.findByRole("list", { name: "Dropped tokens of reply 1" });
    expect(within(gone).getAllByRole("listitem").map((item) => item.querySelector(".token__text")?.textContent)).toEqual(["Y", "o", "u", ":", "␣"]);
    const seen = screen.getByRole("list", { name: "Tokens the model reads for reply 1" });
    expect(within(seen).getAllByRole("listitem").filter((item) => item.querySelector(".token__text"))).toHaveLength(10);
    expect(screen.getByText("Dropped: the first 5 tokens, which the model cannot see")).toBeInTheDocument();
    expect(screen.getByText("In the window: 10 tokens of 10")).toBeInTheDocument();
    const unread = screen.getByRole("list", { name: "Written at the latest step of reply 1" });
    expect(within(unread).getAllByRole("listitem").map((item) => item.querySelector(".token__text")?.textContent)).toEqual(["↵"]);
    expect(screen.getByText("Final token of this reply")).toBeInTheDocument();
  });

  it("does not present unverified tokens as the model's window", async () => {
    const vocab = Array.from({ length: 128 }, (_, id) => ({ id, text: String.fromCharCode(id) }));
    fakeFetch(routes({ "POST /api/chat": cannedChat([]), [`/api/runs/${NEW}/vocab?step=200`]: { body: vocab } }));
    renderAt(`/chat?run=${NEW}`);
    await openTeachingTools();
    await say("hi");
    await waitFor(() => expect(replyTokens(1)).toHaveLength(2));
    expect(screen.getByText(/This server did not say how the script divides into parts/)).toBeVisible();
    expect(screen.queryByRole("button", { name: "Show the tokens in the window" })).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Show the recorded tokens" }));
    expect(await screen.findByRole("list", { name: "Recorded input tokens for reply 1" })).toBeVisible();
    expect(screen.getByText(/did not report where the window starts/)).toBeVisible();
  });

  it("hides context evidence if private-model acknowledgement is withdrawn", async () => {
    const privateRun = run(NEW, { config: { trained_on: { dataset_id: DATASET, dataset_name: "Travel diary", dataset_private: true } } });
    fakeFetch(routes({ "/api/runs": { body: [privateRun] }, "POST /api/chat": chatWithContext(20) }));
    renderAt(`/chat?run=${NEW}`);
    const consent = await screen.findByRole("checkbox", { name: "Use this private model" });
    await userEvent.click(screen.getByText("Explore context", { exact: true }));
    expect(screen.getByText("Allow use of this private model to see its reply context.")).toBeVisible();
    await userEvent.click(consent);
    await say("private words");
    await userEvent.click(await screen.findByRole("button", { name: "Show the full script" }));
    expect(screen.getByLabelText("Full script for reply 1")).toBeVisible();
    await userEvent.click(consent);
    expect(screen.queryByLabelText("Full script for reply 1")).not.toBeInTheDocument();
    expect(screen.getByText("Allow use of this private model to see its reply context.")).toBeVisible();
  });

  it("keeps generated marks when the window cuts through generated output", async () => {
    const stream = liveStream();
    const vocab = Array.from({ length: 128 }, (_, id) => ({ id, text: String.fromCharCode(id) }));
    const nextTurn: ChatRequest[] = [];
    fakeFetch(routes({
      "POST /api/chat": (init) => {
        const body = JSON.parse(String(init?.body)) as ChatRequest;
        return body.messages.length === 1 ? stream.response : chatWithContext(2, nextTurn)(init);
      },
      [`/api/runs/${NEW}/vocab?step=200`]: { body: vocab },
    }));
    renderAt(`/chat?run=${NEW}`);
    await openTeachingTools();
    await say("hi");
    const prompt = "You: hi\nModel:";
    const segments = [{ kind: "you", turn: 0, tokens: 8, start: 0 }, { kind: "cue", turn: 1, tokens: 6, start: 8 }];
    stream.send({ prompt, ids: [...prompt].map(char => char.charCodeAt(0)), segments, window: 2, total: 14, dropped: 12 });
    ["a", "b", "c", "d", "e"].forEach((piece, index) => stream.send(stepReading(index, piece, 2)));
    stream.send({ done: true, text: "abcde", ids: [1, 2, 3, 4, 5], total_ms: 2 });
    stream.close();
    await waitFor(() => expect(replyTokens(1)).toHaveLength(5));
    await userEvent.click(screen.getByRole("button", { name: "Show the tokens in the window" }));
    const seen = await screen.findByRole("list", { name: "Tokens the model reads for reply 1" });
    const dropped = screen.getByRole("list", { name: "Dropped tokens of reply 1" });
    const unread = screen.getByRole("list", { name: "Written at the latest step of reply 1" });
    const generated = (strip: HTMLElement) => [...strip.querySelectorAll(".token--generated .token__text")].map(element => element.textContent);
    expect(generated(seen)).toEqual(["c", "d"]);
    expect(generated(dropped)).toEqual(["a", "b"]);
    expect(generated(unread)).toEqual(["e"]);
    await say("again");
    await waitFor(() => expect(nextTurn.at(0)?.messages[1]).toMatchObject({ role: "model", ids: [1, 2, 3, 4, 5] }));
  });

  it("says the request failed when it fails before the first event", async () => {
    fakeFetch(routes({ "POST /api/chat": { status: 404, body: { error: { code: "checkpoint_not_found", message: "No such checkpoint.", hint: null } } } }));
    renderAt(`/chat?run=${NEW}`);
    await openTeachingTools();
    await say("hi");
    expect(await screen.findByText(/The request failed before the server said what it sent the model/)).toBeInTheDocument();
  });
});

it("requires the chosen run's named private-writing acknowledgement for Send and Retry", async () => {
  const user = userEvent.setup();
  const requests: ChatRequest[] = [];
  const privateRun = (id: string) => run(id, { config: { trained_on: { dataset_id: DATASET, dataset_name: "Travel diary", dataset_private: true } } });
  fakeFetch(routes({
    "/api/runs": { body: [privateRun(NEW), privateRun(OLD)] },
    "POST /api/chat": (init) => {
      requests.push(JSON.parse(String(init?.body)));
      return { status: 503, body: { error: { code: "offline", message: "Please retry." } } };
    },
  }));
  fakeEventSource();
  renderAt(`/chat?run=${NEW}`);
  await user.type(await screen.findByRole("textbox", { name: "Your message" }), "Today{Enter}");
  expect(requests).toHaveLength(0);
  const consent = screen.getByRole("checkbox", { name: /^use this private model$/i });
  expect(screen.getByText(/Travel diary.*word for word/i)).toBeVisible();
  await user.click(consent);
  await user.click(screen.getByRole("button", { name: "Send" }));
  await user.click(await screen.findByRole("button", { name: "Retry" }));
  await waitFor(() => expect(requests).toHaveLength(2));
  expect(requests.every(body => body.run_id === NEW && body.confirm_private === true)).toBe(true);
  await user.click(consent);
  expect(screen.queryByRole("button", { name: "Retry" })).toBeNull();
  await user.click(consent);
  await user.selectOptions(screen.getByRole("combobox", { name: "Run" }), OLD);
  await user.click(screen.getByRole("button", { name: "Clear and change checkpoint" }));
  expect(screen.getByRole("checkbox", { name: /^use this private model$/i })).not.toBeChecked();
  await openTeachingTools();
  await say("Next");
  expect(requests).toHaveLength(2);
});

it("moves focus to the explanation as it opens and never takes a focus the person made afterwards", async () => {
  fakeFetch(routes({ "POST /api/chat": () => streamResponse([
    data({ prompt: "You: hi\nModel:", ids: [1, 2, 3], segments: [], window: 3, total: 3, dropped: 0 }),
    data(step(0, "A", 6)), data(step(1, "B", 7)), data({ done: true, text: "AB", ids: [6, 7], total_ms: 1, stop_reason: "token_limit" }),
  ]) }));
  renderAt(`/chat?run=${NEW}`);
  await say("hi");
  const explain = await screen.findByRole("button", { name: "Explain this reply" });
  explain.focus();
  fireEvent.click(explain);
  const view = screen.getByRole("region", { name: "Inside this reply" });
  expect(within(view).getByRole("heading", { name: "Inside this reply" })).toHaveFocus();
  const next = within(view).getByRole("button", { name: "Next token" });
  next.focus();
  await act(() => new Promise(resolve => setTimeout(resolve, 50)));
  expect(next).toHaveFocus();
  explain.focus();
  fireEvent.click(explain);
  expect(within(view).getByRole("heading", { name: "Inside this reply" })).toHaveFocus();
});

it("names the last input token and says which characters became the unknown token", async () => {
  fakeFetch(routes({
    "/api/tokenisers/cccccccccccc": { body: { id: "cccccccccccc", type: "char", dataset_id: DATASET, vocab_size: 5,
      status: "ready", created_at: "2026-12-01T00:00:00Z", error: null } },
    "/api/tokenisers/cccccccccccc/vocab": { body: [{ id: 0, text: "\uFFFD" }, { id: 1, text: "h" }, { id: 2, text: "i" },
      { id: 3, text: " " }, { id: 4, text: "\n" }, { id: 6, text: "A" }, { id: 7, text: "B" }] },
    "POST /api/chat": () => streamResponse([
      data({ prompt: "You: hi\nModel:", ids: [0, 0, 0, 0, 3, 1, 2, 4, 0, 0, 0, 0, 0, 0], segments: [], window: 14, total: 14, dropped: 0,
        generation: { run_id: NEW, step: 200, revision: "f".repeat(64), top_k: 7, temperature: 0.8, seed: 2, use_cache: true, max_new_tokens: 1 } }),
      data(step(0, "A", 6)), data({ done: true, text: "A", ids: [6], total_ms: 1, stop_reason: "token_limit" }),
    ]),
  }));
  renderAt(`/chat?run=${NEW}`);
  await say("hi");
  await userEvent.click(await screen.findByRole("button", { name: "Explain this reply" }));
  const view = screen.getByRole("region", { name: "Inside this reply" });
  await waitFor(() => expect(within(view).getByLabelText("Last retained token id")).toHaveTextContent("Last input id 0: unknown token"));
  expect(within(view).getByText(/10 of these 14 IDs are 0, the unknown token/)).toHaveTextContent(
    'The tokeniser’s training text never contained "Y", "o", "u", ":", "M", "d", "e" or "l"');
});

it("names a known last input token as other screens do", async () => {
  fakeFetch(routes({
    "/api/tokenisers/cccccccccccc": { body: { id: "cccccccccccc", type: "char", dataset_id: DATASET, vocab_size: 5,
      status: "ready", created_at: "2026-12-01T00:00:00Z", error: null } },
    "/api/tokenisers/cccccccccccc/vocab": { body: [{ id: 0, text: "\uFFFD" }, { id: 1, text: "h" }, { id: 2, text: "i" },
      { id: 3, text: " " }, { id: 4, text: "\n" }, { id: 6, text: "A" }] },
    "POST /api/chat": () => streamResponse([
      data({ prompt: "hi\n", ids: [1, 2, 4], segments: [], window: 3, total: 3, dropped: 0,
        generation: { run_id: NEW, step: 200, revision: "f".repeat(64), top_k: 7, temperature: 0.8, seed: 2, use_cache: true, max_new_tokens: 1 } }),
      data(step(0, "A", 6)), data({ done: true, text: "A", ids: [6], total_ms: 1, stop_reason: "token_limit" }),
    ]),
  }));
  renderAt(`/chat?run=${NEW}`);
  await say("hi");
  await userEvent.click(await screen.findByRole("button", { name: "Explain this reply" }));
  const view = screen.getByRole("region", { name: "Inside this reply" });
  await waitFor(() => expect(within(view).getByLabelText("Last retained token id")).toHaveTextContent("Last input id 4: line break"));
});

it("says a word tokeniser's ID 0 stands for tokens outside its vocabulary, not text it never read", async () => {
  fakeFetch(routes({
    "/api/tokenisers/cccccccccccc": { body: { id: "cccccccccccc", type: "word", dataset_id: DATASET, vocab_size: 4,
      status: "ready", created_at: "2026-12-01T00:00:00Z", error: null } },
    "/api/tokenisers/cccccccccccc/vocab": { body: [{ id: 0, text: "\uFFFD" }, { id: 1, text: "hi" }, { id: 2, text: " " },
      { id: 3, text: "\n" }] },
    "POST /api/chat": () => streamResponse([
      data({ prompt: "You: hi\nModel:", ids: [0, 2, 1, 3, 0], segments: [], window: 5, total: 5, dropped: 0,
        generation: { run_id: NEW, step: 200, revision: "f".repeat(64), top_k: 7, temperature: 0.8, seed: 2, use_cache: true, max_new_tokens: 1 } }),
      data(step(0, "hi", 1)), data({ done: true, text: "hi", ids: [1], total_ms: 1, stop_reason: "token_limit" }),
    ]),
  }));
  renderAt(`/chat?run=${NEW}`);
  await say("hi");
  await userEvent.click(await screen.findByRole("button", { name: "Explain this reply" }));
  const view = screen.getByRole("region", { name: "Inside this reply" });
  const note = await within(view).findByText(/2 of these 5 IDs are 0, the unknown token/);
  expect(note).toHaveTextContent("Each token outside the tokeniser’s vocabulary becomes ID 0");
  expect(note).not.toHaveTextContent("never contained");
});

it("opens a reply at the pre-draw window and calculates only the decision requested", async () => {
  let queried: unknown;
  fakeFetch(routes({
    "POST /api/chat": () => streamResponse([
      data({ prompt: "You: hi\nModel:", ids: [1, 2, 3, 4], segments: [], window: 3, total: 4, dropped: 1,
        generation: { run_id: NEW, step: 200, revision: "f".repeat(64), top_k: 7, temperature: 0.8, seed: 2, use_cache: true, max_new_tokens: 2 } }),
      data({ ...step(0, "A", 6), sampling_evidence: { logit: null, base_prob: 0.3, prob: 0.5, point: null } }), data(step(1, "B", 7)), data({ done: true, text: "AB", ids: [6, 7], total_ms: 1, stop_reason: "token_limit" }),
    ]),
    "POST /api/chat/inspect-token": init => {
      queried = JSON.parse(String(init?.body));
      return { body: { tokens: [{ id: 3, text: "x" }, { id: 4, text: "y" }, { id: 6, text: "A" }],
        position: 2, steps: [], truncated: false } };
    },
  }));
  renderAt(`/chat?run=${NEW}`);
  await say("hi");
  await userEvent.click(await screen.findByRole("button", { name: "Explain this reply" }));
  const view = screen.getByRole("region", { name: "Inside this reply" });
  expect(within(view).getByText("2 3 4")).toBeInTheDocument();
  expect(within(view).getByText("30.0%")).toBeInTheDocument();
  expect(within(view).getByText(/random point and its interval are unavailable/)).toBeInTheDocument();
  expectEveryControlExplained();
  await userEvent.click(within(view).getByRole("button", { name: "Next token" }));
  expect(within(view).getByText("3 4 6")).toBeInTheDocument();
  expect(queried).toBeUndefined();
  await userEvent.click(within(view).getByRole("button", { name: "Calculate this token’s path" }));
  await waitFor(() => expect(queried).toMatchObject({ run_id: NEW, step: 200, ids: [3, 4, 6], revision: "f".repeat(64) }));
  expect(within(view).getByText(/temperature 0.8/i)).toBeInTheDocument();
});

const EXPERIMENT_REVISION = "9".repeat(64);
const EXPERIMENT_IDS = [812349, 912349, 712349];

function experimentPrompt(request: ChatRequest, ids = EXPERIMENT_IDS) {
  return {
    prompt: scriptOf(request), ids, segments: [], window: 2, total: ids.length, dropped: ids.length - 2,
    generation: {
      run_id: request.run_id, step: request.step, revision: EXPERIMENT_REVISION, top_k: request.top_k,
      temperature: request.temperature, seed: request.seed, use_cache: request.use_cache,
      max_new_tokens: request.max_new_tokens, forced: {},
    },
  };
}

function firstDecision(text: string, id: number, prob = 1) {
  return {
    ...step(0, text, id),
    sampling_evidence: { base_prob: 0.3, prob, logit: 1, point: 0.1, lower: 0, upper: prob, sampled_id: id, forced: false },
  };
}

function openExperiment() {
  return userEvent.click(screen.getByText("Try a temperature experiment", { exact: true }));
}

function experimentRegion() {
  return within(screen.getByRole("region", { name: "Try a temperature experiment" }));
}

function experimentCard(number: 1 | 2) {
  return within(experimentRegion().getByRole("region", { name: number === 1 ? "Temperature 0" : /^Temperature (?:0\.5|1|1\.5)$/ }));
}

function experimentMessage() {
  return experimentRegion().getByRole("textbox", { name: "Experiment message" });
}

function runExperiment() {
  return experimentRegion().getByRole("button", { name: "Run both replies" });
}

function stopExperiment() {
  return experimentRegion().getByRole("button", { name: "Stop" });
}

async function setupExperiment(onRequest: (request: ChatRequest, signal: AbortSignal) => Response | Promise<Response>, overrides: FakeRoutes = {}) {
  fakeEventSource();
  fakeFetch(routes({
    "POST /api/chat": init => onRequest(JSON.parse(String(init?.body)), init?.signal!),
    ...overrides,
  }));
  const rendered = renderAt(`/chat?run=${NEW}`);
  await screen.findByRole("checkbox", { name: "Inspect reply tokens" });
  await openExperiment();
  return rendered;
}

it("runs only one immutable pair on keyboard submit and checks first choices by id", async () => {
  const requests: ChatRequest[] = [];
  const signals: AbortSignal[] = [];
  const zero = liveStream();
  const positive = liveStream();
  const ordinary: ChatRequest[] = [];
  let inspection: unknown;
  await setupExperiment((body, signal) => {
    if (body.max_new_tokens !== 24) return cannedChat(ordinary)({ body: JSON.stringify(body) });
    requests.push(body);
    signals.push(signal);
    return requests.length === 1 ? zero.response : positive.response;
  }, { "POST /api/chat/inspect-token": init => {
    inspection = JSON.parse(String(init?.body));
    return { body: { tokens: [{ id: 912349, text: "x" }, { id: 712349, text: "y" }], position: 1, steps: [], truncated: false } };
  } });

  expect(requests).toHaveLength(0);
  expectEveryControlExplained();
  expect(experimentRegion().getByRole("link", { name: "Run the temperature experiment in Terminal" }))
    .toHaveAttribute("href", "/guides/chat-by-hand");
  expect(runExperiment()).toBeDisabled();
  fireEvent.change(experimentMessage(), { target: { value: " ".repeat(3) } });
  expect(runExperiment()).toBeDisabled();
  fireEvent.change(experimentMessage(), { target: { value: "🐦".repeat(161) } });
  expect(runExperiment()).toBeDisabled();
  fireEvent.change(experimentMessage(), { target: { value: "🐦".repeat(160) } });
  expect(runExperiment()).toBeEnabled();
  const message = "  The birds 🐦  ";
  fireEvent.change(experimentMessage(), { target: { value: message } });
  await userEvent.selectOptions(experimentRegion().getByRole("combobox", { name: "Second temperature" }), "1.5");
  expect(requests).toHaveLength(0);
  const form = runExperiment().closest("form")!;
  runExperiment().focus();
  await userEvent.keyboard("{Enter}");
  act(() => { fireEvent.submit(form); fireEvent.submit(form); });
  await waitFor(() => expect(requests).toHaveLength(1));
  expect(requests[0]).toEqual({
    run_id: NEW, step: 200, messages: [{ role: "you", text: message }],
    seed: 0, top_k: null, max_new_tokens: 24, use_cache: true, inspect_reply: true, temperature: 0,
  });
  expect(experimentCard(2).getByText("Waiting for the first reply.")).toBeVisible();
  fireEvent.change(experimentMessage(), { target: { value: "Draft for later" } });
  await userEvent.selectOptions(experimentRegion().getByRole("combobox", { name: "Second temperature" }), "0.5");
  expect(experimentRegion().getByText(message.trim())).toBeVisible();

  zero.send(experimentPrompt(requests[0]!));
  zero.send(firstDecision("\n", 95));
  zero.send({ done: true, text: "", ids: [], total_ms: 1, stop_reason: "newline" });
  zero.close();
  await waitFor(() => expect(requests).toHaveLength(2));
  expect(requests[1]).toEqual({ ...requests[0], temperature: 1.5 });
  expect(signals[1]).toBe(signals[0]);
  positive.send(experimentPrompt(requests[1]!));
  positive.send(firstDecision("�", 137, 0.2));
  positive.send({ done: true, text: "Actual reply", ids: [137], total_ms: 1, stop_reason: "token_limit" });
  positive.close();

  expect(await experimentRegion().findByText("Different first tokens")).toBeVisible();
  expect(experimentCard(1).getByText("Ended at a newline.")).toBeVisible();
  expect(experimentCard(1).getByText("No text before the newline.")).toBeVisible();
  expect(experimentCard(1).getByText("ID 95")).toBeVisible();
  expect(experimentCard(1).getByText("100.0%")).toBeVisible();
  expect(experimentCard(2).getByText("Reached the reply limit.")).toBeVisible();
  expect(experimentCard(2).getByText("Actual reply")).toBeVisible();
  expect(experimentCard(2).getByText("ID 137")).toBeVisible();
  const bytePieceNote = /A token can contain only part of a character/;
  expect(experimentCard(2).getByText(bytePieceNote)).toBeVisible();
  expect(experimentCard(1).queryByText(bytePieceNote)).toBeNull();
  expect(experimentCard(2).getByText("20.0%")).toBeVisible();

  const explain = experimentCard(2).getByRole("button", { name: "Explain this reply" });
  explain.focus();
  await userEvent.keyboard("{Enter}");
  const path = experimentRegion().getByRole("region", { name: "Inside this reply" });
  expect(within(path).getByRole("heading", { level: 2 })).toHaveFocus();
  expect(inspection).toBeUndefined();
  await userEvent.click(within(path).getByRole("button", { name: "Calculate this token’s path" }));
  await waitFor(() => expect(inspection).toEqual({ run_id: NEW, step: 200, revision: EXPERIMENT_REVISION, ids: EXPERIMENT_IDS.slice(-2) }));
  await userEvent.click(within(path).getByRole("button", { name: "Open this token in Explore" }));
  expect(await screen.findByText("Explore opened")).toBeVisible();
  // The Inspect hand-off sends the ids in the explicit local request. A link
  // uses the existing opaque key, with no message or ids on either URL.
  const address = screen.getByTestId("chat-location").textContent!;
  const url = new URL(address, "http://localhost");
  expect(url.pathname).toBe("/explore");
  expect(address).not.toContain(encodeURIComponent(message));
  for (const id of EXPERIMENT_IDS) expect(address).not.toContain(String(id));
  expect(url.searchParams.get("reply")).toMatch(/^[a-f0-9]{32}$/);
  expect(getChatHandoff()?.point.window?.ids).toEqual(EXPERIMENT_IDS.slice(-2));
});

it("keeps the first arm's failure and compares its real first step with the second", async () => {
  const requests: ChatRequest[] = [];
  await setupExperiment(body => {
    requests.push(body);
    const events = [
      data(experimentPrompt(body)), data(firstDecision("A", 82, body.temperature === 0 ? 1 : 0.5)),
      data(body.temperature === 0 ? step(1, "X", 12) : step(1, "Y", 13)),
    ];
    if (body.temperature !== 0) events.push(data({ done: true, text: "A", ids: [82], total_ms: 1 }));
    return streamResponse(events);
  });
  await userEvent.type(experimentMessage(), "The birds");
  await userEvent.click(runExperiment());
  expect(await experimentRegion().findByText("Same first token")).toBeVisible();
  expect(experimentRegion().getByText(/A later recorded token differs/)).toBeVisible();
  expect(experimentCard(1).getByText("The reply ended before the server finished it.")).toBeVisible();
  expect(experimentCard(1).getByText("Stream failed.")).toBeVisible();
  expect(experimentCard(1).getByText("ID 82")).toBeVisible();
  expect(experimentCard(2).getByText("Finished. The server did not record why it stopped.")).toBeVisible();
  expect(requests.map(body => body.temperature)).toEqual([0, 1]);
  expect(experimentCard(1).getByRole("button", { name: "Explain this reply" })).toBeEnabled();

  await say("Normal chat");
  expect(requests.at(-1)).toMatchObject({ max_new_tokens: 100, temperature: 1, messages: [{ role: "you", text: "Normal chat" }] });
  expect(await within(screen.getByRole("region", { name: "Conversation" })).findByRole("button", { name: "Explain this reply" })).toBeVisible();
});

it("keeps individual records when comparison evidence is missing or disagrees", async () => {
  const requests: ChatRequest[] = [];
  await setupExperiment(body => {
    requests.push(body);
    const prompt = experimentPrompt(body, requests.length === 4 ? [812349, 111111, 712349] : EXPERIMENT_IDS);
    return streamResponse([
      data(requests.length === 2 ? { prompt: prompt.prompt, ids: prompt.ids } : prompt),
      data(requests.length === 2 ? step(0, "B", 83) : firstDecision("A", 82)),
      data({ done: true, text: "reply", total_ms: 1, stop_reason: "token_limit" }),
    ]);
  });
  await userEvent.type(experimentMessage(), "Compare");
  await userEvent.click(runExperiment());
  expect(await experimentRegion().findByText("Comparison unavailable")).toBeVisible();
  expect(experimentCard(2).getByText("ID 83")).toBeVisible();
  expect(experimentCard(2).getByText("Seed 0 (requested)")).toBeVisible();
  expect(experimentCard(2).getByText("24 new tokens (requested)")).toBeVisible();
  expect(experimentCard(2).queryByText(/%$/)).not.toBeInTheDocument();
  await userEvent.click(experimentCard(2).getByRole("button", { name: "Explain this reply" }));
  expect(experimentRegion().getByText(/verified internal calculation is unavailable/)).toBeVisible();
  await userEvent.click(runExperiment());
  expect(await experimentRegion().findByText("Different starting conditions")).toBeVisible();
  expect(experimentCard(2).getByText("ID 82")).toBeVisible();
});

it("keeps a stopped arm's first decision, skips the waiting arm and starts a fresh pair after Stop", async () => {
  const zero = liveStream();
  const requests: ChatRequest[] = [];
  const signals: AbortSignal[] = [];
  await setupExperiment((body, signal) => {
    requests.push(body);
    signals.push(signal);
    if (requests.length === 1) return zero.response;
    return streamResponse([data(experimentPrompt(body)), data(firstDecision("R", 707)), data({ done: true, text: "R", total_ms: 1 })]);
  });
  await userEvent.type(experimentMessage(), "Old input");
  await userEvent.click(runExperiment());
  zero.send(experimentPrompt(requests[0]!));
  zero.send(firstDecision("Old", 88));
  expect(await experimentCard(1).findByText("ID 88")).toBeVisible();
  fireEvent.change(experimentMessage(), { target: { value: "" } });
  stopExperiment().focus();
  await userEvent.keyboard("{Enter}");
  expect(experimentMessage()).toHaveFocus();
  expect(signals[0]?.aborted).toBe(true);
  expect(experimentCard(1).getByText("Stopped.")).toBeVisible();
  expect(experimentCard(1).getByText("ID 88")).toBeVisible();
  expect(experimentCard(2).getByText("Stopped before it started.")).toBeVisible();
  expect(experimentRegion().getByText("Shared experiment message")).toBeVisible();
  expect(requests).toHaveLength(1);
  fireEvent.change(experimentMessage(), { target: { value: "New input" } });
  expect(experimentCard(1).getByText("ID 88")).toBeVisible();
  await userEvent.click(runExperiment());
  expect(await experimentRegion().findByText("Same first token")).toBeVisible();
  expect(experimentRegion().queryByText("ID 88")).toBeNull();
  expect(requests.map(body => [body.messages[0]?.text, body.temperature])).toEqual([["Old input", 0], ["New input", 0], ["New input", 1]]);
});

it("ignores late streams after Stop, private permission revocation, checkpoint change and unmount", async () => {
  const requests: ChatRequest[] = [];
  const signals: AbortSignal[] = [];
  const responses: ((response: Response) => void)[] = [];
  const privateRun = run(NEW, { config: { trained_on: { dataset_id: DATASET, dataset_name: "Travel diary", dataset_private: true } } });
  const { unmount } = await setupExperiment((body, signal) => {
    requests.push(body);
    signals.push(signal);
    return new Promise<Response>(resolve => responses.push(resolve));
  }, { "/api/runs": { body: [privateRun] } });
  const consent = screen.getByRole("checkbox", { name: /^use this private model$/i });
  const draft = "private message";
  await userEvent.type(experimentMessage(), draft);
  expect(runExperiment()).toBeDisabled();
  expect(requests).toHaveLength(0);
  await userEvent.click(consent);
  await userEvent.click(runExperiment());
  await userEvent.click(stopExperiment());
  expect(signals[0]?.aborted).toBe(true);
  await userEvent.click(runExperiment());
  await userEvent.click(consent);
  expect(signals[1]?.aborted).toBe(true);
  expect(experimentRegion().queryByRole("region", { name: "Temperature 0" })).toBeNull();
  expect(runExperiment()).toBeDisabled();
  await userEvent.click(consent);
  await userEvent.click(runExperiment());
  await act(async () => {
    responses.slice(0, 2).forEach((resolve, index) => resolve(streamResponse([
      data(experimentPrompt(requests[index]!)), data(firstDecision("late", 6533)), data({ done: true, text: "late", total_ms: 1 }),
    ])));
  });
  expect(requests).toHaveLength(3);
  expect(experimentRegion().queryByText("ID 6533")).toBeNull();
  expect(screen.getByTestId("chat-location")).toHaveTextContent(`/chat?run=${NEW}`);
  expect(screen.getByTestId("chat-location")).not.toHaveTextContent(draft);
  expect(requests.every(body => body.confirm_private === true)).toBe(true);

  await userEvent.selectOptions(screen.getByRole("combobox", { name: "Checkpoint" }), "100");
  expect(signals[2]?.aborted).toBe(true);
  await openExperiment();
  expect(experimentMessage()).toHaveValue("");
  expect(experimentRegion().queryByRole("region", { name: "Temperature 0" })).toBeNull();
  await userEvent.type(experimentMessage(), "At this checkpoint");
  await userEvent.click(runExperiment());
  expect(requests[3]?.step).toBe(100);
  unmount();
  expect(signals[3]?.aborted).toBe(true);
  await act(async () => {
    responses.slice(2).forEach(resolve => resolve(streamResponse([data(firstDecision("late", 7777))])));
  });
  expect(requests).toHaveLength(4);
});

it("hands the selected private token over on an opaque address and restores it on Back", async () => {
  const privateRun = run(NEW, { config: { trained_on: { dataset_id: DATASET, dataset_name: "Travel diary", dataset_private: true } } });
  const requests: ChatRequest[] = [];
  const stream = liveStream();
  let signal: AbortSignal | null | undefined;
  let receiptAtAbort: string | undefined;
  fakeFetch(routes({
    "/api/runs": { body: [privateRun] },
    "POST /api/chat": init => {
      requests.push(JSON.parse(String(init?.body)));
      signal = init?.signal;
      signal?.addEventListener("abort", () => { receiptAtAbort = getChatHandoff()?.key; }, { once: true });
      return stream.response;
    },
  }));
  try {
    renderAt(`/chat?run=${NEW}`);
    await userEvent.click(await screen.findByRole("checkbox", { name: "Use this private model" }));
    await say("authored diary message");
    await act(async () => {
      stream.send(experimentPrompt(requests[0]!));
      stream.send(firstDecision("a", 6));
      stream.send(step(1, "b", 7));
    });
    await userEvent.click(await screen.findByRole("button", { name: "Explain this reply" }));
    const view = screen.getByRole("region", { name: "Inside this reply" });
    await waitFor(() => expect(within(view).getByRole("heading", { name: "Inside this reply" })).toHaveFocus());
    expect(within(view).getByRole("link", { name: "Guide to this Chat decision" }))
      .toHaveAttribute("href", "/guides/follow-a-chat-decision");
    await userEvent.click(within(view).getByRole("button", { name: "Next token" }));
    const invoke = within(view).getByRole("button", { name: "Open this token in the model microscope" });
    invoke.focus();
    await userEvent.keyboard("{Enter}");
    // The reply is still being written, so the page asks first; the answer is given by keyboard.
    expect(screen.getByRole("heading", { name: "Stop the reply being written?" })).toHaveFocus();
    expect(signal?.aborted).toBe(false);
    screen.getByRole("button", { name: "Stop the reply and open" }).focus();
    await userEvent.keyboard("{Enter}");
    const at = await screen.findByRole("button", { name: "Browser Back" });
    expect(screen.getByTestId("chat-location").textContent).toMatch(/^\/microscope\?reply=[a-f0-9]{32}$/);
    expect(signal?.aborted).toBe(true);
    expect(receiptAtAbort).toEqual(getChatHandoff()?.key);
    expect(getChatHandoff()?.point.window?.ids).toEqual([712349, 6]);
    expect(getChatHandoff()?.point.event.token.id).toBe(7);
    await userEvent.click(at);
    expect(await screen.findByRole("heading", { name: "Recorded reply" })).toBeVisible();
    const address = new URL(screen.getByTestId("chat-location").textContent!, "http://localhost");
    expect(address.searchParams.get("run")).toBe(NEW);
    expect(address.searchParams.get("reply")).toBe(receiptAtAbort);
    expect(screen.getByText("Reply 1 · token 2")).toBeVisible();
    expect(screen.getByLabelText("Exact original message")).toHaveTextContent("authored diary message");
    expect(screen.getByRole("link", { name: "Open this token in the model microscope" })).toHaveFocus();
    expect(screen.queryByRole("button", { name: "Send" })).toBeNull();
    expect(screen.getByText(/Stopped after 2 tokens/)).toBeInTheDocument();
    expect(requests).toHaveLength(1);
    await userEvent.click(screen.getByRole("checkbox", { name: "Use this private model" }));
    expect(screen.queryByText("authored diary message")).toBeNull();
    expect(getChatHandoff()).toBeNull();
  } finally {
    clearChatHandoff();
  }
});

it("leaves the ordinary history entry and ongoing reply intact when the handoff is oversized", async () => {
  const stream = liveStream();
  let signal: AbortSignal | null | undefined;
  let request: ChatRequest | undefined;
  fakeFetch(routes({ "POST /api/chat": init => {
    signal = init?.signal;
    request = JSON.parse(String(init?.body));
    return stream.response;
  } }));
  renderAt("/chat?run=" + NEW + "&step=200");
  const message = await screen.findByRole("textbox", { name: "Your message" });
  fireEvent.change(message, { target: { value: "a".repeat(131_073) } });
  fireEvent.click(screen.getByRole("button", { name: "Send" }));
  await act(async () => {
    stream.send(experimentPrompt(request!, [1, 2, 3]));
    stream.send(firstDecision("a", 6));
  });
  await userEvent.click(await screen.findByRole("button", { name: "Explain this reply" }));
  fireEvent.click(screen.getByRole("button", { name: "Open this token in the model microscope" }));
  fireEvent.click(screen.getByRole("button", { name: "Stop the reply and open" }));
  expect(screen.getByRole("alert")).toHaveTextContent("This conversation is too large to keep");
  expect(screen.getByTestId("chat-location")).toHaveTextContent("/chat?run=" + NEW + "&step=200");
  expect(screen.getByTestId("chat-location")).not.toHaveTextContent("reply=");
  expect(signal?.aborted).toBe(false);
  expect(screen.getByRole("button", { name: "Stop" })).toBeVisible();
  expect(getChatHandoff()).toBeNull();
  await act(async () => stream.close());
});

it("gives a recovery path when an opaque return address has lost its tab memory", () => {
  fakeFetch(routes());
  renderAt(`/chat?reply=${"d".repeat(32)}`);
  expect(screen.getByRole("heading", { name: "Recorded reply unavailable" })).toBeVisible();
  expect(screen.getByRole("link", { name: "Open Chat" })).toHaveAttribute("href", "/chat");
});

it("keeps the server's last full UTF-8 decode after Stop and in the saved decision", async () => {
  const stream = liveStream();
  let request: ChatRequest | undefined;
  fakeFetch(routes({ "POST /api/chat": init => {
    request = JSON.parse(String(init?.body));
    return stream.response;
  } }));
  try {
    renderAt(`/chat?run=${NEW}`);
    await say("Save the space");
    // Stop keeps only what the page has read from the stream. Sending is not reading, so wait
    // until the page shows the second step's decode before pressing Stop, rather than counting
    // on the reads finishing within the same turn.
    await waitFor(() => expect(request).toBeDefined());
    stream.send(experimentPrompt(request!));
    stream.send({ ...firstDecision("�", 195), reply_prefix: "�" });
    stream.send({ ...step(1, "�", 169), reply_prefix: "é " });
    expect(await screen.findByText("é", { selector: "p.chat-turn__text" })).toBeVisible();
    await userEvent.click(screen.getByRole("button", { name: "Stop" }));
    await waitFor(() => expect(liveRegion()).toHaveTextContent("Model (incomplete): é"));
    await userEvent.click(screen.getByRole("button", { name: "Explain this reply" }));
    const region = screen.getByRole("region", { name: "Inside this reply" });
    expect(within(region).getByLabelText("Exact reply text").textContent).toBe("é ");
    await userEvent.click(within(region).getByRole("button", { name: "Open this token in Explore" }));
    expect(getChatHandoff()?.point).toMatchObject({ replyText: "é ", canonicalPrefix: true });
    // Opening a point is two navigations, the second after the first has settled
    // (useOpenChatReceipt.ts); under load the click returned before the second, so wait for it.
    expect(await screen.findByText("Explore opened")).toBeVisible();
    const address = new URL(screen.getByTestId("chat-location").textContent!, "http://localhost");
    expect(address.pathname).toBe("/explore");
    expect(address.searchParams.get("reply")).toBe(getChatHandoff()?.key);
  } finally {
    clearChatHandoff();
  }
});

it("keeps the live conversation on screen while the destination's code loads, and shows the frozen reply only on Back", async () => {
  // The app's screens are lazy routes: the push to Explore waits for its code after the
  // Chat entry is rewritten to the reply's key. That rewrite alone must not swap Chat for
  // the frozen reply, which a person (or a test) could otherwise read and act on.
  fakeFetch(routes({ "POST /api/chat": init => {
    const request: ChatRequest = JSON.parse(String(init?.body));
    return streamResponse([data(experimentPrompt(request)), data(firstDecision("A", 82)),
      data({ done: true, text: "A", ids: [82], total_ms: 1 })]);
  } }));
  let arrive!: () => void;
  const code = new Promise<void>(resolve => { arrive = resolve; });
  const router = createMemoryRouter([
    { path: "/chat/*", element: <><ChatScreen /><LocationReadout /></> },
    { path: "/explore", lazy: async () => {
      await code;
      return { Component: () => <><p>Explore opened</p><LocationReadout /></> };
    } },
  ], { initialEntries: [`/chat?run=${NEW}&step=200`] });
  render(<QueryClientProvider client={testQueryClient()}><RouterProvider router={router} /></QueryClientProvider>);
  try {
    await say("Open me elsewhere");
    await userEvent.click(await screen.findByRole("button", { name: "Explain this reply" }));
    const region = screen.getByRole("region", { name: "Inside this reply" });
    await userEvent.click(within(region).getByRole("button", { name: "Open this token in Explore" }));
    await waitFor(() => expect(router.state.navigation.location?.pathname).toBe("/explore"));
    expect(router.state.location.search).toContain("reply=");
    expect(screen.queryByRole("heading", { name: "Recorded reply" })).toBeNull();
    expect(screen.getByRole("button", { name: "Send" })).toBeVisible();
    await act(async () => arrive());
    expect(await screen.findByText("Explore opened")).toBeVisible();
    await act(() => router.navigate(-1));
    expect(await screen.findByRole("heading", { name: "Recorded reply" })).toBeVisible();
    expect(screen.queryByRole("button", { name: "Send" })).toBeNull();
  } finally {
    clearChatHandoff();
  }
});

it("caps cumulative step snapshots while keeping the latest original display text", async () => {
  const first = "a".repeat(70_000);
  const last = first + "é".repeat(15_000);
  const request = { run_id: NEW, step: 200, seed: 1, max_new_tokens: 2, messages: [{ role: "you" as const, text: "Hi" }] };
  fakeFetch({ "POST /api/chat": () => streamResponse([
    data(experimentPrompt(request, [1, 2])), data({ ...step(0, "a"), reply_prefix: first }),
    data({ ...step(1, "�"), reply_prefix: last }), data({ done: true, text: last, ids: [1, 2], total_ms: 2 }),
  ]) });
  let reply = pendingReply(request);
  await streamReply(request, new AbortController().signal, patch => { reply = patch(reply); });
  expect(reply.steps[0]?.reply_prefix).toBe(first);
  expect(reply.steps[1]?.reply_prefix).toBeUndefined();
  expect(reply.text).toBe(last);
  openChatHandoff({ runId: NEW, step: 200, turns: [{ role: "model", reply }], selected: { turn: 0, step: 1 },
    consent: { scope: "", confirmed: false } });
  expect(getChatHandoff()?.point.replyText).toBe(last);
  expect(getChatHandoff()?.point.event.reply_prefix).toBeUndefined();
});

it("reads an imported file locally, then asks for separate consent to calculate with private weights", async () => {
  const privateRun = run(NEW, { config: { trained_on: { dataset_id: DATASET, dataset_name: "Practice diary", dataset_private: true } } });
  const traced: unknown[] = [];
  const net = fakeFetch(routes({
    "/api/runs?read_only=true": { body: [privateRun] },
    "POST /api/chat/inspect-token": init => {
      traced.push(JSON.parse(String(init?.body)));
      return { status: 409, body: { error: { code: "chat_checkpoint_changed", message: "Only the letter survives.", hint: null } } };
    },
  }));
  renderAt(`/chat?run=${NEW}`, true);
  await screen.findByRole("textbox", { name: "Your message" });
  const importedPrompt = "  <b>Private draft</b>\n ";
  const generation = { run_id: NEW, step: 200, revision: EXPERIMENT_REVISION, seed: 0, temperature: 1,
    max_new_tokens: 2, top_k: null, use_cache: true, forced: {} };
  const serial = JSON.stringify({ format: "model-lab-chat-reply", version: 1, runId: NEW, step: 200, selected: { turn: 1, step: 0 },
    turns: [{ role: "you", text: importedPrompt }, { role: "model", reply: {
      status: "done", prompt: "You: original\nModel:", promptIds: [1, 2], error: null,
      context: { window: 2, total: 2, dropped: 0, segments: [] }, seed: 0, maxNewTokens: 2, ids: [7],
      steps: [step(0, "A", 7)], text: "  <script>literal</script>  ", generation, canonicalPrefix: true,
    } }] });
  const user = userEvent.setup();
  await user.click(screen.getByText("Open a saved reply file"));
  const open = screen.getByRole("button", { name: "Open reply JSON" });
  const existingCalls = net.mock.calls.length;
  await user.upload(screen.getByLabelText("Reply JSON file"), new File([serial], "reply.json", { type: "application/json" }));
  expect(open).toBeDisabled();
  await user.click(screen.getByRole("checkbox", { name: "I have permission to open and read this file" }));
  expectEveryControlExplained();
  await user.click(open);
  expect(await screen.findByRole("heading", { name: "Imported reply record" })).toBeVisible();
  expect(screen.getByLabelText("Exact original message").textContent).toBe(importedPrompt);
  expect(screen.getByLabelText("Exact reply text").textContent).toBe("  <script>literal</script>  ");
  expect(net.mock.calls).toHaveLength(existingCalls);
  expect(getChatHandoff()?.consent.confirmed).toBe(false);
  await user.click(screen.getByRole("link", { name: "Play back this reply" }));
  const playback = within(await screen.findByRole("region", { name: "Reply playback" }));
  expect(screen.getByRole("heading", { name: "Imported reply record" })).toBeVisible();
  await user.click(playback.getByRole("checkbox", { name: "Manual mode" }));
  expect(playback.getByRole("button", { name: "Play" })).toBeDisabled();
  await user.click(playback.getByRole("button", { name: "Next phase" }));
  expect(playback.getByRole("heading", { name: "Look up the input tokens" })).toBeVisible();
  await user.click(playback.getByRole("button", { name: "Scores and chances" }));
  expect(playback.getByText("Some or all of these chances are unavailable in this record.")).toBeVisible();
  await user.click(playback.getByRole("button", { name: "Append" }));
  expect(playback.getByText(/A cumulative decode is unavailable/)).toBeVisible();
  expect(screen.getByLabelText("Exact reply text").textContent).toBe("  <script>literal</script>  ");
  const consent = await screen.findByRole("checkbox", { name: "Use this private model" });
  expect(consent).not.toBeChecked();
  expect(traced).toHaveLength(0);
  expect(screen.queryByRole("button", { name: "Calculate this token’s path" })).toBeNull();
  await user.click(consent);
  await user.click(await screen.findByRole("button", { name: "Calculate this token’s path" }));
  expect(await screen.findByText("Only the letter survives.")).toBeVisible();
  expect(traced).toEqual([{ run_id: NEW, step: 200, revision: EXPERIMENT_REVISION, ids: [1, 2], confirm_private: true }]);
  await user.click(screen.getByRole("checkbox", { name: "Use this private model" }));
  expect(screen.queryByLabelText("Exact reply text")).toBeNull();
  expect(getChatHandoff()).toBeNull();
});

it("opts into CPU and RSS measurement for a single stream and labels partial readings after Stop", async () => {
  const stream = liveStream();
  const requests: ChatRequest[] = [];
  fakeFetch(routes({ "POST /api/chat": init => {
    const request = JSON.parse(String(init?.body)) as ChatRequest;
    requests.push(request);
    return request.measure_inference ? stream.response : cannedChat([])(init);
  } }));
  renderAt(`/chat?run=${NEW}`);
  await userEvent.click(await screen.findByText("Reply settings (optional)"));
  const measure = screen.getByRole("checkbox", { name: "Measure native inference for new replies" });
  expect(measure).not.toBeChecked();
  await say("ordinary");
  await waitFor(() => expect(liveRegion()).toHaveTextContent("Model: ok"));
  expect(requests[0]?.measure_inference).toBeUndefined();
  await userEvent.click(measure);
  await say("measured");
  const recording: ChatMeasurement = {
    version: 1, scope: "lab_server_process", device: "cpu", complete: false, model_load: "cached",
    model_load_ms: 1, token_preparation_ms: 2, first_token_wall_ms: 3, time_to_first_token_ms: 7,
    later_tokens_wall_ms: null, reply_work_wall_ms: 8, process_cpu_ms: 5, prompt_tokens: 10, generated_tokens: 1,
    baseline_rss_bytes: 4096, peak_sampled_rss_bytes: 8192, rss_samples_taken: 1, minimum_sample_interval_ms: 100,
    overlap: { native_chat: true, training: false, knowledge: false }, overflow: null,
  };
  await act(async () => {
    stream.send(experimentPrompt(requests[1]!));
    stream.send({ ...step(0, "a"), measurement: recording, reply_prefix: "a" });
  });
  await userEvent.click(screen.getByRole("button", { name: "Stop" }));
  await userEvent.click(await screen.findByText("Native inference measurements"));
  expect(await screen.findByText(/Final measurements are unavailable/)).toBeVisible();
  expect(screen.getByText("Reused saved weights already in memory")).toBeVisible();
  expect(screen.getByText(/Another native Chat request did overlap/)).toBeVisible();
});
