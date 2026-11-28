import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ChatRequest, DatasetInfo, GenStep, RunInfo } from "../../api/types";
import { fakeEventSource, fakeFetch, type Routes as FakeRoutes, streamResponse } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { ChatScreen } from "./ChatScreen";

const NEW = "aaaaaaaaaaaa";
const OLD = "bbbbbbbbbbbb";
const DATASET = "dddddddddddd";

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
    [`/api/datasets/${DATASET}`]: { body: dataset },
    "/api/source/generate_loop": { body: { name: "generate_loop", file: "server/modellab/model/sampling.py", start_line: 1, code: "# loop" } },
    ...overrides,
  };
}

function renderAt(path: string) {
  return renderWithApp(
    <Routes>
      <Route path="/chat/*" element={<ChatScreen />} />
      <Route path="/explore" element={<p>Explore opened</p>} />
    </Routes>,
    { path },
  );
}

async function say(text: string) {
  const input = await screen.findByRole("textbox", { name: "Your message" });
  await userEvent.type(input, text);
  await userEvent.click(screen.getByRole("button", { name: "Send" }));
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

  it("posts the whole conversation each time, with the settings and a seed per reply", async () => {
    const requests: ChatRequest[] = [];
    fakeFetch(routes({ "POST /api/chat": cannedChat(requests) }));
    renderAt(`/chat?run=${NEW}&step=100`);
    await userEvent.clear(await screen.findByRole("spinbutton", { name: "Seed" }));
    await userEvent.type(screen.getByRole("spinbutton", { name: "Seed" }), "5");
    await say("hi");
    await waitFor(() => expect(replyTokens(1)).toEqual(["␣ok", "↵"]));
    expect(liveRegion()).toHaveTextContent("Model: ok");
    expect(requests[0]).toMatchObject({ run_id: NEW, step: 100, messages: [{ role: "you", text: "hi" }], max_new_tokens: 100, temperature: 1, top_k: null, seed: 5 });

    await say("and you?");
    await waitFor(() => expect(requests).toHaveLength(2));
    // The finished reply goes back with its own token ids, as the done event gave them.
    expect(requests[1]?.messages).toEqual([
      { role: "you", text: "hi" },
      { role: "model", text: "ok", ids: [1] },
      { role: "you", text: "and you?" },
    ]);
    expect(requests[1]?.seed).toBe(6);
    expect(screen.getByText(/Reply n is drawn with seed \+ n − 1/)).toBeInTheDocument();
  });

  it("appends tokens as they arrive, and Stop keeps what arrived, marked incomplete", async () => {
    const stream = liveStream();
    fakeFetch(routes({ "POST /api/chat": () => stream.response }));
    renderAt(`/chat?run=${NEW}`);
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
    await say("hi");
    first.send({ prompt: "You: hi\nModel:" });
    first.send(step(0, " He"));
    await waitFor(() => expect(replyTokens(1)).toEqual(["␣He"]));
    await userEvent.click(screen.getByRole("button", { name: "Stop" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Send" })).toBeInTheDocument());

    await say("again");
    await screen.findByRole("alert");
    expect(screen.getByText(/It is left out of the script/)).toBeInTheDocument();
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
    await say("hi");
    expect(await screen.findByRole("alert")).toHaveTextContent("ended before the server finished it");
    expect(screen.getByText("Incomplete")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Retry" })).toBeInTheDocument();
  });

  it("shows the exact text sent to the model, from the prompt event", async () => {
    fakeFetch(
      routes({
        "POST /api/chat": () =>
          streamResponse([data({ prompt: "You: hi  there\nModel:" }), data(step(0, "\n")), data({ done: true, text: "", total_ms: 1 })]),
      }),
    );
    renderAt(`/chat?run=${NEW}`);
    await say("hi  there");
    await waitFor(() => expect(replyTokens(1)).toEqual(["↵"]));
    await userEvent.click(screen.getByRole("button", { name: "Show the exact text sent to the model" }));
    const block = screen.getByLabelText("The exact text sent to the model for reply 1");
    expect(block.textContent).toBe("You:␣hi␣␣there↵\nModel:");
  });

  it("shows the candidates of the token chosen, with its rank, and links it to Explore", async () => {
    fakeFetch(routes({ "POST /api/chat": cannedChat([]) }));
    renderAt(`/chat?run=${NEW}`);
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

    const link = within(side).getByRole("link", { name: /Open this point in Explore/ });
    const url = new URL(link.getAttribute("href") ?? "", "http://lab");
    expect(url.pathname).toBe("/explore");
    // The very tokens the model read and wrote: the prompt's ids, then the reply's first.
    const promptIds = [..."You: hi\nModel:"].map((char) => char.charCodeAt(0));
    expect(Object.fromEntries(url.searchParams)).toEqual({ run: NEW, step: "200", text: "You: hi\nModel: ok", panel: "step", ids: [...promptIds, 1].join(",") });
    expect(side).toHaveTextContent("starting from exactly the tokens the model had read and written");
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
    await say("hi");
    await waitFor(() => expect(replyTokens(1)).toHaveLength(2));
    await say("again");

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Generation stopped with an error: boom");
    expect(screen.getByText("hi")).toBeInTheDocument();
    expect(screen.getByText("again")).toBeInTheDocument();
    expect(replyTokens(1)).toEqual(["␣ok", "↵"]);
    expect(replyTokens(2)).toEqual(["␣so"]);
    expect(screen.getByText("Incomplete")).toBeInTheDocument();

    // The seed control changes, but the reply is asked for again with its own seed.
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
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
    renderAt(`/chat?run=${NEW}`);
    await say("hi");
    await waitFor(() => expect(replyTokens(1)).toHaveLength(2));
    const checkpoint = screen.getByRole("combobox", { name: "Checkpoint" });
    await userEvent.selectOptions(checkpoint, "100");
    expect(confirm).toHaveBeenCalledOnce();
    expect(checkpoint).toHaveValue("200");
    expect(screen.getByText("hi")).toBeInTheDocument();

    confirm.mockReturnValue(true);
    await userEvent.selectOptions(checkpoint, "100");
    await waitFor(() => expect(checkpoint).toHaveValue("100"));
    expect(screen.queryByText("hi")).not.toBeInTheDocument();
  });

  it("says what the model is, and that it has only read its training text", async () => {
    fakeFetch(routes());
    renderAt(`/chat?run=${NEW}`);
    const notice = await screen.findByRole("region", { name: "What you are talking to" });
    await waitFor(() => expect(notice).toHaveTextContent("Outpost docs"));
    expect(notice).toHaveTextContent("does not understand questions");
    expect(notice).toHaveTextContent("maximum new tokens");
    expect(notice).toHaveTextContent("cannot remember, look anything up or understand what you ask");
    expect(notice).toHaveTextContent("machinery behind real assistants, at a scale you can inspect");
    expect(notice).toHaveTextContent("fine-tuning an open model");
    expect(within(notice).getByRole("heading", { name: "A model continuing a script" })).toBeInTheDocument();
  });

  it("shows the empty state, with a link to Train, when there is no model to talk to", async () => {
    fakeFetch(routes({ "/api/runs": { body: [run(NEW, { checkpoints: [], status: "running" })] } }));
    renderAt("/chat");
    expect(await screen.findByRole("heading", { name: "No model to talk to yet" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Train a model" })).toHaveAttribute("href", "/train");
  });
});
