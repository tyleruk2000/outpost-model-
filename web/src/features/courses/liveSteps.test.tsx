/**
 * Steps made hands-on in the third pass (lab-dvd): draws from the learner's chances, the
 * writing loop turn by turn, an update's predictions from the run's own batch, the browser
 * agent's real requests, and reveals that read the learner's own chat script, reply,
 * encoder and knowledge-base input. Each is driven as a learner would, by its controls.
 */
import { QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";
import { appRoutes } from "../../app/routes";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeEventSource, fakeFetch, streamResponse, type Routes } from "../../test/fakes";
import { testQueryClient } from "../../test/render";
import { EVERY_STEP_FAKES, FAKE_RUN } from "./everyStepFakes";
import { draw } from "./widgets/Draws";
import { COURSES } from "../../content/courses";
import { lessonsOf } from "../../content/courses/types";
import serverLimits from "../../test/limits.json";

const WRITES = "/courses/how-a-language-model-writes";
const LEARNS = "/courses/how-a-model-learns";
const ASSISTANT = "/courses/from-model-to-assistant";

beforeAll(async () => { await import("./LessonScreen"); await import("../../content/guideGlossary"); });
beforeEach(() => { fakeEventSource(); localStorage.clear(); });
afterEach(cleanup);

function lab(extra: Routes = {}) {
  const progress = (course: string) => ({ course, steps: {}, last: null, updated_at: null });
  return fakeFetch({
    ...EVERY_STEP_FAKES,
    ...Object.fromEntries(["how-a-language-model-writes", "how-a-model-learns", "from-model-to-assistant"].map(course => [`POST /api/courses/${course}/steps`, { body: progress(course) }])),
    ...extra,
  });
}

function open(path: string) {
  render(<QueryClientProvider client={testQueryClient()}><RouterProvider router={createMemoryRouter(appRoutes, { initialEntries: [path] })} /></QueryClientProvider>);
}

async function predict(option: RegExp) {
  const user = userEvent.setup();
  await user.click(await screen.findByRole("button", { name: option }));
  await user.click(screen.getByRole("button", { name: "Run it and compare" }));
}

const candidates = [{ id: 270, text: " dark", logit: 3, prob: 0.4 }, { id: 32, text: " ", logit: 2, prob: 0.2 }, { id: 99, text: "c", logit: 0, prob: 0.01 }];

describe("drawing tokens in proportion to their chances", () => {
  it("draws each candidate in proportion to its chance, and the rest as one", () => {
    // Random numbers that land in each band: [0, 0.4) " dark", [0.4, 0.6) " ", [0.6, 0.61) "c", the rest above.
    const numbers = [0.1, 0.39, 0.45, 0.605, 0.7, 0.99];
    const tally = draw(candidates, numbers.length, () => numbers.shift()!);
    expect([...tally.entries()].sort()).toEqual([[-1, 2], [270, 2], [32, 1], [99, 1]].sort());
  });

  it("draws only the listed tokens when they are the whole vocabulary, whatever rounding left over", async () => {
    // Every token listed, but the chances, rounded, add up to 0.61: no draw may go to a row that is not there.
    lab({ "POST /api/inspect": { body: { tokens: [{ id: 75, text: "K" }], arch: { vocab_size: 3, block_size: 64 }, truncated: false, unknown: [], position: 0, odds: { raw: candidates, adjusted: candidates } } } });
    open(`${WRITES}/sampling?step=1`);
    // With the old leftover, each draw had a 39% chance of the missing row: one press of 100 shows it.
    await userEvent.click(await screen.findByRole("button", { name: "Draw 100 tokens" }));
    expect(await screen.findByText(/^Draw 1: /)).toBeVisible();
    expect(screen.queryByText(/went to the other tokens together/)).toBeNull();
    expect(screen.queryByText(/the other 0/)).toBeNull();
  });

  it("draws 100 when pressed and counts them beside the chances", async () => {
    lab({ "POST /api/inspect": { body: { tokens: [{ id: 75, text: "K" }], arch: { vocab_size: 300, block_size: 64 }, truncated: false, unknown: [], position: 0, odds: { raw: candidates, adjusted: candidates } } } });
    open(`${WRITES}/sampling?step=1`);
    const button = await screen.findByRole("button", { name: "Draw 100 tokens" });
    expectEveryControlExplained();
    expect(screen.getByText(/the other 297 of its 300 tokens together/)).toBeVisible();
    expect(screen.getByText("the other 297")).toBeVisible();
    await userEvent.click(button);
    expect(await screen.findByText(/^Draw 1: \d+ different rows got at least one of the 100 draws\. (The rarest of the listed tokens drawn: “.+”, with a chance of [\d.]+%, drawn \d+ times?\.|None of the listed tokens was drawn this time; draw again\.)/)).toBeVisible();
    expect(screen.getByRole("button", { name: "Draw 100 more" })).toBeVisible();
    expect(await screen.findByRole("group", { name: "Done" })).toBeVisible();
    // Shares of 100 draws are counts out of 100, written as whole percentages; the chances keep theirs.
    const list = screen.getByRole("list", { name: "Each token's chance, and the share of the 100 draws it got" });
    const shares = [...list.querySelectorAll(".bar-list__value--compare")].map(cell => cell.textContent!.replace("Share of 100 draws ", ""));
    expect(shares).toHaveLength(4);
    for (const share of shares) expect(share).toMatch(/^\d{1,3}%$/);
    expect(shares.reduce((sum, share) => sum + Number.parseInt(share, 10), 0)).toBe(100);
    expect(list.querySelector(".bar-list__value:not(.bar-list__value--compare)")).toHaveTextContent("Chance 40.0%");
  });
});

describe("the writing loop, turn by turn", () => {
  it("sends the IDs so far, picks the likeliest and adds it to the end", async () => {
    const sent: number[][] = [];
    const words = [{ id: 270, text: " dark" }, { id: 271, text: " and" }, { id: 272, text: " cool" }];
    lab({
      [`POST /api/runs/${FAKE_RUN.id}/encode`]: { body: { tokens: [{ id: 75, text: "Keep" }, { id: 76, text: " the" }, { id: 77, text: " water" }], unknown: [] } },
      "POST /api/inspect": init => {
        const ids: number[] = JSON.parse(String(init!.body)).ids;
        sent.push(ids);
        const top = words[sent.length - 1] ?? words[0]!;
        return { body: { tokens: ids.map(id => ({ id, text: "?" })), arch: { vocab_size: 300, block_size: 64 }, truncated: false, unknown: [], position: 0,
          odds: { raw: [{ ...top, logit: 2, prob: 0.5 }, { id: 32, text: " ", logit: 1, prob: 0.1 }], adjusted: [] } } };
      },
    });
    open(`${WRITES}/sampling?step=6`);
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Take one turn" }));
    expect(await screen.findByText("Pick one token: at temperature 0, always the likeliest, “ dark”.")).toBeVisible();
    await user.click(screen.getByRole("button", { name: "Take another turn" }));
    expect(await screen.findByText("Pick one token: at temperature 0, always the likeliest, “ and”.")).toBeVisible();
    expect(sent).toEqual([[75, 76, 77], [75, 76, 77, 270]]);
    expect(screen.getByText("“Keep the water dark and”")).toBeVisible();
    expectEveryControlExplained();
  });
});

describe("the writing loop past the model's context", () => {
  it("says the start of the text no longer fits once it is longer than the context", async () => {
    const small = { ...FAKE_RUN, config: { ...FAKE_RUN.config, block_size: 3 } };
    lab({
      "/api/runs": { body: [small] },
      [`POST /api/runs/${FAKE_RUN.id}/encode`]: { body: { tokens: [{ id: 75, text: "Keep" }, { id: 76, text: " the" }, { id: 77, text: " water" }], unknown: [] } },
      // The lab cuts what it reads to the last 3 tokens, as generation does.
      "POST /api/inspect": init => ({ body: { tokens: (JSON.parse(String(init!.body)).ids as number[]).slice(-3).map(id => ({ id, text: "?" })), arch: { vocab_size: 300, block_size: 3 },
        truncated: false, unknown: [], position: 0, odds: { raw: [{ id: 270, text: " dark", logit: 2, prob: 0.5 }], adjusted: [] } } }),
    });
    open(`${WRITES}/sampling?step=6`);
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Take one turn" }));
    expect(await screen.findByText("Run the tokens so far through the model: it read 3 tokens, its whole context of 3.")).toBeVisible();
    await user.click(screen.getByRole("button", { name: "Take another turn" }));
    expect(await screen.findByText("Run the tokens so far through the model: it read 3 tokens, its whole context of 3; the first 1 token of the text no longer fits, so the model did not read it.")).toBeVisible();
  });
});

describe("how many chances one prediction gives", () => {
  it("is the vocabulary of the model's own tokeniser, never another one's", async () => {
    // The newest run reads a tokeniser no longer in the lab; the lab's only one has 300 entries.
    lab({ "/api/runs": { body: [{ ...FAKE_RUN, config: { ...FAKE_RUN.config, tokeniser_id: "dddddddddddd" } }] } });
    open(`${WRITES}/next-token?step=1`);
    expect(await screen.findByText(/Your newest model's own tokeniser is not in the lab/)).toBeVisible();
  });

  it("asks for a model when the lab holds only a tokeniser", async () => {
    lab({ "/api/runs": { body: [] } });
    open(`${WRITES}/next-token?step=1`);
    expect((await screen.findAllByText(/This step uses your own trained model, and the lab has none yet\./)).length).toBeGreaterThan(0);
    expect(screen.queryByRole("textbox", { name: "Your answer" })).toBeNull();
  });
});

describe("the predictions of one update, from the run's own batch", () => {
  it("is the run's batch size times its context length", async () => {
    lab({ "/api/runs": { body: [{ ...FAKE_RUN, config: { ...FAKE_RUN.config, batch_size: 16, block_size: 32 } }] } });
    open(`${LEARNS}/one-training-step?step=1`);
    expect(await screen.findByText("16")).toBeVisible();
    const box = await screen.findByRole("textbox", { name: "Your answer" });
    await userEvent.type(box, "256{Enter}");
    expect(await screen.findByRole("group", { name: /^Not quite/ })).toBeVisible();
    await userEvent.clear(box);
    await userEvent.type(box, "512{Enter}");
    expect(await screen.findByRole("group", { name: "Right: 512" })).toBeVisible();
  });
});

describe("the browser agent's own requests", () => {
  it("shows the second request's new messages with their roles, the first two folded", async () => {
    lab();
    open(`${ASSISTANT}/conversations-as-text?step=6`);
    const list = await screen.findByRole("list", { name: "The messages the second request adds" });
    expect(within(list).getByText("assistant")).toBeVisible();
    expect(within(list).getByText("tool")).toBeVisible();
    expect(within(list).getByText(/click\(\{"element":7\}\)/)).toBeVisible();
    expect(screen.getByText(/Messages 1 to 2: the same system and user messages/)).toBeVisible();
  });
});

describe("reveals read from the learner's own lab", () => {
  it("lays the conversation out by the lab's own chat and counts its lines", async () => {
    lab({ "POST /api/chat": () => streamResponse([`data: ${JSON.stringify({ prompt: "You: Hi\nModel: Hello\nYou: Where is the torch?\nModel:", ids: [1], total: 30, window: 64, dropped: 0 })}\n\n`]) });
    open(`${ASSISTANT}/conversations-as-text?step=2`);
    await predict(/^3: one for each message/);
    expect(await screen.findByRole("group", { name: /Your prediction does not match: the script is 4 lines/ })).toBeVisible();
    expect(screen.getByRole("list", { name: "The script, line by line" })).toHaveTextContent("Model:");
  });

  it("sets the reply with a system line beside the reply without it", async () => {
    const asked: { system: string }[] = [];
    lab({ "POST /api/courses/chat-reply": init => {
      const body = JSON.parse(String(init!.body));
      asked.push(body);
      return { body: { prompt: `${body.system ? `${body.system}\n` : ""}You: Where is the torch?\nModel:`, reply: body.system ? "by the door" : "in the cupboard", tokens: 3, ended: "line", limit: 40,
        window: 64, total: body.system ? 31 : 21, system_tokens: body.system ? 10 : 0 } };
    } });
    open(`${ASSISTANT}/conversations-as-text?step=9`);
    await predict(/^Something other than “yes”/);
    expect(await screen.findByRole("group", { name: /Your prediction matches: your model did not reply as the line says/ })).toBeVisible();
    expect(screen.getByText("by the door")).toBeVisible();
    expect(screen.getByText("in the cupboard")).toBeVisible();
    expect(screen.getByText(/the line changed what your model read, so it changed what it wrote, but not into what the line asks for\./)).toBeVisible();
    expect(screen.getByText(/It read the whole script, the line included, for every token of its reply\./)).toBeVisible();
    expect(asked.map(body => body.system).sort()).toEqual(["", "Reply with the one word yes."]);
  });

  it("says when a reply does follow the line, without saying it does not", async () => {
    lab({ "POST /api/courses/chat-reply": init => ({ body: { prompt: "x", reply: JSON.parse(String(init!.body)).system ? "Yes." : "No.", tokens: 2, ended: "line", limit: 40, window: 64, total: 20, system_tokens: 8 } }) });
    open(`${ASSISTANT}/conversations-as-text?step=9`);
    await predict(/^Something other than “yes”/);
    expect(await screen.findByRole("group", { name: /Your prediction does not match: your model replied “Yes\.”/ })).toBeVisible();
    expect(screen.queryByText(/not into what the line asks for/)).toBeNull();
  });

  it("says when the line was cut off the front of what a small model reads", async () => {
    lab({ "POST /api/courses/chat-reply": () => ({ body: { prompt: "x", reply: "  ", tokens: 40, ended: "limit", limit: 40, window: 16, total: 60, system_tokens: 29 } }) });
    open(`${ASSISTANT}/conversations-as-text?step=9`);
    await predict(/^Something other than “yes”/);
    expect(await screen.findByText(/Your model reads at most 16 tokens and the script with the line is 60, so the line was cut off the front before it wrote anything: it never read the line, and these replies cannot show what the line does\./)).toBeVisible();
    expect(screen.getAllByText("(only spaces: 2)")).toHaveLength(2);
  });

  it("says in words why it does not have a model trained on private data write", async () => {
    lab({ "POST /api/courses/chat-reply": { status: 403, body: { error: { code: "private_training_data", message: "This model was trained on private data.", hint: "Set confirm_private to true to continue with this model." } } } });
    open(`${ASSISTANT}/conversations-as-text?step=9`);
    await predict(/^Something other than “yes”/);
    expect(await screen.findByText(/Your newest model was trained on private data, so this step does not have it write\./)).toBeVisible();
    expect(screen.queryByText(/confirm_private/)).toBeNull();
  });

  const encoderRun = { id: "e1e1e1e1e1e1", kind: "embedding", status: "finished", step: 24, total_steps: 24, checkpoints: [24], steps_available: [24], created_at: "2026-12-06T10:00:00+00:00", config: {} };
  const meaning = (rows: { position: number; score: number }[], every = { ranked: 2, sum: 1.37, lowest: 0.42, highest: 0.95, below_zero: 0 }) => ({
    snapshot_id: "f".repeat(32), dataset: "Built-in sample", passages: 2, encoder: { run_id: encoderRun.id, step: 24, context: 64, dimensions: 32 },
    meaning: rows.map((row, index) => ({ chunk_id: `c${row.position}`, rank: index + 1, text: "…", ...row })), words: [], every_cosine: every });

  it("searches for the first passage's own opening and finds its cosine is 1", async () => {
    const queries: string[] = [];
    lab({ "/api/runs": { body: [FAKE_RUN, encoderRun] }, "POST /api/courses/meaning-scores": init => {
      queries.push(JSON.parse(String(init!.body)).query);
      return { body: meaning([{ position: 1, score: 0.99999994 }, { position: 2, score: 0.31 }]) };
    } });
    open(`${ASSISTANT}/meaning-search?step=3`);
    await predict(/^1$/);
    expect(await screen.findByRole("group", { name: "Your prediction matches: passage 1's cosine is 1.000" })).toBeVisible();
    expect(queries).toEqual(["About four litres per person per day."]);
  });

  it("adds up every passage's cosine", async () => {
    lab({ "/api/runs": { body: [FAKE_RUN, encoderRun] }, "POST /api/courses/meaning-scores": () => ({ body: meaning([{ position: 1, score: 0.95 }, { position: 2, score: -0.2 }], { ranked: 2, sum: 0.75, lowest: -0.2, highest: 0.95, below_zero: 1 }) }) });
    open(`${ASSISTANT}/meaning-search?step=5`);
    await predict(/^Something other than 1/);
    expect(await screen.findByRole("group", { name: "Your prediction matches: your 2 passages' cosines add up to 0.750" })).toBeVisible();
    expect(screen.getByText(/and 1 below 0, which no chance can be/)).toBeVisible();
  });

  it("says how to train an encoder when the lab holds none", async () => {
    lab();
    open(`${ASSISTANT}/meaning-search?step=3`);
    await predict(/^1$/);
    expect(await screen.findByText(/The step “An encoder of your own” in this lesson trains one\./)).toBeVisible();
  });

  it("lays the saved search out as the knowledge-base input and reads its last line", async () => {
    const kept = "Where should bottled water be kept?";
    lab({
      "/api/knowledge?limit=50": { body: { snapshots: { items: [], next: null }, comparisons: { items: [], next: null }, limits: {}, searches: { items: [{ id: "a".repeat(32), retrieval_kind: "bm25" }], next: null } } },
      [`/api/knowledge/searches/${"a".repeat(32)}`]: { body: { id: "a".repeat(32), question: kept, snapshot_id: "f".repeat(32), candidates: [], selected_chunk_ids: ["c2"], query_terms: [] } },
      "POST /api/courses/rag-input": { body: { search_id: "a".repeat(32), question: kept, dataset: "Built-in sample", passages: [2], text: `Use references if present. Say when unknown. Cite [n].\n[1] Keep it cool.\nQ: ${kept}\nA:` } },
    });
    open(`${ASSISTANT}/build-assistant?step=4`);
    await predict(/^“Q:” and your question/);
    expect(await screen.findByRole("group", { name: "Your prediction does not match: the input ends with “A:”" })).toBeVisible();
    await waitFor(() => expect(screen.getByText(/\[1\] Keep it cool\./)).toBeVisible());
  });
});

describe("how much text a window of tokens holds, from the learner's own tokeniser", () => {
  it("counts the text's characters beside the tokens their tokeniser makes of it", async () => {
    let sent = "";
    lab({ [`POST /api/tokenisers/bbbbbbbbbbbb/encode`]: init => {
      sent = JSON.parse(String(init!.body)).text;
      return { body: { tokens: Array.from({ length: 100 }, (_, id) => ({ id, text: "ab" })), unknown: [] } };
    } });
    open(`${WRITES}/context-window?step=5`);
    const user = userEvent.setup();
    await user.type(await screen.findByRole("textbox", { name: "Your prediction" }), "64");
    expectEveryControlExplained();
    await user.click(screen.getByRole("button", { name: "Run it and compare" }));
    const chars = Array.from(sent).length;
    expect(chars).toBeGreaterThan(300);
    const held = Math.round(64 * chars / 100);
    expect(await screen.findByRole("group", { name: `64 of your tokens hold about ${held} characters of the sample's opening` })).toBeVisible();
    expect(screen.getByText(new RegExp(`cut the text's ${chars} characters into 100 tokens: ${(chars / 100).toFixed(2)} characters a token on average`))).toBeVisible();
    expect(screen.getByText(/the whole text, 100 tokens, does not fit in 64/)).toBeVisible();
  });

  it("never says a window holds more of the text than the text has, for the step's window or the run's", async () => {
    // 50 tokens: a window of 64 holds the whole text, and so does the run's 256; neither holds more of it.
    lab({
      "/api/runs": { body: [{ ...FAKE_RUN, config: { ...FAKE_RUN.config, block_size: 256 } }] },
      [`POST /api/tokenisers/bbbbbbbbbbbb/encode`]: { body: { tokens: Array.from({ length: 50 }, (_, id) => ({ id, text: "abcdef" })), unknown: [] } },
    });
    open(`${WRITES}/context-window?step=5`);
    const user = userEvent.setup();
    await user.type(await screen.findByRole("textbox", { name: "Your prediction" }), "64");
    await user.click(screen.getByRole("button", { name: "Run it and compare" }));
    expect(await screen.findByRole("group", { name: "64 of your tokens hold all 315 characters of the sample's opening" })).toBeVisible();
    expect(screen.getByText(/The whole text, 50 tokens, fits in a window of 64 with 14 tokens to spare; at that rate 64 tokens would hold about 403 characters of text like this\./)).toBeVisible();
    expect(screen.getByText("Your newest run's window is 256 tokens: the whole text fits in it, with 206 tokens to spare.")).toBeVisible();
    expect(screen.queryByText(/about 1,613 characters of this text/)).toBeNull();
  });

  it("says how much of the text the run's window holds when it is smaller than the text", async () => {
    lab({
      "/api/runs": { body: [{ ...FAKE_RUN, config: { ...FAKE_RUN.config, block_size: 16 } }] },
      [`POST /api/tokenisers/bbbbbbbbbbbb/encode`]: { body: { tokens: Array.from({ length: 100 }, (_, id) => ({ id, text: "ab" })), unknown: [] } },
    });
    open(`${WRITES}/context-window?step=5`);
    const user = userEvent.setup();
    await user.type(await screen.findByRole("textbox", { name: "Your prediction" }), "64");
    await user.click(screen.getByRole("button", { name: "Run it and compare" }));
    expect(await screen.findByText("Your newest run's window is 16 tokens: about 50 characters of this text.")).toBeVisible();
  });

  it("asks for a tokeniser, with a link to the step that makes one, on an empty lab", async () => {
    lab({ "/api/runs": { body: [] }, "/api/tokenisers": { body: [] } });
    open(`${WRITES}/context-window?step=5`);
    expect(await screen.findByText(/This step uses your own tokeniser, and the lab has none yet\./)).toBeVisible();
    expect(screen.getByRole("link", { name: "Go to the step that makes one" })).toBeVisible();
    expect(screen.queryByRole("textbox", { name: "Your prediction" })).toBeNull();
  });
});

describe("the reply budget against the context, on the learner's own model", () => {
  /** 500 generation steps after a prompt of `prompt` tokens, each reporting the positions read as the sampler does: at most `window`. */
  const steps = (prompt: number, window: number, text = (index: number) => `w${index}`) => Array.from({ length: 500 }, (_, index) => {
    const read = Math.min(window, prompt + index);
    const cached = prompt + index <= window && index > 0;
    return `data: ${JSON.stringify({ index, token: { id: 300 + index, text: text(index) }, candidates: [], ms: 1, cache_used: cached || index === 0,
      computed_positions: cached ? 1 : read, reused_positions: cached ? read - 1 : 0 })}\n\n`;
  }).concat(`data: ${JSON.stringify({ done: true, text: "", total_ms: 500, ablated: false })}\n\n`);

  it("has the model write 500 tokens and counts what it read for its 100th and its 500th", async () => {
    let asked: Record<string, unknown> = {};
    lab({
      [`POST /api/runs/${FAKE_RUN.id}/encode`]: { body: { tokens: Array.from({ length: 40 }, (_, id) => ({ id, text: `p${id}` })), unknown: [] } },
      "POST /api/generate": init => { asked = JSON.parse(String(init!.body)); return streamResponse(steps(40, 64)); },
    });
    open(`${WRITES}/context-window?step=4`);
    await predict(/^The reply may be longer/);
    expect(await screen.findByRole("group", { name: "Your prediction matches: writing its 500th token, your model read 64 tokens" })).toBeVisible();
    expect(asked).toMatchObject({ run_id: FAKE_RUN.id, max_new_tokens: 500, temperature: 0, step: 500 });
    // 100th token: 40 + 99 = 139 tokens so far, 64 read, 75 no longer fit; 500th: 539, 64, 475.
    expect(screen.getByText(/For its 100th new token the text so far was 139 tokens: it read the last 64, and the first 75 no longer fitted\./)).toBeVisible();
    expect(screen.getByText(/For its 500th new token the text so far was 539 tokens: it read the last 64, and the first 475 no longer fitted\./)).toBeVisible();
    expect(screen.getByText(/it was reading from “w435w436w437w438w439w440”/)).toBeVisible();
  });

  it("asks for the server's limit for one request, and says that number (lab-8hv)", () => {
    const maximum = serverLimits.generation.gpt.max_new_tokens.maximum;
    const writes = COURSES.find(course => course.id === "how-a-language-model-writes")!;
    const step = lessonsOf(writes).flatMap(({ lesson }) => lesson.steps).find(one => one.id === "budget")!;
    const exercise = step.exercise!;
    if (exercise.kind !== "predict" || exercise.reveal.kind !== "budget") throw new Error("The budget step is not a budget prediction.");
    expect(exercise.reveal.budgets[1]).toBe(maximum);
    expect(step.text.join(" ")).toContain(`write ${maximum} tokens`);
    expect(exercise.prompt).toContain(`to ${maximum} new tokens`);
  });

  it("stops the writing when asked, records nothing, and runs it again on request (lab-8hv)", async () => {
    let signal: AbortSignal | undefined;
    let sent = 0;
    const fetched = lab({
      [`POST /api/runs/${FAKE_RUN.id}/encode`]: { body: { tokens: Array.from({ length: 40 }, (_, id) => ({ id, text: `p${id}` })), unknown: [] } },
      "POST /api/generate": init => {
        sent += 1;
        signal = init!.signal ?? undefined;
        if (sent > 1) return streamResponse(steps(40, 64));
        return new Promise<Response>((_, reject) => signal!.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError"))));
      },
    });
    open(`${WRITES}/context-window?step=4`);
    const user = userEvent.setup();
    await predict(/^The reply may be longer/);
    expect(await screen.findByText(/Running it in your lab/)).toBeVisible();
    await waitFor(() => expect(sent).toBe(1));
    // Run it and compare has gone, so the keyboard is moved to Stop rather than lost to the page.
    expect(screen.getByRole("button", { name: "Stop" })).toHaveFocus();
    await user.click(screen.getByRole("button", { name: "Stop" }));
    expect(signal!.aborted).toBe(true);
    expect(await screen.findByText(/You stopped it before your model finished writing\./)).toBeVisible();
    expect(screen.queryByText(/Running it in your lab/)).toBeNull();
    expect(screen.getByRole("button", { name: "Run it again" })).toHaveFocus();
    const recorded = () => fetched.mock.calls.filter(([url, init]) => String(url).includes("/api/courses/") && String(url).endsWith("/steps") && init?.method === "POST"
      && String(init.body).includes('"done"'));
    expect(recorded()).toHaveLength(0);
    expectEveryControlExplained(document.body);
    await user.click(screen.getByRole("button", { name: "Run it again" }));
    expect(await screen.findByRole("group", { name: "Your prediction matches: writing its 500th token, your model read 64 tokens" })).toBeVisible();
    expect(sent).toBe(2);
  });

  it("shows the lab's refusal in place when the newest model would pass the generation limit", async () => {
    const refusal = { code: "generation_work_limit",
      message: "Writing 500 new tokens after this 40-token input needs about 2.1 trillion estimated multiply-adds on this model, more than the lab's limit of 1.2 trillion.",
      hint: "Ask for at most 297 new tokens, or use a shorter input or a smaller model." };
    lab({
      [`POST /api/runs/${FAKE_RUN.id}/encode`]: { body: { tokens: Array.from({ length: 40 }, (_, id) => ({ id, text: `p${id}` })), unknown: [] } },
      "POST /api/generate": { status: 413, body: { error: refusal } },
    });
    open(`${WRITES}/context-window?step=4`);
    await predict(/^The reply may be longer/);
    expect(await screen.findByText(refusal.message)).toBeVisible();
    expect(screen.getByText(refusal.hint)).toBeVisible();
    expect(screen.getByRole("button", { name: "Try again" })).toBeVisible();
  });

  it("says the model read the whole text when it still fits its window", async () => {
    lab({
      "/api/runs": { body: [{ ...FAKE_RUN, config: { ...FAKE_RUN.config, block_size: 1024 } }] },
      [`POST /api/runs/${FAKE_RUN.id}/encode`]: { body: { tokens: Array.from({ length: 40 }, (_, id) => ({ id, text: `p${id}` })), unknown: [] } },
      "POST /api/generate": () => streamResponse(steps(40, 1024)),
    });
    open(`${WRITES}/context-window?step=4`);
    await predict(/^The model can read five times as much/);
    expect(await screen.findByRole("group", { name: "Your prediction does not match: writing its 500th token, your model read 539 tokens" })).toBeVisible();
    expect(screen.getByText(/For its 100th new token the text so far was 139 tokens: it read all of them\./)).toBeVisible();
    // It read more for its 500th only because there was more text: never more than its context.
    expect(screen.getByText("Your model's context, 1,024 tokens, is longer than the text grew here, so nothing fell out of it: it read more for its 500th token only because there was more to read, and it could never read more than 1,024.")).toBeVisible();
  });

  it("says in words why it does not have a model trained on private data write", async () => {
    lab({
      [`POST /api/runs/${FAKE_RUN.id}/encode`]: { body: { tokens: Array.from({ length: 40 }, (_, id) => ({ id, text: `p${id}` })), unknown: [] } },
      "POST /api/generate": { status: 403, body: { error: { code: "private_training_data", message: "The training input is the private dataset 'Notes'.", hint: "Set confirm_private to true to continue with this model." } } },
    });
    open(`${WRITES}/context-window?step=4`);
    await predict(/^The reply may be longer/);
    expect(await screen.findByText(/Your newest model was trained on private data, so this step does not have it write\./)).toBeVisible();
    expect(screen.queryByText(/confirm_private/)).toBeNull();
  });

  it("marks the spaces and new lines of what the model was reading", async () => {
    lab({
      "/api/runs": { body: [{ ...FAKE_RUN, config: { ...FAKE_RUN.config, block_size: 4 } }] },
      [`POST /api/runs/${FAKE_RUN.id}/encode`]: { body: { tokens: Array.from({ length: 40 }, (_, id) => ({ id, text: `p${id}` })), unknown: [] } },
      "POST /api/generate": () => streamResponse(steps(40, 4, index => index % 2 ? " " : "\n")),
    });
    open(`${WRITES}/context-window?step=4`);
    await predict(/^The reply may be longer/);
    expect(await screen.findByText(/it was reading from “␣↵␣↵”…, a part it wrote itself: none of the sample's opening was left in what it read\. ␣ marks a space and ↵ a new line\./)).toBeVisible();
  });

  it("asks for a model, with a link to the step that makes one, on an empty lab", async () => {
    lab({ "/api/runs": { body: [] }, "/api/tokenisers": { body: [] } });
    open(`${WRITES}/context-window?step=4`);
    expect(await screen.findByText(/This step uses your own trained model, and the lab has none yet\./)).toBeVisible();
    expect(screen.getByRole("link", { name: "Go to the step that makes one" })).toBeVisible();
  });
});
