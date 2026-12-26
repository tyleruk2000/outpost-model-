import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, expect, it, vi } from "vitest";
import { fakeEventSource, fakeFetch, type Routes } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { RecorderScreen } from "../recorder/RecorderScreen";
import contextFixture from "./context.test.json";
import { gaps } from "./CompareView";
import type { Run } from "./types";

vi.mock("../guides/GuideDiagram", () => ({ GuideDiagram: () => <figure>Offline boundary diagram</figure> }));
const rec = "/api/recorder";
const oc = "/api/outpost-chat";
const eid = "38a47ab471524bb2a01500ea11cfc24e";
const created = "2026-12-06T03:00:00Z";
const summary = { id: "s1", created_at: created, state: "idle", active_turn_id: null, turn_count: 2, exchange_count: 2,
  metadata: { model: "qwen3:0.6b", source_revision: "2ff2e7f16f9c621bedce2c154d15fdc171b2ce92" } };
const exchange = { id: eid, turn_id: "desk", phase: "turn", method: "POST", path: "/api/chat", protocol: "native", created_at: created,
  request_bytes: 3000, response_bytes: 200, state: "complete", status: 200, elapsed_ms: 10, first_byte_ms: 5, error: null,
  stop_reason: "stop", usage: { prompt_eval_count: 555, eval_count: 14 }, backend_timings_ns: {} };
const turns = [{ id: "desk", question: "When does the return desk open on Fridays?", state: "complete", started_at: created, finished_at: created, outpost_result: null },
  { id: "tools", question: "How many tools can a member borrow?", state: "complete", started_at: created, finished_at: created, outpost_result: null }];
const detail = { capture: { ...summary, turns, exchanges: [exchange, { ...exchange, id: "e2", turn_id: "tools" }] },
  session: { session_id: "s1", documents: [], turns: {}, confirmed_turn_ids: [] } };
const status = { setup: { source_revision: "x", capture_root: "/c", prepared: {}, missing_prepared_assets: [] },
  runtime: { state: "stopped", session_id: null, isolation: null, error: null }, history: [summary], operation: null };
const body = (text: string) => ({ total_bytes: text.length, shown_bytes: text.length, truncated: false, base64: btoa(text) });
const caseSet = { id: "set1", name: "Desk", created_at: created, skipped: [], outpost_questions: null, outpost_questions_note: null,
  cases: [{ id: "c1", session_id: "s1", turn_id: "desk", exchange_id: eid, question: "When does the return desk open on Fridays?",
    recorded_model: "qwen3:0.6b", recorded_digest: null, outpost_revision: "x", request_sha256: "a".repeat(64), request_bytes: 3000,
    settings: { options: {}, think: null, stream: true, tools: 1, truncate: false, shift: false }, recorded_usage: {}, passages: 2,
    outpost_rule: { id: "desk-friday", question: { id: "desk-friday", question: "When does the return desk open on Fridays?",
      answered_by: { document: "morrow", heading: "Return desk" }, why: null, says: [], must_not_say: [] } } },
  { id: "c2", session_id: "s1", turn_id: "tools", exchange_id: "e2", question: "How many tools can a member borrow?", recorded_model: "qwen3:0.6b",
    recorded_digest: null, outpost_revision: "x", request_sha256: "b".repeat(64), request_bytes: 2000,
    settings: { options: {}, think: false, stream: true, tools: 1, truncate: null, shift: null }, recorded_usage: {}, passages: 0, outpost_rule: null }] };
const reply = (content: string) => ({ content, thinking: "", tool_calls: [], done: true, done_reason: "stop", usage: { prompt_eval_count: 555, eval_count: 12 },
  timings_ns: { load_duration: 5e8 }, first_token_ms: 300, first_answer_ms: 300, error: null });
const result = (index: number, case_id: string, model: string, content: string, grade: Run["results"][number]["outpost_grade"]) => ({
  index, case_id, model, state: "complete", error: null, http_status: 200, request_sha256: "c".repeat(64), request_bytes: 3000, response_bytes: 300,
  first_byte_ms: 290, total_ms: 900, reply: reply(content), outpost_grade: grade });
const verdict = (v: string, g: string | null, retrieved: boolean) => ({ verdict: v, grade: g, question_id: "desk-friday", retrieved, refused: v === "missed",
  faults: { invented: false, everything: false, after_refusal: false, none: false }, given: 2 }) as Run["results"][number]["outpost_grade"];
const run: Run = { id: "run1", set_id: "set1", set_name: "Desk", created_at: created, state: "complete", address: "http://127.0.0.1:11434", error: null,
  models: [{ name: "qwen3:0.6b", digest: "d".repeat(64), size: 5e8, parameter_size: "0.6B", quantization: "Q4_K_M", memory: { size: 1.3e9, size_vram: 1.3e9, context_length: 8192 } },
    { name: "qwen3:1.7b", digest: "e".repeat(64), size: 1.4e9, parameter_size: "1.7B", quantization: "Q4_K_M", memory: null }],
  results: [result(1, "c1", "qwen3:0.6b", "It opens at 16:30 [1].", verdict("correct", "right", true)),
    result(2, "c2", "qwen3:0.6b", "Three tools.", null),
    result(3, "c1", "qwen3:1.7b", "The sources do not answer this.", verdict("missed", "wrong", true)),
    result(4, "c2", "qwen3:1.7b", "One tool.", null)] as Run["results"],
  person_grades: {}, progress: null };

function open(routes: Routes, path: string) {
  const requests = fakeFetch({ [rec]: { body: status }, [`${rec}/sessions/s1`]: { body: detail }, ...routes });
  renderWithApp(<RecorderScreen />, { path });
  return requests;
}
beforeEach(fakeEventSource);

it("shows the context stage loading, then each part with Ollama's count and the lab's, and opens a part by keyboard", async () => {
  let release: (value: unknown) => void = () => undefined;
  const pending = new Promise(resolve => { release = resolve; });
  open({ [`${oc}/context/s1/${eid}`]: async () => { await pending; return { body: contextFixture }; },
    [`${rec}/sessions/s1/exchanges/${eid}/request`]: { body: body("{}") }, [`${rec}/sessions/s1/exchanges/${eid}/response`]: { body: body("{}") } },
  "/recorder?session=s1&turn=desk&stage=context");
  expect(await screen.findByText("Reading the request and the model’s tokeniser…")).toBeVisible();
  release(null);
  const reported = await screen.findByText("Reported by Ollama", { exact: false });
  expect(reported.closest("div")).toHaveTextContent("555");
  expect(screen.getByText(/everything but the tool definitions/).closest("div")).toHaveTextContent("384");
  expect(screen.getByText(/Their share,\s+171 tokens/)).toBeVisible();
  expect(screen.getByText(/the same digest now \(7df6b6e09427…\)/)).toBeVisible();
  const share = "Tool definitions and the template’s tool instructions (Ollama’s total minus the lab’s count)";
  expect(screen.getByRole("img", { name: /The prompt takes 555 of 8,192 tokens/ })).toHaveAccessibleName(expect.stringContaining(`${share}: 171`));
  expect(screen.getByText(`${share} · 171`)).toBeVisible();
  expect(screen.getByRole("rowheader", { name: share })).toBeVisible();
  const cut = screen.getByRole("region", { name: "Was anything cut?" });
  expect(cut).toHaveTextContent("The larger of the lab’s count (384) and Ollama’s (555) is 555 tokens, inside the requested window (8,192)");
  expect(cut).toHaveTextContent("Ollama does not report whether it cut a prompt");
  expect(cut).toHaveTextContent("at most 5 passages (24 when the question is limited to chosen documents)");
  const part = screen.getByRole("button", { name: "Passage [1] · Morrow tool library, Return desk" });
  part.focus();
  await userEvent.keyboard("{Enter}");
  const heading = await screen.findByRole("heading", { name: "Passage [1] · Morrow tool library, Return desk" });
  await waitFor(() => expect(heading).toHaveFocus());
  expect(screen.getByLabelText("Exact text of Passage [1] · Morrow tool library, Return desk")).toHaveTextContent("16:30 on Fridays");
  expect(screen.getByRole("list", { name: "Tokens of Passage [1] · Morrow tool library, Return desk" })).toBeVisible();
});

it("explains a context that cannot be read", async () => {
  open({ [`${oc}/context/s1/${eid}`]: { status: 422, body: { error: { code: "outpost_chat_unreadable", message: "This saved request is not a complete chat request.", hint: "Read the raw bytes instead." } } },
    [`${rec}/sessions/s1/exchanges/${eid}/request`]: { body: body("{}") }, [`${rec}/sessions/s1/exchanges/${eid}/response`]: { body: body("{}") } },
  "/recorder?session=s1&turn=desk&stage=context");
  expect(await screen.findByText("This saved request is not a complete chat request.")).toBeVisible();
  expect(within(screen.getByRole("region", { name: "What was in the context" })).getByRole("button", { name: "Try again" })).toBeVisible();
});

it("says sizes stay in bytes when the model's tokeniser is not available", async () => {
  const bytesOnly = { ...contextFixture, counting: { state: "unavailable", reason: "qwen9:1b is not installed in the Ollama model folder.", tokeniser: null },
    lab_total: null, lab_outside_tools: null, tools_derived_tokens: null, template_tokens: null, rendered: null,
    check: { state: "not_counted" }, parts: contextFixture.parts.map(p => ({ ...p, tokens: null, token_ids: null })) };
  open({ [`${oc}/context/s1/${eid}`]: { body: bytesOnly },
    [`${rec}/sessions/s1/exchanges/${eid}/request`]: { body: body("{}") }, [`${rec}/sessions/s1/exchanges/${eid}/response`]: { body: body("{}") } },
  "/recorder?session=s1&turn=desk&stage=context");
  expect(await screen.findByText(/qwen9:1b is not installed/)).toBeVisible();
  expect(screen.getByText(/which are not tokens/)).toBeVisible();
  expect(screen.getAllByText("Not counted").length).toBeGreaterThan(0);
});

it("says when a character in the request could not be shown, and only then (lab-xyv)", async () => {
  const routes = (view: object) => ({ [`${oc}/context/s1/${eid}`]: { body: view },
    [`${rec}/sessions/s1/exchanges/${eid}/request`]: { body: body("{}") }, [`${rec}/sessions/s1/exchanges/${eid}/response`]: { body: body("{}") } });
  open(routes({ ...contextFixture, replaced_characters: 2 }), "/recorder?session=s1&turn=desk&stage=context");
  const note = await screen.findByRole("note");
  expect(note).toHaveTextContent("2 characters in this request could not be shown");
  expect(note).toHaveTextContent("each is half of a character pair with no partner (written \\ud800 or similar), which UTF-8 text cannot hold.");
  expect(note).toHaveTextContent("shown as �, the replacement character");
  expect(note).toHaveTextContent("The recorded request keeps its bytes exactly as they were sent.");
});

it("shows no replaced-character note for a request without one", async () => {
  open({ [`${oc}/context/s1/${eid}`]: { body: { ...contextFixture, replaced_characters: 0 } },
    [`${rec}/sessions/s1/exchanges/${eid}/request`]: { body: body("{}") }, [`${rec}/sessions/s1/exchanges/${eid}/response`]: { body: body("{}") } },
  "/recorder?session=s1&turn=desk&stage=context");
  await screen.findByText("Reported by Ollama", { exact: false });
  expect(screen.queryByText(/could not be shown/)).toBeNull();
});

it("compare: empty with no captures, and the overview's error can be retried", async () => {
  let fail = true;
  fakeFetch({ [rec]: { body: { ...status, history: [] } },
    [oc]: () => fail ? { status: 500, body: { error: { code: "x", message: "Overview failed", hint: "Check the server." } } }
      : { body: { sets: [], runs: [], active: null, ollama_address: "http://127.0.0.1:11434", outpost_checkout: "/o" } } });
  renderWithApp(<RecorderScreen />, { path: "/recorder?view=compare" });
  expect(await screen.findByText("Loading saved case sets and comparisons…")).toBeVisible();
  expect(await screen.findByRole("heading", { name: "No recorded turns yet" })).toBeVisible();
  expect(await screen.findByText("Check the server.")).toBeVisible();
  fail = false;
  await userEvent.click(screen.getAllByRole("button", { name: "Try again" })[0]!);
  expect(await screen.findByRole("heading", { name: "No case sets yet" })).toBeVisible();
});

it("compare: freezes ticked turns, asks Ollama only on request, and runs the chosen models", async () => {
  const overview = { sets: [{ id: "set1", name: "Desk", created_at: created, case_count: 2, graded_by_outpost_rule: 1, models: ["qwen3:0.6b"] }],
    runs: [], active: null, ollama_address: "http://127.0.0.1:11434", outpost_checkout: "/o" };
  const requests = open({ [oc]: { body: overview }, [`${oc}/sets/set1`]: { body: caseSet },
    [`POST ${oc}/sets`]: { status: 201, body: caseSet },
    [`${oc}/models`]: { body: { address: "http://127.0.0.1:11434", version: "0.40.16", models: [
      { name: "qwen3:0.6b", digest: "d", size: 5e8, parameter_size: "0.6B", quantization: "Q4_K_M", family: "qwen3" },
      { name: "qwen3:1.7b", digest: "e", size: 1.4e9, parameter_size: "1.7B", quantization: "Q4_K_M", family: "qwen3" }] } },
    [`POST ${oc}/sets/set1/runs`]: { status: 202, body: { id: "run1", state: "running", done: 0, total: 4 } },
    [`${oc}/runs/run1`]: { body: run } }, "/recorder?view=compare");
  expect(await screen.findByRole("table", { name: "Cases in “Desk”" })).toBeVisible();
  expectEveryControlExplained();
  expect(requests.mock.calls.some(([url]) => String(url).endsWith("/models"))).toBe(false);
  await userEvent.click(await screen.findByRole("checkbox", { name: "Freeze turn Turn 1 · When does the return desk open on Fridays? · complete" }));
  await userEvent.click(screen.getByRole("button", { name: "Freeze into a case set" }));
  const frozen = requests.mock.calls.find(([url, init]) => url === `${oc}/sets` && init?.method === "POST");
  expect(JSON.parse(String(frozen?.[1]?.body))).toEqual({ name: "Recorded Outpost questions", turns: [{ session_id: "s1", turn_id: "desk" }] });
  await waitFor(() => expect(screen.getByRole("heading", { name: "Case sets" })).toHaveFocus());
  await userEvent.click(screen.getByRole("button", { name: "Find installed models" }));
  await userEvent.click(await screen.findByRole("checkbox", { name: "Compare model qwen3:0.6b" }));
  await userEvent.click(screen.getByRole("checkbox", { name: "Compare model qwen3:1.7b" }));
  expectEveryControlExplained();
  await userEvent.click(screen.getByRole("button", { name: "Run comparison" }));
  const started = requests.mock.calls.find(([url, init]) => url === `${oc}/sets/set1/runs` && init?.method === "POST");
  expect(JSON.parse(String(started?.[1]?.body))).toEqual({ models: ["qwen3:0.6b", "qwen3:1.7b"] });
  expect(await screen.findByRole("table", { name: "Replies by case and model" })).toBeVisible();
});

it("compare: shows replies side by side, Outpost's verdicts in words, saves a person's grade and links a real gap to tuning", async () => {
  const overview = { sets: [{ id: "set1", name: "Desk", created_at: created, case_count: 2, graded_by_outpost_rule: 1, models: [] }],
    runs: [{ id: "run1", set_id: "set1", set_name: "Desk", created_at: created, state: "complete", models: run.models }],
    active: null, ollama_address: "http://127.0.0.1:11434", outpost_checkout: "/o" };
  const requests = open({ [oc]: { body: overview }, [`${oc}/sets/set1`]: { body: caseSet }, [`${oc}/runs/run1`]: { body: run },
    [`PUT ${oc}/runs/run1/grades`]: { body: { "c2|qwen3:0.6b": { grade: "wrong", note: "", at: created } } } },
  "/recorder?view=compare&set=set1&run=run1");
  const table = await screen.findByRole("table", { name: "Replies by case and model" });
  expect(within(table).getByText("Right, citing the passage")).toBeVisible();
  expect(within(table).getByText("Said it could not, though the passage was given")).toBeVisible();
  expect(within(table).getAllByText("Not graded yet: no Outpost rule for this question")).toHaveLength(2);
  expectEveryControlExplained();
  await userEvent.selectOptions(screen.getByRole("combobox", { name: "Your grade c2 qwen3:0.6b" }), "wrong");
  const graded = requests.mock.calls.find(([url, init]) => url === `${oc}/runs/run1/grades` && init?.method === "PUT");
  expect(JSON.parse(String(graded?.[1]?.body))).toEqual({ case_id: "c2", model: "qwen3:0.6b", grade: "wrong", note: "" });
  const gap = screen.getByRole("region", { name: "A gap worth taking further" });
  expect(within(gap).getByText(/qwen3:1.7b on “When does the return desk open on Fridays\?”/)).toBeVisible();
  expect(within(gap).getByRole("link", { name: "Take this gap to tuning" })).toHaveAttribute("href", "/train/chat-tuning");
  expect(screen.getByRole("img", { name: /c1 with qwen3:0.6b: 900 milliseconds, first token at 300 milliseconds/ })).toBeVisible();
  expect(screen.getByRole("link", { name: "exact request c1 qwen3:0.6b" })).toHaveAttribute("href", `${oc}/runs/run1/evidence/1/request`);
});

const contextRoutes = (view: unknown) => ({ [`${oc}/context/s1/${eid}`]: { body: view },
  [`${rec}/sessions/s1/exchanges/${eid}/request`]: { body: body("{}") }, [`${rec}/sessions/s1/exchanges/${eid}/response`]: { body: body("{}") } });

it("does not present the counts as a check when the installed model is not the one recorded", async () => {
  const noTools = { ...contextFixture, check: { state: "match", difference: 0 }, lab_total: 555, tools_derived_tokens: null,
    model_identity: { state: "different", recorded: "a".repeat(64), installed: "b".repeat(64) } };
  open(contextRoutes(noTools), "/recorder?session=s1&turn=desk&stage=context");
  expect(await screen.findByText(/counted with the model now installed under this tag, which is not the one recorded/i)).toBeVisible();
  expect(screen.queryByText(/The two agree exactly/)).toBeNull();
});

it("says a request too long to count is too long, and still shows Ollama's total", async () => {
  const tooLong = { ...contextFixture, counting: { state: "too_long", reason: "This request is too long to count here; Ollama's total is still shown.", tokeniser: null },
    lab_total: null, lab_outside_tools: null, tools_derived_tokens: null, template_tokens: null, rendered: null, check: { state: "not_counted" },
    parts: contextFixture.parts.map(p => ({ ...p, tokens: null, token_ids: null })) };
  open(contextRoutes(tooLong), "/recorder?session=s1&turn=desk&stage=context");
  expect(await screen.findByText(/too long to count here; Ollama's total is still shown. Ollama reported 555 prompt tokens/)).toBeVisible();
});

it("compare: sorts gaps into what Outpost's rule found, made-up answers and the person's own grades", () => {
  const wrong = (index: number, retrieved: boolean) => result(index, "c1", "qwen3:0.6b", "x", verdict("wrong", "wrong", retrieved));
  const madeUp = result(3, "c1", "qwen3:1.7b", "England", { ...verdict("made-up", "wrong", false)!, retrieved: null });
  const person = result(4, "c2", "qwen3:1.7b", "One tool.", null);
  const missed = result(5, "c1", "qwen3:1.7b", "The sources do not say.", verdict("missed", "wrong", true));
  const notRetrieved = result(6, "c1", "qwen3:1.7b", "The sources do not say.", verdict("not-retrieved", "wrong", false));
  const found = gaps({ ...run, results: [wrong(1, true), wrong(2, false), madeUp, person, missed, notRetrieved] as Run["results"],
    person_grades: { "c2|qwen3:1.7b": { grade: "wrong", note: "", at: created } } });
  expect(found.carried.map(r => r.index)).toEqual([1, 5]);
  expect(found.madeUp.map(r => r.index)).toEqual([3]);
  expect(found.personWrong.map(r => r.index)).toEqual([4]);
});

const del = "/api/deletions";
const comparisonItem = { kind: "comparison", id: "run1", name: "Comparison of qwen3:0.6b, qwen3:1.7b from 2026-12-06 03:00 (4 replies)",
  path: "outpost_chat/runs/run1", files: 9, bytes: 20480, used_by: [] };
const setItem = { kind: "case set", id: "set1", name: "Case set “Desk” (2 cases)", path: "outpost_chat/sets/set1.json", files: 1, bytes: 8192, used_by: [] };
const listing = (items: object[], extra: object = {}) => ({ items, files: 10, bytes: 28672, used_by: [], elsewhere: [], working: null,
  blocked: false, token: "t".repeat(64), ...extra });

it("compare: says who graded, the run order, the cache and loading, and deletes a comparison only after its preview", async () => {
  const overview = { sets: [{ id: "set1", name: "Desk", created_at: created, case_count: 2, graded_by_outpost_rule: 1, models: [] }],
    runs: [{ id: "run1", set_id: "set1", set_name: "Desk", created_at: created, state: "complete", models: run.models }],
    active: null, ollama_address: "http://127.0.0.1:11434", outpost_checkout: "/o", kept_in: "/data/outpost_chat" };
  const cached = { ...run, order: "model_by_model" as const, warm_up: false, results: run.results.map(r => r.reply
    ? { ...r, reply: { ...r.reply, usage: { ...r.reply.usage, prompt_eval_cached_count: 500 } } } : r) };
  const requests = open({ [oc]: { body: overview }, [`${oc}/sets/set1`]: { body: { ...caseSet,
      cases: caseSet.cases.map(c => ({ ...c, settings: { ...c.settings, options: { temperature: 0.3 } } })) } }, [`${oc}/runs/run1`]: { body: cached },
    [`${del}/outpost-chat-comparison/run1`]: { body: listing([comparisonItem], { files: 9, bytes: 20480 }) },
    [`POST ${del}/outpost-chat-comparison/run1`]: { body: { deleted: [comparisonItem], files: 9, bytes: 20480, finished: [] } } }, "/recorder?view=compare&set=set1&run=run1");
  const table = await screen.findByRole("table", { name: "Replies by case and model" });
  expect(within(table).getAllByText("by the lab’s re-implementation of Outpost’s judge")).toHaveLength(2);
  expect(within(table).getAllByText("Generated (thinking and reply)")).toHaveLength(4);
  expect(within(table).getAllByText("Of which reused from Ollama’s cache")[0]!.closest("div")).toHaveTextContent("500");
  expect(within(table).getAllByText("Includes loading the model:")).toHaveLength(4);
  expect(screen.getByText(/Run order: model by model. Every case went to qwen3:0.6b, then every case to qwen3:1.7b./)).toBeVisible();
  expect(screen.getByText(/the recorded temperature is 0.3 and the recorded seed is not set/)).toBeVisible();
  expect(screen.getByText("/data/outpost_chat")).toBeVisible();
  expectEveryControlExplained();
  expect(requests.mock.calls.some(([url]) => String(url).includes("deletions"))).toBe(false);
  await userEvent.click(screen.getByRole("button", { name: "Preview deleting this comparison" }));
  const question = await screen.findByRole("region", { name: "Delete this comparison?" });
  expect(question).toHaveFocus();
  expect(screen.getByText(/its replies, your grades and the exact requests and responses kept for it\./)).toBeVisible();
  expect(within(question).getByRole("rowheader", { name: /4 replies/ })).toHaveTextContent("outpost_chat/runs/run1");
  expect(screen.getByRole("cell", { name: "9 files, 20 kB" })).toBeVisible();
  expect(requests.mock.calls.some(([, init]) => init?.method === "POST")).toBe(false);
  expectEveryControlExplained();
  await userEvent.click(screen.getByRole("button", { name: "Delete comparison" }));
  const deleted = requests.mock.calls.find(([url, init]) => url === `${del}/outpost-chat-comparison/run1` && init?.method === "POST");
  expect(JSON.parse(String(deleted?.[1]?.body))).toEqual({ token: "t".repeat(64) });
  // The comparison is gone with its question, so the line saying what went takes focus.
  expect(await screen.findByText(/^Deleted Comparison of qwen3:0.6b, qwen3:1.7b/)).toHaveFocus();
});

it("compare: a case set is deleted with the comparisons its preview listed, by keyboard", async () => {
  const overview = { sets: [{ id: "set1", name: "Desk", created_at: created, case_count: 2, graded_by_outpost_rule: 1, models: [] }],
    runs: [], active: null, ollama_address: "http://127.0.0.1:11434", outpost_checkout: "/o" };
  let gone = false;  // as on the server, the list no longer holds the set once it is deleted
  const requests = open({ [oc]: () => ({ body: gone ? { ...overview, sets: [] } : overview }), [`${oc}/sets/set1`]: { body: caseSet },
    [`${del}/outpost-chat-set/set1`]: { body: listing([comparisonItem, setItem], { token: "s".repeat(64) }) },
    [`POST ${del}/outpost-chat-set/set1`]: () => { gone = true; return { body: { deleted: [comparisonItem, setItem], files: 10, bytes: 28672, finished: [] } }; } },
    "/recorder?view=compare&set=set1");
  const opener = await screen.findByRole("button", { name: "Preview deleting this case set" });
  await userEvent.click(opener);
  const question = await screen.findByRole("region", { name: "Delete “Desk”?" });
  expect(question).toHaveFocus();
  expect(within(question).getByText(/and its comparison with every request, reply and grade kept for it\./)).toBeVisible();
  expect(within(question).getByRole("rowheader", { name: /Case set “Desk” \(2 cases\)/ })).toBeVisible();
  await userEvent.keyboard("{Escape}");
  expect(screen.queryByRole("region", { name: "Delete “Desk”?" })).toBeNull();
  expect(opener).toHaveFocus();
  await userEvent.keyboard("{Enter}");
  expect(await screen.findByRole("region", { name: "Delete “Desk”?" })).toHaveFocus();
  await userEvent.click(screen.getByRole("button", { name: "Delete case set" }));
  const deleted = requests.mock.calls.find(([url, init]) => url === `${del}/outpost-chat-set/set1` && init?.method === "POST");
  expect(JSON.parse(String(deleted?.[1]?.body))).toEqual({ token: "s".repeat(64) });
  expect(await screen.findByText(/^Deleted Comparison of .*, Case set “Desk” \(2 cases\) \(10 files, 2\d kB\)\.$/)).toHaveFocus();
});

it("compare: once a case set is deleted the page does not ask for it again from the old list (a 404 in the browser)", async () => {
  let gone = false;
  const overview = { sets: [{ id: "set1", name: "Desk", created_at: created, case_count: 2, graded_by_outpost_rule: 1, models: [] }],
    runs: [], active: null, ollama_address: "http://127.0.0.1:11434", outpost_checkout: "/o" };
  const requests = open({ [oc]: () => ({ body: gone ? { ...overview, sets: [] } : overview }), [`${oc}/sets/set1`]: { body: caseSet },
    [`${del}/outpost-chat-set/set1`]: { body: listing([setItem], { token: "s".repeat(64) }) },
    [`POST ${del}/outpost-chat-set/set1`]: () => { gone = true; return { body: { deleted: [setItem], files: 1, bytes: 2048, finished: [] } }; } },
    "/recorder?view=compare&set=set1");
  const reads = () => requests.mock.calls.filter(([url, init]) => url === `${oc}/sets/set1` && (init?.method ?? "GET") === "GET").length;
  await userEvent.click(await screen.findByRole("button", { name: "Preview deleting this case set" }));
  const before = reads();
  await userEvent.click(await screen.findByRole("button", { name: "Delete case set" }));
  await screen.findByText(/^Deleted Case set “Desk”/);
  await waitFor(() => expect(requests.mock.calls.filter(([url]) => url === oc).length).toBeGreaterThan(1));
  expect(reads()).toBe(before);
});

it("compare: a deleted case set or comparison is not asked for again", async () => {
  // The server no longer has them once the deletion has answered, so asking again would be a 404.
  const summary = { id: "set1", name: "Desk", created_at: created, case_count: 2, graded_by_outpost_rule: 1, models: [] };
  const other = { ...summary, id: "set2", name: "Counter" };
  const listed = { id: "run1", set_id: "set1", set_name: "Desk", created_at: created, state: "complete", models: run.models };
  const overview = { sets: [summary, other], runs: [listed], active: null, ollama_address: "http://127.0.0.1:11434", outpost_checkout: "/o" };
  let sets = [summary, other]; let runs = [listed];
  const gone = (path: string) => ({ status: 404, body: { error: { code: "not_found", message: `${path} is gone`, hint: null } } });
  const requests = open({ [oc]: () => ({ body: { ...overview, sets, runs } }),
    [`${oc}/sets/set1`]: () => sets.includes(summary) ? { body: caseSet } : gone("set1"),
    [`${oc}/sets/set2`]: { body: { ...caseSet, id: "set2", name: "Counter" } },
    [`${oc}/runs/run1`]: () => runs.length ? { body: run } : gone("run1"),
    [`${del}/outpost-chat-comparison/run1`]: { body: listing([comparisonItem], { files: 9, bytes: 20480 }) },
    [`POST ${del}/outpost-chat-comparison/run1`]: () => { runs = []; return { body: { deleted: [comparisonItem], files: 9, bytes: 20480, finished: [] } }; },
    [`${del}/outpost-chat-set/set1`]: { body: listing([setItem]) },
    [`POST ${del}/outpost-chat-set/set1`]: () => { sets = [other]; return { body: { deleted: [setItem], files: 1, bytes: 8192, finished: [] } }; } },
  "/recorder?view=compare&set=set1&run=run1");
  const asked = (path: string) => requests.mock.calls.filter(([url, init]) => url === path && (init?.method ?? "GET") === "GET").length;
  await screen.findByRole("table", { name: "Replies by case and model" });
  await userEvent.click(screen.getByRole("button", { name: "Preview deleting this comparison" }));
  await userEvent.click(await screen.findByRole("button", { name: "Delete comparison" }));
  expect(await screen.findByText(/^Deleted Comparison of/)).toHaveFocus();
  // The list drops it at once, without waiting for the server's new list.
  expect(await screen.findByText("No comparisons of this case set yet")).toBeVisible();
  const runAsks = asked(`${oc}/runs/run1`);
  const setAsks = asked(`${oc}/sets/set1`);
  await userEvent.click(screen.getByRole("button", { name: "Preview deleting this case set" }));
  await userEvent.click(await screen.findByRole("button", { name: "Delete case set" }));
  expect(await screen.findByText(/^Deleted Case set “Desk”/)).toHaveFocus();
  // The next case set is shown instead.
  expect(await screen.findByRole("table", { name: "Cases in “Counter”" })).toBeVisible();
  expect(asked(`${oc}/sets/set1`)).toBe(setAsks);
  expect(asked(`${oc}/runs/run1`)).toBe(runAsks);
  expect(screen.queryByText(/is gone/)).toBeNull();
});

it("compare: a refused deletion says why in place and keeps the question open", async () => {
  const overview = { sets: [{ id: "set1", name: "Desk", created_at: created, case_count: 2, graded_by_outpost_rule: 1, models: [] }],
    runs: [], active: null, ollama_address: "http://127.0.0.1:11434", outpost_checkout: "/o" };
  open({ [oc]: { body: overview }, [`${oc}/sets/set1`]: { body: caseSet },
    [`${del}/outpost-chat-set/set1`]: { body: listing([setItem], { files: 1, bytes: 8192 }) },
    [`POST ${del}/outpost-chat-set/set1`]: { status: 409, body: { error: { code: "deletion_preview_stale",
      message: "What this case set holds has changed since the preview, or the preview is too old.", hint: "Preview the deletion again and confirm what it lists." } } } },
    "/recorder?view=compare&set=set1");
  await userEvent.click(await screen.findByRole("button", { name: "Preview deleting this case set" }));
  const question = await screen.findByRole("region", { name: "Delete “Desk”?" });
  await userEvent.click(within(question).getByRole("button", { name: "Delete case set" }));
  expect(await within(question).findByText(/has changed since the preview/)).toBeVisible();
  expect(screen.getByRole("region", { name: "Delete “Desk”?" })).toBeVisible();
});

it("compare: a preview taken while a comparison of the set runs cannot be confirmed", async () => {
  const overview = { sets: [{ id: "set1", name: "Desk", created_at: created, case_count: 2, graded_by_outpost_rule: 1, models: [] }],
    runs: [], active: null, ollama_address: "http://127.0.0.1:11434", outpost_checkout: "/o" };
  open({ [oc]: { body: overview }, [`${oc}/sets/set1`]: { body: caseSet },
    [`${del}/outpost-chat-set/set1`]: { body: listing([comparisonItem, setItem], { working: "A comparison of this case set is running", blocked: true }) } },
    "/recorder?view=compare&set=set1");
  await userEvent.click(await screen.findByRole("button", { name: "Preview deleting this case set" }));
  expect(await screen.findByText(/A comparison of this case set is running/)).toBeVisible();
  expect(screen.getByRole("button", { name: "Delete case set" })).toBeDisabled();
});

it("compare: each reply says, as computed, whether the bytes sent were the recorded bytes apart from the model", async () => {
  const overview = { sets: [{ id: "set1", name: "Desk", created_at: created, case_count: 2, graded_by_outpost_rule: 1, models: [] }],
    runs: [{ id: "run1", set_id: "set1", set_name: "Desk", created_at: created, state: "complete", models: run.models }],
    active: null, ollama_address: "http://127.0.0.1:11434", outpost_checkout: "/o" };
  const marked = { ...run, results: run.results.map((r, i) => ({ ...r, request_matches_recorded: i !== 1 })) } as Run;
  open({ [oc]: { body: overview }, [`${oc}/sets/set1`]: { body: caseSet }, [`${oc}/runs/run1`]: { body: marked } }, "/recorder?view=compare&set=set1&run=run1");
  const table = await screen.findByRole("table", { name: "Replies by case and model" });
  expect(within(table).getAllByText(/Bytes sent: the recorded bytes with only the model field changed/)).toHaveLength(3);
  expect(within(table).getAllByText(/Bytes sent: not the recorded bytes apart from the model field/)).toHaveLength(1);
});

it("compare: a case or warm-up ended at the lab's time limit says what happened and what to do", async () => {
  const overview = { sets: [{ id: "set1", name: "Desk", created_at: created, case_count: 2, graded_by_outpost_rule: 1, models: [] }],
    runs: [{ id: "run1", set_id: "set1", set_name: "Desk", created_at: created, state: "complete", models: run.models }],
    active: null, ollama_address: "http://127.0.0.1:11434", outpost_checkout: "/o" };
  const slow = { code: "ollama_timeout", message: "Ollama did not finish this reply within 15 minutes, the lab's limit.",
    hint: "Check that Ollama is still answering, or compare a smaller model. The bytes that arrived are saved with this comparison." };
  const warm = { code: "ollama_timeout", message: "Ollama did not finish loading the model within 3 minutes, the lab's limit.",
    hint: "Check that Ollama is still answering; the cases were sent without waiting longer." };
  const ended = { ...run, warm_up: true,
    models: run.models.map(m => ({ ...m, warm_up_result: { http_status: 200, total_ms: 180000, load_duration_ms: null, error: warm } })),
    results: [{ ...run.results[0]!, state: "failed", error: slow, reply: null, outpost_grade: null },
      { ...run.results[1]!, state: "failed", error: { code: "ollama_http", message: "Ollama answered HTTP 500.", hint: null }, reply: null, outpost_grade: null },
      ...run.results.slice(2)] } as Run;
  open({ [oc]: { body: overview }, [`${oc}/sets/set1`]: { body: caseSet }, [`${oc}/runs/run1`]: { body: ended } }, "/recorder?view=compare&set=set1&run=run1");
  const table = await screen.findByRole("table", { name: "Replies by case and model" });
  const [first, second] = within(table).getAllByRole("alert");
  expect(first).toHaveTextContent(`${slow.message} ${slow.hint}`);
  expect(second!.textContent).toBe("Ollama answered HTTP 500."); // no hint: the message alone, nothing after it
  expect(screen.getAllByText(new RegExp(`${warm.message} ${warm.hint}`))).toHaveLength(2);
});

it("compare: a comparison the lab stopped during reads as interrupted, keeps its replies, stops asking and can be deleted (lab-xyv)", async () => {
  const overview = { sets: [{ id: "set1", name: "Desk", created_at: created, case_count: 2, graded_by_outpost_rule: 1, models: [] }],
    runs: [{ id: "run1", set_id: "set1", set_name: "Desk", created_at: created, state: "interrupted", models: run.models }],
    active: null, ollama_address: "http://127.0.0.1:11434", outpost_checkout: "/o" };
  const interrupted = { ...run, state: "interrupted", results: run.results.slice(0, 1),
    error: { code: "outpost_chat_interrupted", message: "The lab stopped while this comparison was running. Replies saved before that are kept.",
      hint: "To replay every case, start a new comparison from the case set." } } as Run;
  const requests = open({ [oc]: { body: overview }, [`${oc}/sets/set1`]: { body: caseSet }, [`${oc}/runs/run1`]: { body: interrupted } },
    "/recorder?view=compare&set=set1&run=run1");
  const table = await screen.findByRole("table", { name: "Replies by case and model" });
  expect(screen.getByText(/State: interrupted\./)).toBeVisible();
  expect(screen.getByText(/^The lab stopped while this comparison was running/)).toHaveTextContent(
    "Replies saved before that are kept. To replay every case, start a new comparison from the case set.");
  expect(within(table).getByText("It opens at 16:30 [1].")).toBeVisible();
  expect(within(table).getAllByText("Not run")).toHaveLength(3);
  expect(screen.queryByRole("button", { name: "Stop comparison" })).toBeNull();
  const preview = screen.getByRole("button", { name: "Preview deleting this comparison" });
  preview.focus();
  expect(preview).toHaveFocus();
  expect(screen.getByRole("heading", { name: "A gap worth taking further" })).toBeVisible();
  // Not running, so the screen does not ask again every second.
  await new Promise(resolve => setTimeout(resolve, 1300));
  expect(requests.mock.calls.filter(([url]) => url === `${oc}/runs/run1`)).toHaveLength(1);
});

it("compare: a rule the lab cannot translate leaves the reply for the person, and says why", async () => {
  const overview = { sets: [{ id: "set1", name: "Desk", created_at: created, case_count: 2, graded_by_outpost_rule: 1, models: [] }],
    runs: [{ id: "run1", set_id: "set1", set_name: "Desk", created_at: created, state: "complete", models: run.models }],
    active: null, ollama_address: "http://127.0.0.1:11434", outpost_checkout: "/o" };
  const refused = { ...run, results: [{ ...run.results[0]!, outpost_grade: { ...verdict("not-graded", null, false)!, retrieved: null,
    reason: "One of the rule's patterns uses a back-reference (\\1), which the lab does not translate from JavaScript." } }] } as Run;
  open({ [oc]: { body: overview }, [`${oc}/sets/set1`]: { body: caseSet }, [`${oc}/runs/run1`]: { body: refused } }, "/recorder?view=compare&set=set1&run=run1");
  expect(await screen.findByText(/Not graded by Outpost’s rule: One of the rule's patterns uses a back-reference/)).toBeVisible();
  expect(screen.getByRole("combobox", { name: "Your grade c1 qwen3:0.6b" })).toBeVisible();
});

it("compare: the warm-up is the person's choice and is sent only when ticked", async () => {
  const overview = { sets: [{ id: "set1", name: "Desk", created_at: created, case_count: 2, graded_by_outpost_rule: 1, models: [] }],
    runs: [], active: null, ollama_address: "http://127.0.0.1:11434", outpost_checkout: "/o" };
  const requests = open({ [oc]: { body: overview }, [`${oc}/sets/set1`]: { body: caseSet },
    [`${oc}/models`]: { body: { address: "http://127.0.0.1:11434", version: "0.40.16", models: [
      { name: "qwen3:0.6b", digest: "d", size: 5e8, parameter_size: "0.6B", quantization: "Q4_K_M", family: "qwen3" }] } },
    [`POST ${oc}/sets/set1/runs`]: { status: 202, body: { id: "run1", state: "running", done: 0, total: 2 } },
    [`${oc}/runs/run1`]: { body: run } }, "/recorder?view=compare&set=set1");
  expect(await screen.findByRole("heading", { name: "What is the same and what differs from the recorded request" })).toBeVisible();
  const box = screen.getByRole("checkbox", { name: "Load each model first" });
  expect(box).not.toBeChecked();
  await userEvent.click(screen.getByRole("button", { name: "Find installed models" }));
  await userEvent.click(await screen.findByRole("checkbox", { name: "Compare model qwen3:0.6b" }));
  await userEvent.click(box);
  await userEvent.click(screen.getByRole("button", { name: "Run comparison" }));
  const started = requests.mock.calls.find(([url, init]) => url === `${oc}/sets/set1/runs` && init?.method === "POST");
  expect(JSON.parse(String(started?.[1]?.body))).toEqual({ models: ["qwen3:0.6b"], warm_up: true });
});
