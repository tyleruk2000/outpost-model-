import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { expect, it } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import { renderWithApp } from "../../test/render";
import { LearnLookupLesson } from "./LearnLookupLesson";
import type { Overview, QwenRecord, RunRecord } from "./api";
import overviewJson from "./testOverview.json";
import recordJson from "./testRecord.json";
import qwenRecordJson from "./testQwenRecord.json";

const base = "/api/learn-lookup";
const overview = overviewJson as unknown as Overview;
const record = recordJson as unknown as RunRecord;
const summary = { id: record.id, created_at: record.created_at, wall_ms: 61_000, seed: 0, threads: 6, right: {}, right_after: {},
  retrieval_after_changed: "wrong" as const, reading: { right: 21, asked: 60 } };
const saved = { ...overview, runs: [summary], runs_total: 1 };

it("shows a loading state while the lesson opens", () => {
  fakeFetch({ [base]: () => new Promise(() => {}) });
  renderWithApp(<LearnLookupLesson />);
  expect(screen.getByText("Opening the learn-or-look-up lesson…")).toBeInTheDocument();
});

it("shows the server's error when the lesson cannot open", async () => {
  fakeFetch({ [base]: { status: 500, body: { error: { code: "boom", message: "The lesson could not be read.", hint: "Try again." } } } });
  renderWithApp(<LearnLookupLesson />);
  expect(await screen.findByText("The lesson could not be read.")).toBeVisible();
});

it("opens with nothing trained, the notes, the questions and an empty result", async () => {
  const calls = fakeFetch({ [base]: { body: overview } });
  renderWithApp(<LearnLookupLesson />);
  expect(await screen.findByRole("heading", { name: "Learn the notes or look them up" })).toBeVisible();
  expect(screen.getByText("No comparison yet")).toBeVisible();
  expect(screen.getByText(/Changed in snapshot 2:/).parentElement).toHaveTextContent("Changed in snapshot 2: Falcon has 5 servers.");
  const questions = screen.getByRole("table", { name: "The seven fixed questions" });
  expect(within(questions).getAllByRole("row")).toHaveLength(8);
  expect(screen.getByText("How long it takes has not been measured on this computer yet.", { exact: false })).toBeVisible();
  expect(screen.getByText("The Qwen arms cannot run here yet.")).toBeVisible();
  expect(screen.getByText("No Qwen run yet")).toBeVisible();
  expect(screen.queryByRole("button", { name: "Run the Qwen arms" })).toBeNull();
  expect(calls.mock.calls.filter(([, init]) => init?.method === "POST")).toHaveLength(0);
  expectEveryControlExplained();
  await expectGlossaryAtFirstUseSoon(document.body);
});

it("shows a saved comparison: every answer, the change, costs, and the chosen answer's evidence", async () => {
  fakeFetch({ [base]: { body: saved }, [`${base}/runs/${record.id}`]: { body: record } });
  renderWithApp(<LearnLookupLesson />);
  const first = await screen.findByRole("table", { name: "Answers against snapshot 1" });
  // Seven questions, four arms.
  expect(within(first).getAllByRole("button")).toHaveLength(28);
  const after = screen.getByRole("table", { name: "Answers against snapshot 2" });
  expect(within(after).getAllByRole("button")).toHaveLength(21);
  expect(screen.getByText("Your last comparison took 61 s in all.", { exact: false })).toBeVisible();
  // The default evidence is retrieval on the changed fact: the search ranks every note and the input holds the passage.
  const detail = screen.getByRole("region", { name: /D\. Base with retrieval: “How many servers does Falcon have\?” \(snapshot 1\)/ });
  expect(within(detail).getByRole("table", { name: "Notes ranked by BM25 score" })).toBeVisible();
  expect(within(detail).getByLabelText("The exact input text")).toHaveTextContent("[1] Falcon has 3 servers.");
  const row = record.before.find(item => item.arm === "scratch" && item.question_id === "desks")!;
  const cell = within(first).getAllByRole("button").find(button => button.getAttribute("aria-label")?.startsWith("A. Trained from scratch on the notes, How many desks"))!;
  fireEvent.click(cell);
  expect(cell).toHaveAttribute("aria-pressed", "true");
  const chosen = screen.getByRole("region", { name: /A\. Trained from scratch on the notes: “How many desks does Falcon have\?”/ });
  await waitFor(() => expect(chosen).toHaveFocus());
  expect(within(chosen).getByLabelText("The exact input text").textContent).toBe(row.prompt + row.answer.output);
  expect(screen.getByRole("table", { name: "Cost of each arm, measured in this run" })).toBeVisible();
  // The base's reading check, from the record, beside what ignoring the passage would score.
  const reading = record.reading_check;
  expect(screen.getByText(`for ${reading.right} of them.`, { exact: false })).toHaveTextContent(
    `given ${reading.asked} new passages that each held the answer, the base wrote that answer for ${reading.right} of them. A model that ignored the passage would get about ${Math.round(reading.by_chance)} right by luck.`);
  // The notice is computed from the record: the passage held the answer for every answerable question here.
  const looked = record.before.filter(item => item.arm === "retrieval" && item.kind !== "absent");
  const held = looked.filter(item => item.search?.chosen[0]?.text.includes(item.check.expected));
  const used = held.filter(item => item.check.verdict === "right");
  expect(screen.getByText(`In ${held.length} of ${looked.length} answerable questions`, { exact: false }))
    .toHaveTextContent(`the model wrote that answer in ${used.length} of them.`);
  // Why C writes pieces of the notes, computed from its training record: how often it read the notes, at what rate.
  const tuned = record.models.trained.training!;
  expect(screen.getByText(/^Why C often writes pieces of the notes/).parentElement).toHaveTextContent(
    `C’s ${tuned.steps} updates read ${tuned.tokens_seen} characters of the ${tuned.text_tokens}-character notes, about ${Math.round(tuned.tokens_seen / tuned.text_tokens)} times over, at a constant learning rate of 0.001.`);
  expectEveryControlExplained();
  await expectGlossaryAtFirstUseSoon(document.body);
});

it("runs, shows the stage and saves; Stop is offered while it runs", async () => {
  let polled = 0;
  const started = new Date(Date.now() - 95_000).toISOString();
  const running = { id: "j1", state: "running", stage: "base", done: 3, total: 3000, started_at: started, run_id: null, error: null };
  let runs = overview;
  const calls = fakeFetch({
    [base]: () => ({ body: runs }),
    [`POST ${base}/runs`]: { status: 202, body: running },
    [`${base}/jobs/j1`]: () => { polled += 1; if (polled > 1) { runs = saved; return { body: { ...running, state: "complete", run_id: record.id } }; } return { body: running }; },
    [`${base}/runs/${record.id}`]: { body: record },
  });
  renderWithApp(<LearnLookupLesson />);
  const run = await screen.findByRole("button", { name: "Run the comparison" });
  run.focus();
  fireEvent.click(run);
  expect(await screen.findByText(/step 2 of 9: Training the base model on practice text \(3 of 3,000 updates\)/)).toBeVisible();
  // How long it has run so far, from the job's start, so the person can judge the wait.
  expect(screen.getByText(/^9\d s so far\./)).toBeVisible();
  // The pressed button is now disabled, so focus moves to Stop rather than falling to the page body.
  expect(screen.getByRole("button", { name: "Stop the comparison" })).toHaveFocus();
  expect(await screen.findByText("Finished and saved", {}, { timeout: 3000 })).toBeVisible();
  // Stop is gone with the run: focus moves to the outcome.
  expect(screen.getByText("Finished and saved").closest("p")).toHaveFocus();
  expect(await screen.findByRole("table", { name: "Answers against snapshot 1" })).toBeVisible();
  const posts = calls.mock.calls.filter(([, init]) => init?.method === "POST");
  expect(posts).toHaveLength(1);
  expect(JSON.parse(String(posts[0]![1]!.body))).toEqual({ seed: 0 });
});

it("keeps focus on another control when a locally started comparison finishes", async () => {
  let complete = false;
  const running = { id: "j1", state: "running", stage: "base", done: 3, total: 3000,
    started_at: new Date().toISOString(), run_id: null, error: null };
  fakeFetch({
    [base]: { body: overview },
    [`POST ${base}/runs`]: { status: 202, body: running },
    [`${base}/jobs/j1`]: () => ({ body: complete ? { ...running, state: "complete" } : running }),
  });
  renderWithApp(<><button>Another action</button><LearnLookupLesson /></>);
  fireEvent.click(await screen.findByRole("button", { name: "Run the comparison" }));
  expect(await screen.findByRole("button", { name: "Stop the comparison" })).toHaveFocus();
  const other = screen.getByRole("button", { name: "Another action" });
  other.focus();
  complete = true;
  expect(await screen.findByText("Finished and saved", {}, { timeout: 3000 })).toBeVisible();
  expect(other).toHaveFocus();
});

it("repeats with the next seed and lays every saved comparison side by side", async () => {
  const counts = (right: number) => ({ right, wrong: 7 - right, unchecked: 0 });
  const runs = [
    { ...summary, id: "b".repeat(32), seed: 2, threads: 6, right: { scratch: counts(0), base: counts(1), trained: counts(3), retrieval: counts(5) },
      retrieval_after_changed: "right" as const },
    { ...summary, seed: 0, threads: 1, right: { scratch: counts(0), base: counts(2), trained: counts(5), retrieval: counts(4) },
      retrieval_after_changed: "wrong" as const },
  ];
  const calls = fakeFetch({ [base]: { body: { ...overview, runs, runs_total: 2 } }, [`${base}/runs/${runs[0]!.id}`]: { body: record },
    [`POST ${base}/runs`]: { status: 202, body: { id: "j2", state: "running", stage: "checking", done: null, total: null, started_at: "x", run_id: null, error: null } },
    [`${base}/jobs/j2`]: () => new Promise(() => {}) });
  renderWithApp(<LearnLookupLesson />);
  const table = await screen.findByRole("table", { name: /Saved comparisons/ });
  expect(within(table).getAllByRole("row")).toHaveLength(3);
  expect(screen.getByText(/A got 0 right, B got 1 to 2 right, C got 3 to 5 right, D got 4 to 5 right \(of 7, snapshot 1\)\. After the note changed, D wrote the new answer \(5\) in 1 of 2\./)).toBeVisible();
  expect(screen.getByText(/Repeat with another seed uses seed 3/)).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "Repeat with another seed" }));
  await waitFor(() => expect(calls.mock.calls.filter(([, init]) => init?.method === "POST")).toHaveLength(1));
  const post = calls.mock.calls.find(([, init]) => init?.method === "POST")!;
  expect(JSON.parse(String(post[1]!.body))).toEqual({ seed: 3 });
  expectEveryControlExplained();
});

it("shows a refused run's reason", async () => {
  fakeFetch({ [base]: { body: overview }, [`POST ${base}/runs`]: { status: 409, body: { error: { code: "knowledge_busy",
    message: "The knowledge-base lab is already doing work.", hint: "Wait for the current operation to finish or stop it and try again." } } } });
  renderWithApp(<LearnLookupLesson />);
  fireEvent.click(await screen.findByRole("button", { name: "Run the comparison" }));
  expect(await screen.findByText("The knowledge-base lab is already doing work.")).toBeVisible();
});

it("shows a saved record that cannot be read as an error", async () => {
  fakeFetch({ [base]: { body: saved }, [`${base}/runs/${record.id}`]: { status: 409, body: { error: { code: "learn_lookup_damaged",
    message: "This saved comparison could not be read or has changed since it was saved.", hint: "Run the comparison again." } } } });
  renderWithApp(<LearnLookupLesson />);
  expect(await screen.findByText("This saved comparison could not be read or has changed since it was saved.")).toBeVisible();
});

const qwenRecord = qwenRecordJson as unknown as QwenRecord;
const qwenSummary = { id: qwenRecord.id, created_at: qwenRecord.created_at, seed: 0, wall_ms: qwenRecord.timing.wall_ms,
  learning_ms: qwenRecord.learning.trained.wall_ms, base_unchanged: true, right: {}, right_after: {} };
const qwenReady = { ...overview, qwen: { ...overview.qwen, bundle_present: true, assets: "ready" as const, training_tools: "ready" as const,
  runnable: true, runs: [qwenSummary], runs_total: 1 } };

it("states the Qwen adapter recipe and the steps the lab still needs, and runs nothing", async () => {
  const calls = fakeFetch({ [base]: { body: overview } });
  renderWithApp(<LearnLookupLesson />);
  expect(await screen.findByRole("heading", { name: "The same comparison on Qwen3-0.6B" })).toBeVisible();
  expect(screen.getByText(/LoRA rank 8, alpha 16, dropout 0, on q_proj and v_proj in every layer/)).toBeInTheDocument();
  expect(screen.getByText(/60 updates; each reads all five notes once/)).toBeInTheDocument();
  expect(screen.getAllByRole("link", { name: "chat model lesson" })[0]).toHaveAttribute("href", "/train/chat-tuning");
  expect(calls.mock.calls.filter(([, init]) => init?.method === "POST")).toHaveLength(0);
});

it("shows a saved Qwen run: every arm's answers before and after the change, costs, the base fingerprint and exact inputs", async () => {
  fakeFetch({ [base]: { body: qwenReady }, [`${base}/runs/${qwenRecord.id}`]: { body: qwenRecord } });
  renderWithApp(<LearnLookupLesson />);
  const before = await screen.findByRole("table", { name: "Qwen answers against snapshot 1" });
  expect(within(before).getAllByRole("row")).toHaveLength(8);
  const after = screen.getByRole("table", { name: "Qwen answers against snapshot 2" });
  const servers = within(after).getByRole("row", { name: /How many servers does Falcon have\?/ });
  for (const arm of ["qwen_trained", "qwen_retrieval", "qwen_retrained"] as const) {
    const row = qwenRecord.after.find(item => item.arm === arm && item.question_id === "servers")!;
    expect(servers).toHaveTextContent(`“${row.check.read}”`);
  }
  const costs = screen.getByRole("table", { name: "Cost of each Qwen arm, measured in this run" });
  expect(within(costs).getByRole("row", { name: /C\. Qwen3-0\.6B with an adapter/ })).toHaveTextContent("60 updates");
  expect(screen.getByText(new RegExp(`Base fingerprint \\(SHA-256 of its weights\\) ${qwenRecord.base.sha256_opened.slice(0, 12)}`))).toBeInTheDocument();
  expect(document.body.textContent).toContain(qwenRecord.before[0]!.answer.rendered_input.split("\n")[0]!);
  expect(screen.getByRole("table", { name: "Your Qwen runs side by side: right answers of 7" })).toBeVisible();
  expectEveryControlExplained();
  await expectGlossaryAtFirstUseSoon(document.body);
});

it("starts the Qwen arms with seed 0 and offers Stop while they run", async () => {
  const job = { id: "q1", kind: "qwen", state: "running", stage: "learning", done: null, total: null, started_at: new Date().toISOString(),
    run_id: null, error: null, seed: 0 };
  const calls = fakeFetch({ [base]: { body: { ...qwenReady, qwen: { ...qwenReady.qwen, runs: [], runs_total: 0 } } },
    [`POST ${base}/qwen-runs`]: { status: 202, body: job }, [`${base}/jobs/q1`]: { body: job },
    [`DELETE ${base}/jobs/q1`]: { body: { ...job, state: "stopping" } } });
  renderWithApp(<LearnLookupLesson />);
  fireEvent.click(await screen.findByRole("button", { name: "Run the Qwen arms" }));
  const stop = await screen.findByRole("button", { name: "Stop the Qwen arms" });
  expect(screen.getByText(/Training an adapter on snapshot 1’s notes/)).toBeVisible();
  const post = calls.mock.calls.find(([, init]) => init?.method === "POST")!;
  expect(String(post[0])).toContain("/qwen-runs");
  expect(JSON.parse(String(post[1]!.body))).toEqual({ seed: 0 });
  fireEvent.click(stop);
  await waitFor(() => expect(calls.mock.calls.some(([, init]) => init?.method === "DELETE")).toBe(true));
});

it("shows why the Qwen arms were refused", async () => {
  fakeFetch({ [base]: { body: { ...qwenReady, qwen: { ...qwenReady.qwen, runs: [], runs_total: 0 } } },
    [`POST ${base}/qwen-runs`]: { status: 409, body: { error: { code: "model_slot_busy", message: "Another local model job still holds the model slot.", hint: "Wait for it." } } } });
  renderWithApp(<LearnLookupLesson />);
  fireEvent.click(await screen.findByRole("button", { name: "Run the Qwen arms" }));
  expect(await screen.findByText("Another local model job still holds the model slot.")).toBeVisible();
});
