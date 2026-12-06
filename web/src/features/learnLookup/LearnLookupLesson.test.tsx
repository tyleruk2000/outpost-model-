import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { expect, it } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { LearnLookupLesson } from "./LearnLookupLesson";
import type { Overview, RunRecord } from "./api";
import overviewJson from "./testOverview.json";
import recordJson from "./testRecord.json";

const base = "/api/learn-lookup";
const overview = overviewJson as unknown as Overview;
const record = recordJson as unknown as RunRecord;
const summary = { id: record.id, created_at: record.created_at, wall_ms: 61_000, right: {} };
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
  expect(screen.getByText("Not present.")).toBeVisible();
  expect(calls.mock.calls.filter(([, init]) => init?.method === "POST")).toHaveLength(0);
  expectEveryControlExplained();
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
  // The notice is computed from the record: the passage held the answer for every answerable question here.
  const looked = record.before.filter(item => item.arm === "retrieval" && item.kind !== "absent");
  const held = looked.filter(item => item.search?.chosen[0]?.text.includes(item.check.expected));
  const used = held.filter(item => item.check.verdict === "right");
  expect(screen.getByText(`In ${held.length} of ${looked.length} answerable questions`, { exact: false }))
    .toHaveTextContent(`the model wrote that answer in ${used.length} of them.`);
  expectEveryControlExplained();
});

it("runs, shows the stage and saves; Stop is offered while it runs", async () => {
  let polled = 0;
  const running = { id: "j1", state: "running", stage: "base", done: 3, total: 1500, started_at: "x", run_id: null, error: null };
  let runs = overview;
  const calls = fakeFetch({
    [base]: () => ({ body: runs }),
    [`POST ${base}/runs`]: { status: 202, body: running },
    [`${base}/jobs/j1`]: () => { polled += 1; if (polled > 1) { runs = saved; return { body: { ...running, state: "complete", run_id: record.id } }; } return { body: running }; },
    [`${base}/runs/${record.id}`]: { body: record },
  });
  renderWithApp(<LearnLookupLesson />);
  fireEvent.click(await screen.findByRole("button", { name: "Run the comparison" }));
  expect(await screen.findByText(/step 2 of 8: Training the base model on practice text \(3 of 1,500 updates\)/)).toBeVisible();
  expect(screen.getByRole("button", { name: "Stop the comparison" })).toBeVisible();
  expect(await screen.findByText("Finished and saved", {}, { timeout: 3000 })).toBeVisible();
  expect(await screen.findByRole("table", { name: "Answers against snapshot 1" })).toBeVisible();
  expect(calls.mock.calls.filter(([, init]) => init?.method === "POST")).toHaveLength(1);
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
