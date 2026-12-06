import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { expect, it } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { ThinkingLesson } from "./ThinkingLesson";
import { connection, digest, job, overview, record } from "./testEvidence";

const base = "/api/thinking";
const onId = "a".repeat(32), offId = "b".repeat(32);
const summary = (think: boolean, id: string) => ({ id, created_at: "2026-12-06T10:00:00Z", state: "complete", question_id: "multiply",
  think, model: "fixture:thinking", digest, right: think, eval_count: think ? 9 : 2, prompt_eval_count: think ? 27 : 33,
  done_reason: "stop", wall_ms: think ? 420 : 30, first_answer_ms: think ? 400 : 20, thinking_pieces: think ? 3 : 0, answer_pieces: 1 });

it("shows a loading state while the lesson opens", () => {
  fakeFetch({ [base]: () => new Promise(() => {}) });
  renderWithApp(<ThinkingLesson />);
  expect(screen.getByText("Opening the thinking lesson…")).toBeInTheDocument();
});

it("shows the server's error when the lesson cannot open", async () => {
  fakeFetch({ [base]: { status: 500, body: { error: { code: "boom", message: "The lesson could not be read.", hint: "Try again." } } } });
  renderWithApp(<ThinkingLesson />);
  expect(await screen.findByText("The lesson could not be read.")).toBeVisible();
});

it("opens with nothing contacted and empty states for runs, template and saved list", async () => {
  const calls = fakeFetch({ [base]: { body: overview } });
  renderWithApp(<ThinkingLesson />);
  expect(await screen.findByRole("heading", { name: "Thinking on and off" })).toBeVisible();
  expect(screen.getAllByText("Not run yet")).toHaveLength(2);
  expect(screen.getByText("Template not read yet")).toBeVisible();
  expect(screen.getByText("No saved runs yet")).toBeVisible();
  expect(screen.getByRole("button", { name: "Run with thinking" })).toBeDisabled();
  expect(calls.mock.calls.filter(([, init]) => init?.method === "POST")).toHaveLength(0);
  expectEveryControlExplained();
});

it("says so when Ollama is not running", async () => {
  fakeFetch({ [base]: { body: overview },
    [`POST ${base}/connect`]: { status: 502, body: { error: { code: "ollama_connection", message: "The lab could not read from local Ollama.",
      hint: "Check that your local Ollama process is running and try again." } } } });
  renderWithApp(<ThinkingLesson />);
  fireEvent.click(await screen.findByRole("button", { name: "Connect to local Ollama" }));
  expect(await screen.findByText("The lab could not read from local Ollama.")).toBeVisible();
  expect(screen.getByText(/If Ollama is not running, start it/)).toBeVisible();
});

it("shows an empty state when Ollama has no eligible models, and the local-only note", async () => {
  fakeFetch({ [base]: { body: overview }, [`POST ${base}/connect`]: { body: { ...connection, models: [], local_only_attested: false } } });
  renderWithApp(<ThinkingLesson />);
  fireEvent.click(await screen.findByRole("button", { name: "Connect to local Ollama" }));
  expect(await screen.findByText("No eligible installed models")).toBeVisible();
  expect(screen.getByText(/Runs are disabled until the operator/)).toBeVisible();
});

it("runs a question both ways and shows the saved evidence side by side", async () => {
  let runs: unknown[] = [];
  let polled = 0;
  const sent: unknown[] = [];
  fakeFetch({
    [base]: () => ({ body: { ...overview, runs } }),
    [`POST ${base}/connect`]: { body: connection },
    [`POST ${base}/runs`]: (init) => {
      const body = JSON.parse(String(init?.body));
      sent.push(body);
      return { status: 202, body: job(body.think, "running") };
    },
    [`${base}/jobs/${"1".repeat(32)}`]: () => {
      if (++polled < 2) return { body: job(true, "running") };
      runs = [summary(true, onId)];
      return { body: job(true, "complete", onId) };
    },
    [`${base}/jobs/${"2".repeat(32)}`]: () => { runs = [summary(false, offId), summary(true, onId)]; return { body: job(false, "complete", offId) }; },
    [`${base}/runs/${onId}`]: { body: record(true, onId) },
    [`${base}/runs/${offId}`]: { body: record(false, offId) },
  });
  renderWithApp(<ThinkingLesson />);
  fireEvent.click(await screen.findByRole("button", { name: "Connect to local Ollama" }));
  fireEvent.change(await screen.findByRole("combobox", { name: "Installed Ollama model" }), { target: { value: `fixture:thinking@${digest}` } });
  fireEvent.change(screen.getByRole("combobox", { name: "Question" }), { target: { value: "multiply" } });
  expect(screen.getByRole("list", { name: "Chat template lines" })).toBeVisible();
  expect(screen.getByText(/The lab writes out the prompt only for the template it checked/)).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "Run with thinking" }));
  expect(await screen.findByLabelText("Thinking text so far")).toHaveTextContent("Fixture thinking so far");
  expect(await screen.findByLabelText("With thinking: thinking text")).toHaveTextContent("Fixture thinking text.");
  const withThinking = screen.getByRole("region", { name: "With thinking" });
  expect(within(withThinking).getByText("Right")).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "Run without thinking" }));
  expect(await screen.findByLabelText("Without thinking: answer text")).toHaveTextContent("418");
  const without = screen.getByRole("region", { name: "Without thinking" });
  expect(within(without).getByText("Wrong")).toBeVisible();
  expect(within(without).getByText(/None. With thinking off the template starts the reply/)).toBeVisible();
  expect(sent).toEqual([{ question_id: "multiply", model: "fixture:thinking", digest, think: true },
    { question_id: "multiply", model: "fixture:thinking", digest, think: false }]);
  // Counts say where they came from, and the charts have text alternatives.
  expect(within(screen.getByRole("region", { name: "With thinking" })).getByRole("rowheader", { name: "Output tokens, thinking and answer together" })).toBeVisible();
  expect(within(withThinking).getByRole("img", { name: /of the 4,096-token window/ })).toBeVisible();
  expect(within(withThinking).getByRole("img", { name: /3 thinking pieces from 50 ms/ })).toBeVisible();
  expect(await screen.findByText(/Only the answer with thinking was right/)).toBeVisible();
  expect(screen.getByRole("table", { name: "Saved thinking runs" })).toBeVisible();
  expectEveryControlExplained();
});

it("stops a run and keeps what arrived", async () => {
  let stopped = false;
  fakeFetch({
    [base]: { body: overview },
    [`POST ${base}/connect`]: { body: connection },
    [`POST ${base}/runs`]: { status: 202, body: job(true, "running") },
    [`${base}/jobs/${"1".repeat(32)}`]: () => ({ body: stopped ? { ...job(true, "stopped"), run_id: null } : job(true, "running") }),
    [`DELETE ${base}/jobs/${"1".repeat(32)}`]: () => { stopped = true; return { body: job(true, "stopping") }; },
  });
  renderWithApp(<ThinkingLesson />);
  fireEvent.click(await screen.findByRole("button", { name: "Connect to local Ollama" }));
  fireEvent.change(await screen.findByRole("combobox", { name: "Installed Ollama model" }), { target: { value: `fixture:thinking@${digest}` } });
  fireEvent.click(screen.getByRole("button", { name: "Run with thinking" }));
  fireEvent.click(await screen.findByRole("button", { name: "Stop this run" }));
  await waitFor(() => expect(screen.getByText(/· stopped/)).toBeVisible());
  expect(screen.queryByRole("button", { name: "Stop this run" })).toBeNull();
});

it("shows the reason when a run fails, such as a missing local-only setting", async () => {
  fakeFetch({
    [base]: { body: overview },
    [`POST ${base}/connect`]: { body: connection },
    [`POST ${base}/runs`]: { status: 202, body: job(true, "running") },
    [`${base}/jobs/${"1".repeat(32)}`]: { body: { ...job(true, "failed"), error: { code: "ollama_local_only",
      message: "Ollama generation requires local-only configuration.", hint: "Set MODELLAB_OLLAMA_LOCAL_ONLY=1." } } },
  });
  renderWithApp(<ThinkingLesson />);
  fireEvent.click(await screen.findByRole("button", { name: "Connect to local Ollama" }));
  fireEvent.change(await screen.findByRole("combobox", { name: "Installed Ollama model" }), { target: { value: `fixture:thinking@${digest}` } });
  fireEvent.click(screen.getByRole("button", { name: "Run with thinking" }));
  expect(await screen.findByText("Ollama generation requires local-only configuration.")).toBeVisible();
});
