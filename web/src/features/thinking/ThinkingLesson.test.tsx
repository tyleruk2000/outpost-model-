import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { expect, it } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { ThinkingLesson } from "./ThinkingLesson";
import type { Metrics, RunRecord } from "./api";
import { connection, digest, job, overview, record } from "./testEvidence";

const base = "/api/thinking";
const onId = "a".repeat(32), offId = "b".repeat(32);
const summary = (think: boolean, id: string) => ({ id, created_at: "2026-12-06T10:00:00Z", state: "complete", question_id: "multiply",
  think, model: "fixture:thinking", digest, right: think, verdict: think ? "right" : "wrong", eval_count: think ? 9 : 2,
  prompt_eval_count: think ? 27 : 33, load_duration: 1_000_000, prompt_eval_cached_count: null, done_reason: "stop", wall_ms: think ? 420 : 30, first_answer_ms: think ? 400 : 20, thinking_pieces: think ? 3 : 0, answer_pieces: 1 });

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
  // Changed on purpose: the refusal now gives the steps to allow runs, not only the rule.
  expect(screen.getByRole("heading", { name: "Runs need one setting first" })).toBeVisible();
  expect(screen.getByText("OLLAMA_NO_CLOUD=1 ollama serve")).toBeVisible();
  expect(screen.getByRole("link", { name: "The full set-up, with the reasons" })).toHaveAttribute("href", expect.stringContaining("use-an-already-installed-local-ollama-model"));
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

/** Show one saved run each way, with these changes to the records, and return the page. */
async function compare(on: Partial<RunRecord> & { metrics?: Partial<Metrics> }, off: Partial<RunRecord> & { metrics?: Partial<Metrics> } = {}) {
  const build = (think: boolean, id: string, change: typeof on) => {
    const base = record(think, id);
    const { metrics, ...rest } = change;
    return { ...base, ...rest, reply: { ...base.reply, ...rest.reply, metrics: { ...base.reply.metrics!, ...metrics } } };
  };
  fakeFetch({
    [base]: { body: { ...overview, runs: [summary(true, onId), summary(false, offId)], runs_total: 2 } },
    [`${base}/runs/${onId}`]: { body: build(true, onId, on) },
    [`${base}/runs/${offId}`]: { body: build(false, offId, off) },
  });
  renderWithApp(<ThinkingLesson />);
  await screen.findByLabelText("With thinking: answer text");
  await screen.findByLabelText("Without thinking: answer text");
}

it("says could not check, with the reason, when the rule cannot pick an answer, beside the raw answer", async () => {
  await compare({ reply: { ...record(true, onId).reply, content: "Four hundred and eight" },
    check: { verdict: "unchecked", right: null, found: null, how: null, reason: "in the whole answer, there is no number written in digits", rule: "Rule text." } });
  const column = screen.getByRole("region", { name: "With thinking" });
  expect(within(column).getByText("Could not check")).toBeVisible();
  expect(within(column).getByText(/the check could not pick one answer: in the whole answer, there is no number written in digits/)).toBeVisible();
  expect(within(column).queryByText("Wrong")).toBeNull();
  expect(within(column).getByLabelText("With thinking: answer text")).toHaveTextContent("Four hundred and eight");
  expect(screen.getByText(/The answer with thinking could not be checked/)).toBeVisible();
});

it("shows a reply cut off at the output limit as cut off, never as wrong", async () => {
  await compare({ reply: { ...record(true, onId).reply, done_reason: "length" },
    check: { right: false, found: "34", rule: "An old record's rule." } });
  const column = screen.getByRole("region", { name: "With thinking" });
  expect(within(column).getByText("Cut off at the output limit")).toBeVisible();
  expect(within(column).queryByText("Wrong")).toBeNull();
  expect(screen.getByText(/The answer with thinking was cut off at the output limit/)).toBeVisible();
});

it("never shows a negative count of extra tokens, and explains a missing answer piece", async () => {
  await compare({ metrics: { eval_count: 1 }, timing: { ...record(true, onId).timing, first_answer_ms: null, answer_pieces: 0 } },
    { metrics: { eval_count: 5 } });
  const summaryText = screen.getByText(/In these two saved runs/).closest("p")!.textContent!;
  expect(summaryText).toMatch(/4 fewer output tokens/);
  expect(summaryText).not.toMatch(/-\d/);
  expect(summaryText).toMatch(/no answer piece arrived with thinking/);
  expect(summaryText).not.toMatch(/—/);
});

it("says the lab's times include loading, and flags a run where loading the model was a large share", async () => {
  await compare({ metrics: { load_duration: 300_000_000 } });
  expect(screen.getByText(/The lab’s times include any time Ollama spent loading the model/)).toBeVisible();
  const column = screen.getByRole("region", { name: "With thinking" });
  expect(within(column).getByText(/This run included loading the model/)).toBeVisible();
  expect(screen.getByText(/With thinking included loading the model/)).toBeVisible();
  expect(within(screen.getByRole("region", { name: "Without thinking" })).queryByText(/This run included loading the model/)).toBeNull();
});

it("shows Ollama's cached prompt count and says a repeated prompt may be read from cache", async () => {
  await compare({ metrics: { prompt_eval_cached_count: 26 } });
  const column = screen.getByRole("region", { name: "With thinking" });
  expect(within(column).getByRole("rowheader", { name: "Prompt tokens read from Ollama’s cache" })).toBeVisible();
  expect(within(column).getByRole("cell", { name: "26" })).toBeVisible();
  expect(within(column).getByText(/not comparable between a first and a later run/)).toBeVisible();
  // A record saved before the count was kept says it was not reported.
  expect(within(screen.getByRole("region", { name: "Without thinking" })).getAllByText("Not reported").length).toBeGreaterThan(0);
});

it("names the model's context length as metadata, not as what it was trained for", async () => {
  await compare({});
  const column = screen.getByRole("region", { name: "With thinking" });
  expect(within(column).getByText(/the model’s metadata allows up to 40,960 tokens/)).toBeVisible();
  expect(screen.queryByText(/trained for/)).toBeNull();
});

it("says which runs are saved and lists older runs on request", async () => {
  const many = Array.from({ length: 3 }, (_, index) => summary(true, String(index).repeat(32)));
  fakeFetch({
    [base]: { body: { ...overview, runs: many.slice(0, 2), runs_total: 3 } },
    [`${base}?runs=100`]: { body: { ...overview, runs: many, runs_total: 3 } },
  });
  renderWithApp(<ThinkingLesson />);
  expect(await screen.findByText(/A run is saved once any text has come back/)).toBeVisible();
  expect(screen.getByText(/Showing the newest 2 of 3 saved runs/)).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "Show older runs" }));
  await waitFor(() => expect(screen.getAllByRole("button", { name: /^Show run / })).toHaveLength(3));
  expect(screen.queryByRole("button", { name: "Show older runs" })).toBeNull();
});

it("says the written-out prompt is the lab's own and that an equal count does not prove it", async () => {
  await compare({});
  expect(screen.getByText(/The text the lab writes out from its copy of this template/)).toBeVisible();
  expect(screen.getByText(/does not prove every character/)).toBeVisible();
  expect(screen.queryByText(/exact text written out/)).toBeNull();
});
