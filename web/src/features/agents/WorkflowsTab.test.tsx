/** The Workflows tab, against runs saved from the real local Ollama on the owner's Mac (workflowEvidence.json). */
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { Route, Routes } from "react-router";
import { expect, it } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { AgentsLab } from "./AgentsLab";
import type { AgentContext, Overview, RunRecord } from "./api";
import { compareRuns, parallelTimes } from "./WorkflowsTab";
import evidence from "./workflowEvidence.json";
import durableEvidence from "./durableEvidence.json";
import workflowFixture from "./workflowFixture.json";

const base = "/api/agents";
const overview = evidence.overview as unknown as Overview;
const rec = (name: keyof typeof evidence) => evidence[name] as unknown as RunRecord;
const chain = rec("chain"), routing = rec("routing"), votes = rec("votes"), evaluator = rec("evaluator"), sections = rec("sections"), approval = rec("approval");
const context = evidence.context as unknown as AgentContext;
const connection = { address: "http://127.0.0.1:11434", version: "0.40.16", local_only_attested: true,
  models: [{ name: "qwen3:1.7b", digest: chain.model.digest, size: 1, parameter_size: "2.0B", quantization: "Q4_K_M",
    capabilities: ["completion", "tools"], tools: true }] };

/** A step of the flow by the start of its accessible name: its kind, label and state word. */
const box = (start: string) => screen.getByRole("button", { name: new RegExp(`^${start.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}`) });
const draw = (path = "/agents/workflows") => renderWithApp(<Routes><Route path="/agents/*" element={<AgentsLab />} /></Routes>, { path });
const opened = (r: RunRecord) => fakeFetch({ [base]: { body: overview }, [`${base}/runs/${r.id}`]: { body: r },
  [`${base}/runs/${r.id}/calls/1/context`]: { body: context } });

it("shows a loading state and then the server's error for a run that cannot be read", async () => {
  fakeFetch({ [base]: { body: overview }, [`${base}/runs/${chain.id}`]: { status: 404, body: { error: { code: "agents_missing",
    message: "This agents lab run is not saved here.", hint: null } } } });
  draw(`/agents/workflows?run=${chain.id}`);
  expect(await screen.findByText("This agents lab run is not saved here.")).toBeVisible();
});

it("opens with the workflow drawn, nothing sent and empty states, every control explained", async () => {
  const calls = fakeFetch({ [base]: { body: { ...overview, runs: [], runs_total: 0 } } });
  draw();
  expect(await screen.findByRole("heading", { name: "2. Workflows or agents?" })).toBeVisible();
  expect(screen.getByRole("link", { name: "Workflows" })).toHaveAttribute("aria-current", "page");
  expect(screen.getByText("No workflow run chosen")).toBeVisible();
  expect(screen.getByText("No finished runs on this task yet")).toBeVisible();
  expect(screen.getByText("No saved workflow runs")).toBeVisible();
  // Prompt chaining is drawn with its three gates before anything has run.
  const drawing = screen.getByRole("group", { name: /^The steps of this workflow: one tab stop/ });
  expect(within(drawing).getByRole("button", { name: "Check. Gate 1: are the numbers in the facts? Not started. Show details." })).toBeInTheDocument();
  expect(screen.getByText("Nothing has run yet.")).toBeVisible();
  expect(screen.getByRole("button", { name: "Run this workflow" })).toBeDisabled();
  expect(calls.mock.calls.filter(([, init]) => init?.method === "POST")).toHaveLength(0);
  expectEveryControlExplained();
});

it("starts parallel votes with five votes", async () => {
  const sent: unknown[] = [];
  fakeFetch({ [base]: { body: overview }, [`POST ${base}/connect`]: { body: connection },
    [`POST ${base}/runs`]: init => { sent.push(JSON.parse(String(init?.body))); return { status: 202, body: { group: "g", kind: "workflow",
      task_id: "seed-cost", pattern: "votes", model: "qwen3:1.7b", state: "running", done: 0, total: 3, run_ids: [], error: null, current: null } }; } });
  draw();
  fireEvent.click(await screen.findByRole("button", { name: "Connect to local Ollama" }));
  fireEvent.change(await screen.findByRole("combobox", { name: "Model" }), { target: { value: `qwen3:1.7b@${chain.model.digest}` } });
  fireEvent.click(screen.getByRole("button", { name: "Parallel votes" }));
  fireEvent.change(screen.getByRole("combobox", { name: "Votes" }), { target: { value: "5" } });
  fireEvent.click(screen.getByRole("button", { name: "Run this workflow" }));
  // The first task in the server's list for prompt chaining is one votes can run too, so it stays chosen.
  await waitFor(() => expect(sent).toEqual([{ kind: "workflow", task_id: "plants-total", pattern: "votes", model: "qwen3:1.7b",
    digest: chain.model.digest, repeats: 3, num_ctx: 4096, budget: 6, overflow: "refuse", votes: 5, rounds: 3, fault: false }]));
});

it("shows where a real chain was stopped by a gate, and the context of its first call", async () => {
  opened(chain);
  draw(`/agents/workflows?run=${chain.id}`);
  const stopped = chain.workflow!.stages.find(s => s.state === "failed")!;
  // The flow opens on the step where the run stopped.
  const gate = await screen.findByRole("button", { name: new RegExp(`^Check\\. ${stopped.label.replace("?", "\\?")} Failed\\. ${stopped.detail}`) });
  expect(gate).toHaveAttribute("aria-pressed", "true");
  fireEvent.click(gate);
  expect(screen.getByRole("region", { name: `Details of ${stopped.label}` })).toHaveTextContent(stopped.detail);
  expect(screen.getAllByText("Failed the check").length).toBeGreaterThan(0);
  // Steps after the gate were never reached; the check was, by the arrow from the gate.
  expect(box("Model call. Call 3: write the answer. Not reached.")).toBeInTheDocument();
  expect(box("Check. The code checks the answer. Failed. Failed the check.")).toHaveAccessibleDescription(/^The run ended here\.$/);
  fireEvent.click(box("Model call. Call 1: list the numbers. Done."));
  fireEvent.click(await screen.findByRole("button", { name: "Inspect the context of call 1" }));
  expect(await screen.findByRole("heading", { name: "What was in the context of call 1" })).toBeVisible();
});

it("shows a real misroute against the route the task was written for", async () => {
  opened(routing);
  draw(`/agents/workflows?run=${routing.id}`);
  const route = routing.workflow!.route!;
  const title = (k: string | null) => overview.routes[k!]!.title;
  expect(await screen.findByText(`Misroute: chose ${title(route.chosen)}; the task was written for ${title(route.expected)}`)).toBeVisible();
  // The routes not chosen were skipped: the code reached the choice and did not run them.
  expect(box("Model call. Call 2: Plants and water. Skipped. Not chosen.")).toBeInTheDocument();
  expect(box(`Model call. Call 1: choose a route. Done.`)).toHaveAccessibleDescription(
    new RegExp(`^This one was chosen: Call 2: ${title(route.chosen)}\\.`));
});

it("grades a real evaluator round by round against the code", async () => {
  opened(evaluator);
  draw(`/agents/workflows?run=${evaluator.id}`);
  const table = await screen.findByRole("table", { name: "The evaluator graded by the code, round by round" });
  const rounds = evaluator.workflow!.rounds!;
  expect(within(table).getAllByRole("row")).toHaveLength(rounds.length + 1);
  for (const r of rounds.filter(x => x.agree === false && !x.approved)) {
    expect(within(table).getAllByText("No: rejected a right draft").length).toBeGreaterThan(0);
    expect(r.code_passed).toBe(true);
  }
  // The first draft was written by the lab on purpose; the drawing says so.
  expect(box("Model call. Draft 1. Done.")).toHaveAccessibleName(/injected\. Show details\.$/);
  // Each round is its own pair of boxes, in order.
  for (const r of rounds) expect(box(`Model call. Review ${r.round}. Done.`)).toBeInTheDocument();
}, 10000);

it("measures whether real parallel calls were computed at the same time", async () => {
  opened(sections);
  draw(`/agents/workflows?run=${sections.id}`);
  const times = parallelTimes(sections.calls, "section")!;
  expect(times.calls).toBe(3);
  expect(await screen.findByText("Sent together; computed together?")).toBeVisible();
  // On the owner's Mac Ollama's own working time fits inside the stage: it computed the calls one after another.
  expect(times.together).toBe(false);
  expect(screen.getByText(/these numbers do not show Ollama computing the calls at the same time/)).toBeVisible();
  expect(screen.getByRole("table", { name: "Each section, checked on its own" })).toBeVisible();
});

it("lists every real vote and the majority", async () => {
  opened(votes);
  draw(`/agents/workflows?run=${votes.id}`);
  const table = await screen.findByRole("table", { name: /^Each vote’s final number/ });
  expect(within(table).getAllByRole("row")).toHaveLength(votes.workflow!.votes!.length + 1);
  expect(within(table).getByText(String(votes.settings.seed * 100 + 1))).toBeVisible();
});

it("keeps a real approval waiting, focuses it, and writes only when approved", async () => {
  const approved = { ...approval, state: "complete", ended: "approved", approval: { ...approval.approval!, state: "approved" },
    check: { passed: false, reasons: ["The answer does not contain 42."], rule: "Passes when the answer contains the number 42." } };
  const posted: unknown[] = [];
  fakeFetch({ [base]: { body: overview }, [`${base}/runs/${approval.id}`]: { body: approval },
    [`POST ${base}/runs/${approval.id}/approval`]: init => { posted.push(JSON.parse(String(init?.body))); return { body: approved }; },
    [`${base}/runs/${approval.id}/note`]: { body: { text: `${approval.approval!.arguments.line}\n` } } });
  draw(`/agents/workflows?run=${approval.id}`);
  const heading = await screen.findByRole("heading", { name: "This run is waiting for your approval" });
  await waitFor(() => expect(heading).toHaveFocus());
  expect(screen.getByText(`write_run_note(${JSON.stringify(approval.approval!.arguments)})`)).toBeVisible();
  expect(box("You. Waiting for your approval. Waiting. Yours to approve or reject, below.")).toBeInTheDocument();
  const run = screen.getByRole("group", { name: /^The steps of this run: / });
  expect(within(run).getByRole("button", { name: /^Tool\. The code writes the line\. Not started\./ })).toBeInTheDocument();
  expect(screen.getByText("A run is waiting for your approval.")).toBeVisible();
  // Several waiting runs would otherwise show identical buttons: each shows which run it opens.
  expect(screen.getByRole("button", { name: `Show the waiting run ${approval.id.slice(0, 8)}` }))
    .toHaveTextContent(`Show the waiting run ${approval.id.slice(0, 8)}`);
  expectEveryControlExplained();
  fireEvent.click(screen.getByRole("button", { name: "Approve and write" }));
  expect(await screen.findByRole("heading", { name: "You approved it" })).toBeVisible();
  expect(posted).toEqual([{ approve: true }]);
  const readBack = await screen.findByText((_, el) => el?.tagName === "P" && !!el.textContent?.startsWith("Read back from"));
  expect(readBack).toHaveTextContent(approval.approval!.arguments.line);
});

it("compares workflows with the agent patterns and the team on the same task", () => {
  const extra = { ...overview.runs.find(r => r.state === "complete")!, id: "z".repeat(32), kind: "pattern" as const, pattern: "tool_loop" as const, task_id: "water-needed", passed: true };
  const rows = compareRuns({ ...overview, runs: [...overview.runs, extra] }, "water-needed");
  expect(rows.map(r => r.kind)).toEqual(["workflow", "workflow", "pattern"]);
  expect(rows.find(r => r.kind === "pattern")!.title).toBe("Tool-use loop");
  // The broken-on-purpose run is a row of its own.
  expect(rows.some(r => r.title.includes("(a step broken on purpose)"))).toBe(true);
  // A run still waiting for approval is not counted.
  expect(compareRuns(overview, "record-water")).toEqual([]);
});

it("never pools runs made with different settings, and says what each row's settings were", () => {
  const base = overview.runs.find(r => r.state === "complete" && r.task_id === "water-needed" && !r.fault)!;
  const wider = { ...base, id: "y".repeat(32), settings: { ...base.settings, num_ctx: base.settings.num_ctx * 2 } };
  const rows = compareRuns({ ...overview, runs: [base, wider] }, "water-needed");
  expect(rows).toHaveLength(2);
  expect(new Set(rows.map(r => r.setup)).size).toBe(2);
  expect(rows.every(r => r.runs.length === 1)).toBe(true);
});

it("claims calls were computed at once only when Ollama's working time exceeds the stage", () => {
  const call = (n: number, start: number, end: number, work: number) => ({ ...sections.calls[0]!, n, role: `section ${n}`, started_ms: start, ended_ms: end,
    timings_ns: { ...sections.calls[0]!.timings_ns, prompt_eval_duration: 0, eval_duration: work * 1e6 } });
  // Three calls in a 100 ms stage, each worked on for 60 ms: 180 ms of work cannot fit unless some overlapped.
  expect(parallelTimes([call(1, 0, 100, 60), call(2, 0, 100, 60), call(3, 0, 100, 60)], "section")!.together).toBe(true);
  // 90 ms of work in a 100 ms stage: it fits, so nothing is shown.
  expect(parallelTimes([call(1, 0, 100, 30), call(2, 0, 100, 30), call(3, 0, 100, 30)], "section")!.together).toBe(false);
  // 105 ms in 100 ms: too close to call.
  expect(parallelTimes([call(1, 0, 100, 35), call(2, 0, 100, 35), call(3, 0, 100, 35)], "section")!.together).toBeNull();
});

it("opened on the approval workflow, sets Repeats to 1 and shows only that workflow's code", async () => {
  fakeFetch({ [base]: { body: { ...overview, runs: [], runs_total: 0 } } });
  draw("/agents/workflows?workflow=approval");
  expect(await screen.findByRole("spinbutton", { name: "Repeats" })).toHaveValue(1);
  expect(screen.getByRole("heading", { name: "The code that does it: Human approval point" })).toBeVisible();
});

it("follows the opened run with the choosers, so the comparison is for the run's own task", async () => {
  opened(routing);
  draw(`/agents/workflows?run=${routing.id}`);
  await screen.findByText(/^Misroute: chose/);
  await waitFor(() => expect(screen.getByRole("button", { name: "Routing" })).toHaveAttribute("aria-pressed", "true"));
  const chooser = screen.getByRole("combobox", { name: "Task for this workflow" });
  expect(chooser).toHaveValue(routing.task.id);
  const title = overview.workflow_tasks.find(t => t.id === routing.task.id)!.title;
  expect(screen.getByText((_, el) => el?.tagName === "P" && el.textContent === `The task: ${title}, the task of the run shown above.`)).toBeVisible();
});

it("lists an approved run as approved and written, not as an answer", async () => {
  const waitingRow = overview.runs.find(r => r.pattern === "approval")!;
  const runs = overview.runs.map(r => r.id === waitingRow.id ? { ...r, state: "complete", ended: "approved", approval: "approved", totals: r.totals } : r);
  fakeFetch({ [base]: { body: { ...overview, runs } } });
  draw();
  const table = await screen.findByRole("table", { name: "Newest first" });
  expect(within(table).getByText("You approved it; the line was written")).toBeVisible();
});

it("explains the call budget as it applies to a workflow's named calls", async () => {
  fakeFetch({ [base]: { body: { ...overview, runs: [], runs_total: 0 } } });
  draw();
  const field = await screen.findByRole("spinbutton", { name: "Model calls allowed per role" });
  expect(field).toHaveAttribute("data-explain", "agents.workflow.budget");
  expect(document.querySelector('[data-help-for="agents.workflow.budget"]')).toHaveTextContent(/each vote, the generator, the evaluator/);
});

it("shows a workflow run a stopped lab left running as recorded: the step that was going not known, no Resume, the list not running", async () => {
  // workflowFixture.json's chain read while call 2 was out, as the server serves it once no lab is running it (lab-59e).
  const left = { ...(workflowFixture.live[1] as unknown as RunRecord), left_running: true };
  const runs = [{ id: left.id, group: left.group, repeat: left.repeat, of: left.of, kind: left.kind, pattern: left.pattern, created_at: left.created_at,
    state: "running", ended: null, settings: left.settings, totals: null, task_id: left.task.id, model: left.model.name, passed: null, left_running: true }];
  fakeFetch({ [base]: { body: { ...overview, runs, runs_total: 1 } }, [`${base}/runs/${left.id}`]: { body: left } });
  draw(`/agents/workflows?run=${left.id}`);
  expect(await screen.findByRole("heading", { level: 4, name: "Left running when the lab stopped" })).toBeVisible();
  expect(box("Model call. Call 2: write the arithmetic. Stopped. Outcome not known: the lab stopped while it ran.")).toBeInTheDocument();
  expect(box("Model call. Call 3: write the answer. Not reached.")).toBeInTheDocument();
  const end = screen.getByRole("heading", { level: 4, name: "Left running when the lab stopped" }).closest("section")!;
  expect(within(end).getByText(/The lab stopped while this run was going/)).toBeVisible();
  expect(end).toHaveTextContent("Only a durable steps run can be carried on; run this workflow again instead.");
  expect(screen.queryByRole("button", { name: "Resume" })).not.toBeInTheDocument();
  const table = screen.getByRole("table", { name: "Newest first" });
  const row = within(table).getByRole("button", { name: `Show workflow run ${left.id.slice(0, 8)}` }).closest("tr")!;
  expect(row).toHaveTextContent("Left running when the lab stopped");
  expect(row).not.toHaveTextContent("Resume");
});

// Durable steps: runs made by the server's own code against the tests' scripted fake Ollama (durableEvidence.json).
const durableRuns = durableEvidence as unknown as { interrupted: RunRecord; resumed: RunRecord; copy: RunRecord;
  notes: Record<string, string[]>; copy_notes: Record<string, string[]>; runs: Overview["runs"]; limits: Overview["limits"];
  workflows: Overview["workflows"]; workflow_tasks: Overview["workflow_tasks"] };
const durableOverview = { ...overview, runs: durableRuns.runs, limits: durableRuns.limits, workflows: durableRuns.workflows,
  workflow_tasks: durableRuns.workflow_tasks };
const durableOpen = (r: RunRecord, lines: Record<string, string[]>, extra = {}) => fakeFetch({ [base]: { body: durableOverview },
  [`${base}/runs/${r.id}`]: { body: r }, [`${base}/runs/${r.id}/notes`]: { body: lines }, ...extra });

it("offers Resume on an interrupted durable run, says what is on disk, and resumes from the journal", async () => {
  const { interrupted } = durableRuns;
  const posted: unknown[] = [];
  durableOpen(interrupted, { "notes.txt": durableRuns.notes["notes.txt"]!, "scratch-notes.txt": [] }, {
    [`POST ${base}/runs/${interrupted.id}/resume`]: (init: RequestInit | undefined) => { posted.push(JSON.parse(String(init?.body)));
      return { status: 202, body: { ...durableOverview.runs[0], state: "running" } }; } });
  draw(`/agents/workflows?run=${interrupted.id}`);
  expect(await screen.findByText(/Interrupted after the write, before the journal records it\./)).toBeVisible();
  expect(screen.getByText(/nothing of it is kept in memory; what is saved on disk is the record and the journal/)).toBeVisible();
  expect(await screen.findByText("1 line with this run’s key: written exactly once")).toBeVisible();
  // The choosers follow the run: the durable workflow, with its interruption point explained.
  await waitFor(() => expect(screen.getByRole("button", { name: "Durable steps" })).toHaveAttribute("aria-pressed", "true"));
  expect(screen.getByRole("combobox", { name: "Interrupt here" })).toBeVisible();
  expectEveryControlExplained();
  fireEvent.click(screen.getByRole("button", { name: "Resume" }));
  await waitFor(() => expect(posted).toEqual([{ journal: true }]));
});

it("offers Resume on a durable run a stopped lab left running, and says that this is the crash durable execution is for", async () => {
  const { interrupted } = durableRuns;
  const left = { ...interrupted, state: "running", ended: null, ended_detail: null, left_running: true } as unknown as RunRecord;
  const posted: unknown[] = [];
  durableOpen(left, { "notes.txt": [], "scratch-notes.txt": [] }, {
    [`POST ${base}/runs/${left.id}/resume`]: (init: RequestInit | undefined) => { posted.push(JSON.parse(String(init?.body)));
      return { status: 202, body: { ...durableOverview.runs[0], state: "running" } }; } });
  draw(`/agents/workflows?run=${left.id}`);
  expect(await screen.findByText(/The lab stopped while this run was going/)).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "Resume" }));
  await waitFor(() => expect(posted).toEqual([{ journal: true }]));
});

it("lists a durable run a stopped lab left running as left running, not as running", async () => {
  const { interrupted } = durableRuns;
  const runs = durableRuns.runs.map(r => r.id === interrupted.id ? { ...r, state: "running" as const, ended: null, left_running: true } : r);
  fakeFetch({ [base]: { body: { ...durableOverview, runs } } });
  draw("/agents/workflows");
  const table = await screen.findByRole("table", { name: "Newest first" });
  const row = within(table).getByRole("button", { name: `Show workflow run ${interrupted.id.slice(0, 8)}` }).closest("tr")!;
  expect(row).toHaveTextContent("Left running when the lab stopped: Resume on its page");
  expect(within(row).queryByText("running")).not.toBeInTheDocument();
});

it("draws which steps a resume replayed from the journal, what that saved, and the write made once", async () => {
  const { resumed } = durableRuns;
  durableOpen(resumed, durableRuns.notes);
  draw(`/agents/workflows?run=${resumed.id}`);
  expect(await screen.findByRole("button", { name: /^Model call\. Call 1: list the numbers\. Done\. Replayed from the journal\./ })).toBeInTheDocument();
  expect(box("Model call. Call 3: write the answer. Done. Replayed from the journal.")).toBeInTheDocument();
  const second = screen.getByRole("list", { name: "Steps of attempt 2" });
  expect(within(second).getAllByText("Replayed from the journal")).toHaveLength(3);
  expect(within(second).getByText("Ran for real")).toBeVisible();
  // The interruption came after the write: on resume the write ran, found its key, and wrote nothing.
  expect(second).toHaveTextContent("The write: Ran for real (the key was already in the file, so nothing was written again)");
  expect(screen.getByText((_, el) => el?.tagName === "P" && !!el.textContent?.startsWith("Not sent again: 3 model calls, 300 tokens read and 30 written"))).toBeVisible();
  expect(await screen.findByText("1 line with this run’s key: written exactly once")).toBeVisible();
  // A finished run offers no resume.
  expect(screen.queryByRole("button", { name: "Resume" })).not.toBeInTheDocument();
});

it("shows a copy resumed without the journal sending every call again and writing the line twice to its scratch notes", async () => {
  const { copy } = durableRuns;
  durableOpen(copy, durableRuns.copy_notes);
  draw(`/agents/workflows?run=${copy.id}`);
  expect(await screen.findByRole("heading", { name: "A copy resumed without the journal" })).toBeVisible();
  expect(await screen.findByText("2 lines: the write was done again, because nothing checked for it")).toBeVisible();
  expect(screen.getByRole("list", { name: "Steps of attempt 1" })).not.toHaveTextContent("Replayed");
});

it("shows the error when a durable run's notes cannot be read", async () => {
  const { resumed } = durableRuns;
  fakeFetch({ [base]: { body: durableOverview }, [`${base}/runs/${resumed.id}`]: { body: resumed },
    [`${base}/runs/${resumed.id}/notes`]: { status: 409, body: { error: { code: "agents_notes_large", message: "This run's notes file is larger than the lab keeps.", hint: null } } } });
  draw(`/agents/workflows?run=${resumed.id}`);
  expect(await screen.findByText("This run's notes file is larger than the lab keeps.")).toBeVisible();
});

it("starts a durable run once, interrupted at the chosen point", async () => {
  const sent: unknown[] = [];
  fakeFetch({ [base]: { body: { ...durableOverview, runs: [] } }, [`POST ${base}/connect`]: { body: connection },
    [`POST ${base}/runs`]: init => { sent.push(JSON.parse(String(init?.body))); return { status: 202, body: { group: "g", kind: "workflow",
      task_id: "water-needed", pattern: "durable", model: "qwen3:1.7b", state: "running", done: 0, total: 1, run_ids: [], error: null, current: null } }; } });
  draw("/agents/workflows?workflow=durable");
  fireEvent.click(await screen.findByRole("button", { name: "Connect to local Ollama" }));
  fireEvent.change(await screen.findByRole("combobox", { name: "Model" }), { target: { value: `qwen3:1.7b@${chain.model.digest}` } });
  expect(screen.getByRole("spinbutton", { name: "Repeats" })).toHaveValue(1);
  fireEvent.change(screen.getByRole("combobox", { name: "Interrupt here" }), { target: { value: "key" } });
  fireEvent.click(screen.getByRole("button", { name: "Run this workflow" }));
  await waitFor(() => expect(sent).toMatchObject([{ pattern: "durable", repeats: 1, interrupt_at: "key", fault: false }]));
  expect(screen.getByRole("heading", { name: "The code that does it: Durable steps" })).toBeVisible();
});
