/** The agents lab screen, against evidence saved from a real run on the owner's Mac (testEvidence.json). */
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { Route, Routes } from "react-router";
import { expect, it } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { AgentsLab } from "./AgentsLab";
import type { AgentContext, Overview, RunRecord, RunSummary } from "./api";
import { groupRuns } from "./Evaluation";
import { workerOverlap } from "./TeamTab";
import evidence from "./testEvidence.json";
import patternFixture from "./patternFixture.json";

const base = "/api/agents";
const overview = evidence.overview as unknown as Overview;
const record = evidence.record as unknown as RunRecord;
const context = evidence.context as unknown as AgentContext;
const team = evidence.team as unknown as RunRecord;
const connection = { address: "http://127.0.0.1:11434", version: "0.40.16", local_only_attested: true,
  models: [{ name: "qwen3:1.7b", digest: record.model.digest, size: 1, parameter_size: "2.0B", quantization: "Q4_K_M",
    capabilities: ["completion", "tools"], tools: true }] };
const summary = (r: RunRecord, passed: boolean): RunSummary => ({ id: r.id, group: r.group, repeat: r.repeat, of: r.of, kind: r.kind,
  pattern: r.pattern, created_at: r.created_at, state: r.state, ended: r.ended, settings: r.settings, totals: r.totals!,
  task_id: r.task.id, model: r.model.name, passed });

const draw = (path = "/agents") => renderWithApp(<Routes><Route path="/agents/*" element={<AgentsLab />} /></Routes>, { path });

it("shows a loading state while the lab opens", () => {
  fakeFetch({ [base]: () => new Promise(() => {}) });
  draw();
  expect(screen.getByText("Opening the agents lab…")).toBeInTheDocument();
});

it("shows the server's error when the lab cannot open", async () => {
  fakeFetch({ [base]: { status: 500, body: { error: { code: "boom", message: "The agents lab could not be read.", hint: "Try again." } } } });
  draw();
  expect(await screen.findByText("The agents lab could not be read.")).toBeVisible();
});

it("opens with nothing sent to Ollama and empty states, every control explained", async () => {
  const calls = fakeFetch({ [base]: { body: overview } });
  draw();
  expect(await screen.findByRole("heading", { name: "What this is for" })).toBeVisible();
  expect(await screen.findByText("No run chosen")).toBeVisible();
  expect(screen.getByText("No call chosen")).toBeVisible();
  expect(screen.getByText("No finished runs for this task yet")).toBeVisible();
  expect(screen.getByRole("button", { name: "Run this pattern" })).toBeDisabled();
  expect(calls.mock.calls.filter(([, init]) => init?.method === "POST")).toHaveLength(0);
  expectEveryControlExplained();
  await expectGlossaryAtFirstUseSoon();
});

it("shows what the lab is for and the loop drawing once, on the first tab, and links back to them from the others", async () => {
  fakeFetch({ [base]: { body: overview } });
  for (const path of ["/agents/team", "/agents/workflows", "/agents/browser"]) {
    const view = draw(path);
    expect(await screen.findByRole("navigation", { name: "Agents lab views" })).toBeVisible();
    expect(screen.queryByRole("heading", { name: "What this is for" })).toBeNull();
    expect(screen.queryByText(/The loop around the model/)).toBeNull();
    expect(screen.getByRole("link", { name: "What agents are for and the loop they share" })).toHaveAttribute("href", "/agents");
    view.unmount();
  }
  draw("/agents");
  expect(await screen.findByRole("heading", { name: "What this is for" })).toBeVisible();
  expect(screen.getByText(/The loop around the model/)).toBeVisible();
  expect(screen.queryByRole("link", { name: "What agents are for and the loop they share" })).toBeNull();
});

it("says so when Ollama is not running", async () => {
  fakeFetch({ [base]: { body: overview }, [`POST ${base}/connect`]: { status: 502, body: { error: { code: "ollama_connection",
    message: "Ollama is not answering at http://127.0.0.1:11434.", hint: "Start Ollama on this computer, then try again." } } } });
  draw();
  fireEvent.click(await screen.findByRole("button", { name: "Connect to local Ollama" }));
  expect(await screen.findByText("Ollama is not answering at http://127.0.0.1:11434.")).toBeVisible();
});

it("starts a batch with the chosen pattern and settings", async () => {
  const sent: unknown[] = [];
  fakeFetch({ [base]: { body: overview }, [`POST ${base}/connect`]: { body: connection },
    [`POST ${base}/runs`]: init => { sent.push(JSON.parse(String(init?.body))); return { status: 202, body: { group: "g", kind: "pattern", task_id: "plants-total",
      pattern: "react", model: "qwen3:1.7b", state: "running", done: 0, total: 3, run_ids: [], error: null, current: null } }; } });
  draw();
  fireEvent.click(await screen.findByRole("button", { name: "Connect to local Ollama" }));
  fireEvent.change(await screen.findByRole("combobox", { name: "Model" }), { target: { value: `qwen3:1.7b@${record.model.digest}` } });
  fireEvent.click(screen.getByRole("button", { name: "Reason, act, observe (ReAct)" }));
  expect(screen.getByRole("button", { name: "Reason, act, observe (ReAct)" })).toHaveAttribute("aria-pressed", "true");
  fireEvent.click(screen.getByRole("button", { name: "Run this pattern" }));
  await waitFor(() => expect(sent).toEqual([{ kind: "pattern", task_id: "plants-total", pattern: "react", model: "qwen3:1.7b",
    digest: record.model.digest, repeats: 3, num_ctx: 4096, budget: 6, overflow: "refuse" }]));
});

it("shows a saved run step by step and what was in a call's context", async () => {
  fakeFetch({ [base]: { body: { ...overview, runs: [summary(record, true)], runs_total: 1 } },
    [`${base}/runs/${record.id}`]: { body: record },
    [`${base}/runs/${record.id}/calls/2/context`]: { body: context } });
  draw(`/agents?task=seed-cost&run=${record.id}`);
  const list = await screen.findByRole("list", { name: "Every step, in order" });
  const tool = within(list).getByText("read_file({\"name\":\"seed-order.txt\"})");
  expect(within(tool.closest("li")!).getByText("Ran")).toBeVisible();
  expect(within(list).getByText("Passed the check")).toBeVisible();
  // The same run as a flow above the list, one box a step; a box's detail links to its row.
  const flow = screen.getByRole("group", { name: /^The steps of this run: / }).closest("figure")!;
  fireEvent.click(within(flow).getByRole("button", { name: /^Tool\. read_file\(\{"name":"seed-order\.txt"\}\)\. Done\. Ran\./ }));
  fireEvent.click(within(flow).getByRole("button", { name: "Show this step in the list" }));
  expect(tool.closest("li")).toHaveFocus();
  fireEvent.click(within(list).getByRole("button", { name: "Inspect the context of call 2" }));
  expect(await screen.findByText("This request inside its 4,096-token context window")).toBeVisible();
  // The real call: Ollama read 460 prompt tokens; the lab counted 152 outside the tools, so the tool share is 308.
  expect(screen.getByText("460")).toBeVisible();
  expect(screen.getByText("152")).toBeVisible();
  expect(screen.getByText(/the tool share \(308 tokens\)/)).toBeVisible();
  const changed = screen.getByRole("heading", { name: "What this call added" }).closest("section")!;
  expect(within(changed).getByText(/Compared with the previous call by/)).toBeVisible();
  expect(within(changed).getByText("Tool results", { exact: false })).toBeVisible();
  // In this call the earlier reply had no text, so the template wrote its tool call (17 tokens): no note about a dropped call.
  expect(screen.queryByText(/A tool call counted as 0 tokens/)).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "The task" }));
  expect(await screen.findByRole("heading", { name: "The task" })).toHaveFocus();
});

it("says why a run failed and what to do when a call ran past the lab's time limit", async () => {
  const error = { code: "ollama_timeout", message: "Ollama did not finish this model call within 4 minutes, the lab's limit.",
    hint: "Check that Ollama is still answering, or try a smaller model or context size." };
  const failed = { ...record, state: "failed", ended: null, ended_detail: null, answer: null, check: null, totals: undefined, error } as RunRecord;
  fakeFetch({ [base]: { body: { ...overview, runs: [summary(failed, false)], runs_total: 1 } },
    [`${base}/runs/${record.id}`]: { body: failed } });
  draw(`/agents?task=seed-cost&run=${record.id}`);
  expect(await screen.findByText(`${error.message} ${error.hint}`)).toBeVisible();
});

it("explains a tool call the chat template left out because the same reply had text", async () => {
  // Ollama's Qwen3 template writes an assistant message's text, or else its tool calls; a call beside text counts 0 tokens.
  const dropped = { ...context, parts: context.parts.map(p => p.kind === "tool_call" ? { ...p, tokens: 0, token_ids: [] } : p) };
  fakeFetch({ [base]: { body: { ...overview, runs: [summary(record, true)], runs_total: 1 } },
    [`${base}/runs/${record.id}`]: { body: record },
    [`${base}/runs/${record.id}/calls/2/context`]: { body: dropped } });
  draw(`/agents?task=seed-cost&run=${record.id}&call=2`);
  expect(await screen.findByText(/A tool call counted as 0 tokens is not a mistake in the count/)).toBeVisible();
});

it("groups runs by task, model, pattern and settings for the evaluation table", () => {
  const passed = summary(record, true), failed = { ...summary(record, false), id: "x".repeat(32) };
  const other = { ...summary(record, true), id: "y".repeat(32), settings: { ...record.settings, num_ctx: 1024 } };
  const groups = groupRuns([passed, failed, other]);
  expect(groups.map(g => [g.setting, g.passed, g.runs.length])).toEqual([
    ["1,024-token window, 6 calls per role", 1, 1], ["4,096-token window, 6 calls per role", 1, 2]]);
  expect(groups.map(g => g.seeds)).toEqual([[record.settings.seed], [record.settings.seed, record.settings.seed]]);
});

it("gives a group's pass rate an interval over its seeds from 5 runs at different seeds, and none when a seed repeats", async () => {
  const runs = [1, 2, 3, 4, 5].map(seed => ({ ...summary(record, seed === 1), id: String(seed).repeat(32), settings: { ...record.settings, seed } }));
  const repeated = runs.map(run => ({ ...run, id: `r${run.id.slice(1)}`, model: "other:1b", settings: { ...run.settings, seed: 1 } }));
  fakeFetch({ [base]: { body: { ...overview, runs: [...runs, ...repeated], runs_total: 10 } } });
  draw("/agents?task=seed-cost");
  const table = await screen.findByRole("table", { name: "How each pattern did on this task" });
  expect(table).toHaveTextContent("1 of 5 runs of this task (95% interval 0.04 to 0.62)");
  expect(table).toHaveTextContent("1 of 5, the same request repeated: no interval");
  expect(screen.getByText(/^Each 95% interval \(Wilson\) is for this task at these settings, over runs with different seeds/)).toBeVisible();
});

it("shows a saved team run: plan, timeline, judge against the code, and the single agent", async () => {
  fakeFetch({ [base]: { body: overview }, [`${base}/runs/${team.id}`]: { body: team } });
  draw(`/agents/team?run=${team.id}`);
  expect(await screen.findByRole("heading", { name: "The plan" })).toBeVisible();
  expect(screen.getByRole("group", { name: "Timeline of model calls" })).toBeVisible();
  expect(screen.getByRole("heading", { name: "The judge, checked against the code" })).toBeVisible();
  expect(screen.getByRole("heading", { name: "One agent alone, same task" })).toBeVisible();
  const overlap = workerOverlap(team.calls)!;
  expect(overlap.calls).toBe(team.calls.filter(c => c.role.startsWith("worker")).length);
  // In this real run the lab sent three workers together, but Ollama's own working time (prompt_eval_duration +
  // eval_duration) adds up to about the stage's length: it computed them one by one while the others queued.
  expect(overlap.busy).toBeGreaterThan(overlap.span * 1.5);
  expect(overlap.working!).toBeLessThan(overlap.span * 1.1);
  expect(screen.getByText(/these numbers do not show Ollama working on calls at the same time/)).toBeVisible();
  expect(screen.getByRole("link", { name: "Planner, workers and judge" })).toHaveAttribute("aria-current", "page");
});

it("keeps the run named in the address when an earlier batch had already finished", async () => {
  const finished = { group: "g", kind: "pattern", task_id: "seed-cost", pattern: "tool_loop", model: "qwen3:1.7b", state: "complete",
    done: 1, total: 1, run_ids: ["f".repeat(32)], error: null, current: null };
  const calls = fakeFetch({ [base]: { body: { ...overview, active: finished } }, [`${base}/runs/${record.id}`]: { body: record } });
  draw(`/agents?task=seed-cost&run=${record.id}`);
  expect(within(await screen.findByRole("list", { name: "Every step, in order" })).getByText("Passed the check")).toBeVisible();
  expect(calls.mock.calls.some(([url]) => String(url).includes("f".repeat(32)))).toBe(false);
});

it("deletes the saved run that is shown, after a preview, and says what went", async () => {
  const path = `/api/deletions/agent-run/${record.id}`;
  const posted: unknown[] = [];
  fakeFetch({ [base]: { body: { ...overview, runs: [summary(record, true)], runs_total: 1 } },
    [`${base}/runs/${record.id}`]: { body: record },
    [path]: { body: { items: [{ id: record.id, kind: "agents lab run", name: "Agents lab run: pattern tool_loop", path: `agents/runs/${record.id}`,
      files: 5, bytes: 4096, used_by: [] }], files: 5, bytes: 4096, used_by: [], working: null, token: "1.abc", finished: [] } },
    [`POST ${path}`]: init => { posted.push(JSON.parse(String(init?.body))); return { body: { deleted: [], files: 5, bytes: 4096 } }; } });
  draw(`/agents?task=seed-cost&run=${record.id}`);
  fireEvent.click(await screen.findByRole("button", { name: "Delete this run" }));
  const panel = await screen.findByRole("region", { name: "Delete this saved run?" });
  expect(within(panel).getByText(`agents/runs/${record.id}`)).toBeVisible();
  expectEveryControlExplained();
  fireEvent.click(within(panel).getByRole("button", { name: "Delete what is listed" }));
  await waitFor(() => expect(posted).toEqual([{ token: "1.abc" }]));
  expect(await screen.findByText("No run chosen")).toBeVisible();
  await waitFor(() => expect(screen.getByText(/^Deleted Agents lab run: pattern tool_loop/)).toHaveFocus());
});

it("does not offer to delete a run while its batch is going", async () => {
  const path = `/api/deletions/agent-run/${record.id}`;
  fakeFetch({ [base]: { body: { ...overview, runs: [summary(record, true)], runs_total: 1 } },
    [`${base}/runs/${record.id}`]: { body: record },
    [path]: { body: { items: [{ id: record.id, name: "Agents lab run", path: `agents/runs/${record.id}`, files: 5, bytes: 4096, used_by: [] }],
      files: 5, bytes: 4096, used_by: [], working: "The batch this run belongs to is still going", token: "1.abc", finished: [] } } });
  draw(`/agents?task=seed-cost&run=${record.id}`);
  fireEvent.click(await screen.findByRole("button", { name: "Delete this run" }));
  const panel = await screen.findByRole("region", { name: "Delete this saved run?" });
  expect(within(panel).getByRole("button", { name: "Delete what is listed" })).toBeDisabled();
  expect(within(panel).getByText(/The batch this run belongs to is still going, so this cannot be deleted now/)).toBeVisible();
});

it("shows a pattern run a stopped lab left running as recorded: the call that was out not known, the end in words, and polls no more", async () => {
  // patternFixture.json's read while call 2 was out, as the server serves it once no lab is running it (lab-59e).
  const left = { ...(patternFixture.live[1] as unknown as RunRecord), left_running: true };
  const calls = fakeFetch({ [base]: { body: { ...overview, runs: [{ ...summary(left, false), passed: null, totals: null, left_running: true }], runs_total: 1 } },
    [`${base}/runs/${left.id}`]: { body: left } });
  draw(`/agents?task=${left.task.id}&run=${left.id}`);
  const flow = (await screen.findByRole("group", { name: /^The steps of this run: / })).closest("figure")!;
  expect(flow).not.toHaveTextContent("read again while it runs");
  expect(within(flow).getByRole("button", { name: /^Model call\. Call 2, agent\. Stopped\. Outcome not known: the lab stopped before its reply was saved\./ })).toBeInTheDocument();
  expect(within(flow).getByRole("button", { name: /^End\. Left running when the lab stopped\. Stopped\./ })).toBeInTheDocument();
  const list = screen.getByRole("list", { name: "Every step, in order" });
  const end = list.lastElementChild as HTMLElement;
  expect(end).toHaveTextContent(/^End Left running when the lab stopped/);
  expect(end).not.toHaveTextContent("End running");
  expect(within(end).getByText(/The lab stopped while this run was going/)).toBeVisible();
  expect(end).toHaveTextContent("Call 2 was sent and its reply was never saved, so its outcome is not known.");
  const table = screen.getByRole("table", { name: /^Newest first/ });
  expect(within(table).getByText("Left running when the lab stopped")).toBeVisible();
  expect(within(table).queryByText("running")).toBeNull();
  // A run no one is running is read once, not polled.
  await new Promise(resolve => setTimeout(resolve, 1000));
  expect(calls.mock.calls.filter(([url]) => String(url).endsWith(`/runs/${left.id}`))).toHaveLength(1);
});
