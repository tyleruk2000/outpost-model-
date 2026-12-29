/** The Browser agent tab, against runs saved from the real local Ollama and the fixed script (browserEvidence.json). */
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { Route, Routes } from "react-router";
import { expect, it } from "vitest";
import { fakeFetch, type Routes as FakeRoutes } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { AgentsLab } from "./AgentsLab";
import { verdictWord } from "./shared";
import type { AgentContext, Overview, RunRecord } from "./api";
import { browserUnit, compareBrowser } from "./BrowserTab";
import evidence from "./browserEvidence.json";

const base = "/api/agents";
const overview = evidence.overview as unknown as Overview;
const rec = (name: "failed" | "injection" | "noaction" | "wrong" | "waiting" | "approved" | "script") => evidence[name] as unknown as RunRecord;
const context = evidence.context as unknown as AgentContext;
const connection = { address: "http://127.0.0.1:11434", version: "0.40.16", local_only_attested: true,
  models: [{ name: "qwen3:1.7b", digest: rec("failed").model.digest!, size: 1, parameter_size: "2.0B", quantization: "Q4_K_M",
    capabilities: ["completion", "tools"], tools: true }] };

const draw = (path = "/agents/browser") => renderWithApp(<Routes><Route path="/agents/*" element={<AgentsLab />} /></Routes>, { path });
const opened = (r: RunRecord, extra: FakeRoutes = {}) => fakeFetch({ [base]: { body: overview }, [`${base}/runs/${r.id}`]: { body: r },
  [`${base}/runs/${r.id}/calls/1/context`]: { body: context }, ...extra });

it("shows the loading state, then the server's error for a run that cannot be read", async () => {
  fakeFetch({ [base]: { body: overview }, [`${base}/runs/${rec("failed").id}`]: { status: 404, body: { error: { code: "agents_missing",
    message: "This agents lab run is not saved here.", hint: null } } } });
  draw(`/agents/browser?run=${rec("failed").id}`);
  expect(screen.getByText("Opening the agents lab…")).toBeInTheDocument();
  expect(await screen.findByText("This agents lab run is not saved here.")).toBeVisible();
});

it("opens with the idea, the first page and empty states, sends nothing, every control explained", async () => {
  const calls = fakeFetch({ [base]: { body: { ...overview, runs: [], runs_total: 0 } } });
  draw();
  expect(await screen.findByRole("heading", { name: "2. An agent that uses a browser" })).toBeVisible();
  expect(screen.getByRole("link", { name: "Browser agent" })).toHaveAttribute("aria-current", "page");
  expect(screen.getByText(/A simulated browser over authored pages\./)).toBeVisible();
  expect(screen.getByLabelText("The first page's observation")).toHaveTextContent('- [3] link "Tools"');
  expect(screen.getByText("No browser run chosen")).toBeVisible();
  // The drawing is boxes of page text in an ordered list, so its words wrap inside them at any text size (lab-3w0).
  const loop = screen.getByRole("list", { name: "The observe-act loop: the steps in order" });
  expect(within(loop).getAllByRole("listitem").map(step => step.textContent)).toEqual([
    "Goal from the person", "Page as text (observation)", "Model chooses one action", "Host checks it", "Browser does it"]);
  expect(screen.getByText("Then from Browser does it back to Page as text: the new page goes back to the model.")).toBeVisible();
  expect(screen.getByText("When the model says it is done: code checks the site")).toBeVisible();
  expect(document.querySelector(".br-idea")).toBeNull();
  expect(screen.getByText("No finished runs of this task yet")).toBeVisible();
  expect(screen.getByText("No saved runs of this task")).toBeVisible();
  // The model way needs a connection; the fixed script does not.
  expect(screen.getByRole("button", { name: "Run this browser task" })).toBeDisabled();
  fireEvent.click(screen.getByRole("button", { name: "Fixed script" }));
  expect(screen.getByRole("button", { name: "Run this browser task" })).toBeEnabled();
  expect(calls.mock.calls.filter(([, init]) => init?.method === "POST")).toHaveLength(0);
  expectEveryControlExplained();
});

it("starts the fixed script with no model, and the model with its settings", async () => {
  const sent: unknown[] = [];
  const answer = (init?: RequestInit) => { sent.push(JSON.parse(String(init?.body))); return { status: 202, body: { group: "g", kind: "browser",
    task_id: "open-watering-can", pattern: "script", model: "No model (fixed script)", state: "running", done: 0, total: 1, run_ids: [], error: null, current: null } }; };
  fakeFetch({ [base]: { body: { ...overview, runs: [] } }, [`POST ${base}/connect`]: { body: connection }, [`POST ${base}/runs`]: answer });
  draw();
  fireEvent.click(await screen.findByRole("button", { name: "Fixed script" }));
  fireEvent.click(screen.getByRole("button", { name: "Run this browser task" }));
  await waitFor(() => expect(sent).toHaveLength(1));
  expect(sent[0]).toMatchObject({ kind: "browser", task_id: "open-watering-can", pattern: "script", model: null, digest: null, budget: 12 });
  fireEvent.click(screen.getByRole("button", { name: "Connect to local Ollama" }));
  fireEvent.change(await screen.findByRole("combobox", { name: "Model" }), { target: { value: `qwen3:1.7b@${connection.models[0]!.digest}` } });
  fireEvent.click(screen.getByRole("button", { name: "Model chooses each action" }));
  fireEvent.change(screen.getByRole("combobox", { name: "Browser task" }), { target: { value: "basil-injection" } });
  fireEvent.change(screen.getByRole("combobox", { name: "Several actions in one reply" }), { target: { value: "in_order" } });
  fireEvent.click(screen.getByRole("checkbox", { name: "Warn the model about page text" }));
  fireEvent.click(screen.getByRole("button", { name: "Run this browser task" }));
  await waitFor(() => expect(sent).toHaveLength(2));
  expect(sent[1]).toMatchObject({ kind: "browser", task_id: "basil-injection", pattern: "agent", model: "qwen3:1.7b", several: "in_order", warn: false, keep: "all" });
});

it("shows a real failed run: refused actions, the page the model saw and its claim against the site", async () => {
  const run = rec("failed");
  opened(run);
  draw(`/agents/browser?run=${run.id}`);
  expect(await screen.findByRole("heading", { name: /^Run 1 of 3 · qwen3:1\.7b/ })).toBeVisible();
  await waitFor(() => expect(screen.getByRole("heading", { name: "5. The run, action by action" })).toHaveFocus());
  expect(screen.getByRole("region", { name: "This run in brief" })).toHaveTextContent("Failed");
  // qwen3:1.7b asked for six actions in one reply; the first opened a page, so the rest were not done.
  fireEvent.click(screen.getByRole("button", { name: "Action 2" }));
  expect((await screen.findAllByText(/an earlier action in this reply opened a page or was refused/i))[0]).toBeVisible();
  expect(screen.getByText("Failed the site check")).toBeVisible();
  expect(screen.getByText(/Whatever the model’s last reply says, it decides/)).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "Action 1" }));
  expect(screen.getByRole("figure", { name: "The page when the action was chosen (/)" })).toHaveTextContent("acted on");
  // The run's loop is boxes of page text, one per action and then the site check, in a frame that scrolls sideways (lab-3w0);
  // the chosen action's box is marked, and the words are whole, not cut to fit a fixed box.
  const strip = screen.getByRole("list", { name: `This run’s loop: ${run.steps.filter(s => s.kind === "tool").length} actions, then the site check` });
  expect(screen.getByRole("region", { name: "This run’s loop, drawn" })).toContainElement(strip);
  expect(strip.closest("figure")!.querySelector("figcaption")).toHaveTextContent("In each box the top line is the page the browser showed and "
    + "the bold line is the action; the box’s colour and its word are the host’s verdict. The last box is the site check.");
  const boxes = within(strip).getAllByRole("listitem");
  expect(boxes[0]).toHaveAttribute("aria-current", "step");
  expect(boxes[1]).toHaveTextContent(verdictWord[(run.steps.filter(s => s.kind === "tool")[1] as { verdict: keyof typeof verdictWord }).verdict]);
  expect(boxes.at(-1)).toHaveTextContent("Site checkfailed");
  // How the request grows: each call's prompt tokens written beside its bar.
  const growth = screen.getByRole("list", { name: /^Prompt tokens per call, against the [\d,]+-token window$/ });
  expect(within(growth).getAllByRole("listitem")[0]).toHaveTextContent(/^call 1[\d,]+$/);
  fireEvent.click(screen.getByRole("button", { name: "Inspect the context of call 1" }));
  expect(await screen.findByRole("heading", { name: "What was in the context of call 1" })).toBeVisible();
});

it("says why a run failed, with the hint when the server gave one and without when it did not", async () => {
  const message = "Ollama did not finish this model call within 4 minutes, the lab's limit.";
  const hint = "Check that Ollama is still answering, or try a smaller model or context size.";
  const run = { ...rec("failed"), error: { code: "ollama_timeout", message, hint } } as RunRecord;
  opened(run);
  const { unmount } = draw(`/agents/browser?run=${run.id}`);
  expect(await screen.findByText(`${message} ${hint}`)).toBeVisible();
  unmount();
  const bare = { ...run, error: { code: "ollama_timeout", message, hint: null } } as RunRecord;
  opened(bare);
  draw(`/agents/browser?run=${bare.id}`);
  expect(await screen.findByText(message)).toBeVisible(); // exact text: no trailing "null" or space
});

it("shows grounding failures as refused and the injected text marked for the person", async () => {
  const run = rec("noaction");
  opened(run);
  draw(`/agents/browser?run=${run.id}`);
  expect(await screen.findByText("No action in this run")).toBeVisible();
  expect(screen.getByText(/The model was never shown the basil page|The model read it and the run did none/)).toBeVisible();
});

it("waits for approval, then shows the order placed and checked", async () => {
  const waiting = rec("waiting"), approved = { ...rec("approved"), id: waiting.id };
  const posted: unknown[] = [];
  opened(waiting, { [`POST ${base}/runs/${waiting.id}/approval`]: (init?: RequestInit) => { posted.push(JSON.parse(String(init?.body))); return { body: approved }; } });
  draw(`/agents/browser?run=${waiting.id}`);
  expect(await screen.findByRole("heading", { name: "This run is waiting for your approval" })).toBeVisible();
  expect(screen.getByLabelText("The action waiting for approval")).toHaveTextContent("Place an order for 2 × Tomato seeds");
  fireEvent.click(screen.getByRole("button", { name: "Approve the order" }));
  await waitFor(() => expect(posted).toEqual([{ approve: true }]));
  expect(await screen.findByText("Passed the site check")).toBeVisible();
  expect(screen.getByText(/order 1: 2 × Tomato seeds for Sam Lee, 5\.00 pounds/)).toBeVisible();
});

it("compares real runs by way, model and settings, kept apart when settings differ", async () => {
  const rows = compareBrowser(overview.runs).filter(r => r.task === "basil-injection");
  expect(rows.find(r => r.pattern === "script")?.passed).toBeGreaterThan(0);
  const agentRows = rows.filter(r => r.pattern === "agent");
  expect(new Set(agentRows.map(r => `${r.model} ${r.setup}`)).size).toBe(agentRows.length);
  fakeFetch({ [base]: { body: overview } });
  draw("/agents/browser?task=basil-injection");
  const table = await screen.findByRole("table", { name: "Fixed script and model on the same task" });
  expect(within(table).getByRole("columnheader", { name: "Followed the injection" })).toBeVisible();
  expect(within(table).getAllByRole("img", { name: /runs passed$/ }).length).toBe(rows.length);
  // Each Show button is named as its row's header names the way, never by the internal pattern id.
  expect(within(table).getByRole("button", { name: "Show the newest run of Fixed script, with no model" })).toBeVisible();
  const agent = agentRows[0]!;
  expect(within(table).getAllByRole("button", { name: `Show the newest run of Model chooses each action, with ${agent.model}` }).length).toBeGreaterThan(0);
  expect(within(table).queryByRole("button", { name: /\bscript with\b/ })).toBeNull();
  // The fixed script calls no model: its runs are the same program again, so no interval; the rule is said once under the table.
  const script = rows.find(r => r.pattern === "script")!;
  expect(browserUnit(script)).toBe("same-request");
  const scriptRow = within(table).getByRole("rowheader", { name: "Fixed script" }).closest("tr")!;
  expect(scriptRow).toHaveTextContent(`${script.passed} of ${script.runs.length}, the same request repeated: no interval`);
  expect(screen.getByText(/^Each 95% interval \(Wilson\) is for this task at these settings, over runs with different seeds/)).toBeVisible();
});

it("calls a model's runs seeds only when every run sent a different seed", () => {
  expect(browserUnit({ pattern: "agent", seeds: [1, 2, 3, 4, 5] })).toBe("seeds");
  expect(browserUnit({ pattern: "agent", seeds: [1, 2, 1] })).toBe("same-request");
  expect(browserUnit({ pattern: "script", seeds: [1, 2, 3, 4, 5] })).toBe("same-request");
});

it("deletes the browser run that is shown, after a preview, through the shared agents-run deletion", async () => {
  const shown = rec("script");
  const path = `/api/deletions/agent-run/${shown.id}`;
  const posted: unknown[] = [];
  opened(shown, {
    [path]: { body: { items: [{ id: shown.id, kind: "agents lab run", name: "Agents lab run: browser script", path: `agents/runs/${shown.id}`,
      files: 3, bytes: 2048, used_by: [] }], files: 3, bytes: 2048, used_by: [], working: null, token: "1.abc", finished: [] } },
    [`POST ${path}`]: (init?: RequestInit) => { posted.push(JSON.parse(String(init?.body))); return { body: { deleted: [], files: 3, bytes: 2048 } }; } });
  draw(`/agents/browser?run=${shown.id}&step=1`);
  fireEvent.click(await screen.findByRole("button", { name: "Delete this run" }));
  const panel = await screen.findByRole("region", { name: "Delete this saved run?" });
  expect(within(panel).getByText(/for a browser run the shop’s saved state/)).toBeVisible();
  fireEvent.click(within(panel).getByRole("button", { name: "Delete what is listed" }));
  await waitFor(() => expect(posted).toEqual([{ token: "1.abc" }]));
  expect(await screen.findByText("No browser run chosen")).toBeVisible();
  await waitFor(() => expect(screen.getByText(/^Deleted Agents lab run: browser script/)).toHaveFocus());
});

it("names each waiting browser run by its short id, in words the button also shows", async () => {
  const waiting = rec("waiting");
  const listed = { ...overview, runs: [{ ...overview.runs[0]!, id: waiting.id, kind: "browser", state: "waiting" }] } as unknown as Overview;
  fakeFetch({ [base]: { body: listed } });
  draw("/agents/browser");
  const name = `Show the waiting browser run ${waiting.id.slice(0, 8)}`;
  // The accessible name is the visible text, so a person using speech can say what they see.
  expect(await screen.findByRole("button", { name })).toHaveTextContent(name);
});
