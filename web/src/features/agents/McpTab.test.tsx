/**
 * The MCP and code mode tab (lab-lsz.7 phase 6), against mcpFixture.json: runs made by the
 * lab's own server routes against the tests' SCRIPTED fake Ollama
 * (server/tests/test_agents_mcp_fixture.py). The fake's token counts (100 read and 10
 * written per call) are not a real model's; nothing here reads a claim from them. A few
 * tests change one field of a fixture record to draw a state the fake cannot reach (said
 * where they do).
 */
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { expect, it } from "vitest";
import { LOCAL_ONLY_BLOCKED } from "../../components/OllamaLocalOnly";
import { guideHref } from "../../content/guideSlugs";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch, type Routes as FakeRoutes } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { AgentsLab } from "./AgentsLab";
import type { Overview, RunSummary } from "./api";
import fixture from "./mcpFixture.json";
import flows from "./mcpFlowFixture.json";
import type { McpMethod, McpOverview, McpRecord } from "./mcpApi";
import evidence from "./testEvidence.json";

const base = "/api/agents";
const runs = fixture.runs as unknown as Record<string, McpRecord>;
const mcpOverview = fixture.mcp_overview as unknown as McpOverview;
const overview = { ...(evidence.overview as unknown as Overview), runs: fixture.summaries, runs_total: fixture.summaries.length, active: null } as unknown as Overview;
const empty = { ...overview, runs: [], runs_total: 0 } as Overview;
const connection = (attested = true) => ({ address: "http://127.0.0.1:11434", version: "0.40.16", local_only_attested: attested,
  models: [{ name: "qwen3:0.6b", digest: "d".repeat(64), size: 1, parameter_size: "0.6B", quantization: "Q4_K_M", capabilities: ["completion", "tools"], tools: true }] });

/** The tab's routes from the fixture, with the saved runs, their MCP bytes and two contexts. */
function routes(extra: FakeRoutes = {}, over: Partial<Overview> = {}): FakeRoutes {
  const out: FakeRoutes = {
    [base]: { body: { ...overview, ...over } }, [`${base}/mcp`]: { body: mcpOverview }, [`${base}/mcp/compare`]: { body: fixture.compare },
    [`POST ${base}/mcp/list`]: { body: fixture.list },
  };
  for (const [name, record] of Object.entries(runs)) {
    out[`${base}/runs/${record.id}`] = { body: record };
    for (const [n, sides] of Object.entries((fixture.mcp as Record<string, Record<string, { request: string; response: string }>>)[name]!)) {
      out[`${base}/runs/${record.id}/mcp/${n}/request`] = { text: sides.request };
      out[`${base}/runs/${record.id}/mcp/${n}/response`] = { text: sides.response };
    }
  }
  out[`${base}/runs/${runs.code_refused!.id}/calls/3/context`] = { body: fixture.contexts.code_refused_3 };
  return { ...out, ...extra };
}

const draw = (path = "/agents/mcp") => renderWithApp(<Routes><Route path="/agents/*" element={<AgentsLab />} /></Routes>, { path });
const open = (record: McpRecord) => draw(`/agents/mcp?run=${record.id}`);
/** A fixture record with some fields changed by the test, to draw a state the scripted fake cannot reach. */
const changed = (record: McpRecord, patch: (r: McpRecord) => void): McpRecord => { const copy = structuredClone(record); patch(copy); return copy; };
const resultSection = () => screen.getByRole("heading", { name: "6. The run, step by step" }).closest("section")!;
/** The run's list of steps: the flow above it draws some of the same words on its boxes. */
const list = async () => within(await screen.findByRole("list", { name: "Every step, in order" }));

it("shows a loading state while the tab's tasks are read, then an error with a retry", async () => {
  fakeFetch({ [base]: { body: empty }, [`${base}/mcp`]: () => new Promise(() => {}) });
  const first = draw();
  expect(await screen.findByText("Reading the MCP tasks…")).toBeVisible();
  first.unmount();
  let calls = 0;
  fakeFetch({ [base]: { body: empty }, [`${base}/mcp/compare`]: { body: fixture.compare_empty },
    [`${base}/mcp`]: () => (++calls === 1 ? { status: 500, body: { error: { code: "boom", message: "The MCP tasks could not be read.", hint: null } } } : { body: mcpOverview }) });
  draw();
  expect(await screen.findByText("The MCP tasks could not be read.")).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "Try again" }));
  expect(await screen.findByRole("heading", { name: "2. What MCP and code mode are for" })).toBeVisible();
});

it("opens with GET requests only, nothing sent to Ollama, every empty state and every control explained", async () => {
  const calls = fakeFetch(routes({ [`${base}/mcp/compare`]: { body: fixture.compare_empty } }, { runs: [], runs_total: 0 }));
  draw();
  expect(await screen.findByRole("heading", { name: "2. What MCP and code mode are for" })).toBeVisible();
  expect(screen.getByRole("link", { name: "MCP and code mode" })).toHaveAttribute("aria-current", "page");
  expect(screen.getByText("No tools listed yet")).toBeVisible();
  expect(screen.getByText("No MCP run chosen")).toBeVisible();
  await waitFor(() => expect(screen.getAllByText("No MCP runs yet")).toHaveLength(2));
  expect(screen.getByRole("button", { name: "Run this MCP task" })).toBeDisabled();
  expect(screen.getByText("Connect to the local Ollama first (above).")).toBeVisible();
  // The drawing is two rows of boxes of page text, so its words wrap inside them at any text size (lab-3w0), and a table twin.
  const loop = screen.getByRole("list", { name: "Tool calls: one round per request for tools" });
  expect(within(loop).getAllByRole("listitem").map(b => b.querySelector("strong")!.textContent)).toEqual([
    "The records", "MCP server", "MCP client and host", "Request to the model", "The model"]);
  const code = screen.getByRole("list", { name: "Code mode: one program makes the calls" });
  expect(within(code).getAllByRole("listitem").map(b => b.textContent)).toEqual([
    "The records(practice or this lab’s)", "MCP servertools/list, tools/call", "The lab’s interpreterruns the program",
    "Request to the modeltyped interface in it", "The modelwrites one program"]);
  expect(screen.getByText(/the tool result goes into the next request\.$/)).toBeVisible();
  expect(screen.getByText("Then from the model back to the lab’s interpreter: it runs the program the model wrote, each tool call the program "
    + "makes goes through the host to the MCP server, and only what the program printed goes into the next request.")).toBeVisible();
  expect(document.querySelector(".mcp-diagram")).toBeNull();
  expect(screen.getByRole("table", { name: "The same drawing as a table" })).toBeVisible();
  expect(screen.getByText(/a drawing of what the lab’s code does, not measured data/)).toBeVisible();
  await waitFor(() => expect(calls.mock.calls.map(([url]) => String(url))).toContain(`${base}/mcp/compare`));
  expect(calls.mock.calls.filter(([, init]) => (init?.method ?? "GET") !== "GET")).toEqual([]);
  expect(calls.mock.calls.map(([url]) => String(url)).filter(url => url.includes("connect") || url.includes("/runs"))).toEqual([]);
  expectEveryControlExplained();
});

it("links to its guide, which follows a real run and says what the real runs on this Mac did", async () => {
  fakeFetch(routes({ [`${base}/mcp/compare`]: { body: fixture.compare_empty } }, { runs: [], runs_total: 0 }));
  draw();
  const purpose = (await screen.findByRole("heading", { name: "2. What MCP and code mode are for" })).closest("section")!;
  expect(within(purpose).getByRole("link", { name: "Agents and MCP" })).toHaveAttribute("href", guideHref("docs/concepts/agents-and-mcp.md"));
});

it("keeps this lab's records disabled with the reason and a link to Settings while the switch is off", async () => {
  fakeFetch(routes());
  draw();
  const lab = await screen.findByRole("button", { name: "This lab’s records" });
  expect(lab).toBeDisabled();
  expect(screen.getByRole("button", { name: "Practice records" })).toHaveAttribute("aria-pressed", "true");
  const server = screen.getByRole("heading", { name: "3. Choose the server" }).closest("section")!;
  expect(within(server).getByText(/This lab’s records can be used only while it is on\./)).toBeVisible();
  expect(within(server).getByRole("link", { name: "MCP server for other programs" })).toHaveAttribute("href", "/settings");
  expect(within(server).getByText(/These are\s+not your runs\./)).toBeVisible();
});

it("offers this lab's records while the switch is on and says what they expose and where the answers go, no more surely than the lab knows", async () => {
  const sent: unknown[] = [];
  fakeFetch(routes({ [`${base}/mcp`]: { body: fixture.mcp_overview_lab_on },
    [`POST ${base}/mcp/list`]: init => { sent.push(JSON.parse(String(init?.body))); return { body: { ...fixture.list, source: "lab" } }; } }));
  draw();
  const lab = await screen.findByRole("button", { name: "This lab’s records" });
  expect(lab).toBeEnabled();
  await userEvent.click(lab);
  expect(lab).toHaveAttribute("aria-pressed", "true");
  // The lab talks only to a loopback Ollama but cannot see whether it passes a prompt on (as OllamaLocalOnly says).
  expect(screen.queryByText(/Nothing leaves this computer/)).toBeNull();
  expect(screen.getByText(/the Ollama at the lab’s loopback address/)).toBeVisible();
  expect(screen.getByText(/it cannot see whether that Ollama passes a prompt on/)).toBeVisible();
  expect(screen.getByText(/never their text, file paths, source addresses or generated samples/)).toBeVisible();
  expect(sent).toEqual([]);  // choosing sends nothing
  await userEvent.click(screen.getByRole("button", { name: "List the tools" }));
  await waitFor(() => expect(sent).toEqual([{ source: "lab" }]));
});

it("lists the tools: the exact bytes both ways, four tools, and what each becomes for each method", async () => {
  const calls = fakeFetch(routes());
  draw();
  await userEvent.click(await screen.findByRole("button", { name: "List the tools" }));
  expect(await screen.findByLabelText("Request of tools/list, exact bytes")).toHaveTextContent(fixture.list.request);
  expect(screen.getByLabelText("Reply of tools/list, exact bytes").textContent).toBe(fixture.list.response);
  expect(screen.getByText(new RegExp(`^Request: ${fixture.list.request_bytes}\\b`))).toBeVisible();
  const tools = screen.getByRole("table", { name: /^The tools as the server listed them/ });
  expect(within(tools).getAllByRole("row").slice(1).map(row => within(row).getAllByRole("rowheader")[0]!.textContent))
    .toEqual(["list_runs", "get_run", "list_datasets", "get_dataset"]);
  // The specification's words, checked character for character on its page on 26 December 2026 (mcpSources.ts).
  expect(screen.getByText(/“For trust & safety and security, clients MUST consider tool annotations to be untrusted unless they come from trusted servers\.”/))
    .toHaveTextContent(/read 26 December 2026/);
  // Where each field goes: inputSchema becomes parameters; title, annotations and outputSchema are not sent by the tool loop.
  const fields = screen.getByRole("table", { name: "Where each field of a listed tool goes" });
  expect(within(within(fields).getByRole("rowheader", { name: "inputSchema" }).closest("tr")!).getByText("function.parameters, unchanged")).toBeVisible();
  for (const dropped of ["title", "outputSchema", "annotations"]) {
    expect(within(within(fields).getByRole("rowheader", { name: dropped }).closest("tr")!).getByText("Not sent")).toBeVisible();
  }
  // The chosen tool three ways, by keyboard.
  const getRun = screen.getByRole("button", { name: "get_run" });
  getRun.focus();
  await userEvent.keyboard("{Enter}");
  expect(getRun).toHaveAttribute("aria-pressed", "true");
  expect(screen.getByLabelText("The code-mode signature of get_run").textContent).toMatch(/^def get_run\(run_id: str\) -> dict:/);
  expect(JSON.parse(screen.getByLabelText("The Ollama tools entry of get_run").textContent!)).toEqual(fixture.list.ollama_tools[1]);
  expect(screen.getByLabelText("The whole typed interface").textContent).toBe(fixture.list.interface);
  expect(calls.mock.calls.filter(([, init]) => init?.method === "POST").map(([url]) => String(url))).toEqual([`${base}/mcp/list`]);
});

it("says so when the server lists no tools, and shows a refused listing as an error", async () => {
  fakeFetch(routes({ [`POST ${base}/mcp/list`]: { body: { ...fixture.list, tools: [], ollama_tools: [], interface: null } } }));
  const view = draw();
  await userEvent.click(await screen.findByRole("button", { name: "List the tools" }));
  expect(await screen.findByText("The server listed no tools")).toBeVisible();
  view.unmount();
  fakeFetch(routes({ [`POST ${base}/mcp/list`]: { status: 403, body: { error: { code: "agents_mcp_off",
    message: "This lab's records are served only while the lab's MCP server is switched on.", hint: "Switch it on in Settings, or choose the practice records." } } } }));
  draw();
  await userEvent.click(await screen.findByRole("button", { name: "List the tools" }));
  expect(await screen.findByText("This lab's records are served only while the lab's MCP server is switched on.")).toBeVisible();
});

it("starts with one run by one method, and a batch of both methods says beforehand how many runs and model calls at most", async () => {
  const sent: unknown[] = [];
  fakeFetch(routes({ [`POST ${base}/connect`]: { body: connection() },
    [`POST ${base}/runs`]: init => { sent.push(JSON.parse(String(init?.body))); return { status: 202, body: { group: "g", kind: "mcp", task_id: "best-run",
      pattern: "both", model: "qwen3:0.6b", state: "running", done: 0, total: 2, run_ids: [], error: null, current: null } }; } }));
  draw();
  await userEvent.click(await screen.findByRole("button", { name: "Connect to local Ollama" }));
  fireEvent.change(await screen.findByRole("combobox", { name: "Model" }), { target: { value: `qwen3:0.6b@${"d".repeat(64)}` } });
  fireEvent.change(screen.getByRole("combobox", { name: "MCP task" }), { target: { value: "best-run" } });
  // The cheapest thing to press is the default: one run by tool calls.
  expect(screen.getByRole("button", { name: "Tool calls" })).toHaveAttribute("aria-pressed", "true");
  expect(screen.getByRole("spinbutton", { name: "Repeats" })).toHaveValue(1);
  const sends = screen.getByText(/^Pressing Run checks the model/);
  expect(sends).toHaveTextContent("makes 1 run: at most 6 model calls in all");
  await userEvent.click(screen.getByRole("button", { name: "Both" }));
  fireEvent.change(screen.getByRole("spinbutton", { name: "Repeats" }), { target: { value: "3" } });
  expect(sends).toHaveTextContent("makes 6 runs (3 by each method), one after another: at most 36 model calls in all");
  fireEvent.change(screen.getByRole("spinbutton", { name: "Repeats" }), { target: { value: "1" } });
  expect(sends).toHaveTextContent("makes 2 runs (1 by each method)");
  expect(sends).toHaveTextContent("up to 6 model calls to qwen3:0.6b");
  expect(screen.getByRole("button", { name: "Run this MCP task" })).toHaveAccessibleDescription(/Pressing Run checks the model/);
  await userEvent.click(screen.getByRole("button", { name: "Run this MCP task" }));
  await waitFor(() => expect(sent).toEqual([{ kind: "mcp", task_id: "best-run", pattern: "both", model: "qwen3:0.6b", digest: "d".repeat(64),
    repeats: 1, num_ctx: 4096, budget: 6, overflow: "refuse", source: "practice" }]));
});

it("refuses to run until local-only Ollama is attested, with the same words as the other tabs", async () => {
  fakeFetch(routes({ [`POST ${base}/connect`]: { body: connection(false) } }));
  draw();
  await userEvent.click(await screen.findByRole("button", { name: "Connect to local Ollama" }));
  fireEvent.change(await screen.findByRole("combobox", { name: "Model" }), { target: { value: `qwen3:0.6b@${"d".repeat(64)}` } });
  expect(screen.getByText(LOCAL_ONLY_BLOCKED)).toBeVisible();
  expect(screen.getByRole("button", { name: "Run this MCP task" })).toBeDisabled();
});

it("says Ollama is not running when Connect fails", async () => {
  fakeFetch(routes({ [`POST ${base}/connect`]: { status: 502, body: { error: { code: "ollama_connection",
    message: "Ollama is not answering at http://127.0.0.1:11434.", hint: "Start Ollama on this computer, then try again." } } } }));
  draw();
  await userEvent.click(await screen.findByRole("button", { name: "Connect to local Ollama" }));
  expect(await screen.findByText("Ollama is not answering at http://127.0.0.1:11434.")).toBeVisible();
  expect(screen.getByRole("button", { name: "Run this MCP task" })).toBeDisabled();
});

it("says the lab is busy when an agent that sleeps is awake, and does not show it as this tab's run", async () => {
  const actor = { group: "w", kind: "actor", task_id: "actor", pattern: "actor_turn", model: "qwen3:1.7b", state: "running", done: 0, total: 1,
    run_ids: ["x"], error: null, current: "x", actor: "greenhouse-keeper", live: { calls: 1, steps: [] } };
  fakeFetch(routes({}, { active: actor as unknown as Overview["active"] }));
  draw();
  expect(await screen.findByText(/The Agents lab is busy: the agent that sleeps “greenhouse-keeper” is awake\./)).toBeVisible();
  expect(screen.getByRole("button", { name: "Run this MCP task" })).toBeDisabled();
  expect(screen.queryByRole("button", { name: "Stop the runs" })).toBeNull();
  expect(screen.queryByText(/run 1 of 1/)).toBeNull();
});

it("shows this tab's batch going with Stop, announces its start once, and keeps focus on Stop across polls", async () => {
  const active = { group: "g", kind: "mcp", task_id: "best-run", pattern: "code_mode", model: "qwen3:0.6b", state: "running", done: 0, total: 3,
    run_ids: ["r1"], error: null, current: "r1", live: { calls: 1, steps: [{ kind: "model_call", call: 1, role: "agent" },
      { kind: "program", call: 1, round: 1, state: "running" }] } };
  const stops: string[] = [];
  fakeFetch(routes({ [`DELETE ${base}/active`]: () => { stops.push("stop"); return { body: { active: { ...active, state: "stopping" } } }; } },
    { active: active as unknown as Overview["active"] }));
  draw();
  const stop = await screen.findByRole("button", { name: "Stop the runs" });
  expect(screen.getByText(/run 1 of 3/)).toBeVisible();
  expect(screen.getByText("Program: running in the lab’s interpreter")).toBeVisible();
  const status = screen.getAllByRole("status").find(el => el.textContent === "MCP runs started.");
  expect(status).toBeDefined();
  stop.focus();
  await new Promise(resolve => setTimeout(resolve, 800)); // one poll of the overview
  expect(screen.getByRole("button", { name: "Stop the runs" })).toHaveFocus();
  await userEvent.keyboard("{Enter}");
  await waitFor(() => expect(stops).toEqual(["stop"]));
});

it("shows a saved code-mode run: the program with line numbers, its five calls in order, what it printed and what went back", async () => {
  const record = runs.code_best!;
  fakeFetch(routes());
  open(record);
  const program = await screen.findByRole("region", { name: "The program of round 1, 8 lines" });
  expect(within(program).getAllByRole("listitem")).toHaveLength(8);
  expect(within(program).getAllByRole("listitem")[0]).toHaveTextContent(/^1ds = \[d for d in list_datasets\(\)/);
  expect(screen.getByText("Ran to the end")).toHaveClass("ag-verdict--ok");
  expect(screen.getByLabelText("What program 1 printed").textContent).toBe("('run-a', 2.31)\n");
  expect(screen.getByLabelText("Sent to the model after program 1").textContent).toBe("Program output:\n('run-a', 2.31)\n");
  const calls = screen.getAllByText("The program calls a tool");
  expect(calls).toHaveLength(5);
  expect(calls.map(tag => tag.parentElement!.querySelector("code")!.textContent)).toEqual(['list_datasets({})', 'list_runs({})',
    'get_run({"run_id":"ds-garden"})'.replace("ds-garden", "run-c"), 'get_run({"run_id":"run-b"})', 'get_run({"run_id":"run-a"})']);
  expect(screen.getByText(/Before sending, the host checked that list_datasets is a tool this server listed in this run/)).toBeVisible();
  // The tools/list exchange's exact bytes, read from the run's folder when opened.
  fireEvent.click(screen.getByText(/^MCP exchange 1:/));
  expect(await screen.findByLabelText("Reply of MCP exchange 1, exact bytes")).toHaveTextContent('"name":"model-lab-practice"');
  expect(screen.getByRole("link", { name: "request" })).toHaveAttribute("href", `${base}/runs/${record.id}/mcp/1/request`);
  // Counted by the lab; tokens are Ollama's counts (here the scripted fake's).
  expect(screen.getByText(/2 model calls and 5 MCP tool calls \(counted by the lab\)/)).toBeVisible();
});

it("shows a refused program where it happened, in the interpreter's own words, then the program that ran", async () => {
  const record = runs.code_refused!;
  fakeFetch(routes());
  open(record);
  const refused = (record.steps.find(s => s.kind === "program") as { message: string }).message;
  expect(await screen.findByLabelText("How program 1 ended")).toHaveTextContent(refused);
  expect(refused).toMatch(/^line 1: `import` is outside the lab's interpreter\./);
  expect(screen.getByText("← line 1: the interpreter stopped here")).toBeVisible();
  expect((await list()).getByText("Refused before it ran")).toHaveClass("ag-verdict--danger");
  expect(screen.getByText("None: a refused program does not run, so it calls nothing.")).toBeVisible();
  expect(screen.getByLabelText("Sent to the model after program 1").textContent).toBe(`The program was refused: ${refused}`);
  expect(screen.getByRole("region", { name: "The program of round 2, 8 lines" })).toBeVisible();
});

it("shows a program of functions alone as not run, apart from a refusal, with what the model was told", async () => {
  const record = runs.code_not_called!;
  fakeFetch(routes());
  open(record);
  const message = (record.steps.find(s => s.kind === "program") as { message: string }).message;
  expect(message).toMatch(/^the program defines `main\(\)` but never calls it, so nothing ran and nothing was printed\./);
  expect(await screen.findByLabelText("How program 1 ended")).toHaveTextContent(message);
  expect((await list()).getByText("Not run: its functions were never called")).toHaveClass("ag-verdict--danger");
  expect(screen.queryByText("Refused before it ran")).toBeNull();
  // Not run, so no line is marked as where the interpreter stopped, and nothing is said about what it printed.
  expect(screen.queryByText(/the interpreter stopped here/)).toBeNull();
  expect(screen.queryByLabelText("What program 1 printed")).toBeNull();
  expect(screen.getByText("None: the program only defined functions and called none of them, so it was not run.")).toBeVisible();
  expect(screen.getByLabelText("Sent to the model after program 1").textContent).toBe(`The program's functions were never called: ${message}`);
  expect(screen.getByLabelText("What program 2 printed")).toHaveTextContent("0.4");
});

it("opens the context of a code-mode call with the typed interface in its system message", async () => {
  fakeFetch(routes());
  open(runs.code_refused!);
  await userEvent.click(await screen.findByRole("button", { name: "Inspect the context of call 3" }));
  expect(await screen.findByRole("heading", { name: "What was in the context of call 3" })).toBeVisible();
  expect(screen.getByText(/In code mode the system message holds the rules, the interpreter’s subset and the typed/)).toBeVisible();
  expect(await screen.findByRole("button", { name: "Instructions, the interpreter's subset and the typed interface" })).toBeVisible();
});

it("shows each way a program can end as it happened: no program, a limit, a tool's failure, Stop", async () => {
  fakeFetch(routes());
  let view = open(runs.code_no_program!);
  expect(await screen.findByText("No program in the reply")).toBeVisible();
  expect(screen.getByText(/the run ended: the lab’s interpreter ran nothing/)).toBeVisible();
  expect(screen.getAllByText(/Answered without a program/).length).toBeGreaterThan(0);
  view.unmount();
  view = open(runs.code_limit!);
  expect(await (await list()).findByText("Stopped at a limit (steps)")).toBeVisible();
  expect(screen.getByLabelText("How program 1 ended")).toHaveTextContent(/20,000 steps/);
  view.unmount();
  view = open(runs.code_error!);
  expect(await screen.findByText("Failed while running")).toBeVisible();
  expect(screen.getByLabelText("How program 1 ended").textContent).toBe(
    "line 1: the tool get_run failed: No run has that id, or it could not be read. Use list_runs to see the ids.");
  expect((await list()).getByText("Ran, the MCP server reported an error")).toHaveClass("ag-verdict--warn");
  // The failure's words do reach the model, as how the program ended.
  expect(screen.getByText(/The program got the tool’s failure, in the words above, and the program ended there\./)).toBeVisible();
  expect(screen.getByLabelText("Sent to the model after program 1")).toHaveTextContent("the tool get_run failed: No run has that id");
  view.unmount();
  open(runs.code_stopped!);
  expect(await screen.findByText("Stopped: Stop was pressed")).toBeVisible();
  expect(screen.getByText("Nothing: Stop was pressed, so no further message was sent.")).toBeVisible();
  expect(resultSection().querySelector(".state--loading")).toBeNull();
});

it("draws a crash, a call left running after Stop, and a program step left running in a failed run without a spinner", async () => {
  // Changed by the test: the scripted fake cannot crash the child or leave a call running.
  const crashed = changed(runs.code_limit!, r => { const p = r.steps.find(s => s.kind === "program") as { state: string; message: string; limit: string | null; line: number | null };
    p.state = "crashed"; p.limit = null; p.line = null;
    p.message = "The program's process ended without saying how the program ended."; });
  const unfinished = changed(runs.code_stopped!, r => { (r.steps.find(s => s.kind === "program") as { unfinished_calls: number }).unfinished_calls = 1; });
  // As service.py leaves a run whose handler raised mid-program: the step as pattern.py first wrote it, nothing after it,
  // no answer, check or totals, and service._error's words.
  const failed = changed(runs.code_best!, r => {
    r.state = "failed"; r.ended = null; r.ended_detail = null; r.check = null; r.answer = null; delete r.totals;
    r.error = { code: "agents_failed", message: "The agent run could not finish.", hint: "Try again." };
    const at = r.steps.findIndex(s => s.kind === "program");
    const p = r.steps[at] as unknown as Record<string, unknown>;
    r.steps[at] = { kind: "program", call: p.call, round: p.round, state: "running", source: p.source, blocks: p.blocks, unclosed: p.unclosed } as never;
    r.steps = r.steps.slice(0, at + 1).concat(r.steps.slice(at + 1).filter(s => s.kind === "tool"));
    r.calls = r.calls.filter(c => c.n <= (p.call as number)); });
  fakeFetch(routes({ [`${base}/runs/${crashed.id}`]: { body: crashed }, [`${base}/runs/${unfinished.id}`]: { body: unfinished },
    [`${base}/runs/${failed.id}`]: { body: failed } }));
  let view = open(crashed);
  expect(await (await list()).findByText("The program’s process failed")).toHaveClass("ag-verdict--danger");
  view.unmount();
  view = open(unfinished);
  expect(await screen.findByText(/One tool call was still\s+running when the lab stopped waiting for it \(up to 30 seconds\)/)).toBeVisible();
  view.unmount();
  open(failed);
  expect(await (await list()).findByText("Did not finish: the run failed while it ran")).toBeVisible();
  expect(screen.getAllByText(/The agent run could not finish\./).length).toBeGreaterThan(0);
  expect(screen.getByText("Nothing: the run failed before the program ended.")).toBeVisible();
  expect(screen.queryByText("Nothing yet.")).toBeNull();
  expect(screen.queryByText("Running")).toBeNull();
  expect(resultSection().querySelector(".state--loading")).toBeNull();
});

it("shows the tool loop's host refusals, the server's error words and a refusal by the switched-off server", async () => {
  fakeFetch(routes());
  let view = open(runs.loop_refusals!);
  expect(await screen.findByText("Refused: wrong arguments")).toHaveClass("ag-verdict--danger");
  expect(screen.getByText(/Refused by the host before anything was sent: the arguments do not fit the input schema/)).toBeVisible();
  expect(screen.getByText("No run has that id, or it could not be read. Use list_runs to see the ids.", { selector: "q" })).toBeVisible();
  view.unmount();
  view = open(runs.lab_refused!);
  expect(await (await list()).findByText("Refused by the MCP server")).toHaveClass("ag-verdict--danger");
  expect(screen.getByText(/This run holds what this lab’s MCP server sent of your records/)).toBeVisible();
  expect(screen.getAllByText("Not checked").length).toBeGreaterThan(0);
  view.unmount();
  // Changed by the test: a run whose server listed no tools.
  // As mcp_tools.discover leaves it: exchange 1 kept, no server named, no tools, no step or model call (END_REASONS words).
  const none = changed(runs.lab_refused!, r => { r.ended = "mcp_unavailable";
    r.ended_detail = "The MCP server did not list its tools, so the model was not called. Its reply did not hold a list of tools the host can read.";
    r.steps = []; r.calls = []; r.answer = null; r.mcp = { ...r.mcp!, server: null, tools: [], exchanges: r.mcp!.exchanges.slice(0, 1) }; });
  fakeFetch(routes({ [`${base}/runs/${none.id}`]: { body: none } }));
  open(none);
  expect(await screen.findAllByText(/The MCP server did not list its tools, so the model was not called/)).not.toHaveLength(0);
});

it("says when a result was capped, in both shapes the record holds", async () => {
  // Changed by the test: the fixture's results are short.
  const capped = changed(runs.loop_best!, r => {
    const tools = r.steps.filter(s => s.kind === "tool") as { capped?: unknown; verdict: string }[];
    tools[0]!.capped = { text_chars: 20000, sent_chars: 16000, limit: 16000 };
    // As mcp_tools.run writes a reply over the cap: bad_reply, the host's words, no result.
    const words = "The MCP server's reply could not be read. The reply was 70000 bytes, more than the 65536 the client reads.";
    Object.assign(tools[1]!, { capped: { reply_bytes: 70000, limit: 65536 }, verdict: "bad_reply", error: words, result: undefined,
      content: JSON.stringify({ ok: false, error: words }) }); });
  fakeFetch(routes({ [`${base}/runs/${capped.id}`]: { body: capped } }));
  open(capped);
  expect(await screen.findByText("The text was 20,000 characters; the host sent only the first 16,000, with a note saying the rest was not sent.")).toBeVisible();
  expect(screen.getByText("The reply was 70,000 bytes, more than the 65,536 the host reads, so nothing of it was sent on.")).toBeVisible();
});

it("describes the sandbox only as the lab's code makes it, with its limits and the extraction rule as the server states it", async () => {
  // The operating system's limits are the route's (code_mode/host.py), not typed into the page: other numbers here show it.
  const process = { cpu_seconds: 7, memory_bytes: 256 * 1024 * 1024 };
  fakeFetch(routes({ [`${base}/mcp`]: { body: { ...mcpOverview, code_mode: { ...mcpOverview.code_mode, process } } } }));
  draw();
  const sandbox = (await screen.findByRole("heading", { name: "8. Where a program runs: the lab’s interpreter" })).closest("section")!;
  expect(within(sandbox).getByText(/The program runs in the lab’s own interpreter for a small part of Python, in a separate process with step, size, time and tool-call limits\./)).toBeVisible();
  expect(within(sandbox).getByText(/nothing at the operating-system level stops it reading files/)).toBeVisible();
  expect(within(sandbox).getByText(/It is not Python itself, not an isolate and not a container/)).toBeVisible();
  expect(within(sandbox).getByText(/macOS enforces no memory limit/)).toHaveTextContent(/held\s+to 256 MiB.*about 7 seconds of CPU time/);
  // interpreter.NotCalled: a program of functions alone is not run, and the model is told.
  expect(within(sandbox).getByText(/top level holds only function definitions is not run/)).toHaveTextContent(/runs as usual even if it prints nothing/);
  // Cloudflare's words, checked character for character on its page on 26 December 2026 (mcpSources.ts).
  expect(within(sandbox).getByText(/“Convert the MCP tools into a TypeScript API, and then ask an LLM to write code that calls that API”/))
    .toHaveTextContent(/26 September 2025; read 26 December 2026/);
  fireEvent.click(within(sandbox).getByText("Which part of a reply is the program (the extraction rule)"));
  expect(within(sandbox).getByText(mcpOverview.code_mode.extraction)).toBeVisible();
  const limits = within(sandbox).getByRole("table", { name: /^The interpreter’s limits/ });
  expect(within(within(limits).getByRole("rowheader", { name: "Steps (one per part of the tree walked)" }).closest("tr")!).getByText("20,000")).toBeVisible();
  expect(within(within(limits).getByRole("rowheader", { name: "Tool calls" }).closest("tr")!).getByText("20")).toBeVisible();
});

it("lists the saved MCP runs and opens one by keyboard", async () => {
  fakeFetch(routes());
  draw();
  const table = await screen.findByRole("table", { name: "Newest first" });
  expect(within(table).getAllByRole("row")).toHaveLength(fixture.summaries.length + 1);
  const first = fixture.summaries[0]!;
  const button = within(table).getByRole("button", { name: `Show MCP run ${first.id.slice(0, 8)}` });
  button.focus();
  await userEvent.keyboard("{Enter}");
  // Focus moves to the opened run's own heading once the run is read.
  const record = Object.values(runs).find(r => r.id === first.id)!;
  await waitFor(() => expect(screen.getByRole("heading", { level: 3, name: new RegExp(`seed ${record.settings.seed}$`) })).toHaveFocus());
});

/** mcpFlowFixture.json: two batches of both methods, made by the server against the scripted fake, and one read while each call was out. */
const pair = flows.both as unknown as Record<McpMethod, McpRecord>;
const pairLive = flows.live as unknown as { active: Overview["active"]; record: McpRecord }[];
function pairRoutes(over: Partial<Overview> = {}, extra: FakeRoutes = {}): FakeRoutes {
  const out: FakeRoutes = { ...routes({}, { runs: flows.summaries as unknown as Overview["runs"], runs_total: flows.summaries.length, ...over }) };
  for (const batch of [flows.both, flows.refusals]) for (const record of Object.values(batch)) out[`${base}/runs/${record.id}`] = { body: record };
  return { ...out, ...extra };
}

it("draws the run opened beside the same task by the other method: two lanes, tool calls first, each box linked to its row", async () => {
  fakeFetch(pairRoutes());
  open(pair.code_mode);
  const flow = await screen.findByRole("group", { name: /^The steps of this run: / });
  expect(screen.getByText(/^The two runs are from the same batch, on the same seed\. Matched on the task and its question, the model and its digest, .* One pair’s times do not show which method is faster/)).toBeVisible();
  const [loop, code] = within(flow).getAllByRole("group");
  expect(loop).toHaveAccessibleName("Tool calls");
  expect(code).toHaveAccessibleName("Code mode");
  expect(within(loop!).getAllByRole("button", { name: /^Model call\./ })).toHaveLength(3);
  expect(within(code!).getAllByRole("button", { name: /^Model call\./ })).toHaveLength(2);
  expect(within(loop!).getAllByRole("button", { name: /^Tool\. get_run\(/ })).toHaveLength(3);
  const tools = within(code!).getByRole("button", { name: /^Tool\. The program’s tool calls\. Done\. 5 calls: list_datasets, list_runs, get_run, get_run, get_run\./ });
  const total = (words: RegExp) => screen.getByText((_, el) => el?.className === "pf__total" && words.test(el.textContent ?? ""));
  expect(total(/^Tool calls, the whole run: model calls: 3; MCP tool calls: 5; time on the lab’s clock: /)).toBeVisible();
  expect(total(/^Code mode, the whole run: model calls: 2; MCP tool calls: 5; time on the lab’s clock: /)).toBeVisible();
  // One tab stop; Enter selects; the detail links to the same step in the list below.
  tools.focus();
  await userEvent.keyboard("{Enter}");
  expect(tools).toHaveAttribute("aria-pressed", "true");
  expect(screen.getByText("Each result went to the program, not to the model: the model sees only what the program prints.")).toBeVisible();
  await userEvent.click(screen.getByRole("button", { name: "Show this step in the list" }));
  expect(document.activeElement).toBe(screen.getByRole("region", { name: "The program of round 1, 8 lines" }).closest("li"));
  // A box of the other run opens that run.
  await userEvent.click(within(loop!).getByRole("button", { name: /^Model call\. Call 1\./ }));
  await userEvent.click(screen.getByRole("button", { name: `Open run ${pair.tool_loop.id.slice(0, 8)}, the other method` }));
  await waitFor(() => expect(screen.getByRole("heading", { level: 3, name: /^Tool calls · run 1 of 1/ })).toHaveFocus());
});

it("draws a run alone, and says why, when no run by the other method can be put beside it", async () => {
  fakeFetch(routes());
  // The only run on this lab's records: no code-mode run has its server.
  open(runs.lab_refused!);
  const flow = await screen.findByRole("group", { name: /^The steps of this run: / });
  expect(within(flow).getAllByRole("group")).toHaveLength(1);
  expect(screen.getByText(/No saved run by code mode has the same task, model, server, settings and seed yet: run Both/)).toBeVisible();
  expect(within(flow).getByRole("button", { name: /^Tool\. list_datasets\(\{\}\)\. Failed\. Refused by the MCP server\./ })).toBeVisible();
  expect(within(flow).getByRole("button", { name: /^Check\. The code checks the answer\. Skipped\. Not checked\./ })).toBeVisible();
});

it("the run going now: each poll adds boxes below, beside the batch's finished run; the selection and focus stay", async () => {
  // The batch's code-mode run read while each call was out, then finished; its tool-calls run is already saved.
  const reads = [...pairLive.filter(r => r.record.pattern === "code_mode").map(r => r.record), pair.code_mode];
  let poll = 0;
  const active = pairLive.at(-1)!.active!;
  fakeFetch(pairRoutes({ active }, { [`${base}/runs/${pair.code_mode.id}`]: () => ({ body: reads[Math.min(poll++, reads.length - 1)] }) }));
  draw();
  const going = await screen.findByRole("group", { name: /^The run going now, step by step: / });
  expect(within(going).getByRole("group", { name: "Tool calls" })).toBeVisible();
  const code = within(going).getByRole("group", { name: "Code mode" });
  const running = within(code).getByRole("button", { name: /^Model call\. Call 1\. Running\. Sent; waiting for the reply\./ });
  // The call still out is selected first; focus it, and the polls keep both.
  expect(running).toHaveAttribute("aria-pressed", "true");
  running.focus();
  await waitFor(() => expect(within(code).getByRole("button", { name: /^Model call\. Call 2\./ })).toBeVisible(), { timeout: 3000 });
  const first = within(code).getByRole("button", { name: /^Model call\. Call 1\./ });
  expect(first).toBe(running);
  expect(first).toHaveFocus();
});

it("shows a run a stopped lab left running as recorded: the call that was out not known, the end in words, the list not running", async () => {
  // mcpFlowFixture.json's code-mode read while call 2 was out, as the server serves it once no lab is running it (lab-59e).
  const left = { ...pairLive.filter(r => r.record.pattern === "code_mode").at(-1)!.record, left_running: true } as McpRecord;
  const listed = (flows.summaries as unknown as RunSummary[]).map(r => r.id === left.id
    ? { ...r, state: "running" as const, ended: null, passed: null, totals: null, left_running: true } : r);
  fakeFetch(pairRoutes({ runs: listed as Overview["runs"] }, { [`${base}/runs/${left.id}`]: { body: left } }));
  open(left);
  const steps = await list();
  const flow = (await screen.findByRole("button", { name: /^End\. Left running when the lab stopped\./ })).closest("figure")!;
  expect(within(flow).getByRole("button", { name: /^Model call\. Call 2\. Stopped\. Outcome not known: the lab stopped before its reply was saved\./ })).toBeInTheDocument();
  expect(within(flow).getByRole("button", { name: /^End\. Left running when the lab stopped\. Stopped\./ })).toBeInTheDocument();
  expect(flow).not.toHaveTextContent("read again while it runs");
  const end = steps.getAllByRole("listitem").at(-1)!;
  expect(end).toHaveTextContent(/^End\s*Left running when the lab stopped/);
  expect(end).not.toHaveTextContent("Still running");
  expect(within(end).getByText(/The lab stopped while this run was going/)).toBeVisible();
  expect(end).toHaveTextContent("Call 2 was sent and its reply was never saved, so its outcome is not known.");
  expect(within(screen.getByRole("region", { name: "This run in brief" })).queryByText("Still running")).toBeNull();
  const table = screen.getByRole("table", { name: "Newest first" });
  const row = within(table).getByRole("button", { name: `Show MCP run ${left.id.slice(0, 8)}` }).closest("tr")!;
  expect(row).toHaveTextContent("Left running when the lab stopped");
  expect(within(row).queryByText("Running")).toBeNull();
});
