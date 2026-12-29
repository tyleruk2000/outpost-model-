/**
 * The comparison of the two methods, from mcpFixture.json's `compare`: the route's own answer
 * over runs made against the tests' SCRIPTED fake Ollama (server/tests/test_agents_mcp_fixture.py).
 * The fake reports 100 tokens read and 10 written per call; those are not a real model's.
 * The figures checked here are worked out by hand from the runs in the fixture.
 */
import { fireEvent, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import fixture from "./mcpFixture.json";
import type { Compare, CompareRow, McpOverview } from "./mcpApi";
import { comparable, figureText, McpCompare } from "./McpCompare";

const overview = fixture.mcp_overview as unknown as McpOverview;
const compare = fixture.compare as unknown as Compare;
const draw = (onShow = vi.fn()) => renderWithApp(<McpCompare overview={overview} onShow={onShow} />);
const cell = (table: HTMLElement, method: string, column: string) => {
  const headers = within(table).getAllByRole("columnheader").map(h => h.textContent ?? "");
  const index = headers.findIndex(h => h.startsWith(column));
  expect(index, `no column ${column}`).toBeGreaterThan(0);
  const row = within(table).getByRole("rowheader", { name: method }).closest("tr")!;
  return row.querySelectorAll("th, td")[index]!.textContent;
};

it("writes a figure as its median, with the range only when the runs differ", () => {
  expect(figureText({ median: 2.5, min: 2, max: 3, total: 5 })).toBe("2.5 (2 to 3)");
  expect(figureText({ median: 3, min: 3, max: 3, total: 3 })).toBe("3");
  expect(figureText({ median: 1234.56, min: 1000, max: 1469.12, total: 2469.12 }, " ms")).toBe("1,234.6 ms (1,000 to 1,469.1)");
  expect(figureText({ median: null, min: null, max: null, total: 0 } as never)).toBe("None");
});

it("keeps rows that cannot be compared apart: another server is another table", () => {
  const groups = comparable(compare.rows);
  expect(groups.map(g => g.map(r => `${r.task_id} ${r.method} ${r.source}`))).toEqual([
    ["one-dataset tool_loop lab"],
    ["one-dataset tool_loop practice", "one-dataset code_mode practice"],
    ["best-run tool_loop practice", "best-run code_mode practice"],
    ["loss-drop tool_loop practice", "loss-drop code_mode practice"],
  ]);
  const other = { ...compare.rows[1]!, settings: { ...compare.rows[1]!.settings, num_ctx: 8192 } } as CompareRow;
  expect(comparable([compare.rows[1]!, other])).toHaveLength(2);
});

it("shows best-run by both methods with figures checked by hand, labelled with whose count each is", async () => {
  fakeFetch({ "/api/agents/mcp/compare": { body: compare } });
  draw();
  const table = await screen.findByRole("table", { name: /^Several dependent calls, then a comparison · qwen3:0\.6b/ });
  // Tool calls: one run (loop_best), 3 model calls and 5 MCP calls: one number each, no spread.
  expect(cell(table, "Tool calls", "Model calls")).toBe("3");
  expect(cell(table, "Tool calls", "MCP calls")).toBe("5");
  expect(cell(table, "Tool calls", "Passed")).toBe("1 of 1 run of this task; no interval is shown below 5 runs of this task; every repeat passed");
  // Code mode: code_best (2 model calls) and code_refused (3), so median 2.5 from 2 to 3; 5 MCP calls each;
  // prompt tokens 200 and 300 (the fake's 100 a call), median 250; code_stopped left out as stopped.
  // Two batches of one run each, so both seed 1: the batch count says why a seed repeats.
  expect(cell(table, "Code mode", "Runs (seeds)")).toBe("2 (1, 1), from 2 batches");
  expect(cell(table, "Code mode", "Left out")).toBe("1 stopped");
  // Both counted runs passed; the stopped one is why "every repeat passed" is not said.
  // Seed 1 twice is the same request repeated: never an interval.
  expect(cell(table, "Code mode", "Passed")).toBe(
    "2 of 2, the same request repeated: no interval; not every repeat ran to its end");
  // What every interval covers, and the rule, said once under the table.
  expect(table.closest(".table-scroll")?.nextElementSibling ?? table.parentElement?.parentElement?.nextElementSibling).toHaveTextContent(
    /^Each 95% interval \(Wilson\) is for this task at these settings, over runs with different seeds; it says nothing about other tasks\. No interval is shown below 5 runs of this task, or for the same request repeated\.$/);
  expect(cell(table, "Code mode", "Model calls")).toBe("2.5 (2 to 3)");
  expect(cell(table, "Code mode", "MCP calls")).toBe("5");
  expect(cell(table, "Code mode", "Prompt tokens")).toBe("250 (200 to 300)");
  expect(cell(table, "Code mode", "Programs tried")).toBe("1.5 (1 to 2)");
  expect(cell(table, "Code mode", "How programs ended")).toBe(
    "1 refused, 0 with functions never called, 0 at a limit, 0 failed, 0 crashed, 0 with no program");
  expect(cell(table, "Tool calls", "Programs tried")).toBe("—");
  // Fewest calls is worked out from the task: 3 against 2.
  expect(cell(table, "Tool calls", "Fewest model calls")).toBe("3");
  expect(cell(table, "Code mode", "Fewest model calls")).toBe("2");
  const headers = within(table).getAllByRole("columnheader").map(h => h.textContent);
  expect(headers).toContain("Model callscounted by the lab");
  expect(headers).toContain("Prompt tokensreported by Ollama");
  expect(headers).toContain("Output tokensreported by Ollama");
  expect(headers).toContain("Wall timemeasured on this computer");
  expect(headers).toContain("Fewest model calls the task allowsworked out");
  expect(screen.getByRole("note")).toHaveTextContent(compare.caveat);
});

it("draws an interval for five runs at five different seeds, and none when a seed repeats", async () => {
  const five = { ...compare.rows[1]!, runs: 5, seeds: [1, 2, 3, 4, 5], passed: 1, not_checked: 0, all_passed: false, left_out_total: 0 } as CompareRow;
  const again = { ...five, method: "code_mode", seeds: [1, 2, 3, 4, 4] } as CompareRow;
  fakeFetch({ "/api/agents/mcp/compare": { body: { ...compare, rows: [five, again] } } });
  draw();
  const table = await screen.findByRole("table", { name: /^One call answers it/ });
  expect(cell(table, "Tool calls", "Passed")).toBe("1 of 5 runs of this task (95% interval 0.04 to 0.62); not every repeat passed");
  expect(cell(table, "Code mode", "Passed")).toBe("1 of 5, the same request repeated: no interval; not every repeat passed");
  expect(within(table).getByRole("link", { name: "95% interval" })).toHaveAttribute("href", "/evaluation/noise");
});

it("names a run the lab left running apart from one that is running now, in the tab's words (lab-ft7)", async () => {
  const left = { ...compare.rows[1]!, all_passed: false, left_out: { running: 1, left_running: 2, stopped: 1, failed: 0 }, left_out_total: 4 } as CompareRow;
  const older = { ...left, method: "code_mode", left_out: { running: 0, stopped: 1, failed: 0 }, left_out_total: 1 } as unknown as CompareRow;
  fakeFetch({ "/api/agents/mcp/compare": { body: { ...compare, rows: [left, older] } } });
  draw();
  const table = await screen.findByRole("table", { name: /^One call answers it/ });
  expect(cell(table, "Tool calls", "Left out")).toBe("1 running, 2 left running when the lab stopped, 1 stopped");
  // A reply saved before the count was added has no left_running: nothing is invented for it.
  expect(cell(table, "Code mode", "Left out")).toBe("1 stopped");
});

it("says when a repeat failed its check, and opens a row's run by keyboard", async () => {
  const onShow = vi.fn();
  fakeFetch({ "/api/agents/mcp/compare": { body: compare } });
  draw(onShow);
  const table = await screen.findByRole("table", { name: /^One call answers it · qwen3:0\.6b .*practice records/ });
  // code_no_program failed, code_limit failed, both_code passed: 1 of 3, all at seed 1.
  expect(cell(table, "Code mode", "Passed")).toBe("1 of 3, the same request repeated: no interval; not every repeat passed");
  const show = within(table).getByRole("button", { name: "Show a run of Code mode on One call answers it" });
  show.focus();
  await userEvent.keyboard("{Enter}");
  expect(onShow).toHaveBeenCalledWith(compare.rows.find(r => r.task_id === "one-dataset" && r.method === "code_mode")!.run_ids[0]);
  // loss-drop by code mode: code_error failed; code_not_called's first program defined main() and never called it.
  const drop = screen.getByRole("table", { name: /^One run, two numbers · qwen3:0\.6b/ });
  expect(cell(drop, "Code mode", "Passed")).toBe("1 of 2, the same request repeated: no interval; not every repeat passed");
  expect(cell(drop, "Code mode", "How programs ended")).toBe(
    "0 refused, 1 with functions never called, 0 at a limit, 1 failed, 0 crashed, 0 with no program");
  fireEvent.click(screen.getByText("How each figure is got"));
  expect(screen.getByText("From the task's design, not from any run.")).toBeVisible();
  expect(screen.getByText(/^Programs whose functions were never called/)).toBeVisible();
});

it("has loading, empty and error states with a retry", async () => {
  fakeFetch({ "/api/agents/mcp/compare": () => new Promise(() => {}) });
  const view = draw();
  expect(await screen.findByText("Reading the saved runs…")).toBeVisible();
  view.unmount();
  fakeFetch({ "/api/agents/mcp/compare": { body: fixture.compare_empty } });
  const empty = draw();
  expect(await screen.findByText("No MCP runs yet")).toBeVisible();
  empty.unmount();
  let calls = 0;
  fakeFetch({ "/api/agents/mcp/compare": () => (++calls === 1 ? { status: 500, body: { error: { code: "x", message: "The saved runs could not be read.", hint: null } } } : { body: compare }) });
  draw();
  expect(await screen.findByText("The saved runs could not be read.")).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "Try again" }));
  expect(await screen.findAllByRole("table")).toHaveLength(4);
});
