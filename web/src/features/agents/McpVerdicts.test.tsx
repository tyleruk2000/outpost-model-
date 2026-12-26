/** An MCP run's verdicts, end reason and an unchecked run are shown in words, never as a code (lab-lsz.7 phase 4). */
import { render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import type { Overview, RunRecord, RunSummary, Step } from "./api";
import { endWord, verdictWord } from "./shared";
import { Trajectory } from "./Trajectory";
import { compareRuns } from "./WorkflowsTab";
import evidence from "./testEvidence.json";

const base = evidence.record as unknown as RunRecord;
const tool = (verdict: "server_error" | "protocol_error" | "bad_reply"): Step => ({
  kind: "tool", call: null, role: "agent", tool: "get_run", arguments: { run_id: "run-z" }, source: "native", repeat: false,
  at_ms: 1, verdict, error: "words", content: '{"ok": false, "error": "The server said no."}' });

it("names the three MCP verdicts and the MCP end reason in plain words", () => {
  expect(verdictWord.server_error).toBe("Ran, the MCP server reported an error");
  expect(verdictWord.protocol_error).toBe("Refused by the MCP server");
  expect(verdictWord.bad_reply).toBe("The MCP server’s reply was malformed or too large");
  expect(endWord.mcp_unavailable).toBe("The MCP server listed no tools");
  for (const word of [...Object.values(verdictWord), ...Object.values(endWord)]) expect(word).not.toMatch(/_/);
});

it("shows an MCP run's tool steps, its ending and a run with no check without a raw code", () => {
  const record: RunRecord = { ...base, kind: "mcp", calls: [], steps: [tool("server_error"), tool("protocol_error"), tool("bad_reply")],
    ended: "mcp_unavailable", ended_detail: "The MCP server did not list its tools, so the model was not called.", answer: null,
    check: { passed: null, reasons: ["These records hold no dataset named “Recipe cards” with a training split."],
      rule: "No check: the records this run's server serves cannot answer the task." } };
  const { container } = render(<Trajectory record={record} onInspect={() => {}} />);
  expect(screen.getByText("Ran, the MCP server reported an error")).toHaveClass("ag-verdict--warn");
  expect(screen.getByText("Refused by the MCP server")).toHaveClass("ag-verdict--danger");
  expect(screen.getByText("The MCP server’s reply was malformed or too large")).toHaveClass("ag-verdict--danger");
  expect(screen.getByText(/The MCP server listed no tools/)).toBeInTheDocument();
  expect(screen.getByText("Not checked")).toBeInTheDocument();
  expect(screen.queryByText("Failed the check")).toBeNull();
  expect(screen.queryByText("Passed the check")).toBeNull();
  expect(container.textContent).not.toMatch(/server_error|protocol_error|bad_reply|mcp_unavailable/);
});

it("leaves MCP runs out of the workflows tab's comparison, which compares the garden tasks", () => {
  const overview = evidence.overview as unknown as Overview;
  const run = { id: "m", group: "g", repeat: 1, of: 1, kind: "mcp", pattern: "tool_loop", created_at: base.created_at,
    state: "complete", ended: "answer", settings: base.settings, totals: base.totals!, task_id: base.task.id, model: "qwen3:0.6b",
    passed: null } as unknown as RunSummary;
  expect(compareRuns({ ...overview, runs: [run] }, base.task.id)).toEqual([]);
});
