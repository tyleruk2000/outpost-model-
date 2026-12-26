/** The sleeping agent runs one tool per reply (lab-05p): a request after the first is shown as not run, in words. */
import { render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import type { RunRecord, Step } from "./api";
import { verdictWord } from "./shared";
import { Trajectory } from "./Trajectory";
import evidence from "./testEvidence.json";

const base = evidence.record as unknown as RunRecord;
const step = (verdict: "ran" | "not_run", tool: string): Step => ({
  kind: "tool", call: 1, role: "agent", tool, arguments: { key: "greenhouse-a" }, source: "native", repeat: false, at_ms: 1, verdict,
  content: verdict === "ran" ? '{"ok": true, "result": "Greenhouse A has 48 tomato plants."}'
    : '{"ok": false, "error": "Not run: only one tool runs per reply. This reply asked for 2 tools; only the first, lookup_note, ran."}' });

it("shows a request after the first in one reply as not run, as a caution and not a refusal", () => {
  expect(verdictWord.not_run).toBe("Not run: only the first tool in a reply runs");
  const record: RunRecord = { ...base, calls: [], steps: [step("ran", "lookup_note"), step("not_run", "calculate")] };
  const { container } = render(<Trajectory record={record} onInspect={() => {}} />);
  expect(screen.getByText("Not run: only the first tool in a reply runs")).toHaveClass("ag-verdict--warn");
  expect(container.textContent).toContain("Not run: only one tool runs per reply.");
  expect(container.textContent).not.toMatch(/not_run/);
});
