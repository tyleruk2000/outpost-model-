/** The table twin alone: everything the drawing says, in its reading order, with loops and totals. */
import { render, screen, within } from "@testing-library/react";
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { prepare } from "./prepare";
import { ProcessFlowTable } from "./ProcessFlowTable";
import type { FlowRecord } from "./types";

const record: FlowRecord = {
  mode: "recorded", source: "Run r-7, saved 28 Dec 2026",
  nodes: [
    { id: "write", label: "Write a draft", kind: "model", state: "done", rounds: 3, figures: [{ label: "time", value: 1200, unit: "ms", basis: "measured" }] },
    { id: "judge", label: "Judge the draft", kind: "check", state: "failed", stateNote: "Failed the check", tags: ["judge"], marks: ["untrusted"] },
    { id: "start", label: "The task", kind: "data", state: "done" },
  ],
  edges: [
    { from: "start", to: "write", taken: true },
    { from: "write", to: "judge", taken: true, label: "draft", figure: { label: "tokens", value: 412, unit: "tokens", basis: "reported" } },
    { from: "judge", to: "write", taken: true, back: true, times: 2, label: "not approved" },
  ],
  total: [{ label: "time", value: 3600, unit: "ms", basis: "measured" }, { label: "steps' times added up", value: 3500, unit: "ms", basis: "worked_out" }],
  note: "Ollama was also working on something else during this run",
};

function draw(value: FlowRecord) {
  const prepared = prepare([{ title: "", record: value }]);
  if (!prepared.ok) throw new Error(prepared.reason);
  render(<ProcessFlowTable label="The steps of this run" lanes={prepared.lanes} />);
  return screen.getByRole("table");
}

describe("ProcessFlowTable", () => {
  it("captions itself with the mode and the source line", () => {
    expect(draw(record)).toHaveAccessibleName("The steps of this run, as a table: recorded. Run r-7, saved 28 Dec 2026");
  });

  it("lists the steps in reading order (layer by layer), not the order the record gave them", () => {
    const table = draw(record);
    expect(within(table).getAllByRole("rowheader").map(h => h.textContent)).toEqual([
      "The task", "Write a draft", "Judge the draft", "From Judge the draft back to Write a draft", "The whole run"]);
  });

  it("carries every word: kind, state with its note, figures with their basis, comes from and goes to, tags, marks", () => {
    const table = draw(record);
    const judge = within(table).getByRole("rowheader", { name: "Judge the draft" }).closest("tr")!;
    expect(within(judge).getAllByRole("cell").map(c => c.textContent)).toEqual([
      "3", "Check", "Failed: Failed the check", "—", "Write a draft, taken (draft, tokens: 412 (reported))",
      "Went back to: Write a draft, 2 times (not approved).", "judge", "untrusted", "—"]);
    const write = within(table).getByRole("rowheader", { name: "Write a draft" }).closest("tr")!;
    expect(write).toHaveTextContent("Ran 3 times; time: 1,200 ms");
    expect(write).toHaveTextContent("The task, taken; Judge the draft, going back, taken (not approved)");
  });

  it("has one row per loop and a last row with the totals and the load note", () => {
    const table = draw(record);
    const loop = within(table).getByRole("rowheader", { name: /^From Judge the draft/ }).closest("tr")!;
    expect(loop).toHaveTextContent("TakenWent back 2 timesnot approved");
    const total = within(table).getByRole("rowheader", { name: "The whole run" }).closest("tr")!;
    expect(total).toHaveTextContent("time: 3,600 ms; steps' times added up: 3,500 ms (worked out). Ollama was also working on something else during this run");
  });

  it("says a loop still undecided in a live run is not yet taken, not 'before a run'", () => {
    const live: FlowRecord = { ...record, mode: "live", edges: record.edges.map(e => e.back ? { ...e, taken: null, times: undefined } : e) };
    const table = draw(live);
    expect(within(table).getByRole("rowheader", { name: /^From Judge the draft/ }).closest("tr")).toHaveTextContent(/^LoopFrom Judge the draft back to Write a draftNot yet/);
  });

  it("keeps a word whole in its column even when the page lets text wrap anywhere", () => {
    // The datasets and knowledge screens set overflow-wrap: anywhere on their content; in a table
    // that shrank the Kind column until "Code" read "Cod / e" at 1440 px.
    const css = readFileSync("src/components/processFlow/ProcessFlow.css", "utf-8");
    expect(css).toMatch(/\.pf \.pf-table :is\(th, td\) \{[^}]*overflow-wrap: break-word/);
  });
});

