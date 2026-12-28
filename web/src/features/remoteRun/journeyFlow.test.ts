import { describe, expect, it } from "vitest";
import type { JourneyRecord, RemoteRunJourney } from "./api";
import fresh from "./fixtures/journey-fresh.json";
import { journeyFlow, RECORD_MARKS, RECORD_STATES } from "./journeyFlow";

// The route's whole reply on a fresh lab (server/tests/test_remote_run_journey.py checks it).
const journey = fresh as unknown as RemoteRunJourney;
const withRecords = (records: Partial<Record<string, JourneyRecord>>): RemoteRunJourney =>
  ({ ...journey, steps: journey.steps.map(step => ({ ...step, record: records[step.id] ?? step.record })) });

describe("the path as a flow", () => {
  it("draws the server's own steps in its order, as this lab's record, with no step reached in a fresh lab", () => {
    const flow = journeyFlow(journey);
    expect(flow.mode).toBe("recorded");
    expect(flow.nodes.map(node => [node.id, node.label])).toEqual([
      ["download", "Download Mistral 7B"], ["train", "Train the adapter"], ["export", "Write the two files"],
      ["check", "Read them back and check"], ["upload", "Send to Cloudflare"], ["run", "Run on Workers AI"]]);
    expect(flow.nodes.every(node => node.state === "not_reached")).toBe(true);
    expect(flow.edges.map(edge => [edge.from, edge.to, edge.taken])).toEqual([
      ["download", "train", false], ["train", "export", false], ["export", "check", false], ["check", "upload", false], ["upload", "run", false]]);
    expect(flow.source).toContain("server/modellab/remote_run/journey.py");
  });

  it("draws a step done only when this lab holds a record of the real step, and a stand-in's work as not reached", () => {
    const flow = journeyFlow(withRecords({ download: "done", train: "done", export: "test_adapter_only", check: "test_adapter_only",
      upload: "stand_in_only", run: "stand_in_only" }));
    expect(flow.nodes.map(node => node.state)).toEqual(["done", "done", "not_reached", "not_reached", "not_reached", "not_reached"]);
    expect(flow.nodes.map(node => node.marks ?? [])).toEqual([[], [], ["test adapter only"], ["test adapter only"], ["stand-in only"], ["stand-in only"]]);
    expect(flow.edges.map(edge => edge.taken)).toEqual([true, false, false, false, false]);
  });

  it("marks each box with where it runs", () => {
    expect(journeyFlow(journey).nodes.map(node => node.tags)).toEqual([
      ["this computer"], ["this computer"], ["this computer"], ["this computer"], ["Cloudflare"], ["Cloudflare"]]);
  });

  it("gives every record the server can send a state, and a mark in words where the state alone would say less", () => {
    const records: JourneyRecord[] = ["done", "not_done", "changed", "test_adapter_only", "stand_in_only", "not_recorded"];
    const steps = records.map((record, i) => ({ ...journey.steps[i]!, record }));
    const nodes = journeyFlow({ ...journey, steps, edges: [] }).nodes;
    expect(nodes.map(node => node.state)).toEqual(records.map(record => RECORD_STATES[record]));
    expect(nodes.map(node => node.state)).toEqual(["done", "not_reached", "failed", "not_reached", "not_reached", "waiting"]);
    expect(nodes.map(node => node.marks?.[0])).toEqual([undefined, undefined, "files changed", "test adapter only", "stand-in only", "not recorded"]);
    expect(Object.keys(RECORD_MARKS).sort()).toEqual(["changed", "not_recorded", "stand_in_only", "test_adapter_only"]);
  });
});
