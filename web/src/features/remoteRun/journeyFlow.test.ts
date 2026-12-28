import { describe, expect, it } from "vitest";
import type { JourneyRecord, RemoteRunJourney } from "./api";
import fresh from "./fixtures/journey-fresh.json";
import { journeyFlow, RECORD_MARKS } from "./journeyFlow";

// The route's whole reply on a fresh lab (server/tests/test_remote_run_journey.py checks it).
const journey = fresh as unknown as RemoteRunJourney;

describe("the path as a flow", () => {
  it("draws the server's own steps in its order, in plan mode, with nothing taken", () => {
    const flow = journeyFlow(journey);
    expect(flow.mode).toBe("plan");
    expect(flow.nodes.map(node => [node.id, node.label])).toEqual([
      ["download", "Download Mistral 7B"], ["train", "Train the adapter"], ["export", "Write the two files"],
      ["check", "Read them back and check"], ["upload", "Send to Cloudflare"], ["run", "Run on Workers AI"]]);
    expect(flow.nodes.every(node => node.state === "not_started")).toBe(true);
    expect(flow.edges.map(edge => [edge.from, edge.to, edge.taken])).toEqual([
      ["download", "train", null], ["train", "export", null], ["export", "check", null], ["check", "upload", null], ["upload", "run", null]]);
    expect(flow.source).toContain("server/modellab/remote_run/journey.py");
  });

  it("marks each box with where it runs and, in words, what this lab's records hold", () => {
    const flow = journeyFlow(journey);
    expect(flow.nodes.map(node => node.tags)).toEqual([
      ["this computer"], ["this computer"], ["this computer"], ["this computer"], ["Cloudflare"], ["Cloudflare"]]);
    expect(flow.nodes.every(node => node.marks?.[0] === "not done in this lab")).toBe(true);
  });

  it("gives every record the server can send its own mark", () => {
    const records: JourneyRecord[] = ["done", "not_done", "changed", "test_adapter_only", "stand_in_only", "not_recorded"];
    const steps = records.map((record, i) => ({ ...journey.steps[i % journey.steps.length]!, id: journey.steps[i % 6]!.id, record }));
    const marks = journeyFlow({ ...journey, steps, edges: [] }).nodes.map(node => node.marks![0]);
    expect(marks).toEqual(records.map(record => RECORD_MARKS[record]));
    expect(new Set(marks).size).toBe(records.length);
  });
});
