/**
 * The dataset build's flow against buildFlowFixture.json, whose datasets the lab's own build code
 * made in the background and the route returned (server/tests/test_dataset_build_flow_fixture.py,
 * with its drift test): one build read at the start of each stage, one refused, one cancelled.
 */
import { describe, expect, it } from "vitest";
import { layoutFlow } from "../../components/processFlow/layout";
import { prepare } from "../../components/processFlow/prepare";
import type { DatasetInfo } from "../../api/types";
import fixture from "./buildFlowFixture.json";
import { buildFlow } from "./buildFlow";
import { BUILD_STAGES } from "./buildStages";

const live = fixture.live as unknown as DatasetInfo[];
const failed = fixture.failed as unknown as DatasetInfo;
const cancelled = fixture.cancelled as unknown as DatasetInfo;
const states = (d: DatasetInfo) => buildFlow(d)!.nodes.map(n => [n.id, n.state]);

describe("buildFlow", () => {
  it("draws nothing for a dataset with no report, as the report says", () => {
    expect(buildFlow({ ...live[0]!, build_report: null })).toBeNull();
  });

  it("follows the code's order: every recorded stage is in BUILD_STAGES, in that order", () => {
    for (const d of [...live, failed, cancelled]) {
      const recorded = d.build_report!.stages.map(s => s.stage);
      expect(recorded.map(s => BUILD_STAGES.indexOf(s))).toEqual([...recorded.map(s => BUILD_STAGES.indexOf(s))].sort());
      expect(recorded.every(s => BUILD_STAGES.includes(s))).toBe(true);
    }
  });

  it("live: each read marks the stage under way running and the ones to come not started; finished stages keep their measured time", () => {
    expect(live.map(states)).toEqual([
      [["sources", "running"], ["read", "not_started"], ["publish", "not_started"]],
      [["sources", "done"], ["read", "running"], ["publish", "not_started"]],
      [["sources", "done"], ["read", "done"], ["publish", "running"]],
      [["sources", "done"], ["read", "done"], ["publish", "done"]],
    ]);
    const second = buildFlow(live[1]!)!;
    expect(second.mode).toBe("live");
    expect(second.source).toMatch(/read again each time the build’s progress moves to another stage$/);
    const sources = live[1]!.build_report!.stages[0]!;
    // Below a second in ms, so a few ms is not "0 s"; from a second up in seconds (the fixture's read took over 5 s).
    expect(second.nodes[0]!.figures).toEqual([{ label: "time", value: Math.round((sources.end_ms! - sources.start_ms) * 10) / 10, unit: "ms", basis: "measured" }]);
    const read = live[2]!.build_report!.stages[1]!;
    expect(buildFlow(live[2]!)!.nodes[1]!.figures![0]).toMatchObject({ unit: read.end_ms! - read.start_ms < 1000 ? "ms" : "s" });
    // Running says no more than its state: the note under the drawing says when a time is recorded.
    expect(second.nodes[1]).toMatchObject({ label: "Extract, clean and split", state: "running" });
    expect(second.nodes[1]!.stateNote).toBeUndefined();
    expect(second.note).toMatch(/^A stage’s time is recorded when the next one starts/);
    expect(second.nodes[1]!.figures).toBeUndefined();
    expect(second.edges.map(e => e.taken)).toEqual([true, null]);
    // The same boxes in the same places at every read.
    const places = live.map(d => { const f = buildFlow(d)!; return layoutFlow(f.nodes, f.edges).place; });
    for (const place of places) expect(place).toEqual(places[0]);
  });

  it("finished: the elapsed time and the saved files' size as the total, from the report", () => {
    const ready = live.at(-1)!;
    const flow = buildFlow(ready)!;
    expect(flow.mode).toBe("recorded");
    expect(ready.build_report!.wall_ms!).toBeGreaterThan(1000);
    expect(flow.total).toEqual([{ label: "elapsed time", value: Math.round(ready.build_report!.wall_ms!) / 1000, unit: "s", basis: "measured" },
      { label: "saved record files", value: ready.build_report!.output!.record_bytes, unit: "bytes", basis: "measured" }]);
    expect(prepare([{ title: "", record: flow }]).ok).toBe(true);
  });

  it("refused: the read stage failed with the server's words, saving not reached and its arrow not taken", () => {
    const flow = buildFlow(failed)!;
    expect(states(failed)).toEqual([["sources", "done"], ["read", "failed"], ["publish", "not_reached"]]);
    expect(flow.nodes[1]!.stateNote).toBe("The fixture's reader refused the input.");
    expect(flow.edges.map(e => e.taken)).toEqual([true, false]);
  });

  it("cancelled: the stage under way stopped, with no time, and the rest not reached", () => {
    expect(states(cancelled)).toEqual([["sources", "done"], ["read", "stopped"], ["publish", "not_reached"]]);
    expect(buildFlow(cancelled)!.nodes[1]).toMatchObject({ stateNote: "Cancel was pressed while it ran" });
  });

  it("a Spark build has the Spark split between reading and saving; an interrupted one says the lab stopped", () => {
    // Changed by the test: the fixture's machine has no local Spark.
    const report = { ...live[1]!.build_report!, processor: "spark" as const };
    expect(states({ ...live[1]!, build_report: report })).toEqual([["sources", "done"], ["read", "running"], ["spark", "not_started"], ["publish", "not_started"]]);
    expect(buildFlow({ ...live[1]!, build_report: report })!.nodes[1]!.label).toBe("Extract and clean");
    const interrupted = { ...cancelled, build_report: { ...cancelled.build_report!, outcome: "interrupted" as const } };
    expect(buildFlow(interrupted)!.nodes[1]).toMatchObject({ state: "stopped", stateNote: "The lab stopped while it ran; no end was recorded" });
  });
});
