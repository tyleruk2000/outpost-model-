/**
 * A training run's loop against trainingFlowFixture.json, whose runs the lab's own server code
 * trained and read back through the run page's routes (server/tests/test_training_flow_fixture.py,
 * with its drift test).
 */
import { describe, expect, it } from "vitest";
import { layoutFlow } from "../../components/processFlow/layout";
import { prepare } from "../../components/processFlow/prepare";
import type { FlowRecord } from "../../components/processFlow/types";
import fixture from "./trainingFlowFixture.json";
import { LOOP, trainingFlow, type TrainingRecord } from "./trainingFlow";

const runs = fixture.runs as unknown as Record<string, TrainingRecord>;
const node = (flow: FlowRecord, id: string) => flow.nodes.find(n => n.id === id)!;
const ids = (flow: FlowRecord) => flow.nodes.map(n => n.id);
const back = (flow: FlowRecord) => flow.edges.find(e => e.back)!;

describe("trainingFlow", () => {
  it("draws every fixture run, folded: the five parts of a step once, one arrow back, the side steps and the end", () => {
    for (const [name, run] of Object.entries(runs)) {
      const flow = trainingFlow(run);
      expect(prepare([{ title: "", record: flow }]).ok, name).toBe(true);
      expect(ids(flow).filter(id => (LOOP as readonly string[]).includes(id)), name).toEqual([...LOOP]);
      expect(ids(flow).slice(-4), name).toEqual(["evaluation", "checkpoint", "snapshot", "end"]);
      expect(flow.nodes.length, name).toBeLessThanOrEqual(10);
    }
  });

  it("a finished run: each part ran once a step, the loop went back steps − 1 times, the side steps counted from the records", () => {
    const run = runs.finished!;
    const flow = trainingFlow(run);
    expect(flow.mode).toBe("recorded");
    expect(ids(flow)[0]).toBe("initial");
    for (const key of LOOP) expect(node(flow, key)).toMatchObject({ state: "done", rounds: 24 });
    expect(back(flow)).toMatchObject({ from: "optimiser", to: "data", times: 23, taken: true, label: "the next step" });
    expect(node(flow, "evaluation")).toMatchObject({ state: "done", rounds: 3 });
    expect(node(flow, "checkpoint")).toMatchObject({ state: "done", rounds: 2 });
    expect(node(flow, "snapshot")).toMatchObject({ state: "done", rounds: 4 });
    expect(node(flow, "end")).toMatchObject({ label: "Finished", state: "done", stateNote: "After step 24, the last" });
    expect(flow.edges.find(e => e.to === "end")).toMatchObject({ from: "checkpoint", taken: true });
    expect(flow.edges.find(e => e.to === "evaluation")!.label).toBe("every 10 steps and at the last");
    // One arrow back only; what follows a side step is said in words, never "the run ended here".
    expect(flow.edges.filter(e => e.back)).toHaveLength(1);
    expect(node(flow, "evaluation").after).toBe("Then a save, if one is due on that step, then the next step");
    expect(node(flow, "snapshot").after).toBe("Then the next step");
    // The side steps sit together under the update, the end below them.
    const { layers } = layoutFlow(flow.nodes, flow.edges);
    expect(layers.find(l => l.includes("evaluation"))!.filter(id => !id.startsWith("pass:"))).toEqual(["evaluation", "checkpoint", "snapshot"]);
  });

  it("figures from the records: the latest loss, the latest held-back loss, each part's share of the measured time", () => {
    const run = runs.finished!;
    const flow = trainingFlow(run);
    const last = run.steps.at(-1)!;
    expect(node(flow, "forward").figures![0]).toEqual({ label: "loss at step 24", value: last.loss, text: last.loss.toFixed(3), unit: "score", basis: "measured" });
    expect(node(flow, "evaluation").figures![0]).toMatchObject({ label: "held-back loss at step 24", value: run.evals.at(-1)!.val_loss });
    const elapsed = run.phases.reduce((a, r) => a + r.elapsed_s, 0);
    const backward = run.phases.reduce((a, r) => a + r.seconds.backward, 0);
    expect(node(flow, "backward").figures).toEqual([{ label: "share of measured time", value: backward / elapsed, unit: "share", basis: "worked_out" }]);
    // The shares of the boxes and "other" make the whole measured time.
    const shares = flow.nodes.flatMap(n => n.figures ?? []).filter(f => f.label.startsWith("share of measured time")).reduce((a, f) => a + f.value!, 0);
    const other = run.phases.reduce((a, r) => a + r.seconds.other, 0) / elapsed;
    expect(shares + other).toBeCloseTo(1, 6);
    expect(flow.total![0]).toEqual({ label: "steps done, of 24 planned", value: 24, unit: "count", basis: "measured" });
    expect(flow.note).toMatch(/^Phase times cover 24 steps; other step work/);
  });

  it("phase timing off: no shares, and the note says why", () => {
    const flow = trainingFlow(runs.untimed!);
    expect(ids(flow)[0]).toBe("data");
    expect(node(flow, "backward").figures).toBeUndefined();
    expect(node(flow, "forward").figures).toHaveLength(1);
    expect(flow.note).toBe("Phase timing was off for this run, so the boxes carry no share of the time");
  });

  it("live: running then paused, the same boxes and arrows (nothing refolds), only counts and states change", () => {
    const running = trainingFlow(runs.running!);
    const paused = trainingFlow(runs.paused!);
    expect(running.mode).toBe("live");
    expect(ids(paused)).toEqual(ids(running));
    expect(paused.edges.map(e => [e.from, e.to])).toEqual(running.edges.map(e => [e.from, e.to]));
    expect(node(running, "forward").state).toBe("running");
    expect(node(paused, "forward").state).toBe("waiting");
    expect(node(running, "checkpoint")).toMatchObject({ state: "not_started" });
    // Not run yet in a live run: undecided, not "not taken"; the starting save is in the checkpoints' share.
    expect(running.edges.find(e => e.to === "checkpoint")!.taken).toBeNull();
    expect(running.edges.find(e => e.to === "end")!.taken).toBeNull();
    expect(node(running, "checkpoint").figures![0]!.label).toBe("share of measured time, with the starting save");
    expect(node(running, "snapshot")).toMatchObject({ state: "skipped", stateNote: "Off for this run" });
    // Off for the run: no share of the time at all (it read "0%"), and the arrow says why in words.
    expect(node(running, "snapshot").figures).toBeUndefined();
    expect(running.edges.find(e => e.to === "snapshot")!.label).toBe("never: the snapshot interval is 0");
    // "Other" is worded as the boxes' shares are, to a tenth.
    expect(running.note).toMatch(/took (\d+\.\d|under 0\.1)% of the measured time$/);
    expect(node(running, "end")).toMatchObject({ state: "not_started", label: "The last step" });
    expect(node(running, "end").stateNote).toMatch(/^Step 100,000; \d+ steps done so far$/);
  });

  it("stopped: the end is stopped, reached through the checkpoint saved on Stop", () => {
    const run = runs.stopped!;
    const flow = trainingFlow(run);
    expect(node(flow, "end")).toMatchObject({ label: "Stopped", state: "stopped", stateNote: `You stopped it after step ${run.run.step}` });
    expect(flow.edges.find(e => e.to === "end")).toMatchObject({ from: "checkpoint", label: "on Stop", taken: true });
    expect(node(flow, "checkpoint").rounds).toBe(1);
  });

  it("failed: the end failed with the record's message, reached from the step, not from a save", () => {
    const run = runs.failed!;
    const flow = trainingFlow(run);
    expect(node(flow, "end")).toMatchObject({ label: "Failed", state: "failed" });
    expect(node(flow, "end").stateNote).toContain("After step 7 was recorded: ");
    expect(node(flow, "end").stateNote).toContain("the token file went away");
    expect(flow.edges.filter(e => e.to === "end")).toEqual([{ from: "optimiser", to: "end", taken: true, label: "failed" }]);
    for (const key of LOOP) expect(node(flow, key)).toMatchObject({ state: "done", rounds: 7 });
    expect(node(flow, "checkpoint").state).toBe("not_reached");
    // Timed, but it failed before its first interval was written.
    expect(flow.note).toBe("Phase timing was on, but no timed interval was written before the run ended");
  });

  it("queued: a plan of the steps the code will run", () => {
    const run = runs.finished!;
    const flow = trainingFlow({ ...run, run: { ...run.run, status: "queued", step: 0, checkpoints: [], snapshots: [] },
      steps: [], evals: [], saved: undefined, phases: [] });
    expect(flow.mode).toBe("plan");
    expect(ids(flow)[0]).toBe("initial");
    expect(back(flow).times).toBeUndefined();
    expect(flow.total).toEqual([{ label: "steps", value: 24, unit: "count", basis: "planned" }]);
    expect(flow.note).toBe("Phase timing is on; the shares appear once the first interval, of up to ten steps, is written");
  });

  it("live after one step: the arrow back is undecided, not 'not taken'", () => {
    const run = runs.running!;
    const flow = trainingFlow({ ...run, steps: run.steps.slice(0, 1), evals: [], saved: { checkpoints: [], snapshots: [] },
      run: { ...run.run, step: 1, checkpoints: [] } });
    expect(back(flow)).toMatchObject({ taken: null });
    expect(back(flow).times).toBeUndefined();
  });

  it("interrupted: the lab stopped while it trained; the end says so and is stopped, not failed", () => {
    const run = runs.stopped!;
    const flow = trainingFlow({ ...run, run: { ...run.run, status: "interrupted", error: null } });
    expect(node(flow, "end")).toMatchObject({ label: "Interrupted", state: "stopped",
      stateNote: `The lab stopped after step ${run.steps.at(-1)!.step} was recorded` });
  });
});

