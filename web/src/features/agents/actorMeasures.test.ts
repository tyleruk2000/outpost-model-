/**
 * The arithmetic of the agent that sleeps, checked against values worked out by hand from
 * actorFixture.json. The fixture was made by the lab's server code against the tests'
 * scripted fake Ollama (its `about` says so): the numbers are a machine's real timings of
 * real child processes, but no real model answered.
 */
import { describe, expect, it } from "vitest";
import type { ActorView, TurnRecordPart } from "./actorApi";
import { callTable, DURABLE_OBJECT_GB, gbSeconds, sleepIntervals, wakeRows, wakeTotals } from "./actorMeasures";
import type { RunRecord } from "./api";
import fixture from "./actorFixture.json";

const carried = fixture.carried_on as unknown as ActorView;
const crashed = fixture.crashed as unknown as ActorView;
const turn2 = fixture.runs["26f87798ab88468fbf314e2286fe9cc8"] as unknown as RunRecord & { actor: TurnRecordPart };

describe("the agent's wakes, worked out", () => {
  it("says the fixture is not a real model's output", () => {
    expect(fixture.real_model).toBe(false);
    expect(fixture.about).toMatch(/not a real model's output/);
  });

  it("takes each wake's awake time from its start and end, and its processor share from the wake's own process", () => {
    const rows = wakeRows(carried);
    // 22:20:25.059 to 22:20:26.006; 22:22:26.367 to 27.020; 22:22:27.132 to 27.684.
    expect(rows.map(r => r.awake_s)).toEqual([0.947, 0.653, 0.552]);
    // 0.3402 s of processor time over a wake of 945.9 ms; the killed wake reported nothing.
    expect(rows[0]!.cpu_share).toBeCloseTo(0.3402 / 0.9459, 6);
    expect(rows[1]!.cpu_s).toBeNull();
    expect(rows[1]!.cpu_share).toBeNull();
    expect(rows[1]!.maxrss_bytes).toBeNull();
    expect(rows[2]!.first_request).toBe("replayed");
    expect(rows[2]!.cpu_share).toBeCloseTo(0.3141 / 0.5508, 6);
  });

  it("finds the asleep time in the gaps between wakes, equal to the server's total", () => {
    const intervals = sleepIntervals(carried);
    const asleep = intervals.filter(i => i.kind === "asleep");
    // created 22:20:24.755 to wake 1 (0.304 s), wake 1 to wake 2 (120.361 s), wake 2 to 3 (0.112 s), wake 3 to now (0.032 s).
    expect(asleep.map(i => Math.round(i.seconds * 1000) / 1000)).toEqual([0.304, 120.361, 0.112, 0.032]);
    const totals = wakeTotals(carried);
    expect(totals.asleep_s).toBeCloseTo(120.809, 3);
    expect(totals.asleep_s).toBeCloseTo(carried.totals.asleep_s, 3);
    expect(totals.awake_s).toBeCloseTo(2.152, 3);
    expect(totals.awake_s).toBeCloseTo(carried.totals.awake_s, 3);
  });

  it("adds processor time only over the wakes that reported it", () => {
    const totals = wakeTotals(carried);
    expect(totals.cpu_s).toBeCloseTo(0.6543, 6);
    expect(totals.cpu_wakes).toBe(2);
    expect(totals.reported_wall_s).toBeCloseTo(1.4967, 6);
    expect(totals.cpu_share).toBeCloseTo(0.6543 / 1.4967, 6);
  });

  it("draws intervals whose sums are the server's totals, in every state of the fixture", () => {
    for (const key of ["after_wake_1", "timer_due", "crashed", "carried_on", "awake", "stopped"] as const) {
      const view = fixture[key] as unknown as ActorView;
      const intervals = sleepIntervals(view);
      const sum = (kind: string) => intervals.filter(i => i.kind === kind).reduce((t, i) => t + i.seconds, 0);
      expect(sum("awake"), key).toBeCloseTo(view.totals.awake_s, 3);
      expect(sum("asleep"), key).toBeCloseTo(view.totals.asleep_s, 3);
      expect(sum("unknown"), key).toBe(0);
    }
  });

  it("counts an awake agent's running wake up to the read's now", () => {
    const awake = fixture.awake as unknown as ActorView;
    // Made 22:22:28.011, wake 1 began 22:22:28.070, read at 22:22:28.606: 0.059 s asleep, 0.536 s awake so far.
    expect(wakeRows(awake)[0]!.awake_s).toBe(0.536);
    expect(sleepIntervals(awake).map(i => [i.kind, Math.round(i.seconds * 1000) / 1000])).toEqual([["asleep", 0.059], ["awake", 0.536]]);
  });

  it("leaves a wake with no recorded end out of both awake and asleep, as the server's totals do", () => {
    // Wake 2 left open by a lab that stopped. The server's totals for it, worked out by hand: awake is wake 1 only
    // (0.947 s); not known is wake 2's start (22:22:26.367) to the read's now (22:22:27.033), 0.666 s; asleep is the
    // rest of the 122.278 s since 22:20:24.755, 120.665 s.
    const view = { ...crashed, wakes: crashed.wakes.map(w => w.n === 2 ? { ...w, ended_at: null, outcome: "ended_with_lab" as const } : w),
      totals: { ...crashed.totals, end_unknown: 1, awake_s: 0.947, unknown_s: 0.666, asleep_s: 120.665 } };
    const totals = wakeTotals(view);
    expect([totals.end_unknown, totals.awake_s, totals.unknown_s, totals.asleep_s]).toEqual([1, 0.947, 0.666, 120.665]);
    const intervals = sleepIntervals(view);
    const sum = (kind: string) => intervals.filter(i => i.kind === kind).reduce((t, i) => t + i.seconds, 0);
    expect(sum("unknown")).toBeCloseTo(0.666, 3);
    expect(sum("asleep")).toBeCloseTo(120.665, 3);
    // Once the lab's start has settled it, its time ends there.
    const settled = { ...view, wakes: view.wakes.map(w => w.n === 2 ? { ...w, settled_at: "2026-12-26T22:22:26.467+00:00" } : w) };
    expect(sleepIntervals(settled).filter(i => i.kind === "unknown")[0]!.seconds).toBeCloseTo(0.1, 3);
  });

  it("works out duration as the pricing page's examples do: seconds × 128 MB / 1 GB", () => {
    expect(DURABLE_OBJECT_GB).toBe(0.128);
    // The page's own example: 1,000,000 seconds * 128 MB / 1 GB = 128,000 GB-s.
    expect(gbSeconds(1_000_000)).toBeCloseTo(128_000, 6);
    expect(gbSeconds(carried.totals.awake_s)).toBeCloseTo(2.152 * 0.128, 9);
  });
});

describe("a turn's model calls, attempt by attempt", () => {
  it("shows which calls each attempt sent and which it replayed from the journal", () => {
    const table = callTable(turn2);
    expect(table.attempts).toEqual([1, 2]);
    expect(table.rows.map(r => [r.step, ...r.cells.map(c => c ? `${c.how}${c.call ? ` ${c.call}` : ""}` : "not reached")])).toEqual([
      ["c1", "sent 1", "replayed"],
      ["c2", "sent 2", "replayed"],
      ["c3", "sent 3", "replayed"],
      ["c4", "sent 4", "replayed"],
      ["c5", "not reached", "sent 5"],
    ]);
    expect(table.sent).toBe(5);
    expect(table.replayed).toBe(4);
  });

  it("gives no call numbers when the record's calls do not match the counts sent", () => {
    const short = { ...turn2, calls: turn2.calls.slice(0, 4) };
    expect(callTable(short).rows.flatMap(r => r.cells).every(c => !c || c.call == null)).toBe(true);
  });
});
