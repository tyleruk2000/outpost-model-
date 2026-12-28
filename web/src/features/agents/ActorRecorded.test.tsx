/**
 * Recorded on the owner’s Mac, against actorEvidence.json: the real runs of 26 December 2026 on
 * qwen3:1.7b and qwen3:0.6b after the change to one tool per reply (lab-05p), built from the
 * lab's own replies saved then. The expected values here are read from that file by hand (its
 * runs, wakes, totals and checks).
 */
import { fireEvent, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { renderWithApp } from "../../test/render";
import type { ActorView } from "./actorApi";
import evidence from "./actorEvidence.json";
import { gbSeconds, sleepIntervals, wakeRows } from "./actorMeasures";
import { ActorRecorded, RECORDED } from "./ActorRecorded";

const keeper = RECORDED.actors["greenhouse-keeper"].state as ActorView;

describe("the evidence file", () => {
  it("says it is from real runs, with the machine, Ollama's version, both models' digests, the load and the seeds", () => {
    expect(evidence.about.real_model).toBe(true);
    expect(evidence.about.ollama.version).toBe("0.40.16");
    expect(evidence.about.models.map(m => m.name)).toEqual(["qwen3:1.7b", "qwen3:0.6b"]);
    expect(evidence.about.models.every(m => /^[a-f0-9]{64}$/.test(m.digest))).toBe(true);
    expect(evidence.about.busy).toMatch(/load average/);
    expect(evidence.about.seeds).toMatch(/all five runs of a model sent seed 1 for the message and seed 2 for the timer/);
    expect(evidence.about.seeds).toMatch(/close to one run made five times, and 1 of 5 is what these runs did, not a pass rate/);
    for (const step of evidence.steps) expect(step.loadavg_1m).toBeGreaterThan(0);
  });

  it("holds five runs of the worked example a model, with the message as the fixture has it", () => {
    expect(RECORDED.example_runs["qwen3:1.7b"]).toHaveLength(5);
    expect(RECORDED.example_runs["qwen3:0.6b"]).toHaveLength(5);
    expect(RECORDED.example_runs["qwen3:1.7b"].filter(r => r.passed).map(r => r.actor)).toEqual(["greenhouse-keeper-5"]);
    expect(RECORDED.example_runs["qwen3:0.6b"].filter(r => r.passed)).toEqual([]);
    expect(evidence.about.message).toMatch(/^Greenhouse A's tomatoes were just planted\. Use remember to keep that\./);
  });

  it("has totals the wakes add up to: awake from each wake's start and end, asleep the gaps", () => {
    const awake = wakeRows(keeper).reduce((t, r) => t + (r.awake_s ?? 0), 0);
    expect(awake).toBeCloseTo(keeper.totals.awake_s, 2);
    const asleep = sleepIntervals(keeper).filter(i => i.kind === "asleep").reduce((t, i) => t + i.seconds, 0);
    expect(asleep).toBeCloseTo(keeper.totals.asleep_s, 2);
    expect(keeper.totals).toMatchObject({ wakes: 9, end_unknown: 0, calls_sent: 11, calls_replayed: 4 });
  });
});

describe("Recorded on the owner’s Mac", () => {
  it("gives each model's pass count, run by run, with the one-tool rule seen in the model's own requests", () => {
    renderWithApp(<ActorRecorded />);
    expect(screen.getByText("qwen3:1.7b: the worked example’s code check passed in 1 of 5 runs")).toBeVisible();
    expect(screen.getByText("qwen3:0.6b: the worked example’s code check passed in 0 of 5 runs")).toBeVisible();
    // The same requests again (seed 1 for the message, 2 for the timer): the shared rule gives no interval.
    expect(screen.getAllByText("No interval: the same request repeated, and nothing says what an interval over its repeats would cover.")).toHaveLength(2);
    const big = screen.getByRole("table", { name: /qwen3:1\.7b: the worked example, run by run/ });
    const rows = within(big).getAllByRole("row").slice(1);
    expect(rows.map(r => r.querySelector("th")?.textContent)).toEqual(
      ["greenhouse-keeper", "greenhouse-keeper-2", "greenhouse-keeper-3", "greenhouse-keeper-4", "greenhouse-keeper-5"]);
    for (const row of rows) expect(row.textContent).toMatch(/set_timer\(.*\): Not run: only the first tool in a reply runs; set_timer\(.*\): Ran/);
    expect(rows[4]!.textContent).toContain("Greenhouse A requires 24 litres of water.");
    expect(rows[4]!.textContent).toMatch(/Passed$/);
    expect(rows[0]!.textContent).toMatch(/Not passed: board$/);
    const small = screen.getByRole("table", { name: /qwen3:0\.6b: the worked example, run by run/ });
    expect(within(small).getAllByText("Nothing to deliver: no timer was set")).toHaveLength(5);
    expect(small.textContent).toContain("<remember key=\"greenhouse-a\"");
    expect(screen.getByText(/The prompt was not changed to make it pass/)).toBeVisible();
    expect(screen.getByText(/none looked up/)).toBeVisible();
    expect(screen.getByText(/The code check reads the agent’s files, not its steps, so it passed that one run although the look-up/)).toBeVisible();
    expect(screen.getByText(/not a pass rate/)).toBeVisible();
  });

  it("shows the crash at the chosen point carried on with one board line, and the later turns in the model's own words", () => {
    renderWithApp(<ActorRecorded />);
    const table = screen.getByRole("table", { name: /greenhouse-keeper \(qwen3:1\.7b\): each message/ });
    const turn2 = within(table).getAllByRole("row").find(r => r.querySelector("th")?.textContent === "2")!;
    expect(turn2.textContent).toContain("Greenhouse A requires 7.2 litres of water for its tomato plants.");
    expect(turn2.textContent).toMatch(/attempt 1 in wake 2: 3 sent, 0 replayed, ended by signal 9 at the chosen point “after the line is written, before the journal records it”; attempt 2 in wake 3: 1 sent, 3 replayed/);
    expect(screen.getByLabelText("board.txt of greenhouse-keeper").textContent).toBe(
      "Greenhouse A requires 7.2 litres of water for its tomato plants.  [key greenhouse-keeper/2/t3]\n");
    const turn6 = within(table).getAllByRole("row").find(r => r.querySelector("th")?.textContent === "6")!;
    expect(turn6.textContent).toMatch(/attempt 1 in wake 7: 1 sent, 0 replayed, ended by signal 9 at the chosen point/);
    expect(turn6.textContent).toContain("{\"name\": \"lookup_note\"");
  });

  it("measures every wake with its label, a recorded crash's chosen point, and the duration line worked out", () => {
    renderWithApp(<ActorRecorded />);
    const wakes = screen.getAllByRole("table", { name: /Each wake: one process’s life/ })[0]!;
    expect(within(wakes).getAllByText(/^Ended by signal 9 \(SIGKILL\)\. The crash point chosen was/)).toHaveLength(2);
    expect(within(wakes).getAllByText(/^Stopped: ended by signal 15 \(SIGTERM\)/)).toHaveLength(2);
    expect(within(wakes).getAllByText("not known: the process was killed before it could report").length).toBeGreaterThan(0);
    // 19.972 s awake × 128 MB / 1 GB = 2.556416 GB-s.
    expect(gbSeconds(keeper.totals.awake_s)).toBeCloseTo(2.556416, 6);
    expect(document.querySelector(".ag-actor-gbs")?.textContent).toMatch(/19\.972 s awake × 128 MB \/ 1 GB = 2\.556 GB-s, beside 1\.521 s of processor time/);
  });

  it("shows what Ollama did after Stop the process now, reading by reading, with the model reloading said", () => {
    renderWithApp(<ActorRecorded />);
    const first = screen.getByRole("table", { name: /The first stop: the Ollama runner’s processor time/ });
    const rows = within(first).getAllByRole("row").slice(1);
    const stop = rows.find(r => r.textContent?.includes("(the stop)"))!;
    expect(stop.querySelector("th")?.textContent).toBe("2.44 (the stop)");
    expect(rows.at(-1)!.textContent).toContain("2.34 s");
    expect(within(first).getByText("A new runner process")).toBeVisible();
    expect(screen.getByRole("table", { name: /The second stop/ })).toBeVisible();
    expect(screen.getByText(/In both runs Ollama had loaded the model again for the call/)).toBeVisible();
    expect(screen.getByText(/took 986\.8 ms before the first stop and 907\.0 ms/)).toBeVisible();
  });

  it("says a restart listed the timer as due and delivered nothing", () => {
    renderWithApp(<ActorRecorded />);
    expect(screen.getByText(/It listed the timer as due \(greenhouse-helper\/3\/t1, due for 21\.2 s\), the wakes were still 4 as before \(4\)/)).toBeVisible();
    fireEvent.click(screen.getAllByText("The same intervals as a table")[0]!);
    expect(screen.getByRole("table", { name: /Each interval since the agent was made/ })).toBeVisible();
  });
});
