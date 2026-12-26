/**
 * Recorded on the owner’s Mac, against actorEvidence.json: the real runs of 26 December 2026 on
 * qwen3:1.7b and qwen3:0.6b, built from the lab's own replies saved then. The expected
 * values here are read from that file by hand (its wakes, totals and checks).
 */
import { fireEvent, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { renderWithApp } from "../../test/render";
import type { ActorView } from "./actorApi";
import evidence from "./actorEvidence.json";
import { gbSeconds, sleepIntervals, wakeRows } from "./actorMeasures";
import { ActorRecorded, RECORDED } from "./ActorRecorded";

const big = RECORDED.actors["greenhouse-keeper"].state as ActorView;

describe("the evidence file", () => {
  it("says it is from real runs, with the machine, Ollama's version, both models' digests and the load", () => {
    expect(evidence.about.real_model).toBe(true);
    expect(evidence.about.ollama.version).toBe("0.40.16");
    expect(evidence.about.models.map(m => m.name)).toEqual(["qwen3:1.7b", "qwen3:0.6b"]);
    expect(evidence.about.models.every(m => /^[a-f0-9]{64}$/.test(m.digest))).toBe(true);
    expect(evidence.about.busy).toMatch(/load average/);
    for (const step of evidence.steps) expect(step.loadavg_1m).toBeGreaterThan(0);
  });

  it("has totals the wakes add up to: awake from each wake's start and end, asleep the gaps", () => {
    const awake = wakeRows(big).reduce((t, r) => t + (r.awake_s ?? 0), 0);
    expect(awake).toBeCloseTo(big.totals.awake_s, 2);
    const asleep = sleepIntervals(big).filter(i => i.kind === "asleep").reduce((t, i) => t + i.seconds, 0);
    expect(asleep).toBeCloseTo(big.totals.asleep_s, 2);
    expect(big.totals).toMatchObject({ wakes: 10, end_unknown: 0, calls_sent: 10, calls_replayed: 2 });
  });
});

describe("Recorded on the owner’s Mac", () => {
  it("says neither model passed the worked example, with each check's reason", () => {
    renderWithApp(<ActorRecorded />);
    expect(screen.getByText("qwen3:1.7b: the worked example’s code check did not pass (run when the example ended)")).toBeVisible();
    expect(screen.getByText("qwen3:0.6b: the worked example’s code check did not pass (run when the example ended)")).toBeVisible();
    expect(screen.getByText(/The same check run again after these extra turns also does not pass/)).toBeVisible();
    expect(screen.getAllByText(/Not passed: No entry in memory\.json contains 'tomato'\./)).toHaveLength(2);
    expect(screen.getByText(/Passed: 1 timer set \(wanted 1\)/)).toBeVisible();
    expect(screen.getByText(/the prompt was not changed to make it pass/)).toBeVisible();
    // Said before the results: the message does not ask for the board line the check wants.
    expect(screen.getByText(/It does not ask for the look-up, the sum or the board line/)).toBeVisible();
  });

  it("shows each turn in the model's own words and the crash carried on with one board line", () => {
    renderWithApp(<ActorRecorded />);
    const keeper = screen.getByRole("table", { name: /greenhouse-keeper \(qwen3:1\.7b\): each message/ });
    const turn3 = within(keeper).getAllByRole("row").find(r => r.querySelector("th")?.textContent === "3")!;
    expect(turn3.textContent).toContain("Greenhouse A's tomato plants need 10 litres of water today.");
    expect(turn3.textContent).toMatch(/attempt 1 in wake 3: 1 sent, 0 replayed, ended by signal 9 at the chosen point “after the line is written, before the journal records it”; attempt 2 in wake 4: 1 sent, 1 replayed/);
    expect(screen.getByLabelText("board.txt of greenhouse-keeper").textContent).toBe("Greenhouse A's tomato plants need 10 litres of water today.  [key greenhouse-keeper/3/t3]\n");
    const small = screen.getByRole("table", { name: /greenhouse-small \(qwen3:0\.6b\)/ });
    expect(small.textContent).toContain("None of the requested functions have been called.");
  });

  it("measures every wake with its label, a recorded crash's chosen point, and the duration line worked out", () => {
    renderWithApp(<ActorRecorded />);
    const wakes = screen.getByRole("table", { name: /Each wake: one process’s life/ });
    expect(within(wakes).getAllByText(/^Ended by signal 9 \(SIGKILL\)\. The crash point chosen was/)).toHaveLength(2);
    expect(within(wakes).getAllByText(/^Stopped: ended by signal 15 \(SIGTERM\)/)).toHaveLength(2);
    expect(within(wakes).getAllByText("not known: the process was killed before it could report").length).toBeGreaterThan(0);
    // 18.138 s awake × 128 MB / 1 GB = 2.321664 GB-s.
    expect(gbSeconds(big.totals.awake_s)).toBeCloseTo(2.321664, 6);
    expect(document.querySelector(".ag-actor-gbs")?.textContent).toMatch(/18\.138 s awake × 128 MB \/ 1 GB = 2\.322 GB-s, beside 1\.397 s of processor time/);
  });

  it("shows what Ollama did after Stop the process now, reading by reading", () => {
    renderWithApp(<ActorRecorded />);
    const runner = screen.getByRole("table", { name: /The Ollama runner’s processor time/ });
    const rows = within(runner).getAllByRole("row").slice(1);
    const stop = rows.find(r => r.textContent?.includes("(the stop)"))!;
    expect(stop.querySelector("th")?.textContent).toBe("2.15 (the stop)");
    expect(rows.at(-1)!.textContent).toContain("25.34 s");
    expect(screen.getByText(/^In one run, Ollama stopped generating within one reading of Stop the process now/)).toBeVisible();
    expect(screen.getByText(/took 68\.9 ms before and 59\.0 ms after the stop/)).toBeVisible();
  });

  it("says a restart listed the timer as due and delivered nothing", () => {
    renderWithApp(<ActorRecorded />);
    expect(screen.getByText(/It listed the timer as due \(greenhouse-keeper\/7\/t1, due for 24\.8 s\), the wakes were still 10 as before \(10\)/)).toBeVisible();
    fireEvent.click(screen.getAllByText("The same intervals as a table")[0]!);
    expect(screen.getByRole("table", { name: /Each interval since the agent was made/ })).toBeVisible();
  });
});
