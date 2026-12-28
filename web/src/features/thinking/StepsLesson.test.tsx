import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { expect, it } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { outsideSentence, pct, StepsLesson } from "./StepsLesson";
import type { StepsJob, StepsOverview, StepsRecord } from "./stepsApi";
import fixture from "./stepsTestRecord.json";

// A record made by the server's own training code with 20 updates (stepsTestRecord.json): real output, not a result.
// It was made before the first update's learning rate was fixed (6 December 2026); it is only drawn here, not quoted.
const record = fixture.record as unknown as StepsRecord;
const base = "/api/thinking/steps";
const overview: StepsOverview = {
  settings: record.settings, step_choices: [1000, 2000, 4000], max_seeds: 3, checks: 8, trained_problems: 7800,
  held_pairs: 300, checked: 200, examples: fixture.examples as StepsOverview["examples"], recorded: null, runs: [], runs_total: 0, active: null,
};
const row = { id: record.id!, created_at: record.created_at!, steps: 20, seeds: [0, 1], right: { direct: 0, steps: 0, filler: 0 } };
const recorded = { ...record, id: undefined, created_at: undefined, recorded_at: "2026-12-06", machine: "Darwin 24.6.0, arm64 (15.6.1)", python: "3.15.2", threads: 8 };

it("shows a loading state while the exercise opens", () => {
  fakeFetch({ [base]: () => new Promise(() => {}) });
  renderWithApp(<StepsLesson />);
  expect(screen.getByText("Opening the worked-steps exercise…")).toBeInTheDocument();
});

it("shows the server's error when the exercise cannot open", async () => {
  fakeFetch({ [base]: { status: 500, body: { error: { code: "boom", message: "The exercise could not be read.", hint: "Try again." } } } });
  renderWithApp(<StepsLesson />);
  expect(await screen.findByText("The exercise could not be read.")).toBeVisible();
});

it("opens with the three forms drawn from the server's own lines, an empty result and nothing trained", async () => {
  const calls = fakeFetch({ [base]: { body: overview } });
  renderWithApp(<StepsLesson />);
  expect(await screen.findByRole("heading", { name: "Can a small model learn to show its working?" })).toBeVisible();
  const forms = screen.getByRole("heading", { name: "1. One problem, written three ways" }).closest("section")!;
  expect(within(forms).getByText("7+8=15, 4+3+1=8")).toBeVisible();
  expect(within(forms).getByText("...............")).toBeVisible();
  expect(screen.getByText("You have not trained it yet")).toBeVisible();
  expect(screen.getByRole("button", { name: "Recorded on the lab’s Mac" })).toBeDisabled();
  expect(calls.mock.calls.filter(([, init]) => init?.method === "POST")).toHaveLength(0);
  expectEveryControlExplained();
});

it("shows a saved run: share right per form, the curve, what each model wrote and the steps check", async () => {
  fakeFetch({ [base]: { body: { ...overview, runs: [row], runs_total: 1 } }, [`${base}/runs/${record.id}`]: { body: record } });
  renderWithApp(<StepsLesson />);
  const strip = await screen.findByRole("region", { name: "Share right on problems never trained on" });
  expect(within(strip).getByText("Answer only")).toBeVisible();
  expect(within(strip).getAllByText("0%")).toHaveLength(3);
  expect(screen.getByText(/Share right as training went on\./)).toBeVisible();
  const table = screen.getByRole("table", { name: "What each model wrote" });
  const first = record.arms.find(a => a.form === "direct" && a.seed === 0)!.answers[0]!;
  expect(within(table).getByRole("rowheader", { name: `${first.a}+${first.b} = ${first.a + first.b}` })).toBeVisible();
  expect(screen.getByRole("table", { name: "The steps model’s working, checked" })).toBeVisible();
  expectEveryControlExplained();
});

it("labels the recorded result with its machine and date", async () => {
  fakeFetch({ [base]: { body: { ...overview, recorded } } });
  renderWithApp(<StepsLesson />);
  expect(await screen.findByText(/Recorded on 2026-12-06 on Darwin 24\.6\.0, arm64 \(15\.6\.1\), Python 3\.15\.2/)).toBeVisible();
  expect(screen.getByText(/on the CPU with 8 threads, by scripts\/record_steps_training\.py/)).toBeVisible();
  expect(screen.getByText(/the same seed can give different numbers with another\s+thread count/)).toBeVisible();
  expect(screen.getByRole("button", { name: "Recorded on the lab’s Mac" })).toHaveAttribute("aria-pressed", "true");
  fireEvent.click(screen.getByRole("button", { name: "Your runs" }));
  expect(screen.getByText("You have not trained it yet")).toBeVisible();
});

// The recorded run's finals (server/modellab/thinking/steps_recorded.json): answer only 146, 196 and 194 of 200 over seeds 0 to 2.
const RECORDED_FINALS: Record<string, number[]> = { direct: [146, 196, 194], steps: [200, 200, 200], filler: [3, 4, 4] };
const withFinals = (from: StepsRecord): StepsRecord => ({ ...from, seeds: [0, 1, 2], arms: (["direct", "steps", "filler"] as const).flatMap(form => {
  const arm = from.arms.find(a => a.form === form)!;
  return [0, 1, 2].map(seed => ({ ...arm, seed, final: { ...arm.final, right: RECORDED_FINALS[form]![seed]!, checked: 200 } }));
}) });

it("gives each trained model's count its interval over the problems, and says when another seed lies outside it", async () => {
  const finals = withFinals(recorded as StepsRecord);
  expect(outsideSentence(finals.arms, "direct")).toBe("Answer only: seed 0 was right on 146 of 200, 95% interval 0.66 to 0.79, and seed 1 (196) and seed 2 (194) lie outside it: an interval over these problems says nothing about another training run.");
  expect(outsideSentence(finals.arms, "filler")).toBeNull();
  fakeFetch({ [base]: { body: { ...overview, recorded: finals } } });
  renderWithApp(<StepsLesson />);
  const table = await screen.findByRole("table", { name: /^Right on the held-back problems, for each way of writing/ });
  expect(within(table).getAllByRole("row")).toHaveLength(10);
  expect(table).toHaveTextContent("146 of 200 problems (95% interval 0.66 to 0.79)");
  expect(table).not.toHaveTextContent("drawn the same way");
  expect(screen.getByText(/^Each 95% interval \(Wilson\) is for problems drawn the same way; it says nothing about problems of another kind or another training run\./)).toBeVisible();
  expect(screen.getByText(/^Answer only: seed 0 was right on 146 of 200/)).toBeVisible();
});

it("shows the error when a saved run cannot be read", async () => {
  fakeFetch({ [base]: { body: { ...overview, runs: [row], runs_total: 1 } },
    [`${base}/runs/${record.id}`]: { status: 409, body: { error: { code: "steps_run_damaged", message: "This saved worked-steps run could not be verified.", hint: null } } } });
  renderWithApp(<StepsLesson />);
  expect(await screen.findByText("This saved worked-steps run could not be verified.")).toBeVisible();
});

it("trains with the chosen settings, shows progress and offers Stop", async () => {
  const posted: unknown[] = [];
  const job: StepsJob = { id: "j1", state: "running", started_at: "2026-12-06T12:00:00Z", steps: 2000, seeds: [0, 1], arm: 1, arms: 6,
    form: "steps", seed: 0, curve: [{ ...record.arms[1]!.curve[1]!, step: 500 }], done: [{ form: "direct", seed: 0, ...record.arms[0]!.final }],
    run_id: null, error: null };
  fakeFetch({ [base]: { body: overview }, [`POST ${base}/runs`]: (init: RequestInit | undefined) => {
    posted.push(JSON.parse(String(init?.body))); return { status: 202, body: job }; }, [`${base}/jobs/j1`]: { body: job } });
  renderWithApp(<StepsLesson />);
  fireEvent.change(await screen.findByRole("combobox", { name: "Seeds" }), { target: { value: "2" } });
  fireEvent.change(screen.getByRole("combobox", { name: "Updates per model" }), { target: { value: "2000" } });
  fireEvent.click(screen.getByRole("button", { name: "Train the three models" }));
  await waitFor(() => expect(posted).toEqual([{ seeds: 2, steps: 2000 }]));
  expect(await screen.findByText(/Training model 2 of 6:/)).toBeVisible();
  expect(screen.getByText(/update 500 of 2,000/)).toBeVisible();
  expect(screen.getByRole("button", { name: "Stop training" })).toBeEnabled();
  expect(screen.getByRole("button", { name: "Train the three models" })).toBeDisabled();
  expectEveryControlExplained();
});

it("shows why training was refused", async () => {
  fakeFetch({ [base]: { body: overview }, [`POST ${base}/runs`]: { status: 409, body: { error: { code: "steps_busy",
    message: "A worked-steps run is already training.", hint: "Wait for it to finish or stop it, then try again." } } } });
  renderWithApp(<StepsLesson />);
  fireEvent.click(await screen.findByRole("button", { name: "Train the three models" }));
  expect(await screen.findByText("A worked-steps run is already training.")).toBeVisible();
});

it("writes a share to one decimal place, as the chart does, without rounding a half the wrong way", () => {
  expect(pct(531 / 600)).toBe("88.5%");
  expect(pct(7 / 200)).toBe("3.5%");
  expect(pct(0)).toBe("0%");
  expect(pct(1)).toBe("100%");
  expect(pct(1 / 3)).toBe("33.3%");
});
