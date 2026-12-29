import { act, fireEvent, screen, within } from "@testing-library/react";
import { beforeEach, expect, it } from "vitest";
import { fakeEventSource, eventSources, fakeFetch } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { A, B, compareRun } from "./compareFixtures";
import { WhereTimeGoes, ComparePhases } from "./WhereTimeGoes";

const zero = { data: 0, transfer: 0, forward: 0, backward: 0, optimiser: 0, evaluation: 0, checkpoint: 0, snapshot: 0, other: 0 };
function interval(start_step: number, step: number, data: number, forward: number) {
  return { type: "run.phases" as const, session: "session", run_id: A, start_step, step, steps: step - start_step + 1,
    seconds: { ...zero, data, forward }, elapsed_s: data + forward, logical_bytes: 2000, logical_mb_per_s: .002 / data,
    read_mode: "mapped" as const, location_name: "Loft share", device: "cpu" };
}
const run = compareRun(A, { config: { measure_phases: true } });
const url = `/api/runs/${A}/phases`;
beforeEach(() => fakeEventSource());

it("uses summed seconds and actual step counts and lets a learner inspect a different interval", async () => {
  fakeFetch({ [url]: { body: [interval(1, 10, .9, .1), interval(11, 11, .2, .8)] } });
  renderWithApp(<WhereTimeGoes run={run} />);
  expect(await screen.findByRole("img", { name: /time per training step/i })).toBeInTheDocument();
  expect(screen.getByText(/55%.*preparing the batch/i)).toBeInTheDocument();
  expect(screen.getByText(/181.8 ms/)).toBeInTheDocument(); // 2000 ms / 11 updates
  expect(screen.getByText(/Loft share/)).toBeInTheDocument();
  expect(screen.getByText(/recorded training device/i)).toHaveTextContent("CPU");
  expect(screen.getByText(/4,000 bytes/)).toHaveTextContent(/update batches/i);
  expect(screen.getByText(/4,000 bytes/)).toHaveTextContent(/evaluation reads.*timed separately/i);
  const slider = screen.getByRole("slider", { name: "Inspect a group of steps" });
  expectEveryControlExplained();
  slider.focus();
  fireEvent.change(slider, { target: { value: "0" } });
  expect(screen.getByRole("table", {name: /steps 1–10/i})).toBeInTheDocument();
  const table = screen.getByRole("table", {name: /steps 1–10/i});
  expect(within(within(table).getByText("Preparing the batch").closest("tr")!).getByText("90")).toBeInTheDocument();
});

it("keeps a live interval heard before the first response and deduplicates a replay", async () => {
  let resolve!: (response: Response) => void;
  fakeFetch({ [url]: () => new Promise<Response>(r => { resolve = r; }) });
  renderWithApp(<WhereTimeGoes run={run} />);
  expect(screen.getByText(/loading the phase timings/i)).toBeInTheDocument();
  const row = interval(1, 5, .9, .1);
  act(() => eventSources[0]!.emit(row));
  await act(async () => resolve(new Response(JSON.stringify([]))));
  act(() => eventSources[0]!.emit(row));
  expect(await screen.findByText(/200 ms per step across 5 measured steps/i)).toBeInTheDocument();
});

it("shows legacy, error, and empty states independently in Compare", async () => {
  fakeFetch({ [url]: { status: 500, body: {error:{code:"read_failed", message:"Could not read intervals",hint:"Reconnect"}} },
    [`/api/runs/${B}/phases`]: {body: []} });
  const old = compareRun("cccccc333333");
  renderWithApp(<ComparePhases runs={[run, compareRun(B, {config: { measure_phases: true }}), old]} />);
  expect(await screen.findByText("Could not read intervals")).toBeInTheDocument();
  expect(screen.getByText(/no completed timing interval/i)).toBeInTheDocument();
  expect(screen.getByText(/phase timing was off or unavailable/i)).toBeInTheDocument();
});

it("compares real per-step durations independently for each run", async () => {
  fakeFetch({ [url]: {body:[interval(1, 10, 1, 2)]}, [`/api/runs/${B}/phases`]: {body:[{...interval(1, 2, 2, 1), run_id:B, location_name:"Lab data folder", read_mode:"memory", device:"mps"}]} });
  renderWithApp(<ComparePhases runs={[run, compareRun(B, {config:{measure_phases:true}})]} />);
  expect(await screen.findByText(/300 ms per step across 10 measured steps/i)).toBeInTheDocument();
  expect(await screen.findByText(/1,500 ms per step across 2 measured steps/i)).toBeInTheDocument();
  expect(within(screen.getByRole("region", {name:`Phase timings for ${A}`})).getByText(/recorded training device/i)).toHaveTextContent("CPU");
  expect(within(screen.getByRole("region", {name:`Phase timings for ${B}`})).getByText(/recorded training device/i)).toHaveTextContent("mps");
  expect(screen.getAllByText("Preparing the batch").length).toBeGreaterThanOrEqual(2);
});

it("focuses the timing heading when the run is opened at its anchor", async () => {
  fakeFetch({[url]: {body:[interval(1, 2, .3, .7)]}});
  renderWithApp(<WhereTimeGoes run={run} />, {path:`/runs/${A}#where-the-time-goes`});
  expect(await screen.findByRole("heading", {name:"Where the time goes"})).toHaveFocus();
});

it.each(["Runs", "Compare"])("%s only claims coverage through the latest published timing interval while training", async view => {
  fakeFetch({[url]: {body: []}});
  const staleDetail = { ...run, status: "running" as const, step: 0 };
  renderWithApp(view === "Runs" ? <WhereTimeGoes run={staleDetail} /> : <ComparePhases runs={[staleDetail]} />);
  await screen.findByText("No completed timing interval");
  act(() => eventSources[0]!.emit(interval(1, 10, .5, .5)));
  await screen.findByText(/100 ms per step across 10 measured steps/i);
  act(() => eventSources[0]!.emit({type: "run.step", run_id: A, step: 15, loss: 1.8, tokens_per_s: 128, lr: .001, grad_norm: .5}));
  expect(document.body).not.toHaveTextContent("10 of 10 completed steps");
  expect(screen.getByText(/latest timed step is 10/i)).toBeInTheDocument();
  act(() => eventSources[0]!.emit(interval(11, 20, .4, .6)));
  expect(await screen.findByText(/latest timed step is 20/i)).toHaveTextContent("2 recorded intervals");
});

// lab-7va: the weight measurement has its own phase; intervals from before lack its key.
function measuredInterval(start_step: number, step: number, measurement: number) {
  const row = interval(start_step, step, .2, .3);
  return { ...row, seconds: { ...row.seconds, optimiser: .1, weight_measurement: measurement }, elapsed_s: row.elapsed_s + .1 + measurement };
}
const measuring = compareRun(A, { config: { measure_phases: true, measure_weight_updates: true } });
const OLD_NOTE = "The optimiser phase includes the optional weight measurement.";

it("keeps the old note and no measurement row when every interval is from before the phase existed", async () => {
  fakeFetch({ [url]: { body: [interval(1, 10, .9, .1)] } });
  renderWithApp(<WhereTimeGoes run={measuring} />);
  expect(await screen.findByText(OLD_NOTE)).toBeInTheDocument();
  expect(screen.queryByText("Measuring weight movement")).not.toBeInTheDocument();
  expect(document.body).not.toHaveTextContent("NaN");
});

it("shows the measurement's own row, without the old note, when every interval records it", async () => {
  fakeFetch({ [url]: { body: [measuredInterval(1, 10, .4)] } });
  renderWithApp(<WhereTimeGoes run={measuring} />);
  const table = await screen.findByRole("table", { name: /steps 1–10 · phase breakdown/i });
  const row = within(table).getByText("Measuring weight movement").closest("tr")!;
  expect(within(row).getByText("40")).toBeInTheDocument(); // 400 ms over 10 steps
  expect(screen.queryByText(OLD_NOTE)).not.toBeInTheDocument();
  expect(document.body).not.toHaveTextContent("NaN");
});

it("labels the measurement's row with the steps it covers when old and new intervals are mixed", async () => {
  fakeFetch({ [url]: { body: [interval(1, 10, .9, .1), measuredInterval(11, 20, .4)] } });
  renderWithApp(<WhereTimeGoes run={measuring} compact />);
  const table = await screen.findByRole("table", { name: "All measured steps" });
  const row = within(table).getByText(/Measuring weight movement \(steps 11–20\)/).closest("tr")!;
  // 400 ms over the 10 steps that recorded it, not over all 20.
  expect(within(row).getByText("40")).toBeInTheDocument();
  expect(screen.getByText("Up to step 10, the optimiser phase includes the optional weight measurement.")).toBeInTheDocument();
  expect(document.body).not.toHaveTextContent("NaN");
});

it("never shows the measurement's row for a run that does not measure weight updates", async () => {
  fakeFetch({ [url]: { body: [{ ...interval(1, 10, .9, .1), seconds: { ...zero, data: .9, forward: .1, weight_measurement: 0 } }] } });
  renderWithApp(<WhereTimeGoes run={run} compact />);
  await screen.findByRole("table", { name: "All measured steps" });
  expect(screen.queryByText(/Measuring weight movement/)).not.toBeInTheDocument();
  expect(screen.queryByText(OLD_NOTE)).not.toBeInTheDocument();
});
