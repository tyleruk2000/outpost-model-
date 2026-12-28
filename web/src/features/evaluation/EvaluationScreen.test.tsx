import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch, type Routes as Replies } from "../../test/fakes";
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import { renderWithApp } from "../../test/render";
import { EvaluationScreen } from "./EvaluationScreen";
import { POLL_MS } from "./evaluationApi";
import fixture from "./evaluationFixture.json";

// Every reply is the server's own (server/tests/test_evaluation_fixture.py), made through its
// routes against the tests' scripted stand-in for Ollama: no figure here is about a real model.
expect(fixture.real_model).toBe(false);

const B = "/api/evaluation";
const SET = fixture.set;
const COMPLETE = fixture.run_complete;
const report = (scorer: string) => `${B}/sets/garden/report?scorer=${scorer}&simulations=false`;
/** The finished lab, every run listed; the set as it was before its look at the held-out cases. */
const overview = { ...fixture.overview, sets: fixture.overview.sets.map(s => ({ ...s, held_out_looks: 0 })) };
const base: Replies = {
  [B]: { body: overview },
  [`${B}/sets/garden`]: { body: SET },
  [report("tolerant")]: { body: fixture.report },
  [report("strict")]: { body: fixture.report },
  ...Object.fromEntries([fixture.run_complete, fixture.run_stopped, fixture.run_resumed, fixture.run_failed, fixture.held_out_run, fixture.judge_run]
    .map(run => [`${B}/runs/${run.id}`, { body: run }])),
  [`POST ${B}/plans`]: { body: fixture.plan },
};

function mount(routes: Replies = {}, path = "/evaluation/score") {
  const net = fakeFetch({ ...base, ...routes });
  renderWithApp(<Routes><Route path="/evaluation/*" element={<EvaluationScreen />} /></Routes>, { path });
  return net;
}
const sent = (net: ReturnType<typeof fakeFetch>) => net.mock.calls.map(([input, init]) =>
  `${(init?.method ?? "GET").toUpperCase()} ${String(input).replace(/^https?:\/\/[^/]+/, "")}`);

beforeEach(() => window.sessionStorage.clear());
afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); });

it("shows a loading state while the sets and runs are read", async () => {
  mount({ [B]: () => new Promise(() => undefined) });
  expect(await screen.findByText("Reading the evaluation sets and runs…")).toBeInTheDocument();
});

it("shows the server's words with a retry when the lab cannot be read", async () => {
  mount({ [B]: { status: 500, body: { error: { code: "broken", message: "The evaluation folder is unreadable.", hint: "Check the data folder." } } } });
  expect(await screen.findByText("The evaluation folder is unreadable.")).toBeInTheDocument();
  expect(screen.getByText("Check the data folder.")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Try again" })).toBeInTheDocument();
});

it("says there is no set yet and opens the garden set from a press", async () => {
  const user = userEvent.setup();
  const net = mount({ [B]: { body: fixture.overview_empty }, [`POST ${B}/sets`]: { body: SET } }, "/evaluation");
  expect(await screen.findByText("No set yet")).toBeInTheDocument();
  expect(sent(net).filter(call => call.startsWith("POST"))).toEqual([]);
  expectEveryControlExplained();
  await user.click(screen.getByRole("button", { name: "Open the garden set" }));
  await waitFor(() => expect(sent(net)).toContain(`POST ${B}/sets`));
  const post = net.mock.calls.find(([input, init]) => String(input).endsWith(`${B}/sets`) && init?.method === "POST")!;
  expect(JSON.parse(String(post[1]!.body))).toEqual({ from: "garden" });
});

it("the Score step with no set sends to the cases first", async () => {
  mount({ [B]: { body: fixture.overview_empty } });
  expect(await screen.findByText("No set yet")).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Open the cases" })).toHaveAttribute("href", "/evaluation/cases");
});

it("lists the cases, keeps an edit with the server's check and shows its refusal in its words", async () => {
  const user = userEvent.setup();
  const net = mount({ [`PUT ${B}/sets/garden`]: fixture.part_scored }, "/evaluation/cases");
  const table = await screen.findByRole("table", { name: /The cases of Garden watering/ });
  expect(within(table).getAllByRole("row")).toHaveLength(SET.cases.length + 1);
  expect(screen.getByText(/Looks at the held-out cases so far: 0/)).toBeInTheDocument();
  await expectGlossaryAtFirstUseSoon();
  await user.click(screen.getByRole("button", { name: "Edit case t001" }));
  expect(screen.getByRole("heading", { name: "Case t001" })).toHaveFocus();
  expectEveryControlExplained();
  await user.selectOptions(screen.getByRole("combobox", { name: "Part" }), "held-out");
  await user.click(screen.getByRole("button", { name: "Save the case" }));
  expect(await screen.findByText(fixture.part_scored.body.error.message)).toBeInTheDocument();
  const put = net.mock.calls.find(([, init]) => init?.method === "PUT")!;
  expect(JSON.parse(String(put[1]!.body)).cases.find((c: { id: string }) => c.id === "t001").part).toBe("held-out");
});

it("opens the Score step without sending anything to Ollama: only the plan is asked of the lab", async () => {
  const net = mount();
  expect(await screen.findByText(/48 calls planned/)).toBeInTheDocument();
  const posts = sent(net).filter(call => call.startsWith("POST"));
  expect(new Set(posts)).toEqual(new Set([`POST ${B}/plans`]));
  expect(sent(net).some(call => call.includes("/held-out") || call.includes("/connect") || call.includes("/calls/"))).toBe(false);
  await expectGlossaryAtFirstUseSoon();
  expectEveryControlExplained();
});

it.each([
  ["over the call limit", fixture.plan_over_limit],
  ["with no room in the saved replies", fixture.plan_store_full],
  ["of a model the lab has not listed", fixture.plan_not_listed],
])("shows a plan %s refused, each reason by its field, and keeps Start off", async (_, refused) => {
  mount({ [`POST ${B}/plans`]: { body: refused } });
  const box = await screen.findByText("This plan cannot start:");
  const list = box.parentElement!;
  for (const r of refused.refusals) expect(within(list).getByText(new RegExp(r.message.slice(0, 30).replace(/[()]/g, ".")))).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Start" })).toBeDisabled();
  // A refused plan sends nothing, so it is not said to have nothing to send.
  expect(screen.queryByText(/to send\. Time:/)).toBeNull();
});

it("starts a run from a press, moves the focus to its status line and reads it again while it goes", async () => {
  const user = userEvent.setup();
  const going = fixture.run_going;
  const net = mount({
    [`POST ${B}/runs`]: { body: fixture.run_started },
    [`${B}/runs/${going.id}`]: { body: going },
  }, "/evaluation/score");
  const start = await screen.findByRole("button", { name: "Start" });
  await waitFor(() => expect(start).toBeEnabled());
  await user.click(start);
  await waitFor(() => expect(screen.getByText(/^Running\./)).toBeInTheDocument());
  await waitFor(() => expect(screen.getByText(/^Running\./).closest(".ev-status")).toHaveFocus());
  expect(screen.getByRole("button", { name: "Stop" })).toBeEnabled();
  expect(sent(net)).toContain(`POST ${B}/runs`);
});

it("reads a run going every 2 seconds, stops reading once it ends and reads the report once then", async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  let reads = 0;
  const going = fixture.run_going;
  const net = mount({
    [B]: { body: fixture.overview_going },
    [`${B}/runs/${going.id}`]: () => { reads += 1; return { body: reads < 3 ? going : COMPLETE }; },
  });
  await screen.findByText(/^Running\./);
  expect(reads).toBe(1);
  await act(async () => { await vi.advanceTimersByTimeAsync(POLL_MS); });
  expect(reads).toBe(2);
  await act(async () => { await vi.advanceTimersByTimeAsync(POLL_MS); });
  await screen.findByText(/^Complete\./);
  const reports = sent(net).filter(call => call.includes("/report")).length;
  await act(async () => { await vi.advanceTimersByTimeAsync(POLL_MS * 5); });
  expect(reads).toBe(3);
  expect(sent(net).filter(call => call.includes("/report")).length).toBe(reports);
});

it("stops a run going from a press and offers Resume once it has stopped", async () => {
  const user = userEvent.setup();
  const stopped = fixture.run_stopped;
  let state: "going" | "stopped" = "going";
  const net = mount({
    [B]: { body: { ...fixture.overview_going, running: { ...fixture.run_going, id: stopped.id } } },
    [`${B}/runs/${stopped.id}`]: () => ({ body: state === "going" ? { ...fixture.run_going, id: stopped.id } : stopped }),
    [`POST ${B}/runs/${stopped.id}/stop`]: () => { state = "stopped"; return { body: fixture.stop }; },
    [`POST ${B}/runs/${stopped.id}/resume`]: { body: fixture.run_resumed },
  }, `/evaluation/score?run=${stopped.id}`);
  await user.click(await screen.findByRole("button", { name: "Stop" }));
  await screen.findByText(/^Stopped\./);
  await waitFor(() => expect(screen.getByText(/^Stopped\./).closest(".ev-status")).toHaveFocus());
  expectEveryControlExplained();
  await user.click(screen.getByRole("button", { name: "Resume" }));
  await waitFor(() => expect(sent(net)).toContain(`POST ${B}/runs/${stopped.id}/resume`));
});

it("shows a failed run's error in the server's words", async () => {
  mount({}, `/evaluation/score?run=${fixture.run_failed.id}`);
  expect(await screen.findAllByText(fixture.run_failed.error!.message)).not.toHaveLength(0);
  expect(screen.getByRole("button", { name: "Resume" })).toBeInTheDocument();
  const alert = screen.getAllByRole("alert").find(a => a.textContent?.includes(fixture.run_failed.error!.message));
  expect(alert).toBeDefined();
  expect(within(alert!).getByText(fixture.run_failed.error!.code)).toBeInTheDocument();
  expect(screen.queryByText("Something went wrong.")).toBeNull();
});

it("shows a finished run's grid in words, opens a reply by keyboard, and draws each setting's pass rate with the seed it uses", async () => {
  const user = userEvent.setup();
  const row = SET.cases.find(c => COMPLETE.case_ids.includes(c.id))!.id;
  const first = COMPLETE.lines.find(line => line.seed === 1 && line.case === row && line.prompt === COMPLETE.spec.prompts[0] && line.model === COMPLETE.spec.models[0])!;
  mount({ [`${B}/sets/garden/calls/${first.key}`]: { body: fixture.call } }, `/evaluation/score?run=${COMPLETE.id}`);
  const grid = await screen.findByRole("table", { name: /Each call’s outcome/ });
  const cells = within(grid).getAllByRole("button");
  expect(cells[0]).toHaveAttribute("tabindex", "0");
  expect(cells.filter(cell => cell.getAttribute("tabindex") === "0")).toHaveLength(1);
  cells[0]!.focus();
  await user.keyboard("{ArrowRight}");
  expect(cells[1]).toHaveFocus();
  await user.keyboard("{Home}{Enter}");
  expect(await screen.findByText(/The plants need water\./)).toBeInTheDocument();
  expect(screen.getByRole("heading", { name: new RegExp(`^Case ${first.case}, prompt`) })).toHaveFocus();
  // The scorer table: both settings' pass rates, the seed and the cases they are over.
  expect(await screen.findAllByText(/12 of 12 cases/)).not.toHaveLength(0);
  expect(screen.getByText(/at the setting’s smallest seed \(seed 1\)/)).toBeInTheDocument();
  expect(screen.getByText(/12 of the 12 planned tuning cases/)).toBeInTheDocument();
  expect(document.body.textContent).not.toMatch(/significan|better/i);
});

it("says why a pass rate has no interval when too few cases are finished", async () => {
  mount({ [report("tolerant")]: { body: fixture.report_too_few } }, `/evaluation/score?run=${fixture.run_stopped.id}`);
  expect(await screen.findByText(/1 of the 6 planned tuning cases/)).toBeInTheDocument();
  expect(screen.getAllByText(/no interval is shown below 5 cases/).length).toBeGreaterThan(0);
});

it("counts calls not ok, and the load, of the tuning runs only: a held-out run's are not the scorer table's", async () => {
  const held = fixture.held_out_run;
  const withHeld = { ...fixture.report, runs: [...fixture.report.runs, { ...held.summary, id: held.id, state: held.state,
    not_ok: [{ n: 1, case: "h001", prompt: "steps", model: "qwen3:0.6b", seed: 1, ended: "timed_out" }] }] };
  mount({ [report("tolerant")]: { body: withHeld } }, `/evaluation/score?run=${COMPLETE.id}`);
  expect(await screen.findByText("Every call held ended ok, so none is left out.")).toBeInTheDocument();
  expect(screen.queryByText(new RegExp(`Run …${held.id.slice(-6)}`))).toBeNull();
});

it("never shows a held-out outcome in the grid: a held-out run's cells say only held out", async () => {
  mount({}, `/evaluation/score?run=${fixture.held_out_run.id}`);
  const grid = await screen.findByRole("table", { name: /Each call’s outcome/ });
  const texts = within(grid).getAllByRole("button").map(cell => cell.textContent);
  expect(texts.every(text => text?.startsWith("held out"))).toBe(true);
});

it("says nothing of a held-out reply cut off, and says where the count of looks is the set's own", async () => {
  const held = fixture.held_out_run;
  const cut = { ...held, lines: held.lines.map(line => ({ ...line, cut_off: true })) };
  mount({ [`${B}/runs/${held.id}`]: { body: cut } }, `/evaluation/score?run=${held.id}`);
  const grid = await screen.findByRole("table", { name: /Each call’s outcome/ });
  expect(within(grid).queryByText(/cut off/)).toBeNull();
  expect(screen.getByText(/The count is this set’s own: another set holding the same cases/)).toBeInTheDocument();
});

it("starts the held-out run without counting a look, then looks once, counts it and moves the focus there", async () => {
  const user = userEvent.setup();
  let pressed = 0;
  const net = mount({
    [`POST ${B}/sets/garden/held-out`]: () => { pressed += 1; return { body: pressed === 1 ? fixture.held_out_started : fixture.held_out_look }; },
  }, `/evaluation/score?run=${COMPLETE.id}`);
  const check = await screen.findByRole("button", { name: "Check on the held-out cases" });
  expect(screen.getByText(/Looks at the held-out cases of Garden watering so far: 0\./)).toBeInTheDocument();
  expect(screen.queryByText(/Held-out cases:/)).toBeNull();
  await user.click(check);
  const started = await screen.findByText(/^Started a run of .* No look is counted\./);
  await waitFor(() => expect(started).toHaveFocus());
  expect(screen.queryByText(/100 of 100 cases/)).toBeNull();
  await user.click(screen.getByRole("button", { name: "Check on the held-out cases" }));
  const heading = await screen.findByRole("heading", { name: /^Look 1 at the held-out cases/ });
  expect(heading).toHaveFocus();
  expect(screen.getByText(/This was the first look at this set’s held-out cases, and it is counted/)).toBeInTheDocument();
  expect(screen.getByText(/100 of 100 cases/)).toBeInTheDocument();
  const body = JSON.parse(String(net.mock.calls.filter(([input]) => String(input).endsWith("/held-out"))[0]![1]!.body));
  expect(body).toEqual({ setting: fixture.report.settings[0]!.id, start: true });
});

/** The overview with the held-out run in another state (its record as the overview lists it). */
const withHeldRun = (change: Record<string, unknown>) => ({ ...overview, runs: overview.runs.map(r => r.id === fixture.held_out_run.id ? { ...r, ...change } : r) });

it("resumes a stopped held-out run instead of starting another, counts no look and shows no held-out figure", async () => {
  const user = userEvent.setup();
  const held = fixture.held_out_run;
  const stopped = { ...held, state: "stopped", progress: { ...held.progress!, held: 37, ok: 37, sent: 37 } };
  const net = mount({
    [B]: { body: withHeldRun({ state: "stopped", progress: stopped.progress }) },
    [`${B}/runs/${held.id}`]: { body: { ...stopped, summary: { ...held.summary, state: "stopped", held: 37, scored: 37, sent: 37 } } },
    [`POST ${B}/runs/${held.id}/resume`]: { body: { ...fixture.held_out_started.run, resumed_from: held.id } },
  }, `/evaluation/score?run=${COMPLETE.id}`);
  expect(await screen.findByText(/The held-out run of this setting stopped after 37 of its 100 calls/)).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Check on the held-out cases" })).toBeNull();
  await user.click(screen.getByRole("button", { name: "Resume the held-out run" }));
  await waitFor(() => expect(sent(net)).toContain(`POST ${B}/runs/${held.id}/resume`));
  expect(sent(net).some(call => call.endsWith("/held-out"))).toBe(false);
  const line = await screen.findByText(/^Resumed the held-out run of .* No look is counted, and nothing held-out is shown\./);
  await waitFor(() => expect(line).toHaveFocus());
  expect(screen.queryByText(/Held-out cases:/)).toBeNull();
});

it("after a held-out run whose calls did not all end ok, offers a counted look at the scored cases only and says how many it covers", async () => {
  const user = userEvent.setup();
  const held = fixture.held_out_run;
  const partial = { ...fixture.held_out_look, scored: 97, held_out: { ...fixture.held_out_look.held_out!, held_out: { ...fixture.held_out_look.held_out!.held_out, n: 97 } } };
  const net = mount({
    [B]: { body: withHeldRun({ progress: { ...held.progress!, ok: 97, not_ok: 3 } }) },
    [`POST ${B}/sets/garden/held-out`]: { body: partial },
  }, `/evaluation/score?run=${COMPLETE.id}`);
  await user.click(await screen.findByRole("button", { name: "Look at the scored held-out cases only" }));
  const heading = await screen.findByRole("heading", { name: /^Look 1 at the held-out cases/ });
  expect(heading).toHaveFocus();
  expect(screen.getByText(/covers only the 97 of the 100 held-out cases scored/)).toBeInTheDocument();
  const body = JSON.parse(String(net.mock.calls.find(([input]) => String(input).endsWith("/held-out"))![1]!.body));
  expect(body.start).toBe(false);
});

it("says a second look is no longer at unseen cases", async () => {
  const user = userEvent.setup();
  mount({ [`POST ${B}/sets/garden/held-out`]: { body: { ...fixture.held_out_look, looks: 2 } } }, `/evaluation/score?run=${COMPLETE.id}`);
  await user.click(await screen.findByRole("button", { name: "Check on the held-out cases" }));
  expect(await screen.findByRole("heading", { name: /^Look 2 at the held-out cases/ })).toBeInTheDocument();
  expect(screen.getByText(/they are no longer unseen/)).toBeInTheDocument();
});

it("connects only from a press and says when the local-only setting is missing", async () => {
  const user = userEvent.setup();
  const net = mount({
    [`POST ${B}/connect`]: { body: { ...fixture.connect, local_only_attested: false } },
    "/api/system": { body: { container: false } },
  });
  await screen.findByText(/48 calls planned/);
  expect(sent(net)).not.toContain(`POST ${B}/connect`);
  await user.click(screen.getByRole("button", { name: "Connect to local Ollama" }));
  expect(await screen.findByText(/need one setting first/)).toBeInTheDocument();
});
