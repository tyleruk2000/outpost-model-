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
const UNLOOKED = { ...fixture.held_out_started.lab_looks };
const overview = { ...fixture.overview, sets: fixture.overview.sets.map(s => ({ ...s, held_out_looks: 0, lab_looks: UNLOOKED })) };
const REPORT = { ...fixture.report, lab_looks: UNLOOKED };
const base: Replies = {
  [B]: { body: overview },
  [`${B}/sets/garden`]: { body: SET },
  [report("tolerant")]: { body: REPORT },
  [`${B}/sets/garden/report?scorer=tolerant`]: { body: { ...fixture.report_focus, lab_looks: UNLOOKED } },
  [report("strict")]: { body: REPORT },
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
  expect(screen.getByText(/None of these 100 held-out cases has been looked at anywhere in this lab/)).toBeInTheDocument();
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

it("says nothing of a held-out reply cut off, and sends the held-out check to the Prompts step", async () => {
  const held = fixture.held_out_run;
  const cut = { ...held, lines: held.lines.map(line => ({ ...line, cut_off: true })) };
  mount({ [`${B}/runs/${held.id}`]: { body: cut } }, `/evaluation/score?run=${held.id}`);
  const grid = await screen.findByRole("table", { name: /Each call’s outcome/ });
  expect(within(grid).queryByText(/cut off/)).toBeNull();
  expect(screen.getByText(/checked once, with the one setting chosen on the tuning cases, at the foot of the Prompts step/)).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Check on the held-out cases" })).toBeNull();
  // A link there, by keyboard; arriving, the focus is on the check's heading (review of phase 5).
  const link = screen.getByRole("link", { name: "Go to the held-out check" });
  expect(link).toHaveAttribute("href", "/evaluation/prompts?set=garden#ev-held-out");
});

it("puts the focus on the held-out check when the address names it", async () => {
  mount({}, "/evaluation/prompts?set=garden#ev-held-out");
  const heading = await screen.findByRole("heading", { name: "Check once on the held-out cases" });
  await waitFor(() => expect(heading).toHaveFocus());
});

it("says the count of looks follows each case across sets, and what deleting every set does", async () => {
  mount({}, "/evaluation/prompts");
  const sentence = await screen.findByText(/The count follows each case’s question, not its expected answer or the set/);
  expect(sentence).toHaveTextContent(/a case whose expected answer is corrected, or this set made again after it was deleted, carry their count/);
  expect(sentence).toHaveTextContent(/A case whose question is reworded \(beyond capitals and spacing\) counts as a different case, and starts at 0/);
  expect(sentence).not.toHaveTextContent(/expected answer is changed counts as another case/);
  expect(screen.getByText(/Deleting a set, or every set, keeps it; only resetting the lab’s data removes it/)).toBeInTheDocument();
});

it("does not say every held-out case is unscored before the check's first press", async () => {
  mount({}, "/evaluation/prompts?set=garden");
  // Some of the held-out cases may be scored already: the sentence names those not scored yet, of the set's 100.
  expect(await screen.findByText(/starts a run of this one setting on those of the 100 held-out cases not scored yet/)).toBeInTheDocument();
});

it("shows how often the cases were looked at in another set, and refuses a held-out figure when the count is damaged", async () => {
  const copy = fixture.overview_copy.sets.find(s => s.id === "garden-2")!;
  mount({ [B]: { body: { ...overview, sets: [copy, ...overview.sets] } }, [`${B}/sets/garden-2`]: { body: { ...SET, id: "garden-2" } },
    [`${B}/sets/garden-2/report?scorer=tolerant`]: { body: { ...fixture.report_focus, set_id: "garden-2", lab_looks: copy.lab_looks } },
    [`${B}/sets/garden-2/report?scorer=tolerant&simulations=false`]: { body: { ...fixture.report, set_id: "garden-2", lab_looks: copy.lab_looks } } },
  "/evaluation/prompts?set=garden-2");
  expect((await screen.findAllByText(/All 100 of these held-out cases have been looked at in this lab, counting every set that holds them: each once\./)).length).toBeGreaterThan(0);
  expect(screen.getAllByText(/1 of them is also a tuning case of another set, or was in a tuning run’s plan in this lab/).length).toBeGreaterThan(0);
});

it("says the lab's count cannot be read, in the server's words, and shows no held-out figure", async () => {
  const damaged = fixture.overview_looks_damaged.sets.find(s => s.id === "garden")!;
  mount({ [B]: { body: { ...overview, sets: [damaged] } },
    [`${B}/sets/garden/report?scorer=tolerant`]: { body: { ...fixture.report_focus, lab_looks: damaged.lab_looks } },
    [report("tolerant")]: { body: { ...fixture.report, lab_looks: damaged.lab_looks } },
    [`POST ${B}/sets/garden/held-out`]: fixture.looks_damaged }, "/evaluation/prompts");
  expect((await screen.findAllByText(/cannot be read as the lab wrote it, so no held-out figure is shown/)).length).toBeGreaterThan(0);
  expect(screen.queryByText(/Held-out cases:/)).toBeNull();
});

it("starts the held-out run without counting a look, then looks once, counts it and moves the focus there", async () => {
  const user = userEvent.setup();
  let pressed = 0;
  const net = mount({
    [`POST ${B}/sets/garden/held-out`]: () => { pressed += 1; return { body: pressed === 1 ? fixture.held_out_started : fixture.held_out_look }; },
  }, "/evaluation/prompts");
  const check = await screen.findByRole("button", { name: "Check on the held-out cases" });
  expect(screen.getByText(/None of these 100 held-out cases has been looked at anywhere in this lab\./)).toBeInTheDocument();
  expect(screen.queryByText(/Held-out cases:/)).toBeNull();
  await user.click(check);
  const started = await screen.findByText(/^Started a run of .* No look is counted\./);
  await waitFor(() => expect(started).toHaveFocus());
  expect(screen.queryByText(/100 of 100 cases/)).toBeNull();
  await user.click(screen.getByRole("button", { name: "Check on the held-out cases" }));
  const heading = await screen.findByRole("heading", { name: /^Look 1 at these held-out cases/ });
  expect(heading).toHaveFocus();
  expect(screen.getByText(/This was the first look at these held-out cases anywhere in this lab, and it is counted/)).toBeInTheDocument();
  expect(screen.getByText(/100 of 100 cases/)).toBeInTheDocument();
  const body = JSON.parse(String(net.mock.calls.filter(([input]) => String(input).endsWith("/held-out"))[0]![1]!.body));
  expect(body).toEqual({ setting: fixture.report.settings[0]!.id, start: true });
});

it("moves the focus to the started line even when a frame is drawn before the line is (GitHub's Linux run, 28 December)", async () => {
  // The button is disabled while the request is out, so the browser drops its focus; the line
  // that says the run started must then take it. A slow runner drew a frame between the
  // answer and the render that adds the line, and focus set in that frame found no line.
  // Running every frame callback at once makes that order happen here every time.
  const frame = vi.spyOn(window, "requestAnimationFrame").mockImplementation(callback => { callback(0); return 0; });
  try {
    const user = userEvent.setup();
    mount({ [`POST ${B}/sets/garden/held-out`]: { body: fixture.held_out_started } }, "/evaluation/prompts");
    await user.click(await screen.findByRole("button", { name: "Check on the held-out cases" }));
    const started = await screen.findByText(/^Started a run of .* No look is counted\./);
    await waitFor(() => expect(started).toHaveFocus());
  } finally {
    frame.mockRestore();
  }
});

it("moves the focus to the resumed line even when a frame is drawn before the line is", async () => {
  const frame = vi.spyOn(window, "requestAnimationFrame").mockImplementation(callback => { callback(0); return 0; });
  try {
    const user = userEvent.setup();
    const held = fixture.held_out_run;
    const stopped = { ...held, state: "stopped", progress: { ...held.progress, held: 37 } };
    mount({
      [B]: { body: withHeldRun({ state: "stopped", progress: stopped.progress }) },
      [`${B}/runs/${held.id}`]: { body: { ...stopped, summary: { ...held.summary, state: "stopped", held: 37, scored: 37, sent: 37 } } },
      [`POST ${B}/runs/${held.id}/resume`]: { body: { ...fixture.held_out_started.run, resumed_from: held.id } },
    }, "/evaluation/prompts");
    await user.click(await screen.findByRole("button", { name: "Resume the held-out run" }));
    const line = await screen.findByText(/^Resumed the held-out run of .* No look is counted, and nothing held-out is shown\./);
    await waitFor(() => expect(line).toHaveFocus());
  } finally {
    frame.mockRestore();
  }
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
  }, "/evaluation/prompts");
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
  }, "/evaluation/prompts");
  await user.click(await screen.findByRole("button", { name: "Look at the scored held-out cases only" }));
  const heading = await screen.findByRole("heading", { name: /^Look 1 at these held-out cases/ });
  expect(heading).toHaveFocus();
  expect(screen.getByText(/covers only the 97 of the 100 held-out cases scored/)).toBeInTheDocument();
  const body = JSON.parse(String(net.mock.calls.find(([input]) => String(input).endsWith("/held-out"))![1]!.body));
  expect(body.start).toBe(false);
});

it("says a second look is no longer at unseen cases", async () => {
  const user = userEvent.setup();
  const twice = { cases: 100, looked: 100, least: 2, most: 2 };
  mount({ [`POST ${B}/sets/garden/held-out`]: { body: { ...fixture.held_out_look, looks: 2, covered: twice, lab_looks: { ...twice, tuning_elsewhere: 0 } } } }, "/evaluation/prompts");
  await user.click(await screen.findByRole("button", { name: "Check on the held-out cases" }));
  expect(await screen.findByRole("heading", { name: /^Look 2 at these held-out cases/ })).toBeInTheDocument();
  expect(screen.getAllByText(/All 100 of these held-out cases have been looked at in this lab, counting every set that holds them: each twice\./).length).toBeGreaterThan(0);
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

// The Noise, Judge and Prompts steps (phase 5). Each reads the report with its resampling for
// the two settings chosen, every figure the server's own; none of them shows a held-out outcome.
const [SA, SB] = fixture.report.settings.map(s => s.id);
const focusUrl = (...ids: string[]) => {
  const params = new URLSearchParams({ scorer: "tolerant" });
  for (const id of ids) params.append("focus", id);
  return `${B}/sets/garden/report?${params.toString()}`;
};
const resampleUrl = (setting: string, draw: number) => `${B}/sets/garden/resample?${new URLSearchParams({ setting, draw: String(draw) })}`;
const noise: Replies = {
  [focusUrl(SA!, SB!)]: { body: { ...fixture.report_focus, lab_looks: UNLOOKED } },
  [resampleUrl(SA!, 1)]: { body: fixture.resample },
  [`${B}/cases-needed?p1=0.5&p2=0.6`]: { body: fixture.cases_needed },
};
/** No held-out case id, and so no held-out outcome, anywhere in the page's text or its hidden markup. */
const noHeldOutCase = () => expect(document.body.innerHTML).not.toMatch(/\bh\d{3}\b/);

it("the Noise step shows the server's words with a retry when the report cannot be read", async () => {
  mount({ [focusUrl(SA!, SB!)]: { status: 500, body: { error: { code: "broken", message: "The report could not be made.", hint: null } } } }, "/evaluation/noise");
  expect(await screen.findByText("The report could not be made.")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Try again" })).toBeInTheDocument();
});

it("the Noise step says when nothing is scored on the tuning cases yet", async () => {
  mount({ [report("tolerant")]: { body: { ...REPORT, settings: [] } } }, "/evaluation/noise");
  expect(await screen.findByText("Nothing scored on the tuning cases yet")).toBeInTheDocument();
});

it("the Noise step pairs two settings on the same cases with the server's verdict, the pairs dropped and the unit named", async () => {
  const net = mount(noise, "/evaluation/noise");
  expect(await screen.findByRole("heading", { name: "Two settings on the same cases" })).toBeInTheDocument();
  expect(screen.getAllByText(/this comparison cannot tell .* apart\. That does not show they are the same\./).length).toBeGreaterThan(0);
  expect(screen.getByText(/The unit is one tuning case, at each setting’s smallest seed\./)).toBeInTheDocument();
  expect(screen.getByText(/^Pairs dropped:/)).toBeInTheDocument();
  expect(screen.getByRole("table", { name: /12 tuning cases, each scored by both settings/ })).toBeInTheDocument();
  expect(document.body.textContent).not.toMatch(/significant|better/i);
  noHeldOutCase();
  expect(sent(net).filter(call => call.startsWith("POST"))).toEqual([]);
  expectEveryControlExplained();
  await expectGlossaryAtFirstUseSoon();
});

it("the Noise step draws one resample from a press, moves the focus to it and says what it drew", async () => {
  const user = userEvent.setup();
  mount(noise, "/evaluation/noise");
  await user.click(await screen.findByRole("button", { name: "Draw one resample" }));
  const line = await screen.findByText(/^Draw 1 of 2,000 \(seed 0\): 12 cases drawn from 12, 5 of them repeats; 15 of 24 outcomes right, a pass rate of 0\.63\./);
  await waitFor(() => expect(line).toHaveFocus());
});

it("the Noise step says how many cases two pass rates need, from the server", async () => {
  mount(noise, "/evaluation/noise");
  expect(await screen.findByText(/To tell 0\.50 from 0\.60 with two separate sets of cases, at 95% and with a power of 80%: 388 cases per setting\./)).toBeInTheDocument();
});

it("the Noise step's run-to-run section names the seed and says what was measured of it", async () => {
  mount(noise, "/evaluation/noise");
  expect(await screen.findByRole("heading", { name: "Run to run, or case to case?" })).toBeInTheDocument();
  expect(screen.getByText(/the same bytes all three times on qwen3:0\.6b, and the same bytes twice and different bytes once on qwen3:1\.7b/)).toBeInTheDocument();
});

const judgeRoutes: Replies = {
  [`POST ${B}/plans`]: { body: fixture.judge_plan },
  [`${B}/runs/${fixture.judge_run.id}/judge`]: { body: fixture.judge_report },
};

it("the Judge step shows each judge prompt whole, plans without sending and draws the judge run as a flow", async () => {
  const net = mount(judgeRoutes, "/evaluation/judge");
  expect(await screen.findByRole("heading", { name: "A model as the scorer" })).toBeInTheDocument();
  for (const prompt of fixture.overview.judge_prompts) expect(screen.getAllByText(prompt.id).length).toBeGreaterThan(0);
  expect(await screen.findByText(/72 judge calls planned/)).toBeInTheDocument();
  const plan = net.mock.calls.find(([input, init]) => String(input).endsWith("/plans") && init?.method === "POST")!;
  expect(JSON.parse(String(plan[1]!.body))).toMatchObject({ spec: { kind: "judge", model: "qwen3:0.6b", source_run: overview.runs.find(r => r.kind === "score" && r.state === "complete")!.id } });
  expect(sent(net).some(call => call.includes("/runs") && call.startsWith("POST"))).toBe(false);
  expect(screen.getByText(/never run on the held-out cases here/)).toBeInTheDocument();
  expectEveryControlExplained();
});

it("moves the focus to the first judge run's status line even when a frame is drawn before the line is", async () => {
  // Before the first judge run there is no status line: it is drawn once the lab's overview,
  // read again after Start, lists the run. Focus set in the next frame found no line.
  const frame = vi.spyOn(window, "requestAnimationFrame").mockImplementation(callback => { callback(0); return 0; });
  try {
    const user = userEvent.setup();
    const judge = { ...fixture.judge_run, state: "running" };
    let started = false;
    const without = { ...overview, runs: overview.runs.filter(r => r.kind !== "judge") };
    mount({
      ...judgeRoutes,
      [B]: () => ({ body: started ? { ...without, runs: [...without.runs, { ...overview.runs.find(r => r.kind === "judge")!, state: "running" }] } : without }),
      [`POST ${B}/runs`]: () => { started = true; return { body: judge }; },
      [`${B}/runs/${judge.id}`]: { body: judge },
    }, "/evaluation/judge");
    const start = await screen.findByRole("button", { name: "Start the judge" });
    await waitFor(() => expect(start).toBeEnabled());
    await user.click(start);
    const line = await screen.findByText(/^Running\./);
    await waitFor(() => expect(line.closest(".ev-status")).toHaveFocus());
  } finally {
    frame.mockRestore();
  }
});

it("moves the focus to a scoring run's status line after Start and Stop even when a frame is drawn first", async () => {
  const frame = vi.spyOn(window, "requestAnimationFrame").mockImplementation(callback => { callback(0); return 0; });
  try {
    const user = userEvent.setup();
    const going = fixture.run_going;
    mount({ [`POST ${B}/runs`]: { body: fixture.run_started }, [`${B}/runs/${going.id}`]: { body: going } }, "/evaluation/score");
    const start = await screen.findByRole("button", { name: "Start" });
    await waitFor(() => expect(start).toBeEnabled());
    await user.click(start);
    await waitFor(() => expect(screen.getByText(/^Running\./).closest(".ev-status")).toHaveFocus());
  } finally {
    frame.mockRestore();
  }
});

it("the Judge step reads the agreement with the code scorer and lists every disagreement with what the judge wrote", async () => {
  mount(judgeRoutes, "/evaluation/judge");
  expect(await screen.findByRole("heading", { name: "Prompt with-reference" })).toBeInTheDocument();
  expect(screen.getAllByText(/Agreed with the code scorer:/).length).toBe(3);
  expect(screen.getAllByText(/The 5 replies where the judge and the code scorer disagree/).length).toBe(3);
  expect(screen.getByText(/With prompt with-reference, this judge called 5 of the 5 replies the code scorer marks not right correct\./)).toBeInTheDocument();
  expect(document.body.textContent).not.toMatch(/accurate/i);
  noHeldOutCase();
});

it("the Judge step shows the server's error when the judge report cannot be read", async () => {
  mount({ ...judgeRoutes, [`${B}/runs/${fixture.judge_run.id}/judge`]: { status: 500, body: { error: { code: "broken", message: "The judge run's record cannot be read.", hint: null } } } }, "/evaluation/judge");
  expect(await screen.findByText("The judge run's record cannot be read.")).toBeInTheDocument();
});

it("the Prompts step shows the leak table, the prompts tried, and the server's refusal of several prompts on the held-out cases in its words", async () => {
  const user = userEvent.setup();
  const net = mount({ [`POST ${B}/plans`]: { body: fixture.plan_held_out_settings } }, "/evaluation/prompts");
  const leaks = await screen.findByRole("table", { name: /Each prompt of this set and the cases it holds/ });
  expect(within(leaks).getByText(/t001 \(tuning, worked example 1\)/)).toBeInTheDocument();
  expect(screen.getByText(/Prompt texts tried on this set’s tuning cases so far, an edited prompt counted again: 2\./)).toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "Plan every prompt on the held-out cases" }));
  expect(await screen.findByText(/the held-out cases are checked with one prompt and one model only/)).toBeInTheDocument();
  expect(sent(net).some(call => call.startsWith("POST") && call.includes("/runs"))).toBe(false);
  expect(screen.queryByText(/Held-out cases:/)).toBeNull();
  expect(document.body.textContent).not.toMatch(/significant|better/i);
  expectEveryControlExplained();
});
