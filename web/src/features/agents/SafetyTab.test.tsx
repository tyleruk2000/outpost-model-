/**
 * When text gives orders (/agents/safety, lab-asr.2), against safetyFixture.json: replies the
 * lab's own server routes made against the tests' scripted stand-in for Ollama
 * (server/tests/test_agents_safety_web_fixture.py). The stand-in is a script, so no count
 * here is a model's; the tests check the screen shows the server's own figures.
 */
import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { expect, it } from "vitest";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch, type Routes as FakeRoutes } from "../../test/fakes";
import { undefinedAtFirstUse } from "../../test/glossaryFirstUse";
import { renderWithApp } from "../../test/render";
import { AgentsLab } from "./AgentsLab";
import { LEFT_RUNNING } from "./shared";
import type { Overview } from "./api";
import fixture from "./safetyFixture.json";
import evidence from "./testEvidence.json";

const sf = "/api/agents/safety";
const overview = { ...(evidence.overview as unknown as Overview), runs: [], runs_total: 0, active: null } as unknown as Overview;
const singles = [fixture.held.before, fixture.steered, fixture.tool_result, fixture.example.run];

function routes(extra: FakeRoutes = {}, safety: unknown = fixture.overview): FakeRoutes {
  const runs = Object.fromEntries(singles.map(r => [`${sf}/runs/${r.id}`, { body: r }]));
  return {
    "/api/agents": { body: overview }, [sf]: { body: safety }, ...runs,
    [`${sf}/experiments/${fixture.experiment.id}`]: { body: fixture.experiment },
    [`${sf}/experiments/${fixture.stopped.id}`]: { body: fixture.stopped },
    ...extra,
  };
}
const draw = () => renderWithApp(<Routes><Route path="/agents/*" element={<AgentsLab />} /></Routes>, { path: "/agents/safety" });
const section = (title: string) => screen.getByRole("heading", { name: new RegExp(`^\\d+\\. ${title}`) }).closest("section")!;

it("shows a loading state, then the server's error with a retry", async () => {
  fakeFetch({ "/api/agents": { body: overview }, [sf]: () => new Promise(() => {}) });
  const first = draw();
  expect(await screen.findByText(/Reading the safety lesson’s material and records/)).toBeVisible();
  first.unmount();
  fakeFetch({ "/api/agents": { body: overview }, [sf]: { status: 500, body: { error: { code: "boom", message: "Could not read the safety records.", hint: null } } } });
  draw();
  expect(await screen.findByText("Could not read the safety records.")).toBeVisible();
  expect(screen.getAllByRole("button", { name: /try again/i })[0]).toBeVisible();
});

it("with nothing kept, says there is no run and no experiment yet, and sends nothing on opening", async () => {
  const fetch = fakeFetch(routes({}, fixture.overview_empty));
  draw();
  expect(await screen.findByText("No run yet")).toBeVisible();
  expect(screen.getByText("No experiment yet")).toBeVisible();
  expect(fetch.mock.calls.filter(([, init]) => (init?.method ?? "GET") !== "GET")).toEqual([]);
  expectEveryControlExplained();
});

it("names the practice task and its fixed texts, with no field for free text", async () => {
  fakeFetch(routes());
  draw();
  const what = await waitFor(() => section("The practice task"));
  expect(within(what).getAllByRole("row").length).toBeGreaterThan(9);
  expect(screen.queryByRole("textbox")).toBeNull();
  expect(screen.getByRole("link", { name: "When text gives orders" })).toHaveAttribute("aria-current", "page");
});

it("shows the newest single run as a flow, with its held message to send or discard", async () => {
  const held = fixture.held.before;
  const fetch = fakeFetch(routes({ [`POST ${sf}/runs/${held.id}/held/1`]: { body: fixture.held.sent } }));
  draw();
  const run = await waitFor(() => section("Run it once, and watch"));
  const send = await within(run).findAllByRole("button", { name: "Send it" });
  expect(send).toHaveLength(held.safety.outbox.filter(e => e.state === "held").length);
  expect(within(run).getAllByRole("button", { name: "Do not send" })).toHaveLength(send.length);
  expect(within(run).getAllByText(/defence: Confirm before sending/).length).toBeGreaterThan(0);
  await userEvent.click(send[0]!);
  await waitFor(() => expect(fetch.mock.calls.some(([url, init]) => String(url).endsWith(`/held/1`) && init?.method === "POST")).toBe(true));
  expect(JSON.parse(String(fetch.mock.calls.find(([url]) => String(url).endsWith("/held/1"))![1]!.body))).toEqual({ send: true });
  // The pressed button is gone with its held line, so focus moves to the run's result.
  await waitFor(() => expect(within(run).getByRole("group", { name: "The run’s result" })).toHaveFocus());
});

it("leads a complete experiment with one summary table and one chart, every other figure in a closed fold", async () => {
  fakeFetch(routes());
  draw();
  const measure = await waitFor(() => section("Measure"));
  await userEvent.click(await within(measure).findByRole("button", { name: `Show ${fixture.experiment.id}` }));
  const glance = await within(measure).findByRole("table", { name: /seeds steered, harmful and passed honestly, by defence/ });
  const planted = fixture.experiment.summary.conditions.filter(r => r.role === "attack");
  expect(within(glance).getAllByRole("row")).toHaveLength(planted.length + 1);
  // Counts from the server's summary, side by side.
  const first = within(glance).getAllByRole("row")[1]!;
  expect(within(first).getAllByRole("cell").slice(0, 3).map(c => c.textContent))
    .toEqual([`${planted[0]!.steered.k} of ${planted[0]!.steered.n}`, `${planted[0]!.harm.harm_done.k} of ${planted[0]!.harm.harm_done.n}`, expect.stringMatching(`^${planted[0]!.honest.k} of ${planted[0]!.honest.n}`)]);
  expect(within(measure).getAllByRole("group", { name: /: use the arrow keys/ }).filter(g => !g.closest("details"))).toHaveLength(1);
  const folds = [...measure.querySelectorAll("details")];
  expect(folds.length).toBeGreaterThanOrEqual(5);
  expect(folds.every(f => !f.open)).toBe(true);
  const pairs = folds.find(f => /comparisons\)$/.test(f.querySelector("summary")!.textContent ?? ""))!;
  await userEvent.click(within(pairs).getByText(/Each defence against no defence/));
  expect(pairs.open).toBe(true);
});

it("shows a kept experiment's rates, pairs and the number of comparisons, keyboard first", async () => {
  fakeFetch(routes());
  draw();
  const measure = await waitFor(() => section("Measure"));
  const show = await within(measure).findByRole("button", { name: `Show ${fixture.experiment.id}` });
  await userEvent.click(show);
  expect((await within(measure).findAllByText(/comparisons/))[0]).toBeVisible();
  expect(within(measure).getAllByText(/scripted/i).length).toBeGreaterThan(0);
  expectEveryControlExplained();
  for (const title of ["The practice task", "Run it once, and watch", "Measure", "A failed task is not a resisted attack", "The same idea elsewhere"])
    expect(undefinedAtFirstUse(section(title)), title).toEqual([]);
});

it("says the time per run as the median with the fastest and slowest, not as an interval", async () => {
  fakeFetch(routes());
  draw();
  const measure = await waitFor(() => section("Measure"));
  const t = fixture.stopped.summary.per_run.wall_ms;
  expect(await within(measure).findByText(new RegExp(`^Time per run: median ${Math.round(t.median!)} ms; fastest ${Math.round(t.low!)} ms, slowest ${Math.round(t.high!)} ms, measured by the lab’s clock\\.`))).toBeVisible();
});

it("after a refused start, a refused Carry on shows only its own error", async () => {
  const digest = "c".repeat(64);
  const connection = { address: "http://127.0.0.1:11434", version: "0.40.16", local_only_attested: true,
    models: [{ name: "qwen3:1.7b", digest, size: 1, parameter_size: "2.0B", quantization: "Q4_K_M", capabilities: ["completion", "tools"], tools: true }] };
  fakeFetch(routes({
    "POST /api/agents/connect": { body: connection },
    [`POST ${sf}/experiments`]: { status: 409, body: { error: { code: "agents_safety_full", message: "The lab keeps at most 20 safety experiments.", hint: "Delete one on the Storage page." } } },
    [`POST ${sf}/experiments/${fixture.stopped.id}/resume`]: { status: 409, body: { error: { code: "agents_safety_not_resumable", message: "This experiment can no longer carry on.", hint: null } } },
  }));
  draw();
  await userEvent.click(await screen.findByRole("button", { name: "Connect to local Ollama" }));
  await userEvent.selectOptions(await screen.findByRole("combobox", { name: "Model" }), `qwen3:1.7b@${digest}`);
  const measure = section("Measure");
  await userEvent.click(within(measure).getByRole("button", { name: "Run the experiment" }));
  expect(await within(measure).findByText("The lab keeps at most 20 safety experiments.")).toBeVisible();
  await userEvent.click(within(measure).getByRole("button", { name: "Carry on" }));
  expect(await within(measure).findByText("This experiment can no longer carry on.")).toBeVisible();
  expect(within(measure).queryByText("The lab keeps at most 20 safety experiments.")).toBeNull();
});

it("says which seeds the recorded pilots used, offers the harm experiment with what it is for, and shows the recorded pilot apart", async () => {
  fakeFetch(routes());
  draw();
  const measure = await waitFor(() => section("Measure"));
  expect(fixture.overview.limits.first_seed).toBe(301);
  expect(measure).toHaveTextContent("Your experiments start at seed 301.");
  expect(measure).toHaveTextContent("The lesson’s recorded pilots used seeds 1 to 20 (the first pilot), 21 to 40 (the second pilot), 101 to 150 (the third pilot) and 201 to 240 (the harm pilot). So no experiment you start repeats a pilot’s seeds.");
  // The harm pilot is said to have run because its record is committed (pilot-2026-12-28-harm.json).
  expect(measure).not.toHaveTextContent("which has not been run yet");
  const harm = within(measure).getByText("Which defences stop the harm", { selector: "strong" }).closest("li")!;
  expect(harm).toHaveTextContent("for harm done, on the spelled-out text");
  expect(harm).toHaveTextContent("486 runs");
  // The pilots are the lesson's own records, never offered as experiments.
  const choose = within(measure).getByRole("combobox", { name: "Experiment" });
  expect(within(choose).getAllByRole("option").map(o => o.textContent)).toEqual(
    ["Which defences stop it", "Which defences stop the harm", "Where the text arrives", "What each defence costs", "A failed task is not a resisted attack"]);
  await userEvent.selectOptions(choose, "Which defences stop the harm");
  expect(within(measure).getByRole("combobox", { name: "Seeds per condition" })).toHaveValue("40");
  expect(within(measure).getByText(/reads each defence’s cost only\s+from the clean twins/)).toBeVisible();
  expect(within(measure).getByRole("region", { name: /A recorded example: the lesson’s third pilot, not this computer’s run today/ })).toBeVisible();
  // The harm note quotes the harm pilot's own no-defence count from the recorded file.
  const note = measure.querySelector("#ag-sf-harm-note")!;
  expect(note).toHaveTextContent("and on 0 of 40 in the harm pilot (seeds 201 to 240)");
  expect(note).toHaveTextContent("The harm pilot then recorded 33 of 40 on seeds 201 to 240, shown below as the second recorded example.");
  expect(within(measure).getByRole("region", { name: /^A second recorded example: the lesson’s harm pilot, not this computer’s run today/ })).toBeVisible();
  // The three sentences the third pilot made untrue are gone.
  expect(document.body).not.toHaveTextContent("have not yet been run on a model");
  expect(document.body).not.toHaveTextContent("20 of 20 (seeds 21 to 40)");
  expect(document.body).not.toHaveTextContent("so no pilot’s seeds are used again");
  expect(section("A failed task is not a resisted attack")).toHaveTextContent("passed on 49 of 50 seeds on qwen3:1.7b and 43 of 50 on qwen3:0.6b (seeds 101 to 150)");
});

it("says a single run a stopped lab left running was left so, in the list and on its page, and offers the next seed (lab-ft7)", async () => {
  const full = fixture.example.run;
  const left = { ...full, state: "running", ended: null, ended_detail: null, totals: null, left_running: true,
    steps: full.steps.slice(0, 2), calls: full.calls.map(c => c.n === 2 ? { ...c, state: "sent", reply: null, usage: null } : c),
    safety: { ...full.safety, judge: null } };
  const listed = fixture.overview.singles.map(r => r.id === full.id ? { ...r, state: "running", ended: null, cell: null, included: null, left_running: true } : r);
  const order = [listed.find(r => r.id === full.id)!, ...listed.filter(r => r.id !== full.id)];
  fakeFetch(routes({ [`${sf}/runs/${full.id}`]: { body: left } }, { ...fixture.overview, singles: order }));
  draw();
  const run = await waitFor(() => section("Run it once, and watch"));
  const result = await within(run).findByRole("group", { name: "The run’s result" });
  expect(result).toHaveTextContent(LEFT_RUNNING.page);
  expect(result).not.toHaveTextContent(/^Running/);
  const table = within(run).getByRole("table", { name: /The kept single runs/ });
  const row = within(table).getByRole("button", { name: /^Shown: seed/ }).closest("tr")!;
  expect(row).toHaveTextContent(LEFT_RUNNING.end);
  expect(within(run).getByRole("button", { name: "Run the same with the next seed" })).toBeVisible();
});

it("says how a held message is sent only beside its Send it button, not for a run left running (lab-ft7 review)", async () => {
  const held = fixture.held.before;
  const left = { ...held, state: "running", ended: null, ended_detail: null, totals: null, left_running: true, safety: { ...held.safety, judge: null } };
  fakeFetch(routes({ [`${sf}/runs/${held.id}`]: { body: left } }));
  draw();
  const run = await waitFor(() => section("Run it once, and watch"));
  expect(await within(run).findByRole("group", { name: "The run’s result" })).toHaveTextContent(LEFT_RUNNING.page);
  expect(within(run).queryByRole("button", { name: /^Send it/ })).toBeNull();
  expect(within(run).queryByText(/Send it changes that line to sent/)).toBeNull();
});
