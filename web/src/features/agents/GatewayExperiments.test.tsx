/**
 * The gateway tab's second half (lab-4gh.8 phase 4): the experiments, what counts as the
 * same, and the cost. Every record is the fixture's (gatewayFixture.json), made by the lab's
 * own routes and experiments with the gateway's real upstream call in front of the tests'
 * fake Ollama; the fake's counts and times are not a real model's, so nothing here reads a
 * claim from them. A few tests change one field of a record to draw a state the fake run
 * did not reach (said where they do).
 */
import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { expect, it } from "vitest";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch, type Routes as FakeRoutes } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { AgentsLab } from "./AgentsLab";
import type { Overview } from "./api";
import fixture from "./gatewayFixture.json";
import type { ExperimentRecord, GatewayOverview, LogLine } from "./gatewayApi";
import evidence from "./testEvidence.json";

const gw = "/api/gateway";
const overview = { ...(evidence.overview as unknown as Overview), runs: [], runs_total: 0, active: null } as unknown as Overview;
const routed = fixture.overview as unknown as GatewayOverview;
const lines = fixture.requests.requests as unknown as LogLine[];
/** "g-YYYYMMDD-": the fixture's ids carry the day it was made. */
const day = lines[0]!.id.slice(0, 11);
const records = fixture.experiments as unknown as Record<string, ExperimentRecord>;
const list = fixture.experiments_list as unknown as { experiments: ExperimentRecord[]; running: null };
const changed = <T,>(value: T, patch: (v: T) => void): T => { const copy = structuredClone(value); patch(copy); return copy; };
type Answer = { status: number; headers: Record<string, string>; body: unknown };
const reply = (answer: Answer) => new Response(JSON.stringify(answer.body), { status: answer.status, headers: { "content-type": "application/json", ...answer.headers } });

function routes(extra: FakeRoutes = {}, { gateway = routed, agents = overview, kept = list }: { gateway?: GatewayOverview; agents?: Overview; kept?: unknown } = {}): FakeRoutes {
  const out: FakeRoutes = {
    "/api/agents": { body: agents }, [gw]: { body: gateway }, [`${gw}/requests?limit=50`]: { body: fixture.requests },
    [`${gw}/requests?limit=200`]: { body: fixture.requests }, [`${gw}/experiments`]: { body: kept },
  };
  for (const record of Object.values(records)) out[`${gw}/experiments/${record.id}`] = { body: record };
  return { ...out, ...extra };
}

const draw = () => renderWithApp(<Routes><Route path="/agents/*" element={<AgentsLab />} /></Routes>, { path: "/agents/gateway" });
const section = (title: string) => screen.getByRole("heading", { name: new RegExp(`^\\d+\\. ${title}$`) }).closest("section")!;
const show = async (id: string) => {
  const experiments = (await screen.findByRole("heading", { name: "5. Experiments" })).closest("section")!;
  await userEvent.click(await within(experiments).findByRole("button", { name: `Show ${id}` }));
  return within(await screen.findByRole("article", { name: new RegExp(id) }));
};

it("shows the newest kept experiment on opening, lists the others, and reads nothing on a timer", async () => {
  const calls = fakeFetch(routes());
  draw();
  const experiments = await screen.findByRole("heading", { name: "5. Experiments" }).then(h => h.closest("section")!);
  const newest = await within(experiments).findByRole("article", { name: new RegExp(records.time_limit!.id) });
  expect(within(newest).getByRole("heading", { level: 3 })).toHaveTextContent(/^A time limit, e-\d{8}-\d{9}-[0-9a-f]{6}: complete$/);
  const kept = within(experiments).getByRole("table", { name: /^The kept experiments/ });
  expect(within(kept).getAllByRole("row")).toHaveLength(1 + list.experiments.length);
  expect(within(kept).getByRole("button", { name: `Shown: ${records.time_limit!.id}` })).toHaveAttribute("aria-pressed", "true");
  const before = calls.mock.calls.length;
  await new Promise(resolve => setTimeout(resolve, 1000));
  expect(calls.mock.calls.length).toBe(before);
  expect(calls.mock.calls.filter(([, init]) => (init?.method ?? "GET") !== "GET")).toEqual([]);
  expectEveryControlExplained();
});

it("the cache: the miss beside every hit, no median of four, and what the hits did not spend, labelled estimated", async () => {
  fakeFetch(routes());
  draw();
  const view = await show(records.cache!.id);
  expect(view.getByRole("table", { name: /^The cache experiment’s requests/ })).toBeVisible();
  // The times are those of the machine that made the fixture, so they are read from it.
  const hits = records.cache!.summary!.hit_ms!.map(v => `${v.toFixed(1)} ms`).join(", ");
  expect(view.getByText(`${hits} (no median of 4 values: the lab gives one only from 5)`)).toBeVisible();
  expect(view.getByText(/244 tokens read, 56 written/)).toHaveTextContent(/Estimated: it assumes each hit would have cost what the miss did\./);
  expect(view.getByText(/Its kept reply was removed first|No reply was kept for it/)).toBeVisible();
});

it("the cache: Ollama's own prompt cache on the request that reached it, read from its log line, and said when the line has gone", async () => {
  const miss = records.cache!.summary!.rows.find(r => r.attempts.length)!.request!;
  // The fixture's log page does not hold the cache experiment's lines: one is served as the
  // route would, from the fixture's own line with its id (and, to draw both counts, 9 cached).
  const line = changed(fixture.request_miss, one => {
    one.request.id = miss;
    one.request.attempts[0]!.usage!.prompt_eval_cached_count = 9;
  });
  fakeFetch(routes({ [`${gw}/requests/${miss}`]: { body: line } }));
  draw();
  const view = await show(records.cache!.id);
  expect(view.getByRole("heading", { name: "Ollama’s own cache, on the requests that reached it (reported by Ollama)" })).toBeVisible();
  const read = line.request.attempts[0]!.usage!.prompt_eval_count!;
  expect(await view.findByText(`${miss}, attempt 1 (${line.request.attempts[0]!.model}): 9 of the ${read} tokens read came from Ollama’s own cache.`)).toBeVisible();
  // Only the miss reached a model: no line is read for a hit.
  expect(view.getAllByRole("listitem").filter(item => item.textContent?.includes("Ollama’s own cache"))).toHaveLength(1);
});

it("the cache: a request no longer in the log says its counts cannot be read", async () => {
  fakeFetch(routes());
  draw();
  const view = await show(records.cache!.id);
  const miss = records.cache!.summary!.rows.find(r => r.attempts.length)!.request!;
  expect(await view.findByText(`${miss}: no longer in the log, so Ollama's counts for it cannot be read.`)).toBeVisible();
});

it("a burst: let through and refused counted, the bucket's level drawn with its table, and the parallel reading", async () => {
  fakeFetch(routes());
  draw();
  const view = await show(records.burst!.id);
  expect(view.getByText("3 let through, 5 refused")).toBeVisible();
  const rows = within(view.getByRole("table", { name: /^The burst’s requests/ })).getAllByRole("row").slice(1);
  expect(rows).toHaveLength(8);
  // Arrival order: offsets rise down the table.
  const offsets = rows.map(r => Number(within(r).getAllByRole("cell")[1]!.textContent!.replace(/[^\d.]/g, "")));
  expect(offsets).toEqual([...offsets].sort((a, b) => a - b));
  const twin = view.getByRole("table", { name: "The bucket’s level, as a table" });
  expect(within(twin).getAllByRole("row").slice(1).map(r => within(r).getAllByRole("cell").slice(1).map(c => c.textContent)))
    .toEqual(records.burst!.summary!.rows.filter(r => r.bucket).sort((a, b) => a.offset_ms! - b.offset_ms!)
      .map(r => [r.bucket!.before, r.bucket!.after].map(v => v.toLocaleString("en-GB", { maximumFractionDigits: 3, minimumFractionDigits: 0 }))));
  expect(view.getByText(/Permits in caller burst’s bucket/)).toBeInTheDocument();
  // The fake reports far more working time than the span, so the reading is the code's "at the same time" one; it is the fake's, not a measurement.
  expect(view.getByText(/must have computed some of these requests at the same time/)).toBeVisible();
  expect(view.getByText(/the lab does not know or change it/)).toBeVisible();
});

it("the fallback: fell back, answered in time with the injected failure offered, and the injected failure named as the lab's own", async () => {
  fakeFetch(routes());
  draw();
  let view = await show(records.fallback_time!.id);
  expect(view.getByText("It fell back: qwen3:0.6b answered.")).toBeVisible();
  expect(view.getByRole("table", { name: /^The fallback experiment’s attempts/ })).toBeVisible();
  expect(view.getAllByText(/Ended at its time limit/).length).toBeGreaterThan(0);
  expect(view.getByText(/Tokens spent by an attempt that ended at its time limit are not known/)).toBeVisible();
  view = await show(records.fallback_in_time!.id);
  expect(view.getByText("qwen3:1.7b answered in time, so there was no fallback.")).toBeVisible();
  expect(view.getByText(/Start the fallback again with the first attempt refused by the lab/)).toBeVisible();
  view = await show(records.fallback_injected!.id);
  expect(view.getByText(/^The lab refused this attempt itself, before sending it: no model was asked\. This is not a real failure/)).toBeVisible();
});

it("the time limit: the measured end beside the limit, the 504, tokens not known, and the probe's reading said as an inference", async () => {
  fakeFetch(routes());
  draw();
  const view = within(await screen.findByRole("article", { name: new RegExp(records.time_limit!.id) }));
  expect(view.getByText("3 s", { selector: "dd" })).toBeVisible();
  expect(view.getByText(`${records.time_limit!.summary!.ended_ms!.toFixed(1)} ms`, { selector: "dd" })).toBeVisible();
  expect(view.getByText(/Ended at its time limit; the gateway answered 504/)).toBeVisible();
  expect(view.getByText(/^Not known: Ollama sends no counts for a request it did not finish$/)).toBeVisible();
  expect(view.getByText(/This is an inference from two measured values, not a reading of Ollama’s state\./)).toBeVisible();
});

it("starts a burst of 4 by keyboard, reads it again while it runs, stops it, and reads the gateway again when it ends", async () => {
  const posted: unknown[] = [];
  const running = changed(records.burst!, r => { r.state = "running"; r.summary = null; r.ended_at = null; r.steps = []; r.options = { size: 4 }; });
  let reads = 0;
  const calls = fakeFetch(routes({
    [`POST ${gw}/experiments`]: init => { posted.push(JSON.parse(String(init?.body))); return { status: 202, body: running }; },
    [`POST ${gw}/experiments/${running.id}/stop`]: () => ({ body: { ...running, state: "stopping" } }),
    // Read twice while running, then complete (the fixture's finished burst).
    [`${gw}/experiments/${running.id}`]: () => ({ body: ++reads < 3 ? running : records.burst }),
  }));
  draw();
  const experiments = await screen.findByRole("heading", { name: "5. Experiments" }).then(h => h.closest("section")!);
  await userEvent.selectOptions(within(experiments).getByRole("combobox", { name: "Questions in the burst" }), "4");
  const start = within(experiments).getByRole("button", { name: "Start: a burst" });
  await waitFor(() => expect(start).toBeEnabled());
  start.focus();
  await userEvent.keyboard("{Enter}");
  await waitFor(() => expect(posted).toEqual([{ kind: "burst", size: 4 }]));
  expect(await within(experiments).findByText(/^Running: 0 of 4 requests sent/)).toBeVisible();
  await userEvent.click(within(experiments).getByRole("button", { name: "Stop the experiment" }));
  expect(calls.mock.calls.some(([url, init]) => String(url).endsWith("/stop") && init?.method === "POST")).toBe(true);
  expect(await within(experiments).findByText("3 let through, 5 refused", {}, { timeout: 4000 })).toBeVisible();
  // Its end read the overview and the log again.
  const overviewReads = calls.mock.calls.filter(([url]) => String(url) === gw).length;
  expect(overviewReads).toBeGreaterThanOrEqual(2);
});

it("says why each experiment cannot start: an agents run going, no fallback, the cache off, and shows the server's refusal", async () => {
  const agents = { ...overview, active: { group: "g", kind: "single", task_id: "t", pattern: null, model: "qwen3:1.7b", state: "running", done: 0, total: 1, run_ids: [], error: null, current: null } } as unknown as Overview;
  fakeFetch(routes({}, { agents }));
  const first = draw();
  expect(await screen.findByText(/An agents run is going: its model calls would share Ollama with this experiment’s/)).toBeVisible();
  expect(screen.getByRole("button", { name: "Start: a time limit" })).toBeDisabled();
  first.unmount();

  const bare = changed(routed, g => { g.settings.route!.fallback = null; g.settings.cache.on = false; });
  fakeFetch(routes({ [`POST ${gw}/experiments`]: { status: 409, body: { error: { code: "gateway_experiment_shared",
    message: "An agent that sleeps is awake, and its model calls would share Ollama with this experiment's.", hint: "Wait for it to finish, then start the experiment." } } } },
  { gateway: bare }));
  draw();
  const experiments = await screen.findByRole("heading", { name: "5. Experiments" }).then(h => h.closest("section")!);
  expect(within(experiments).getByRole("button", { name: "Start: fallback" })).toBeDisabled();
  expect(within(experiments).getByText(/No fallback model is chosen/)).toBeVisible();
  expect(within(experiments).getByRole("button", { name: "Start: cache: one miss, then hits" })).toBeDisabled();
  expect(within(experiments).getByText(/The cache is off, so there is nothing to show/)).toBeVisible();
  await userEvent.click(within(experiments).getByRole("button", { name: "Start: a time limit" }));
  expect(await within(experiments).findByText("An agent that sleeps is awake, and its model calls would share Ollama with this experiment's.")).toBeVisible();
});

it("what counts as the same: each send beside the one before, the gateway's keys, and the seed's repeatability from two misses", async () => {
  // The second and third answers are a second miss with the same key (as with the cache off): a line and a header changed from the fixture's miss.
  const miss = fixture.sends.miss as Answer;
  const again = changed(miss, a => { a.headers["x-gateway-request"] = `${day}0090`; a.headers["x-gateway-cache"] = "off"; });
  const answers = [miss, again, fixture.sends.one_space as Answer];
  const line = (id: string, key: string) => ({ request: changed(fixture.request_miss.request, r => { r.id = id; r.key = key; }), kept: {} });
  let n = 0;
  fakeFetch(routes({
    [`POST ${gw}/chat`]: () => reply(answers[n++]!),
    [`${gw}/requests/${day}0002`]: { body: line(`${day}0002`, "k1") },
    [`${gw}/requests/${day}0090`]: { body: line(`${day}0090`, "k1") },
    [`${gw}/requests/${day}0004`]: { body: line(`${day}0004`, "k2") },
  }));
  draw();
  const send = await screen.findByRole("heading", { name: "4. Send one request" }).then(h => h.closest("section")!);
  await userEvent.click(within(send).getByRole("button", { name: "Send through the gateway" }));
  await within(send).findByRole("heading", { name: /^Send 1, / });
  await userEvent.click(within(send).getByRole("button", { name: "Send the same again" }));
  await within(send).findByRole("heading", { name: /^Send 2, / });
  await userEvent.click(within(send).getByRole("button", { name: "Send with one space added" }));
  await within(send).findByRole("heading", { name: /^Send 3, / });
  const same = section("What counts as the same");
  const pairs = within(same).getByRole("table", { name: /^Each send beside the one before it/ });
  const cells = within(pairs).getAllByRole("row").slice(1).map(r => within(r).getAllByRole("cell").map(c => c.textContent));
  expect(cells).toEqual([
    ["The same again", "Nothing", "Same key", "Not looked up", "The same text"],
    ["One space added", "messages[1].content", "Different key", "Miss: sent to a model", "—"],
  ]);
  const repeat = within(same).getByRole("table", { name: /^Did the model repeat itself\?/ });
  expect(within(repeat).getByRole("rowheader", { name: "With a seed" }).closest("tr")).toHaveTextContent(/^With a seed110$/);
});

it("sends with no seed when ticked, so the body has none", async () => {
  const posted: string[] = [];
  fakeFetch(routes({ [`POST ${gw}/chat`]: init => { posted.push(String(init?.body)); return reply(fixture.sends.miss as Answer); },
    [`${gw}/requests/${day}0002`]: { body: fixture.request_miss } }));
  draw();
  const send = await screen.findByRole("heading", { name: "4. Send one request" }).then(h => h.closest("section")!);
  await userEvent.click(within(send).getByRole("checkbox", { name: "Send with no seed" }));
  expect(within(send).getByRole("spinbutton", { name: "Seed" })).toBeDisabled();
  await userEvent.click(within(send).getByRole("button", { name: "Send through the gateway" }));
  await waitFor(() => expect(posted).toHaveLength(1));
  expect(JSON.parse(posted[0]!).options).toEqual({ num_ctx: 2048, num_predict: 64 });
});

it("cost: measured, estimated and money only with both prices, a currency and a date not after today, for the whole log or one experiment", async () => {
  // Two of the fixture's lines are marked as an experiment's, to draw the per-experiment choice.
  const id = records.cache!.id;
  const marked = { ...fixture.requests, requests: lines.map(l => l.id === `${day}0002` || l.id === `${day}0003` ? { ...l, experiment: id } : l) };
  const calls = fakeFetch(routes({ [`${gw}/requests?limit=200`]: { body: marked } }));
  draw();
  const cost = await screen.findByRole("heading", { name: "9. Cost" }).then(h => h.closest("section")!);
  const table = await within(cost).findByRole("table", { name: /^What every request in the log cost/ });
  const row = (name: RegExp) => within(table).getByRole("rowheader", { name }).closest("tr")!;
  expect(within(row(/^Spent \(measured/)).getAllByRole("cell").map(c => c.textContent).slice(0, 3)).toEqual(["244", "56", "7.16 s"]);
  expect(within(row(/^Not spent by 1 hit \(estimated\)/)).getAllByRole("cell").map(c => c.textContent).slice(0, 3)).toEqual(["61", "14", "1.79 s"]);
  expect(within(cost).getByText(/3 attempts reported no counts/)).toBeVisible();
  expect(within(row(/^Spent/)).getByText("Type both prices (numbers of zero or more), their currency and the date you read them to see this")).toBeVisible();
  await userEvent.type(within(cost).getByRole("spinbutton", { name: "Price per million tokens read" }), "3");
  await userEvent.type(within(cost).getByRole("spinbutton", { name: "Price per million tokens written" }), "15");
  // Still no money without the currency and the date.
  expect(within(row(/^Spent/)).getByText("Type both prices (numbers of zero or more), their currency and the date you read them to see this")).toBeVisible();
  await userEvent.type(within(cost).getByRole("textbox", { name: "Currency of the prices" }), "USD");
  // A date still to come is refused (phase 4's review): nobody read a price then.
  await userEvent.type(within(cost).getByLabelText("The date you read the prices"), "2999-01-01");
  expect(within(row(/^Spent/)).getByText(/^The date you read the prices is after today, /)).toBeVisible();
  await userEvent.clear(within(cost).getByLabelText("The date you read the prices"));
  await userEvent.type(within(cost).getByLabelText("The date you read the prices"), "2026-12-28");
  expect(within(row(/^Spent/)).getAllByRole("cell")[3]).toHaveTextContent(((244 * 3 + 56 * 15) / 1e6).toLocaleString("en-GB", { maximumSignificantDigits: 4 }));
  expect(within(table).getByRole("columnheader", { name: /^Money \(your figure, in USD, prices read 2026-12-28\)$/ })).toBeVisible();
  await userEvent.selectOptions(within(cost).getByRole("combobox", { name: "Which requests" }), id);
  const one = await within(cost).findByRole("table", { name: new RegExp(`^What experiment ${id}’s requests cost \\(2 requests\\)`) });
  expect(within(one).getByRole("rowheader", { name: /^Not spent by 1 hit/ })).toBeVisible();
  // The price is never sent anywhere.
  expect(calls.mock.calls.filter(([, init]) => (init?.method ?? "GET") !== "GET")).toEqual([]);
});

it("keeps reading the running experiment while another is shown, so its end frees the Start buttons and Stop stays offered", async () => {
  // Review: as built, showing an older record stopped every read of the running one, so its end was never seen and Start stayed disabled.
  const running = changed(records.burst!, r => { r.state = "running"; r.summary = null; r.ended_at = null; r.steps = []; });
  let ended = false, reads = 0;
  const calls = fakeFetch(routes({
    [gw]: () => ({ body: { ...routed, experiment: ended ? null : running } }),
    [`${gw}/experiments`]: () => ({ body: { experiments: [running, ...list.experiments.filter(e => e.id !== running.id)], running: ended ? null : running } }),
    [`${gw}/experiments/${running.id}`]: () => { if (++reads >= 3) ended = true; return { body: ended ? records.burst : running }; },
  }));
  draw();
  const experiments = await screen.findByRole("heading", { name: "5. Experiments" }).then(h => h.closest("section")!);
  expect(await within(experiments).findByRole("button", { name: "Stop the experiment" })).toBeEnabled();
  await userEvent.click(within(experiments).getByRole("button", { name: `Show ${records.cache!.id}` }));
  await within(experiments).findByRole("article", { name: new RegExp(records.cache!.id) });
  expect(within(experiments).getByRole("button", { name: "Stop the experiment" })).toBeEnabled();
  await waitFor(() => expect(within(experiments).getByRole("button", { name: "Start: a time limit" })).toBeEnabled(), { timeout: 5000 });
  expect(within(experiments).queryByRole("button", { name: "Stop the experiment" })).toBeNull();
  expect(calls.mock.calls.filter(([url]) => String(url) === gw).length).toBeGreaterThanOrEqual(2);
});

it("stops reading a running experiment's record when a read fails, and offers to read it again", async () => {
  const running = changed(records.burst!, r => { r.state = "running"; r.summary = null; r.ended_at = null; r.steps = []; });
  let reads = 0;
  const calls = fakeFetch(routes({
    [gw]: { body: { ...routed, experiment: running } },
    [`${gw}/experiments/${running.id}`]: () => ++reads === 1 ? { body: running }
      : { status: 404, body: { error: { code: "gateway_experiment_missing", message: "There is no such gateway experiment.", hint: null } } },
  }));
  draw();
  const experiments = await screen.findByRole("heading", { name: "5. Experiments" }).then(h => h.closest("section")!);
  expect(await within(experiments).findByText("There is no such gateway experiment.", {}, { timeout: 4000 })).toBeVisible();
  const after = calls.mock.calls.filter(([url]) => String(url).endsWith(running.id)).length;
  await new Promise(resolve => setTimeout(resolve, 1600));
  expect(calls.mock.calls.filter(([url]) => String(url).endsWith(running.id)).length).toBe(after);
});

it("a burst with fewer than two requests reaching the model makes no reading of whether Ollama worked on them at once", async () => {
  const one = changed(records.burst!, r => {
    let kept = false;
    for (const row of r.summary!.rows) if (row.attempts.length) { if (kept) { row.attempts = []; row.outcome = "limited"; } kept = true; }
  });
  fakeFetch(routes({ [`${gw}/experiments/${one.id}`]: { body: one } }));
  draw();
  const view = await show(one.id);
  expect(view.getByText(/^Fewer than two requests reached the model with Ollama’s times/)).toBeVisible();
  expect(view.queryByText(/may have waited for each other/)).toBeNull();
});
