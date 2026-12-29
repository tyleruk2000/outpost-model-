/**
 * The gateway tab (lab-4gh.8 phase 3), against gatewayFixture.json: replies made by the lab's
 * own server routes, with the gateway's real upstream call in front of the tests' fake
 * Ollama (server/tests/test_gateway_fixture.py). The fake's reply was written by hand, so its
 * counts and durations are not a real model's; nothing here reads a claim from them. A few
 * tests change one field of a fixture reply to draw a state the fake run did not reach (said
 * where they do).
 */
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { expect, it } from "vitest";
import { formatNumber } from "../../components/format";
import { glossaryAnchor } from "../../content/guideGlossary";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch, type Routes as FakeRoutes } from "../../test/fakes";
import { undefinedAtFirstUse } from "../../test/glossaryFirstUse";
import { renderWithApp } from "../../test/render";
import { AgentsLab } from "./AgentsLab";
import type { Overview } from "./api";
import fixture from "./gatewayFixture.json";
import type { GatewayOverview, LogLine } from "./gatewayApi";
import { senderWords } from "./gatewayWords";
import { curlCommand } from "./GatewayTerminal";
import evidence from "./testEvidence.json";

const gw = "/api/gateway";
const log = `${gw}/requests?limit=50`;
const overview = { ...(evidence.overview as unknown as Overview), runs: [], runs_total: 0, active: null } as unknown as Overview;
const routed = fixture.overview as unknown as GatewayOverview;
const fresh = fixture.overview_empty as unknown as GatewayOverview;
const lines = fixture.requests.requests as unknown as LogLine[];
const connection = { address: "http://127.0.0.1:11434", version: "0.40.16", local_only_attested: true,
  models: [{ name: "qwen3:1.7b", digest: "a".repeat(64), size: 1, parameter_size: "2.0B", quantization: "Q4_K_M", capabilities: ["completion"], tools: false },
    { name: "qwen3:0.6b", digest: "b".repeat(64), size: 1, parameter_size: "0.6B", quantization: "Q4_K_M", capabilities: ["completion"], tools: false }] };

type Answer = { status: number; headers: Record<string, string>; body: unknown };
const reply = (answer: Answer) => new Response(JSON.stringify(answer.body), { status: answer.status, headers: { "content-type": "application/json", ...answer.headers } });
const changed = <T,>(value: T, patch: (v: T) => void): T => { const copy = structuredClone(value); patch(copy); return copy; };

const noExperiments = { experiments: [], running: null };

function routes(extra: FakeRoutes = {}, gateway: GatewayOverview = routed, requests: unknown = fixture.requests): FakeRoutes {
  return {
    "/api/agents": { body: overview }, [gw]: { body: gateway }, [log]: { body: requests },
    // The cost table reads the whole log, 200 lines at a time; the experiments section reads the kept records.
    [`${gw}/requests?limit=200`]: { body: requests }, [`${gw}/experiments`]: { body: noExperiments },
    "POST /api/agents/connect": { body: connection },
    ...extra,
  };
}

const draw = (path = "/agents/gateway") => renderWithApp(<Routes><Route path="/agents/*" element={<AgentsLab />} /></Routes>, { path });
const section = (title: string) => screen.getByRole("heading", { name: new RegExp(`^\\d+\\. ${title}$`) }).closest("section")!;

it("shows a loading state while the gateway is read, then an error with a retry", async () => {
  fakeFetch({ "/api/agents": { body: overview }, [gw]: () => new Promise(() => {}) });
  const first = draw();
  expect(await screen.findByText("Reading the gateway’s settings and records…")).toBeVisible();
  first.unmount();
  let calls = 0;
  fakeFetch(routes({ [gw]: () => (++calls === 1 ? { status: 500, body: { error: { code: "boom", message: "The gateway could not be read.", hint: null } } } : { body: fresh }) }));
  draw();
  expect(await screen.findByText("The gateway could not be read.")).toBeVisible();
  fireEvent.click(screen.getByRole("button", { name: "Try again" }));
  expect(await screen.findByRole("heading", { name: "2. What a gateway is for" })).toBeVisible();
});

it("says plainly, from another computer, that the gateway answers this computer only", async () => {
  const refusal = { code: "gateway_this_computer_only", message: "The gateway answers this computer only: this request came from another computer on the network.",
    hint: "Send it from the computer the lab runs on (to 127.0.0.1 or localhost). The rest of the lab is reachable from the network as before; the gateway is not, by the owner’s choice." };
  fakeFetch(routes({ [gw]: { status: 403, body: { error: refusal } } }));
  draw();
  expect(await screen.findByText(refusal.message)).toBeVisible();
  expect(screen.getByText(refusal.hint)).toBeVisible();
  // Trying again from the same computer cannot help, so there is no Try again; the tab says what it is and where it works.
  expect(screen.queryByRole("button", { name: "Try again" })).toBeNull();
  expect(screen.getByText(/^This tab teaches an AI gateway: one place in front of the local model/)).toBeVisible();
});

it("opens with GET requests only, no chat sent, every empty state, the drawing's twin and every control explained", async () => {
  const calls = fakeFetch(routes({}, fresh, { ...fixture.requests, requests: [] }));
  draw();
  expect(await screen.findByRole("heading", { name: "2. What a gateway is for" })).toBeVisible();
  expect(screen.getByRole("link", { name: "A gateway" })).toHaveAttribute("aria-current", "page");
  expect(screen.getAllByRole("heading", { level: 2 }).map(h => h.textContent).filter(t => /^\d+\. /.test(t ?? ""))).toEqual([
    "1. Connect to the local model", "2. What a gateway is for", "3. The gateway’s settings", "4. Send one request", "5. Experiments", "6. Measured on a busy computer", "7. What counts as the same", "8. The request log", "9. Cost",
    "10. The same idea elsewhere", "11. Try it from a terminal"]);
  expect(await screen.findByText("No requests yet: send one")).toBeVisible();
  expect(screen.getByText("Nothing sent from this tab yet")).toBeVisible();
  expect(screen.getByText(/Press Connect to choose the models/)).toBeVisible();
  expect(screen.getByRole("button", { name: "Send through the gateway" })).toBeDisabled();
  expect(screen.getByText(/with no route the gateway refuses every request/)).toBeVisible();
  // The drawing is boxes of page text, so its words wrap inside them at any text size (lab-3w0): the callers, the gateway's
  // five stages in order, and the two models.
  expect(within(screen.getByRole("list", { name: "The callers" })).getAllByRole("listitem").map(c => c.textContent)).toEqual([
    "The help page", "The support tool", "The nightly script"]);
  expect(within(screen.getByRole("list", { name: "The gateway" })).getAllByRole("listitem").map(s => s.textContent)).toEqual([
    "1. Check and log", "2. Rate limit", "3. Cachea hit goes straight back", "4. Route, time limits", "5. Fallback"]);
  expect(within(screen.getByRole("list", { name: "The models" })).getAllByRole("listitem").map(m => m.textContent)).toEqual([
    "First modeltried first", "Fallback modeltried if the first fails"]);
  expect(screen.getByText("both in Ollama on this computer")).toBeVisible();
  expect(document.querySelector(".ag-gw-diagram")).toBeNull();
  expect(screen.getByRole("table", { name: "The same drawing as a table" })).toBeVisible();
  expect(screen.getByText(/a drawing of what the lab’s gateway code does, not measured data/)).toBeVisible();
  expect(screen.getByText(/The lab’s other screens call Ollama directly; only requests sent to this gateway go through it\./)).toBeVisible();
  // Phase 4's sections: each empty, with the reason a Start button is disabled.
  expect(await screen.findByText("No experiment yet")).toBeVisible();
  expect(screen.getByRole("button", { name: "Start: a burst" })).toBeDisabled();
  expect(within(section("Experiments")).getByText(/with no route there is nothing to send to/)).toBeVisible();
  expect(screen.getByText("No pair of sends yet")).toBeVisible();
  expect(screen.getByText("No request has gone to the model twice yet")).toBeVisible();
  expect(await screen.findByText("No requests yet: nothing has been spent")).toBeVisible();
  expect(calls.mock.calls.filter(([, init]) => (init?.method ?? "GET") !== "GET")).toEqual([]);
  expect(calls.mock.calls.map(([url]) => String(url)).filter(url => url.includes("/chat") || url.includes("connect"))).toEqual([]);
  expectEveryControlExplained();
  // The tab's own sections (the Agents lab's shared note above them is checked on its own tab).
  for (const title of ["What a gateway is for", "The gateway’s settings", "Send one request", "Experiments", "What counts as the same", "The request log", "Cost",
    "Try it from a terminal"]) {
    await waitFor(() => expect(undefinedAtFirstUse(section(title)), title).toEqual([]));
  }
});

it("links each of the lesson's terms to its glossary entry", async () => {
  fakeFetch(routes());
  draw();
  const purpose = (await screen.findByRole("heading", { name: "2. What a gateway is for" })).closest("section")!;
  for (const term of ["AI gateway", "Request log", "Exact-match cache", "Time to live", "Rate limit", "Token bucket", "Retry-After", "Time limit", "Fallback",
    "Cache hit and miss", "Cache key"]) expect(glossaryAnchor(term), term).toBeTruthy();
  await waitFor(() => expect(within(purpose).getByRole("link", { name: "AI gateway" })).toHaveAttribute("href", expect.stringContaining("glossary")));
  expect(within(purpose).getByRole("link", { name: "bucket of permits" })).toBeVisible();
  // The bucket holds permits, never "tokens", on the page.
  expect(within(purpose).getByText(/what the bucket holds are called permits/)).toBeVisible();
});

it("saves a route from the models Connect listed, and saving sends nothing to Ollama", async () => {
  const saved: unknown[] = [];
  // The overview read after saving holds the saved settings, as the real server's does: the form and its "Saved" line stay.
  fakeFetch(routes({ [`PUT ${gw}/settings`]: init => { saved.push(JSON.parse(String(init?.body))); return { body: fixture.settings_saved }; },
    [gw]: () => ({ body: saved.length ? { ...fresh, settings: fixture.settings_saved.settings } : fresh }) }));
  draw();
  await userEvent.click(await screen.findByRole("button", { name: "Connect to local Ollama" }));
  const settings = section("The gateway’s settings");
  await userEvent.selectOptions(await within(settings).findByRole("combobox", { name: "First model" }), `qwen3:1.7b@${"a".repeat(64)}`);
  await userEvent.selectOptions(within(settings).getByRole("combobox", { name: "Fallback model" }), `qwen3:0.6b@${"b".repeat(64)}`);
  expect(within(settings).getByRole("combobox", { name: "Fallback model" }).querySelectorAll("option")).toHaveLength(2);  // never the first model
  await userEvent.click(within(settings).getByRole("button", { name: "Save the gateway’s settings" }));
  await waitFor(() => expect(saved).toEqual([fixture.settings_saved.settings]));
  expect(await within(settings).findByText("Saved. Nothing was sent to Ollama.")).toBeVisible();
  // Save is then disabled (nothing has changed), so focus moves to the line that says it was saved, not to the page.
  await waitFor(() => expect(within(settings).getByText("Saved. Nothing was sent to Ollama.")).toHaveFocus());
});

it("refuses an overall limit below the attempt limit before saving, and shows the server's refusal while an experiment runs", async () => {
  fakeFetch(routes({ [`PUT ${gw}/settings`]: { status: 409, body: { error: { code: "gateway_experiment_busy",
    message: "A gateway experiment is running, so its settings cannot change now.", hint: "Wait for it to finish or stop it, then try again." } } } }));
  draw();
  const settings = await screen.findByRole("heading", { name: "3. The gateway’s settings" }).then(h => h.closest("section")!);
  await userEvent.selectOptions(within(settings).getByRole("combobox", { name: "Overall limit" }), "5");
  expect(within(settings).getByText("The overall limit cannot be less than the attempt limit.")).toBeVisible();
  expect(within(settings).getByRole("button", { name: "Save the gateway’s settings" })).toBeDisabled();
  await userEvent.selectOptions(within(settings).getByRole("combobox", { name: "Overall limit" }), "90");
  await userEvent.click(within(settings).getByRole("button", { name: "Save the gateway’s settings" }));
  expect(await within(settings).findByText("A gateway experiment is running, so its settings cannot change now.")).toBeVisible();
});

it("says when a routed model's digest changed since it was saved", async () => {
  fakeFetch(routes({ "POST /api/agents/connect": { body: changed(connection, c => { c.models[0]!.digest = "c".repeat(64); }) } }));
  draw();
  await userEvent.click(await screen.findByRole("button", { name: "Connect to local Ollama" }));
  expect(await screen.findByText(/qwen3:1\.7b has a different digest now \(cccccccccccc, saved aaaaaaaaaaaa\)/)).toBeVisible();
});

it("sends the example, the same again and one space added: a miss, a hit with no model, and a miss again", async () => {
  const posted: string[] = [];
  const answers = [fixture.sends.miss, fixture.sends.hit, fixture.sends.one_space] as Answer[];
  const one = (id: string) => ({ request: changed(fixture.request_miss.request, r => { r.id = id; }), kept: fixture.request_miss.kept });
  const extra: FakeRoutes = { [`POST ${gw}/chat`]: init => { posted.push(String(init?.body)); return reply(answers[posted.length - 1]!); } };
  for (const a of answers) {
    const id = a.headers["x-gateway-request"]!;
    extra[`${gw}/requests/${id}`] = { body: a === fixture.sends.hit ? { request: lines.find(l => l.outcome === "cached"), kept: {} } : one(id) };
  }
  fakeFetch(routes(extra));
  draw();
  const send = await screen.findByRole("heading", { name: "4. Send one request" }).then(h => h.closest("section")!);
  expect(within(send).getByRole("button", { name: "Send the same again" })).toBeDisabled();
  await userEvent.click(within(send).getByRole("button", { name: "Send through the gateway" }));
  const first = await within(send).findByRole("heading", { name: /^Send 1, request g-\d{8}-0002: HTTP 200, answered by the first model$/ });
  // The buttons are disabled while the request is out, so focus moves to the result's heading rather than being lost.
  await waitFor(() => expect(first).toHaveFocus());
  const card = first.closest("article")!;
  expect(within(card).getByLabelText("Reply text of send 1")).toHaveTextContent("That is 24 litres a day.");
  // The header's value, then what it means, without saying the word twice.
  expect(within(card).getByText(/^miss \(sent to a model\)$/)).toBeVisible();
  expect(within(card).getByText(/Code check, by the lab’s code/)).toHaveTextContent(/passed\.$/);
  expect(within(card).getByRole("table", { name: /^Attempts of request/ })).toBeVisible();
  // The flow above the time bars says which way the request went: a miss, through one attempt to the answer.
  const flow = within(card).getByRole("group", { name: /^The steps request g-\d{8}-0002 went through: one tab stop/ });
  expect(within(flow).getByRole("button", { name: /^Check\. Look in the cache\. Done\. Miss\./ })).toBeVisible();
  expect(within(flow).getByRole("button", { name: /^Model call\. Attempt 1, qwen3:1\.7b\. Done\./ })).toHaveAccessibleDescription(/^Went on to: Answer \(answered\)\.$/);
  // One figure a box, each step's own time, the same number "Where the time went" draws below it.
  const sent = (fixture.requests.requests as unknown as LogLine[]).find(r => r.id === fixture.sends.miss.headers["x-gateway-request"])!;
  const attempt = sent.attempts[0]!;
  expect(within(flow).getByRole("button", { name: /Attempt 1/ })).toHaveTextContent(`time: ${formatNumber(attempt.ended_ms - attempt.started_ms, { digits: 1 })} ms`);
  expect(within(card).getByText(`Attempt 1, qwen3:1.7b: answered, ${formatNumber(attempt.ended_ms - attempt.started_ms, { digits: 1 })} ms`)).toBeVisible();
  expect(within(flow).getByRole("button", { name: /Look in the cache/ })).toHaveTextContent(`time: ${formatNumber(sent.lookup_ms!, { digits: 1 })} ms`);
  expect(within(flow).getByRole("button", { name: /Room with Ollama/ })).not.toHaveTextContent(/ ms/);
  await userEvent.click(within(flow).getByRole("button", { name: /Look in the cache/ }));
  expect(within(card).getByRole("region", { name: "Details of Look in the cache" })).toHaveTextContent("Where the time went, below, draws this time on one axis with the others.");
  expect(within(card).getByText(/Time in this browser \(measured by this browser, not saved\)/)).toBeVisible();
  expect(JSON.parse(posted[0]!)).toEqual({ ...routed.example.body, model: "qwen3:1.7b" });

  await userEvent.click(within(send).getByRole("button", { name: "Send the same again" }));
  const hit = await within(send).findByRole("heading", { name: /^Send 2, .*: HTTP 200, answered from the cache$/ });
  expect(posted[1]).toBe(posted[0]);  // the exact bytes again
  expect(within(hit.closest("article")!).getByText(/A hit returns the first reply again, byte for byte\. No model was asked/)).toBeVisible();
  expect(within(hit.closest("article")!).getByText(/No attempt was made: the reply came from the cache/)).toBeVisible();
  const hitFlow = within(hit.closest("article")!).getByRole("group", { name: /went through: one tab stop/ });
  expect(within(hitFlow).getByRole("button", { name: /^Check\. Look in the cache\. Done\. Hit\./ })).toBeVisible();
  expect(within(hitFlow).getByRole("button", { name: /^Model call\. Attempt 1, .*\. Not reached\./ })).toHaveAccessibleDescription("Not reached.");
  expect(within(hitFlow).getByRole("button", { name: /^End\. Answer\. Done\. From the cache\./ })).toBeVisible();

  await userEvent.click(within(send).getByRole("button", { name: "Send with one space added" }));
  await waitFor(() => expect(within(send).getByRole("heading", { name: /^Send 3, / })).toHaveFocus());
  expect(JSON.parse(posted[2]!).messages[1].content).toBe(`${routed.example.body.messages[1]!.content} `);
  const table = within(send).getByRole("table", { name: /^Every send from this tab/ });
  expect(within(table).getAllByRole("row").slice(1).map(r => within(r).getAllByRole("cell")[4]!.textContent))
    .toEqual(["miss", "hit", "miss"]);
});

it("shows a refusal with Retry-After, the gateway paused, and a request whose line was not kept", async () => {
  // The 503 and the lost line are drawn from the server's error shape and header (routes.py, core.py PAUSED, x-gateway-log), not from the fake run.
  const answers: Answer[] = [fixture.sends.limited as Answer,
    { status: 503, headers: {}, body: { error: { code: "gateway_paused", message: "The gateway's records are being deleted, so it is not taking requests for a moment.", hint: "Try again in a few seconds." } } },
    { ...(fixture.sends.miss as Answer), headers: { ...fixture.sends.miss.headers, "x-gateway-log": "not-kept" } }];
  let n = 0;
  fakeFetch(routes({ [`POST ${gw}/chat`]: () => reply(answers[n++]!),
    [`${gw}/requests/${fixture.sends.limited.headers["x-gateway-request"]}`]: { body: { request: lines.find(l => l.outcome === "limited"), kept: {} } } }));
  draw();
  const send = await screen.findByRole("heading", { name: "4. Send one request" }).then(h => h.closest("section")!);
  await userEvent.click(within(send).getByRole("button", { name: "Send through the gateway" }));
  expect(await within(send).findByText("This caller has no permit left; the next comes in 10 s.")).toBeVisible();
  expect(within(send).getByText("10 s until this caller’s next permit")).toBeVisible();
  await userEvent.click(within(send).getByRole("button", { name: "Send the same again" }));
  expect(await within(send).findByText("The gateway's records are being deleted, so it is not taking requests for a moment.")).toBeVisible();
  expect(within(send).getByRole("heading", { name: "Send 2: HTTP 503, refused: gateway_paused" })).toBeVisible();
  await userEvent.click(within(send).getByRole("button", { name: "Send the same again" }));
  expect(await within(send).findByText(/This request’s line was not kept: the gateway could not write its log\. The request was still answered\./)).toBeVisible();
});

it("the log: a line kept from before the gateway answered this computer only says network, plainly", async () => {
  // Changed by the test: the gateway now refuses another computer before it writes a line, so only
  // a log kept from before the owner's decision of 28 December 2026 holds a network line (lab-jf7).
  const id = fixture.request_miss.request.id;
  const old = { ...fixture.requests, requests: lines.map(l => l.id === id ? { ...l, from: "network" } : l) };
  fakeFetch(routes({}, routed, old));
  draw();
  const table = await screen.findByRole("table", { name: /^The request log, newest first/ });
  const pageRow = within(table).getByRole("rowheader", { name: id }).closest("tr")!;
  expect(within(pageRow).getByText("network")).toBeVisible();
  expect(within(pageRow).getByText(/^Caller page, from the network: a line kept from before the gateway answered this computer only\./)).toBeVisible();
  expect(screen.getByText(/Some lines came from the network: they were kept from before the gateway answered this computer only/)).toBeVisible();
});

it("the log: newest first, where each line came from, details and kept bytes by keyboard", async () => {
  const id = fixture.request_miss.request.id;
  const calls = fakeFetch(routes({ [`${gw}/requests/${id}`]: { body: fixture.request_miss },
    [`${gw}/requests/${id}/attempts/1/request`]: { text: fixture.attempt_bytes.request, headers: { "content-type": "application/json" } },
    [`${log}&caller=my-script`]: { body: { ...fixture.requests, requests: lines.filter(l => l.caller === "my-script") } } }));
  draw();
  const table = await screen.findByRole("table", { name: /^The request log, newest first/ });
  expect(within(table).getAllByRole("rowheader").map(h => h.textContent)).toEqual(lines.map(l => l.id));
  // The fixture's client was this computer, as every request the gateway now answers is: every line says so.
  for (const row of within(table).getAllByRole("row").slice(1)) expect(row).toHaveTextContent("this computer");
  expect(within(table).queryByText("network")).toBeNull();
  expect(screen.queryByText(/Some lines came from the network/)).toBeNull();
  const pageRow = within(table).getByRole("rowheader", { name: id }).closest("tr")!;
  expect(within(pageRow).getByText(/^Caller page, from this computer/)).toBeVisible();
  const details = within(pageRow).getByRole("button", { name: `Details of ${id}` });
  details.focus();
  await userEvent.keyboard("{Enter}");
  expect(details).toHaveAttribute("aria-expanded", "true");
  // The details sit under the table, outside its sideways-scrolling box, with the request's flow.
  const opened = screen.getByRole("region", { name: `Details of request ${id}` });
  expect(details).toHaveAttribute("aria-controls", opened.id);
  expect(table.contains(opened)).toBe(false);
  expect(opened.closest(".table-scroll")).toBeNull();
  expect(within(opened).getByRole("button", { name: /^Check\. Look in the cache\. Done\. Miss\./ })).toBeVisible();
  const show = await screen.findByRole("button", { name: "Show the bytes attempt 1 sent to Ollama" });
  show.focus();
  await userEvent.keyboard("{Enter}");
  expect(await screen.findByLabelText(`Attempt 1 of ${id}, request, exact bytes`)).toHaveTextContent(fixture.attempt_bytes.request);
  await userEvent.selectOptions(screen.getByRole("combobox", { name: "Caller" }), "my-script");
  await waitFor(() => expect(within(screen.getByRole("table", { name: /^The request log/ })).getAllByRole("rowheader")).toHaveLength(4));
  expect(calls.mock.calls.filter(([, init]) => (init?.method ?? "GET") !== "GET")).toEqual([]);
});

it("marks only the requests this tab sent as its own", () => {
  const page = lines.find(l => l.caller === "page" && l.outcome === "answered")!;
  expect(senderWords(page, new Set([page.id]))).toBe("Sent from this tab");
  // After a reload the tab knows none of its earlier ids: a page line is then neither claimed nor said to be someone else's.
  const local = senderWords({ ...page, from: "this computer" }, new Set());
  expect(local).toMatch(/^Caller page, from this computer, not among this tab’s sends since it was opened/);
  expect(local).toMatch(/this tab before it was reloaded/);
  const network = senderWords({ ...page, from: "network" }, new Set());
  expect(network).toMatch(/kept from before the gateway answered this computer only/);
  expect(network).toMatch(/the gateway cannot tell them apart/);
  for (const words of [local, network]) expect(words).not.toMatch(/not sent from this tab/);
  expect(senderWords({ ...page, caller: "my-script", source: "front_door", from: "network" }, new Set())).toBe("A program on another computer, in a line kept from before the gateway answered this computer only");
  expect(senderWords({ ...page, caller: "experiment", source: "experiment", from: null }, new Set())).toBe("An experiment of this lab");
});

it("pages the log 50 at a time and filters with no match", async () => {
  fakeFetch(routes({ [log]: { body: { ...fixture.requests, next: lines.at(-1)!.id } },
    [`${log}&before=${lines.at(-1)!.id}`]: { body: { ...fixture.requests, requests: [changed(lines[0]!, l => { l.id = "g-20261226-0001"; })] } },
    [`${log}&outcome=full`]: { body: { ...fixture.requests, requests: [] } } }));
  draw();
  await userEvent.click(await screen.findByRole("button", { name: "Show older requests" }));
  expect(await screen.findByRole("rowheader", { name: "g-20261226-0001" })).toBeVisible();
  await userEvent.selectOptions(screen.getByRole("combobox", { name: "Outcome" }), "full");
  expect(await screen.findByText("No request matches these filters")).toBeVisible();
});

it("names damaged records, keeps showing the rest, and offers Delete the gateway's records through its preview", async () => {
  // The damage text is the server's own (core.py Gateway._failed), set on the fixture's overview.
  const damaged = changed(routed, g => { g.damage.log = "The gateway could not write its request log, so the latest requests are not in it."; g.damage.log_unreadable_lines = 2; });
  const deleted: unknown[] = [];
  fakeFetch(routes({ "/api/deletions/agent-gateway/records": { body: fixture.deletion_preview },
    "POST /api/deletions/agent-gateway/records": init => { deleted.push(JSON.parse(String(init?.body))); return { body: { deleted: true, bytes: 1, files: 1 } }; } }, damaged));
  draw();
  expect(await screen.findByText(/Part of the gateway’s records is damaged \(Request log: The gateway could not write its request log/)).toBeVisible();
  const logSection = section("The request log");
  expect(within(logSection).getByText("Request log: 2 lines could not be read and are left out")).toBeVisible();
  expect(await within(logSection).findByRole("table", { name: /^The request log/ })).toBeVisible();
  await userEvent.click(within(logSection).getByRole("button", { name: "Delete the gateway’s records" }));
  expect(await within(logSection).findByText("The gateway's request log")).toBeVisible();
  expect(within(logSection).getByText(/The gateway’s settings are kept/)).toBeVisible();
  await userEvent.click(within(logSection).getByRole("button", { name: "Delete what is listed" }));
  // The fixture's preview holds no token (each preview's is new), so the confirmation is counted, not compared.
  await waitFor(() => expect(deleted).toHaveLength(1));
  expect(await within(logSection).findByText(/^Deleted /)).toBeVisible();
});

it("gives a curl command with the JSON content type, its own caller, curl's time, and says who can reach the door", async () => {
  fakeFetch(routes());
  draw();
  const terminal = await screen.findByRole("heading", { name: "11. Try it from a terminal" }).then(h => h.closest("section")!);
  const command = curlCommand("http://127.0.0.1:8321", routed);
  expect(command).toContain("-H 'content-type: application/json'");
  expect(command).toContain("-H 'x-gateway-caller: my-script'");
  expect(command).toContain("%{time_total}");
  expect(command).toMatch(/http:\/\/127\.0\.0\.1:8321\/api\/gateway\/chat$/);
  expect(JSON.parse(command.match(/--data-binary '(.*)' \\/)![1]!)).toEqual({ ...routed.example.body, model: "qwen3:1.7b" });
  await userEvent.click(within(terminal).getByText("The curl command"));
  expect(within(terminal).getByLabelText("The curl command")).toHaveTextContent(`${window.location.origin}/api/gateway/chat`);
  expect(within(terminal).getByText(/^This computer only\. Every gateway route, this page’s included, refuses a request from another computer/)).toBeVisible();
  expect(within(terminal).getByText("gateway_this_computer_only", { selector: "code" })).toBeVisible();
  for (const header of routed.front_door.reply_headers) expect(within(terminal).getByText(header, { selector: "code" })).toBeVisible();
});
