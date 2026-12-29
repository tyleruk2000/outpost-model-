/**
 * An agent that sleeps, against states the lab's server returned for the scripted fake
 * Ollama (actorFixture.json): the words its fake model wrote are not a real model's.
 */
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { Route, Routes } from "react-router";
import { expect, it } from "vitest";
import { fakeFetch, type Routes as FakeRoutes } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import { renderWithApp } from "../../test/render";
import fixture from "./actorFixture.json";
import { AgentsLab } from "./AgentsLab";
import type { Overview } from "./api";
import evidence from "./browserEvidence.json";

const base = "/api/agents";
const actors = `${base}/actors`;
const lab = { ...(evidence.overview as unknown as Overview), runs: [], runs_total: 0, active: null } as Overview;
const digest = fixture.created.actor.model.digest;
const connection = { address: "http://127.0.0.1:11434", version: "0.40.16", local_only_attested: true,
  models: [{ name: "qwen3:1.7b", digest, size: 1, parameter_size: "2.0B", quantization: "Q4_K_M", capabilities: ["completion", "tools"], tools: true }] };
type State = keyof typeof fixture & ("created" | "left_in_mailbox" | "after_wake_1" | "timer_due" | "crashed" | "carried_on" | "awake" | "stopped");
const view = (s: State) => fixture[s] as unknown as Record<string, unknown> & { actor: { name: string } };
const one = (s: State) => ({ ...fixture.overview, actors: fixture.overview.actors.filter(a => a.name === view(s).actor.name) });

const draw = (path = "/agents/actor") => renderWithApp(<Routes><Route path="/agents/*" element={<AgentsLab />} /></Routes>, { path });
const routes = (s: State, extra: FakeRoutes = {}) => fakeFetch({
  [base]: { body: lab }, [actors]: { body: one(s) }, [`${actors}/${view(s).actor.name}`]: { body: view(s) },
  [`${actors}/${view(s).actor.name}/check`]: { body: fixture.check }, [`POST ${base}/connect`]: { body: connection },
  ...Object.fromEntries(Object.entries(fixture.runs).map(([id, r]) => [`${base}/runs/${id}`, { body: r }])),
  ...extra,
});
const posts = (calls: ReturnType<typeof fakeFetch>) => calls.mock.calls.filter(([, init]) => (init?.method ?? "GET") !== "GET");
async function connect() {
  fireEvent.click(await screen.findByRole("button", { name: "Connect to local Ollama" }));
  fireEvent.change(await screen.findByRole("combobox", { name: "Model" }), { target: { value: `qwen3:1.7b@${digest}` } });
}

it("shows the loading state, then the server's error with a retry", async () => {
  fakeFetch({ [base]: { body: lab }, [actors]: { status: 500, body: { error: { code: "boom", message: "The agents’ folders could not be read.", hint: null } } } });
  draw();
  expect(await screen.findByText("The agents’ folders could not be read.")).toBeVisible();
  expect(screen.getAllByRole("button", { name: /Try again|Retry/ })[0]).toBeVisible();
});

it("draws the loop as boxes of page text, so its words wrap inside them at any text size (lab-b54)", async () => {
  // It was an SVG with its text sized in rem: at twice the text size the words ran out of the
  // boxes, which kept their size. Now each stage is an HTML box in an ordered list.
  fakeFetch({ [base]: { body: lab }, [actors]: { body: fixture.empty } });
  draw();
  const loop = await screen.findByRole("list", { name: "Asleep, woken, asleep again: the five stages in order" });
  expect(document.querySelector(".ag-actor-cycle")).toBeNull();
  const stages = within(loop).getAllByRole("listitem");
  expect(stages.map(stage => stage.querySelector("strong")!.textContent)).toEqual([
    "1. The agent’s folder", "2. A message or a timer", "3. A wake: a new process", "4. One message at a time", "5. Writes back and exits",
  ]);
  expect(stages[0]).toHaveTextContent("actor.json, memory.json, timers.json, mailbox/, … Asleep: no process exists");
  expect(stages[4]).toHaveTextContent("memory, timers, board, turns; the lab records the wake in wakes.json");
  expect(screen.getByText("Then asleep again: back to 1.")).toBeVisible();
  expect(screen.getByText("Not in the loop: the model’s weights, in Ollama")).toBeVisible();
  expect(screen.getByRole("table", { name: /The same loop as a table/ })).toBeVisible();
});

it("opens with the idea and no agents, sends only GETs, every control explained and every term defined", async () => {
  const calls = fakeFetch({ [base]: { body: lab }, [actors]: { body: fixture.empty } });
  draw();
  expect(await screen.findByRole("heading", { name: "2. What this is for" })).toBeVisible();
  expect(screen.getByRole("link", { name: "An agent that sleeps" })).toHaveAttribute("aria-current", "page");
  expect(screen.getByRole("list", { name: /^Asleep, woken, asleep again/ })).toBeVisible();
  expect(screen.getByRole("table", { name: /The same loop as a table/ })).toBeVisible();
  expect((await screen.findAllByText("No agents yet: make one")).length).toBeGreaterThan(0);
  expect(screen.getByRole("textbox", { name: "Name" })).toHaveValue("greenhouse-keeper");
  expect(screen.getByRole("button", { name: "Create" })).toBeDisabled();
  expect(screen.getByText(/Connect to the local Ollama and choose a model first/)).toBeVisible();
  expect(posts(calls)).toHaveLength(0);
  expectEveryControlExplained();
  await expectGlossaryAtFirstUseSoon(document.querySelector(".ag-actor")!);
});

it("shows the real runs recorded on the Mac in their own section, before and after the person makes an agent", async () => {
  fakeFetch({ [base]: { body: lab }, [actors]: { body: fixture.empty } });
  const { unmount } = draw();
  expect(await screen.findByRole("heading", { name: "Recorded on the owner’s Mac" })).toBeVisible();
  const recorded = screen.getByRole("region", { name: "Recorded on the owner’s Mac" });
  expect(within(recorded).getByText(/qwen3:1\.7b: the worked example’s code check passed in 1 of 5 runs/)).toBeVisible();
  expect(screen.getByText(/qwen3:0\.6b in none\. Those runs were the same requests again, so neither count has an interval\./)).toBeVisible();
  expect(recorded.querySelector(".ag-actor-gbs")?.textContent).toMatch(/19\.972 s awake × 128 MB \/ 1 GB = 2\.556 GB-s/);
  expect(within(recorded).getByText(/not agents in this lab/)).toBeVisible();
  unmount();
  routes("crashed");
  draw("/agents/actor?actor=greenhouse-keeper");
  expect(await screen.findByRole("heading", { name: "4. The state folder of greenhouse-keeper" })).toBeVisible();
  // Still there once the person has an agent of their own, kept apart from it and named from the list of their agents.
  const kept = screen.getByRole("region", { name: "Recorded on the owner’s Mac" });
  expect(within(kept).getByText(/qwen3:1\.7b: the worked example’s code check passed in 1 of 5 runs/)).toBeVisible();
  expect(within(kept).getByText(/not agents in this lab, even where a name is the same/)).toBeVisible();
  const make = screen.getByRole("region", { name: "3. Make an agent that sleeps" });
  expect(within(make).getByRole("link", { name: "Recorded on the owner’s Mac" })).toHaveAttribute("href", "#ag-actor-recorded");
  // The person's own state section does not hold the recorded runs.
  expect(within(screen.getByRole("region", { name: /4\. The state folder of greenhouse-keeper/ })).queryByText(/Recorded on the owner’s Mac/)).toBeNull();
  // The person's measured wakes and the recorded ones are told apart by name, so a screen reader's list of regions does not hold two of each.
  const inside = new Set([...kept.querySelectorAll("[aria-label]")].map(e => e.getAttribute("aria-label")));
  const outside = [...document.querySelectorAll("[aria-label]")].filter(e => !kept.contains(e)).map(e => e.getAttribute("aria-label"));
  expect(outside.filter(n => inside.has(n))).toEqual([]);
  expect(within(screen.getByRole("region", { name: "8. Measured" })).getByRole("region", { name: "Each wake, measured" })).toBeInTheDocument();
  expect(within(kept).getByRole("region", { name: "Each wake, measured on the owner’s Mac" })).toBeInTheDocument();
});

it("quotes each provider page word for word with its link and the date read", async () => {
  fakeFetch({ [base]: { body: lab }, [actors]: { body: fixture.empty } });
  draw();
  const table = await screen.findByRole("table", { name: /what this lab’s code does, and what each provider’s page says/ });
  const billing = within(table).getAllByRole("row").find(r => r.querySelector("th")?.textContent === "What waiting costs")!;
  expect(billing.textContent).toContain("“Durable Objects are billed for compute duration (wall-clock time) while the Durable Object is actively running or is idle in memory but unable to hibernate.”");
  expect(within(billing).getAllByRole("link", { name: "Cloudflare Durable Objects pricing" })[0]).toHaveAttribute("href", "https://developers.cloudflare.com/durable-objects/platform/pricing/");
  expect(billing.textContent).toContain("read 26 December 2026");
  expect(screen.queryByText(/What the providers’ pages say is not shown yet/)).toBeNull();
});

it("opening an agent reads its files with GETs only and shows its state", async () => {
  const calls = routes("crashed");
  draw("/agents/actor?actor=greenhouse-keeper");
  expect(await screen.findByRole("heading", { name: "4. The state folder of greenhouse-keeper" })).toBeVisible();
  expect(screen.getByText(/Held by a process: none\./)).toBeVisible();
  expect(screen.getByRole("heading", { name: "Crashed mid-turn" })).toBeVisible();
  expect(screen.getAllByText(/Ended by signal 9 \(SIGKILL\)\. You chose the crash point “After the line is written, before the journal records it”/).length).toBeGreaterThan(0);
  expect(screen.getByRole("button", { name: "Wake to carry on" })).toBeDisabled();
  expect(screen.getByRole("button", { name: "Discard the unfinished turn" })).toBeEnabled();
  expect(posts(calls)).toHaveLength(0);
  expectEveryControlExplained();
  await expectGlossaryAtFirstUseSoon(document.querySelector(".ag-actor")!);
});

it("makes an agent with the model chosen under Connect, sending one POST and nothing to Ollama", async () => {
  const sent: unknown[] = [];
  routes("created", {
    [actors]: { body: fixture.empty },
    [`POST ${actors}`]: init => { sent.push(JSON.parse(String(init?.body))); return { status: 201, body: fixture.created }; },
  });
  draw();
  await connect();
  const create = await screen.findByRole("button", { name: "Create" });
  await waitFor(() => expect(create).toBeEnabled());
  expect(screen.getByText(/Will make agents\/actors\/greenhouse-keeper\/ with actor\.json naming qwen3:1\.7b\. Nothing is sent to Ollama\./)).toBeVisible();
  fireEvent.click(create);
  await waitFor(() => expect(sent).toEqual([{ name: "greenhouse-keeper", model: "qwen3:1.7b", digest }]));
  await waitFor(() => expect(screen.getByRole("heading", { name: "4. The state folder of greenhouse-keeper" })).toHaveFocus());
});

it("leaves a message without waking, then sends and wakes with the crash point chosen", async () => {
  const sent: unknown[] = [];
  const message = (init?: RequestInit) => {
    const body = JSON.parse(String(init?.body)) as { wake: boolean };
    sent.push(body);
    return body.wake ? { status: 202, body: { message: "000002", wake: { n: 1 }, actor: view("awake") } }
      : { status: 201, body: { message: "000001", wake: null, actor: view("left_in_mailbox") } };
  };
  routes("created", { [`POST ${actors}/greenhouse-keeper/messages`]: message });
  draw("/agents/actor?actor=greenhouse-keeper");
  const leave = await screen.findByRole("button", { name: "Leave it in the mailbox" });
  expect(screen.getByRole("button", { name: "Send and wake" })).toBeDisabled();
  fireEvent.click(leave);
  await waitFor(() => expect(sent).toHaveLength(1));
  expect(sent[0]).toEqual({ text: fixture.overview.example.message, wake: false, crash_at: null });
  expect(await screen.findByText(/Sent POST \/api\/agents\/actors\/greenhouse-keeper\/messages with wake false: message 000001/)).toBeVisible();
  expect(screen.getByLabelText("The wake")).toHaveFocus();
  await connect();
  fireEvent.change(screen.getByRole("combobox", { name: "Crash at" }), { target: { value: "call:1" } });
  expect(screen.getByText(/that process sends itself SIGKILL after model call 1 is journalled/)).toBeVisible();
  const send = screen.getByRole("button", { name: "Send and wake" });
  await waitFor(() => expect(send).toBeEnabled());
  fireEvent.click(send);
  await waitFor(() => expect(sent).toHaveLength(2));
  expect(sent[1]).toEqual({ text: fixture.overview.example.message, wake: true, crash_at: "call:1" });
});

it("carries on after a crash: one POST to wake, and the turn's calls sent against replayed with each effect once", async () => {
  const sent: string[] = [];
  routes("crashed", {
    [`POST ${actors}/greenhouse-keeper/wake`]: init => { sent.push(String(init?.body)); return { status: 202, body: { wake: { n: 3 }, actor: view("carried_on") } }; },
    [`${actors}/greenhouse-keeper/files/board.txt`]: { text: fixture.files["board.txt"] },
    [`${actors}/greenhouse-keeper/files/memory.json`]: { text: fixture.files["memory.json"] },
  });
  draw("/agents/actor?actor=greenhouse-keeper");
  await connect();
  const carry = await screen.findByRole("button", { name: "Wake to carry on" });
  await waitFor(() => expect(carry).toBeEnabled());
  expect(screen.getByText(/Wake to carry on will start a new process: turn 2’s attempt 2 replays every step its journal holds/)).toBeVisible();
  fireEvent.click(carry);
  await waitFor(() => expect(sent).toEqual([JSON.stringify({ crash_at: null })]));
  expect(await screen.findByText(/Sent POST \/api\/agents\/actors\/greenhouse-keeper\/wake with no crash point: wake 3 started\./)).toBeVisible();
  const turns = await screen.findByRole("table", { name: /Each turn: one message handled/ });
  fireEvent.click(within(turns).getByRole("button", { name: "Show turn 2 step by step" }));
  await waitFor(() => expect(screen.getByRole("heading", { name: /^Turn 2, run/ })).toHaveFocus());
  const calls = await screen.findByRole("table", { name: /Turn 2’s model calls, attempt by attempt/ });
  expect(within(calls).getAllByText("Replayed from the journal: nothing sent").length).toBeGreaterThan(0);
  const effects = await screen.findByRole("table", { name: /Each change this turn made/ });
  await waitFor(() => expect(within(effects).queryByText("Reading the file…")).toBeNull());
  expect(within(effects).getAllByText("Once").length).toBeGreaterThan(0);
  expect(within(effects).queryByText(/times$/)).toBeNull();
});

it("while awake shows the process and Stop, announces only the wake's end, and keeps focus through polls", async () => {
  let state: State = "awake";
  const stops: number[] = [];
  routes("awake", {
    [actors]: () => ({ body: { ...one("awake"), held: state === "awake" ? view("awake").held : null } }),
    [`${actors}/seed-keeper`]: () => ({ body: view(state) }),
    [`DELETE ${actors}/seed-keeper/process`]: () => { stops.push(1); return { body: { actor: view("awake") } }; },
  });
  draw("/agents/actor?actor=seed-keeper");
  expect(await screen.findByText(/Awake: wake 1, process 76637\./)).toBeVisible();
  const stop = screen.getByRole("button", { name: "Stop the process now" });
  expect(screen.getByRole("button", { name: "Send and wake" })).toBeDisabled();
  fireEvent.click(stop);
  await waitFor(() => expect(stops).toHaveLength(1));
  const status = screen.getByLabelText("The wake");
  await waitFor(() => expect(status).toHaveFocus());
  state = "stopped";
  await waitFor(() => expect(document.querySelector(".visually-hidden[role='status']")).toHaveTextContent(/^Wake 1 ended\. Stopped: ended by signal 15 \(SIGTERM\)/), { timeout: 4000 });
  expect(status).toHaveFocus();
});

it("says in words why a wake cannot start: held by another process, a damaged file, the attestation, another run, another model", async () => {
  const crashed = view("crashed");
  const states: [Record<string, unknown>, RegExp, { attested?: boolean; active?: Overview["active"]; digest?: string }][] = [
    [{ ...crashed, state: "locked", lock: { held_by_other_process: true, pid: 4242 } }, /Another process holds this agent’s lock\. Wait for it to end itself/, {}],
    [{ ...crashed, state: "damaged", damaged: ["memory.json"] }, /A damaged file \(memory\.json\) stops every wake before any call/, {}],
    [crashed, /Ollama’s cloud features off/, { attested: false }],
    [crashed, /Another agents lab run is going/, { active: { kind: "patterns", state: "running" } as unknown as Overview["active"] }],
    [crashed, /now has another digest than the one this agent was made with, so a wake will be refused/, { digest: "e".repeat(64) }],
  ];
  for (const [state, reason, { attested = true, active = null, digest: installed = digest }] of states) {
    fakeFetch({
      [base]: { body: { ...lab, active } }, [actors]: { body: one("crashed") }, [`${actors}/greenhouse-keeper`]: { body: state },
      [`POST ${base}/connect`]: { body: { ...connection, local_only_attested: attested, models: [{ ...connection.models[0], digest: installed }] } },
    });
    const { unmount } = draw("/agents/actor?actor=greenhouse-keeper");
    const button = await screen.findByRole("button", { name: "Connect to local Ollama" });  // a wake needs no model chosen: it uses the agent's own
    if (!active) fireEvent.click(button);
    expect((await screen.findAllByText(reason)).length, String(reason)).toBeGreaterThan(0);
    if (!String(reason).includes("digest")) expect(screen.getByRole("button", { name: "Wake to carry on" })).toBeDisabled();
    unmount();
  }
});

it("shows a locked agent's holder and a damaged agent's file, and keeps Delete for both", async () => {
  const crashed = view("crashed");
  for (const [state, words] of [
    [{ ...crashed, state: "locked", lock: { held_by_other_process: true, pid: 4242 } }, /Held by another process \(process 4242\)\./],
    [{ ...crashed, state: "damaged", damaged: ["memory.json"] }, /Damaged: memory\.json\. The lab could not read this file/],
  ] as const) {
    routes("crashed", { [`${actors}/greenhouse-keeper`]: { body: state } });
    const { unmount } = draw("/agents/actor?actor=greenhouse-keeper");
    expect(await screen.findByText(words)).toBeVisible();
    expect(screen.getByRole("button", { name: "Delete this agent" })).toBeEnabled();
    unmount();
  }
});

it("refuses a ninth agent before anything is sent", async () => {
  const eight = Array.from({ length: 8 }, (_, i) => ({ ...fixture.overview.actors[0]!, name: `keeper-${i}` }));
  const calls = routes("created", { [actors]: { body: { ...fixture.overview, actors: eight } } });
  draw();
  await connect();
  expect(await screen.findByText("The lab keeps at most 8 agents that sleep. Delete one to make another.")).toBeVisible();
  expect(screen.getByRole("button", { name: "Create" })).toBeDisabled();
  expect(posts(calls).filter(([url]) => String(url).endsWith(actors))).toHaveLength(0);
});

it("shows a refused wake in the server's words, not its code alone", async () => {
  routes("crashed", { [`POST ${actors}/greenhouse-keeper/wake`]: { status: 409, body: { error: { code: "actor_lock_unsupported",
    message: "The lab could not lock this agent's folder, so it cannot make sure only one process writes it at a time. Nothing was changed.",
    hint: "Keep the lab's data folder on this computer's own disk: a network drive, and some external ones, may not support file locks." } } } });
  draw("/agents/actor?actor=greenhouse-keeper");
  await connect();
  const carry = await screen.findByRole("button", { name: "Wake to carry on" });
  await waitFor(() => expect(carry).toBeEnabled());
  fireEvent.click(carry);
  expect(await screen.findByText(/The lab could not lock this agent's folder/)).toBeVisible();
  expect(screen.getByText(/a network drive, and some external ones, may not support file locks/)).toBeVisible();
});
