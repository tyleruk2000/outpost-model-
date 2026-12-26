/**
 * An agent that sleeps, on the real built lab. Making the agent and leaving a message in
 * its mailbox go to the real server, which sends nothing to Ollama. Connect is faked with
 * a model (its digest is made up), and every request that would start a wake (Send and
 * wake, Wake the agent, Deliver due timers, Wake to carry on) is answered here with the
 * states the lab's server returned for the tests' scripted fake Ollama
 * (web/src/features/agents/actorFixture.json): no wake reaches the real server, so no
 * process is started and nothing contacts a model. The fake model's words are not a
 * real model's.
 */
import { readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";
import { noPageOverflow } from "./helpers/layout";

const fixture = JSON.parse(readFileSync(new URL("../web/src/features/agents/actorFixture.json", import.meta.url), "utf-8"));
const root = "/api/agents";
const actors = `${root}/actors`;
type Phase = "real" | "left_in_mailbox" | "after_wake_1" | "timer_due" | "crashed" | "carried_on" | "awake" | "stopped";
const digest: string = fixture.created.actor.model.digest;
const connection = { address: "http://127.0.0.1:11434", version: "0.40.16", local_only_attested: true,
  models: [{ name: "qwen3:1.7b", digest, size: 1, parameter_size: "2.0B", quantization: "Q4_K_M", capabilities: ["completion", "tools"], tools: true }] };

/**
 * Aborts every other origin, fakes Connect, and from the first wake on serves the agent's
 * state from the fixture. Returns the non-GET requests the page sent, and which of them
 * reached the real server.
 */
async function guard(page: Page, baseURL: string, start: Phase = "real") {
  const origin = new URL(baseURL).origin;
  const state = { phase: start as Phase, sent: [] as string[], real: [] as string[] };
  const serve = (phase: Exclude<Phase, "real">) => fixture[phase];
  await page.context().route("**/*", route => new URL(route.request().url()).origin === origin ? route.fallback() : route.abort());
  await page.route(url => url.pathname.startsWith(root), async route => {
    const req = route.request();
    const path = new URL(req.url()).pathname;
    const method = req.method();
    if (method !== "GET") state.sent.push(`${method} ${path}`);
    if (path === `${root}/connect`) return route.fulfill({ json: connection });
    const wakes = (next: Exclude<Phase, "real">, body: Record<string, unknown>) => {
      state.phase = next;
      return route.fulfill({ status: 202, json: { ...body, actor: serve(next) } });
    };
    if (method === "POST" && /\/messages$/.test(path)) {
      const body = req.postDataJSON() as { wake: boolean };
      if (body.wake) return wakes("after_wake_1", { message: "000002", wake: { n: 1 } });
      state.real.push(`${method} ${path}`);
      return route.fallback();
    }
    if (method === "POST" && path.endsWith("/wake")) return wakes(state.phase === "crashed" ? "carried_on" : "after_wake_1", { wake: { n: 3 } });
    if (method === "POST" && path.endsWith("/deliver")) return wakes("crashed", { delivered: ["000002"], wake: { n: 2 } });
    if (method === "DELETE" && path.endsWith("/process")) return wakes("stopped", {});
    if (method === "POST" && path.endsWith("/discard")) return route.abort();
    if (method !== "GET") { state.real.push(`${method} ${path}`); return route.fallback(); }
    if (state.phase === "real") return route.fallback();
    const view = serve(state.phase);
    const name = view.actor.name;
    if (path === actors) return route.fulfill({ json: { ...fixture.overview, actors: fixture.overview.actors.filter((a: { name: string }) => a.name === name)
      .map((a: object) => ({ ...a, state: view.state, held: view.held })), held: view.held } });
    if (path === `${actors}/${name}`) return route.fulfill({ json: view });
    if (path === `${actors}/${name}/check`) return route.fulfill({ json: fixture.check });
    const file = path.match(/\/files\/([^/]+)$/)?.[1];
    if (file && file in fixture.files) return route.fulfill({ body: fixture.files[file], contentType: "text/plain; charset=utf-8" });
    const run = path.match(/\/runs\/([0-9a-f]+)$/)?.[1];
    if (run && run in fixture.runs) return route.fulfill({ json: fixture.runs[run] });
    return route.fallback();
  });
  return state;
}

async function fits(page: Page) {
  for (const [width, theme] of [[390, "dark"], [390, "light"], [1440, "light"], [1440, "dark"]] as const) {
    await page.setViewportSize({ width, height: 900 });
    await page.emulateMedia({ colorScheme: theme, reducedMotion: "reduce" });
    await noPageOverflow(page, width);
  }
}

async function connect(page: Page) {
  await page.getByRole("button", { name: "Connect to local Ollama", exact: true }).click();
  await page.getByRole("combobox", { name: "Model", exact: true }).selectOption(`qwen3:1.7b@${digest}`);
}

test("make an agent, leave a message, wake it, deliver its timer into a real crash and carry on", async ({ page, baseURL }) => {
  const state = await guard(page, baseURL!);
  await page.goto("/agents/actor");
  await expect(page.getByRole("heading", { name: "2. What this is for" })).toBeVisible();
  await expect(page.getByRole("img", { name: /the agent is a folder of files and no process/ })).toBeAttached();
  await expect(page.getByText("No agents yet: make one").first()).toBeVisible();
  // With no agent yet, the real runs recorded on the Mac (actorEvidence.json), at both widths and in both themes.
  await expect(page.getByRole("heading", { name: "Recorded on the owner’s Mac" })).toBeVisible();
  await expect(page.getByText("qwen3:1.7b: the worked example’s code check did not pass (run when the example ended)")).toBeVisible();
  await expect(page.getByRole("table", { name: /The Ollama runner’s processor time/ })).toBeVisible();
  expect(state.sent).toEqual([]);
  await fits(page);

  // Made by the real server: a folder and actor.json, nothing sent to Ollama.
  await connect(page);
  const create = page.getByRole("button", { name: "Create", exact: true });
  await expect(create).toBeEnabled();
  await create.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("heading", { name: "4. The state folder of greenhouse-keeper" })).toBeFocused();
  await expect(page.getByText("Held by a process: none.")).toBeVisible();
  const leave = page.getByRole("button", { name: "Leave it in the mailbox", exact: true });
  await leave.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByText(/with wake false: message 000001 was written to the mailbox\. Nothing was sent to Ollama\./)).toBeVisible();
  await expect(page.getByLabel("The wake")).toBeFocused();
  expect(state.real).toEqual([`POST ${actors}`, `POST ${actors}/greenhouse-keeper/messages`]);
  // The recorded runs stay, in their own section, once the person has an agent; the link beside the list reaches them by keyboard.
  const recorded = page.getByRole("region", { name: "Recorded on the owner’s Mac" });
  await expect(recorded.getByText("qwen3:1.7b: the worked example’s code check did not pass (run when the example ended)")).toBeVisible();
  await expect(recorded.getByText(/not agents in this lab, even where a name is the same/)).toBeVisible();
  const toRecorded = page.getByRole("region", { name: "3. Make an agent that sleeps" }).getByRole("link", { name: "Recorded on the owner’s Mac" });
  await toRecorded.focus();
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(/#ag-actor-recorded$/);
  await expect(recorded.getByRole("heading", { name: "Recorded on the owner’s Mac" })).toBeInViewport();
  // Focus moves with the scroll (the heading can take focus), so the next Tab starts inside the recorded section.
  await expect(recorded.getByRole("heading", { name: "Recorded on the owner’s Mac" })).toBeFocused();
  await fits(page);

  // From here the server's states for the scripted fake are served: no wake reaches the real server.
  state.phase = "left_in_mailbox";
  await page.getByRole("button", { name: "Wake the agent", exact: true }).click();
  await expect(page.getByText(/Went back to sleep: its process finished the mailbox and exited by itself/).first()).toBeVisible();
  await expect(page.getByRole("table", { name: /Each timer the agent set|timers/i }).first()).toBeVisible();

  state.phase = "timer_due";
  await page.reload();
  await connect(page);
  await page.getByRole("combobox", { name: "Crash at", exact: true }).selectOption("effect_done");
  const deliver = page.getByRole("button", { name: "Deliver due timers", exact: true });
  await expect(deliver).toBeEnabled();
  await deliver.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("heading", { name: "Crashed mid-turn" })).toBeVisible();
  await expect(page.getByText(/Ended by signal 9 \(SIGKILL\)\. You chose the crash point “After the line is written, before the journal records it”/).first()).toBeVisible();
  await fits(page);

  const carry = page.getByRole("button", { name: "Wake to carry on", exact: true });
  await carry.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByText(/wake 3 started\./)).toBeVisible();
  const show = page.getByRole("table", { name: /Each turn: one message handled/ }).getByRole("button", { name: "Show turn 2 step by step", exact: true });
  await show.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("heading", { name: /^Turn 2, run/ })).toBeFocused();
  await expect(page.getByRole("table", { name: /Turn 2’s model calls, attempt by attempt/ }).getByText("Replayed from the journal: nothing sent").first()).toBeVisible();
  const effects = page.getByRole("table", { name: /Each change this turn made/ });
  await expect(effects.getByText("Once").first()).toBeVisible();
  await expect(effects.getByText(/^\d+ times$/)).toHaveCount(0);
  await expect(page.getByText("The example’s code check passes")).toBeVisible();
  await expect(page.getByRole("heading", { name: "8. Measured" })).toBeVisible();
  expect(state.real).toEqual([`POST ${actors}`, `POST ${actors}/greenhouse-keeper/messages`]);
  await fits(page);
});

test("an awake agent is stopped by keyboard and says how its process ended", async ({ page, baseURL }) => {
  const state = await guard(page, baseURL!, "awake");
  await page.setViewportSize({ width: 390, height: 900 });
  await page.emulateMedia({ colorScheme: "dark" });
  await page.goto("/agents/actor?actor=seed-keeper");
  await expect(page.getByText(/Awake: wake 1, process \d+\./)).toBeVisible();
  const stop = page.getByRole("button", { name: "Stop the process now", exact: true });
  await stop.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByText(/Stopped: ended by signal 15 \(SIGTERM\)/).first()).toBeVisible();
  await expect(page.getByLabel("The wake")).toBeFocused();
  expect(state.real).toEqual([]);
  await noPageOverflow(page, 390);
});
