import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch, type Routes as Replies } from "../../test/fakes";
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import { renderWithApp } from "../../test/render";
import { InterventionScreen } from "./InterventionScreen";
import copying from "./copyingFixture.json";
import fixture from "./interventionsFixture.json";

// Every reply below the runs list is the server's own (server/tests/test_interventions_fixture.py),
// made on a tiny GPT trained in the tests: none of its numbers is about a real model.
expect(fixture.real_model).toBe(false);
const source = fixture.check.source;
const RUN = source.run_id;
const run = {
  id: RUN, kind: "gpt", status: "completed", created_at: "2026-12-28T05:00:00Z", checkpoints: [source.step], snapshots: [],
  steps_available: [source.step], config: { n_layer: 2, n_embd: 32, dataset_id: "d", tokeniser_id: "t" },
};
const manifest = {
  run_id: RUN, step: source.step, revision: source.revision, kind: "gpt", format: "checkpoint", file_bytes: 1,
  architecture: fixture.check.architecture, settings: {}, tokeniser: { id: "t", ...fixture.check.tokeniser }, capabilities: [],
};
const sources = Object.fromEntries(["pair_checks", "patch_hooks", "restored_share", "linear_probe"]
  .map(name => [`/api/source/${name}`, { body: { name, title: name, file: "server/modellab/interventions/hooks.py", start_line: 1, code: "x = 1" } }]));
const ready = fixture.job_ready;

function mount(routes: Replies = {}, path = "/intervene") {
  const net = fakeFetch({
    ...sources,
    "/api/runs?read_only=true": { body: [run] },
    "/api/datasets": { body: [] }, "/api/tokenisers": { body: [] },
    [`POST /api/runs/${RUN}/model-state`]: { text: JSON.stringify(manifest) },
    "/api/interventions/overview": { body: fixture.overview_empty },
    "/api/interventions/records": { body: { maps: [], kept: fixture.overview_empty.kept } },
    "POST /api/interventions/check": { body: fixture.check },
    [`/api/interventions/copying?run_id=${RUN}`]: { body: copying.copying_other },
    ...routes,
  });
  renderWithApp(<Routes><Route path="/intervene" element={<InterventionScreen />} /></Routes>, { path });
  return net;
}

const sent = (net: ReturnType<typeof fakeFetch>) => net.mock.calls.map(([input, init]) =>
  `${(init?.method ?? "GET").toUpperCase()} ${String(input).replace(/^https?:\/\/[^/]+/, "")}`);
const body = (net: ReturnType<typeof fakeFetch>, path: string) =>
  JSON.parse(String(net.mock.calls.find(([input, init]) => String(input).endsWith(path) && init?.method === "POST")![1]!.body));

async function writePair(user: ReturnType<typeof userEvent.setup>, corrupted = "ab cab c") {
  await screen.findByText(/^Step 40, revision/, {}, { timeout: 5000 });
  await user.type(screen.getByRole("textbox", { name: "Clean" }), "ab cab a");
  await user.type(screen.getByRole("textbox", { name: "Corrupted" }), corrupted);
}

beforeEach(() => window.sessionStorage.clear());
afterEach(() => vi.unstubAllGlobals());

it("shows loading states while the runs and the saved maps are read", async () => {
  mount({ "/api/runs?read_only=true": () => new Promise(() => undefined), "/api/interventions/records": () => new Promise(() => undefined) });
  expect(await screen.findByText("Reading your saved GPT runs…")).toBeInTheDocument();
  expect(screen.getByText("Reading the saved maps…")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Check the pair" })).toBeDisabled();
});

it("says what to do with no saved GPT and no saved map, and still draws the controls", async () => {
  mount({ "/api/runs?read_only=true": { body: [] } });
  expect(await screen.findByText("No saved GPT yet")).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Train a GPT" })).toHaveAttribute("href", "/train/lesson");
  expect(await screen.findByText("No saved map yet")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Patch every place" })).toBeDisabled();
  expect(screen.getByText("Check a pair first.")).toBeInTheDocument();
});

it("shows the server's words with a retry when the runs cannot be read", async () => {
  mount({ "/api/runs?read_only=true": { status: 500, body: { error: { code: "broken", message: "The runs folder is unreadable.", hint: "Try again." } } } });
  expect(await screen.findByText("The runs folder is unreadable.")).toBeInTheDocument();
  expect(screen.getAllByRole("button", { name: "Try again" }).length).toBeGreaterThan(0);
});

it("opens without running the model: only the step's identity is read until a button is pressed", async () => {
  const net = mount();
  // The first full drawing of the screen in a test process loads its chunks: wait longer than the default.
  await screen.findByText(new RegExp(`^Step 40, revision ${source.revision.slice(0, 12)}: 2 layers, 2 heads, 32 wide`), {}, { timeout: 5000 });
  expect(sent(net).filter(call => call.startsWith("POST "))).toEqual([`POST /api/runs/${RUN}/model-state`]);
  // Section 9 also shows the lab's own recorded runs, so section 1 does not claim every number on the page.
  expect(screen.getByText("Every number in sections 2 to 8 comes from runs of this saved step on this computer’s processor; section 9 also shows the lab’s own recorded runs.")).toBeInTheDocument();
  expectEveryControlExplained();
  await expectGlossaryAtFirstUseSoon();
});

it("checks a usable pair, draws the three runs, patches every place, follows a chosen cell and saves the map", async () => {
  const user = userEvent.setup();
  let reads = 0;
  const net = mount({
    "POST /api/interventions/start": { status: 202, body: fixture.job_running },
    "POST /api/interventions/status": () => ({ body: reads++ === 0 ? fixture.job_running : reads > 2 ? { ...fixture.job_saved, result: ready.result } : ready }),
    "POST /api/interventions/save": { body: fixture.saved },
    // The overview says a map is running until the server's status says it has ended.
    "/api/interventions/overview": () => ({ body: { ...fixture.overview_empty, busy: reads > 0 && reads < 2 } }),
  });
  await writePair(user);
  expect(screen.getByRole("option", { name: /· 2 layers × 32 wide · 1 save$/ })).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Patch every place" })).toBeDisabled();
  await user.click(screen.getByRole("button", { name: "Check the pair" }));
  expect(body(net, "/api/interventions/check")).toEqual({
    run_id: RUN, step: 40, expected_revision: source.revision, confirm_private: false, clean: "ab cab a", corrupted: "ab cab c" });

  // Section 3: every check in the server's words, the strips with the change outlined, the margins.
  const checks = await screen.findByRole("table", { name: /^Every check of this pair/ });
  expect(within(checks).getByRole("rowheader", { name: "The two answers are told apart" }).closest("tr"))
    .toHaveTextContent("✓ PassedThe two runs differ by 19.090 in the margin between the answers.");
  expect(screen.getByText("The pair is usable: every check passed.")).toBeInTheDocument();
  const corrupted = screen.getByRole("list", { name: "Corrupted prompt’s tokens" });
  const outlined = [...corrupted.querySelectorAll(".token--changed")];
  expect(outlined).toHaveLength(1);
  expect(within(corrupted).getAllByRole("listitem")[7]).toContainElement(outlined[0] as HTMLElement);
  expect(outlined[0]).toHaveTextContent("(changed)");
  expect(screen.getByText(/^Clean run: margin \+9\.822, top token “b”\. Corrupted run: margin −9\.268, top token “a”\. Corrupted run with one patch: not run yet/)).toBeInTheDocument();
  expect(screen.getByText(/^A map of this pair is 102 patched runs/)).toBeInTheDocument();
  expect(screen.getByText(/No map has been drawn in this lab since it started, so there is no estimate/)).toBeInTheDocument();

  await user.click(screen.getByRole("button", { name: "Patch every place" }));
  expect(await screen.findByRole("button", { name: "Stop" })).toBeInTheDocument();
  expect(await screen.findByText(new RegExp(`^0 of 92 patched runs; now the residual stream · ${fixture.job_running.elapsed_seconds.toFixed(1).replace(".", "\\.")} s of at most 75 s\\.`))).toBeInTheDocument();

  // Ready: the maps, the hold for Save in words, and the patched run following the default cell.
  expect(await screen.findByRole("heading", { name: "Residual stream" }, { timeout: 3000 })).toBeInTheDocument();
  expect(screen.getByText(/^This map is not saved\. The lab holds it in memory for 2 minutes from when it finished, until about/)).toBeInTheDocument();
  expect(screen.getByText(/Save then says the job is not kept, and you would patch again\.$/)).toBeInTheDocument();
  expect(screen.getByText(/Leaving or reloading this page loses it too/)).toBeInTheDocument();
  // The overview is read again once the map has ended, so it no longer says one is running.
  await waitFor(() => expect(screen.queryByText(/^A patching map or a pair check is running in this lab now/)).toBeNull());
  expect(screen.getAllByText(DO_NOT_ADD)).toHaveLength(4);
  expect(await screen.findByText(/Patched at the residual stream after embeddings, position 7 \(“c”\): margin \+9\.822, restored share 1\.000, its top token is the clean answer\./)).toBeInTheDocument();

  // A cell chosen by keyboard in the heads map: the three runs follow it.
  const heads = screen.getByRole("group", { name: /^Heads: the share of the clean answer restored/ });
  act(() => heads.focus());
  await user.keyboard("{ArrowDown}{Enter}");
  expect(screen.getByText(/Patched at head 0 of block 1, at every position: margin −7\.138, restored share 0\.112, its top token is not the clean answer\./)).toBeInTheDocument();
  expect(screen.getByRole("combobox", { name: "Map" })).toHaveValue("heads");

  // Sections 6 and 7 from the same map.
  expect(screen.getByText(/^No cell differs by 0\.05 or more and restores under 0\.05, so none is outlined\./)).toBeInTheDocument();
  expect(screen.getByRole("table", { name: /^Each head: patched from the clean run/ })).toHaveTextContent("block 1, head 0");

  expectEveryControlExplained();
  await user.click(screen.getByRole("button", { name: "Save this map" }));
  expect(await screen.findByText(/^Saved: 8 positions, /)).toBeInTheDocument();
  // The Save button has gone: the line saying where the map is takes the focus.
  await waitFor(() => expect(document.activeElement).toBe(screen.getByText(/^Saved: 8 positions, /)));
  expect(sent(net)).toContain("POST /api/interventions/save");
  await expectGlossaryAtFirstUseSoon();
}, 30_000);

const DO_NOT_ADD = "Shares do not add up: patching two places together can restore more or less than the two shares added.";

it("refuses a pair of different lengths in the server's words, keeps Patch disabled, and offers the search", async () => {
  const user = userEvent.setup();
  const net = mount({
    "POST /api/interventions/check": { body: fixture.check_refused },
    "POST /api/interventions/suggest": { body: fixture.suggest },
  });
  await writePair(user, "ab cab aa");
  await user.click(screen.getByRole("button", { name: "Check the pair" }));
  expect(await screen.findByText(/^The clean prompt is 8 tokens and the corrupted one 9\. A patch copies a vector/)).toBeInTheDocument();
  expect(screen.getByRole("alert")).toHaveTextContent("No map is drawn for this pair. This check failed: Same length.");
  expect(screen.getByText("The two prompts first differ at position 8.")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Patch every place" })).toBeDisabled();
  expect(screen.getByText("The pair did not pass its checks.")).toBeInTheDocument();
  expect(screen.getByText("The three runs are drawn once a pair passes its checks.")).toBeInTheDocument();

  await user.click(screen.getByRole("button", { name: "Suggest a corrupted prompt" }));
  expect(body(net, "/api/interventions/suggest")).toEqual({ run_id: RUN, step: 40, expected_revision: source.revision, confirm_private: false, clean: "ab cab a" });
  expect(await screen.findByText(/^The lab tried 35 one-token changes \(up to the 20 highest-scoring tokens at each position\); 5 changed the top token; the largest gap was 31\.348, found by changing position 7\./)).toBeInTheDocument();
  // A search under a hundredth of a second is not "0.00 s"; one thread is not "1 threads".
  expect(screen.getByText(/Took under 0\.01 s with 6 threads\.$/)).toBeInTheDocument();
  // Its two trailing spaces can be seen, marked as other quoted prompts are (lab-5os).
  expect(screen.getByText(/Corrupted prompt:/)).toHaveTextContent("Corrupted prompt: ab␣cab␣␣ (␣ marks a space and ↵ a new line), answers “b” and “c”.");
  await user.click(screen.getByRole("button", { name: "Use this corrupted prompt" }));
  expect(screen.getByRole("textbox", { name: "Corrupted" })).toHaveValue("ab cab  ");
  expect(screen.getByRole("textbox", { name: "Clean answer" })).toHaveValue("b");
  expect(screen.getByRole("textbox", { name: "Corrupted answer" })).toHaveValue("c");
  expect(screen.getByText(/changed after this check: check the pair again before patching/)).toBeInTheDocument();
  expectEveryControlExplained();
});

it.each([
  ["timed out", fixture.job_timed_out, /^The map passed this lesson's time limit of 75 seconds after 76\.0 seconds, so it stopped\. Nothing was kept\. When it stopped, the computer's load average was/],
  ["failed", fixture.job_failed, /^The patching map could not be finished\.$/],
])("says a map that %s in the server's words and keeps nothing", async (_, finished, words) => {
  const user = userEvent.setup();
  mount({ "POST /api/interventions/start": { status: 202, body: fixture.job_running }, "POST /api/interventions/status": { body: finished } });
  await writePair(user);
  await user.click(screen.getByRole("button", { name: "Check the pair" }));
  await user.click(await screen.findByRole("button", { name: "Patch every place" }));
  expect(await screen.findByText(words, {}, { timeout: 3000 })).toBeInTheDocument();
  expect(screen.getByText(finished.error.hint)).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Save this map" })).toBeNull();
  expect(screen.getByRole("button", { name: "Patch every place" })).toBeEnabled();
});

it("keeps Patch disabled while the pair is being checked again, since the check holds the saved-model slot", async () => {
  const user = userEvent.setup();
  let hold = false;
  mount({ "POST /api/interventions/check": () => hold ? new Promise(() => undefined) : Promise.resolve(new Response(JSON.stringify(fixture.check), { headers: { "content-type": "application/json" } })) });
  await writePair(user);
  await user.click(screen.getByRole("button", { name: "Check the pair" }));
  expect(await screen.findByText("The pair is usable: every check passed.")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Patch every place" })).toBeEnabled();
  hold = true;
  await user.click(screen.getByRole("button", { name: "Check the pair" }));
  expect(await screen.findByText("Running the clean and the corrupted prompt once each…")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Patch every place" })).toBeDisabled();
  expect(screen.getByText("Wait for the check to finish.")).toBeInTheDocument();
});

it("says a time estimate under a hundredth of a second as such, never as 0.00 s", async () => {
  const user = userEvent.setup();
  const estimate = { seconds: 0.0021, from_seconds: 0.004, from_multiply_adds: 202_000_000 };
  mount({ "POST /api/interventions/check": { body: { ...fixture.check, plan: { ...fixture.check.plan, estimate } } } });
  await writePair(user);
  await user.click(screen.getByRole("button", { name: "Check the pair" }));
  expect(await screen.findByText(/Estimate, not a measurement: under 0\.01 s, scaled from the last map this lab drew \(under 0\.01 s for 202 million multiply-adds\)\./)).toBeInTheDocument();
});

it("says a stopped map kept nothing, and a job a restart forgot in the server's words", async () => {
  const user = userEvent.setup();
  let reads = 0;
  mount({
    "POST /api/interventions/start": { status: 202, body: fixture.job_running },
    "POST /api/interventions/cancel": { body: fixture.job_stopping },
    "POST /api/interventions/status": () => reads++ === 0 ? { body: fixture.job_running } : { status: 404, body: fixture.job_not_found },
  });
  await writePair(user);
  await user.click(screen.getByRole("button", { name: "Check the pair" }));
  await user.click(await screen.findByRole("button", { name: "Patch every place" }));
  await user.click(await screen.findByRole("button", { name: "Stop" }));
  expect(await screen.findByText(/^Stopping at the next check\. Nothing will be kept\./)).toBeInTheDocument();
  // The Stop button is disabled and then gone: the progress line holds the focus.
  expect(document.activeElement).toBe(screen.getByText(/^Stopping at the next check/).closest("[role='status']"));
  expect(await screen.findByText(fixture.job_not_found.error.message, {}, { timeout: 3000 })).toBeInTheDocument();
  expect(screen.getByText("Patch again.")).toBeInTheDocument();
});

it("says another reading holds the slot, naming a patching map among them", async () => {
  const user = userEvent.setup();
  mount({ "POST /api/interventions/check": { status: 409, body: { error: { code: "model_state_busy", message: "A saved model inspection is already in progress.", hint: "Try again when it finishes." } } } });
  await writePair(user);
  await user.click(screen.getByRole("button", { name: "Check the pair" }));
  expect(await screen.findByText("A saved model inspection is already in progress.")).toBeInTheDocument();
  expect(screen.getByText(/Another reading is using it now: a Model microscope view, a pair check, or a patching map/)).toBeInTheDocument();
});

it("opens a saved map named in the address, says its run is gone, and links its JSON", async () => {
  const net = mount({
    "/api/runs?read_only=true": { body: [] },
    "/api/interventions/records": { body: fixture.records },
    [`/api/interventions/records/${fixture.saved.id}`]: { body: fixture.record },
  }, `/intervene?map=${fixture.saved.id}`);
  expect(await screen.findByRole("heading", { name: "Residual stream" })).toBeInTheDocument();
  expect(screen.getByText(new RegExp(`^Run ${RUN.slice(0, 6)}\\w* is no longer in this lab; the saved map still opens\\.`))).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Open this saved map’s JSON" })).toHaveAttribute("href", `/api/interventions/records/${fixture.saved.id}`);
  expect(screen.getByRole("button", { name: "Delete this saved map" })).toBeInTheDocument();
  expect(sent(net).filter(call => call.startsWith("POST "))).toEqual([]);
  await waitFor(() => expect(screen.getByText(/^Showing the saved map made /)).toBeInTheDocument());
  expectEveryControlExplained();
});

it("asks before opening a private saved map", async () => {
  const user = userEvent.setup();
  const net = mount({
    "/api/interventions/records": { body: { ...fixture.records, maps: [{ ...fixture.records.maps[0]!, private: true }] } },
    [`/api/interventions/records/${fixture.saved.id}?confirm_private=true`]: { body: { ...fixture.record, private: true } },
  }, `/intervene?map=${fixture.saved.id}`);
  const confirm = await screen.findByRole("checkbox", { name: "Open this private map" });
  expect(sent(net).some(call => call.includes(`/records/${fixture.saved.id}`))).toBe(false);
  await user.click(confirm);
  expect(await screen.findByRole("heading", { name: "Residual stream" })).toBeInTheDocument();
});

it("lets a whole-row control's help box span the row too (lab-5os)", async () => {
  const { readFileSync } = await import("node:fs");
  const css = readFileSync("src/features/interventions/interventions.css", "utf8").replace(/\s+/g, " ");
  expect(css).toContain(".intervene-wide, .explained:has(> .intervene-wide) { grid-column: 1 / -1; }");
});
