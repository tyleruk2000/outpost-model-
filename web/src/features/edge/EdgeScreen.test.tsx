import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { afterEach, expect, it, vi } from "vitest";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch, type Routes as Replies } from "../../test/fakes";
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import { renderWithApp } from "../../test/render";
import { EdgeScreen } from "./EdgeScreen";
import fixture from "./edgeFixture.json";
import type { Bench, BenchSummary, EdgeOverview, EdgePlan } from "./edgeApi";
import { ladder, median, ms } from "./edgeMath";
import { longDate, recorded, recordedKey, recordedLabel } from "./recordedEvidence";

afterEach(() => vi.unstubAllGlobals());

// Made by the server's own code through its routes (server/tests/test_edge_fixture.py).
const overview = fixture.overview as unknown as EdgeOverview;
const plan = fixture.plan as unknown as EdgePlan;
const bench = fixture.bench as unknown as Bench;
const benches = fixture.benches as unknown as BenchSummary[];
const [first, second] = bench.runs;
const vocab = Array.from({ length: 57 }, (_, id) => ({ id, text: String.fromCharCode(97 + (id % 26)) }));
const sources = Object.fromEntries(["edge_variants", "edge_ladder", "quantise_affine"]
  .map(name => ["/api/source/" + name, { body: { name, title: name, file: "server/modellab/edge/variants.py", start_line: 1, code: "x = 1" } }]));
const planPath = `/api/edge/plan?run_ids=${overview.runs[0]!.run_id}`;

function mount(routes: Replies = {}, path = "/edge") {
  const net = fakeFetch({
    ...sources, "/api/edge/overview": { body: overview }, "/api/edge/benches": { body: benches },
    [`/api/edge/benches/${bench.id}`]: { body: bench }, [planPath]: { body: { ...plan, runs: plan.runs.slice(0, 1) } },
    [`/api/runs/${first!.run_id}/vocab?step=${first!.step}`]: { body: vocab }, ...routes,
  });
  renderWithApp(<Routes><Route path="/edge" element={<EdgeScreen />} /></Routes>, { path });
  return net;
}

const sent = (net: ReturnType<typeof fakeFetch>) => net.mock.calls.map(([input, init]) =>
  `${(init?.method ?? "GET").toUpperCase()} ${String(input).replace(/^https?:\/\/[^/]+/, "")}`);

it("shows loading states while the runs and the benches are read", async () => {
  mount({ "/api/edge/overview": () => new Promise(() => undefined), "/api/edge/benches": () => new Promise(() => undefined) });
  expect(await screen.findByText("Reading your saved GPT runs…")).toBeInTheDocument();
  expect(screen.getByText("Reading the saved benches…")).toBeInTheDocument();
});

it("says what to do with no saved GPT and no bench", async () => {
  mount({ "/api/edge/overview": { body: { ...overview, runs: [] } }, "/api/edge/benches": { body: [] } });
  expect(await screen.findByText("No saved GPT yet")).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Train a GPT" })).toHaveAttribute("href", "/train/lesson");
  expect(await screen.findByText("No bench saved yet")).toBeInTheDocument();
});

it("shows errors with a retry when the overview or the benches cannot be read", async () => {
  const broken = { status: 500, body: { error: { code: "broken", message: "The edge folder is unreadable.", hint: "Try again." } } };
  mount({ "/api/edge/overview": broken, "/api/edge/benches": broken });
  expect((await screen.findAllByText("The edge folder is unreadable.")).length).toBe(2);
  expect(screen.getAllByRole("button", { name: "Try again" }).length).toBeGreaterThan(1);
});

it("opens without contacting Ollama or starting anything, and draws the saved bench from its raw rows", async () => {
  const net = mount();
  const table = await screen.findByRole("table", { name: /^The ladder of 32-bit \(as trained\)/ });
  const rungs = ladder(bench.variants[0]!.timing!.repetitions!);
  const newProcess = rungs.find(rung => rung.id === "new_process")!;
  expect(within(table).getByRole("rowheader", { name: "New process" }).closest("tr")).toHaveTextContent(ms(newProcess.spread.median));
  // The plan is worked out before Start: the 32-bit file's numbers from the shapes.
  expect(await screen.findByRole("region", { name: "What the bench will write, worked out before it runs" })).toHaveTextContent(
    `${plan.runs[0]!.files[0]!.available ? (plan.runs[0]!.files[0] as { worked_out_bytes: number }).worked_out_bytes.toLocaleString("en-GB") : ""} bytes`);
  // What each variant stores and computes in, as the server describes it, before anything runs.
  const planned = screen.getByRole("region", { name: "What the bench will write, worked out before it runs" });
  expect(within(planned).getByRole("rowheader", { name: "8-bit storage" }).closest("tr")).toHaveTextContent("32-bit floats (turned back before running)");
  expect(within(planned).getByRole("rowheader", { name: "16-bit (F16)" }).closest("tr")).toHaveTextContent("16-bit floats16-bit floats");
  const quality = screen.getByRole("region", { name: "Quality by variant, table" });
  const q = bench.quality[first!.run_id] as { variants: Record<string, { held_back_loss: number }> };
  expect(within(quality).getByRole("rowheader", { name: "4-bit storage" }).closest("tr")).toHaveTextContent(
    Number(q.variants["int4-storage"]!.held_back_loss.toPrecision(6)).toString());
  const size = within(screen.getByRole("region", { name: "Size against quality, by run" })).getByRole("table");
  expect(within(size).getAllByRole("row")).toHaveLength(3);
  expect(size).toHaveTextContent(second!.run_id);
  await waitFor(() => expect(sent(net)).toContain(`GET /api/edge/benches/${bench.id}`));
  expect(sent(net).filter(call => !call.startsWith("GET "))).toEqual([]);
  expect(sent(net).some(call => call.includes("ollama") || call.includes("/api/agents"))).toBe(false);
  expectEveryControlExplained();
  await expectGlossaryAtFirstUseSoon();
});

it("adds the person's round trip to the measured first token, labelled, and never sends it", async () => {
  const user = userEvent.setup();
  const net = mount();
  const field = await screen.findByRole("spinbutton", { name: "Your round trip in milliseconds" });
  await user.type(field, "40");
  await user.type(screen.getByRole("textbox", { name: "How you measured it" }), "ping to a nearby city");
  const warm = median(bench.variants[0]!.timing!.repetitions!.flatMap(r => r.warm.map(w => w.first_token_ms)))!;
  const row = screen.getByRole("rowheader", { name: "The wait for the first token if the machine were that far away" }).closest("tr")!;
  expect(row).toHaveTextContent(`${ms(40 + warm)} warm`);
  expect(row).toHaveTextContent("Worked out from your figure and the bench’s measurement (a sum)");
  expect(screen.getByRole("rowheader", { name: "The network between the person and the machine" }).closest("tr")).toHaveTextContent("40 ms (ping to a nearby city)");
  expect(net.mock.calls.some(([, init]) => typeof init?.body === "string" && init.body.includes("nearby city"))).toBe(false);
});

it("outlines the first token that differs and names it in words, not by colour alone", async () => {
  const changed = structuredClone(bench);
  const own = changed.quality[first!.run_id] as { variants: Record<string, { greedy_ids: number[]; first_difference: number | null }> };
  own.variants["int4-storage"]!.greedy_ids[3] = (own.variants["int4-storage"]!.greedy_ids[3]! + 1) % 57;
  own.variants["int4-storage"]!.first_difference = 3;
  mount({ [`/api/edge/benches/${bench.id}`]: { body: changed } });
  const reply = await screen.findByRole("list", { name: "4-bit storage’s greedy reply" });
  const marked = within(reply).getAllByRole("listitem")[3]!;
  expect(marked).toHaveClass("edge-tokens__first-difference");
  expect(marked).toHaveTextContent(/^First difference: /);
  expect(within(screen.getByRole("region", { name: "Quality by variant, table" })).getByRole("rowheader", { name: "4-bit storage" }).closest("tr")).toHaveTextContent("First differs at token position 3 (from 0)");
});

it("compares the 32-bit loss with the run's own record: an exact match where one is required, else within a stated tolerance", async () => {
  const own = bench.quality[first!.run_id] as unknown as { recorded_check: Record<string, unknown> };
  expect(own.recorded_check.tolerance).toBe(0);
  mount();
  expect(await screen.findByText(/: the same number exactly, as an exact match was required \(exact: the same device adds the same numbers in the same order\)\.$/)).toBeInTheDocument();
});

it("states a non-zero tolerance and whether the difference is within it", async () => {
  const changed = structuredClone(bench);
  const own = changed.quality[first!.run_id] as unknown as { recorded_check: Record<string, unknown> };
  Object.assign(own.recorded_check, { difference: 0.00002, tolerance: 0.0001, tolerance_basis: "not measured: no difference was measured for this device", within: true });
  mount({ [`/api/edge/benches/${bench.id}`]: { body: changed } });
  expect(await screen.findByText(/: a difference of 0\.00002, within the tolerance of 0\.0001 \(not measured: no difference was measured for this device\)\.$/)).toBeInTheDocument();
});

it("shows PyTorch's own warning for the deprecated 8-bit compute variant, word for word", async () => {
  const dynamic = bench.variants.find(variant => variant.id === "int8-dynamic")!;
  expect(dynamic.deprecated && dynamic.note).toBeTruthy();
  mount();
  const speedSection = (await screen.findByRole("heading", { name: "Speed and memory by variant" })).closest("section")!;
  expect(speedSection).toHaveTextContent(`${dynamic.label}: PyTorch ${bench.conditions.torch}’s own warning when this bench made it, word for word: “${dynamic.note}”`);
});

it("says quality is not available when the run's held-back text is gone, and keeps the speed", async () => {
  mount({ [`/api/edge/benches/${bench.id}`]: { body: { ...bench, quality: { [first!.run_id]: { unavailable: "Not available: the held-back text this run trained against is no longer in the lab." } } } } });
  // Said in the quality section, and again on the bench's flow, whose quality box is skipped with the record's reason.
  expect((await screen.findAllByText(/^Not available: the held-back text this run trained against is no longer in the lab\./)).length).toBeGreaterThan(0);
  expect(screen.getByRole("heading", { name: "Quality by variant" }).closest("section")).toHaveTextContent("Not available: the held-back text this run trained against is no longer in the lab.");
  expect(screen.getByRole("region", { name: "Speed and memory by variant, table" })).toBeInTheDocument();
});

it("asks before opening a private bench", async () => {
  const user = userEvent.setup();
  const privateBenches = benches.map(summary => ({ ...summary, runs: summary.runs.map(run => ({ ...run, private: true })) }));
  const net = mount({ "/api/edge/benches": { body: privateBenches }, [`/api/edge/benches/${bench.id}?confirm_private=true`]: { body: bench } });
  await user.click(await screen.findByRole("checkbox", { name: "Open this private bench" }));
  expect(await screen.findByRole("table", { name: /^The ladder of/ })).toBeInTheDocument();
  expect(sent(net)).not.toContain(`GET /api/edge/benches/${bench.id}`);
});

it("says so when the run a link names is not a saved GPT here, rather than benching another without a word", async () => {
  mount({}, "/edge?run=0123456789ab");
  expect(await screen.findByText(/^The link named run 0123456789ab, which is not a saved lab GPT in this lab/)).toBeInTheDocument();
  expect(screen.getByRole("combobox", { name: "Run to bench" })).toHaveValue(overview.runs[0]!.run_id);
});

it("chooses the run a link names when it is a saved GPT here", async () => {
  const named = overview.runs[1]!.run_id;
  mount({ [`/api/edge/plan?run_ids=${named}`]: { body: { ...plan, runs: plan.runs.slice(0, 1) } } }, `/edge?run=${named}`);
  expect(await screen.findByRole("combobox", { name: "Run to bench" })).toHaveValue(named);
  expect(screen.queryByText(/^The link named run/)).toBeNull();
});

it("hides MPS with a sentence when this computer has none", async () => {
  mount({ "/api/edge/overview": { body: { ...overview, devices: ["cpu"] } } });
  expect(await screen.findByText(/MPS, the Mac’s graphics processor, is not available on this computer/)).toBeInTheDocument();
  expect(screen.queryByRole("combobox", { name: "Device to time on" })).toBeNull();
});

it("starts a bench, follows it, opens it, and can stop one", async () => {
  const user = userEvent.setup();
  let polls = 0;
  const net = mount({
    "/api/edge/benches": { body: [] },
    "POST /api/edge/benches": { body: { job_id: "job1" } },
    "/api/edge/jobs/job1": () => ({ body: polls++ === 0 ? fixture.job_running : fixture.job_completed }),
  });
  await user.click(await screen.findByRole("button", { name: "Start the bench" }));
  const call = net.mock.calls.find(([input, init]) => String(input).endsWith("/api/edge/benches") && init?.method === "POST")!;
  expect(JSON.parse(String(call[1]!.body))).toEqual({ run_ids: [overview.runs[0]!.run_id], step: overview.runs[0]!.last_step, device: "cpu",
    threads: 1, prompt: null, confirm_private: false });
  expect(await screen.findByText(/^Opening the saved steps/)).toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "Stop the bench" }));
  await waitFor(() => expect(sent(net)).toContain("POST /api/edge/jobs/job1/cancel"));
});

it("with no bench saved, opens the recorded example labelled with its machine, date and load, and asks the lab for nothing about it", async () => {
  const net = mount({ "/api/edge/benches": { body: [] } });
  expect(await screen.findByText("No bench saved yet")).toBeInTheDocument();
  const entry = recorded.benches[0]!;
  const heading = await screen.findByRole("heading", { name: `Recorded on ${recorded.machine.label}, ${longDate(recorded.recorded_on)}` });
  const note = heading.closest("section")!;
  expect(note).toHaveTextContent("This is not your bench.");
  expect(note).toHaveTextContent(`was ${entry.load_before[0]} when the bench started and ${entry.load_after[0]} when it ended`);
  expect(note).toHaveTextContent("They are not this computer’s best times");
  expect(note).toHaveTextContent("Not measured: the network");
  expect(screen.getByRole("combobox", { name: "Saved bench" })).toHaveValue(recordedKey(0));
  // Its runs are not in this lab: no run link, no request for their vocabulary, no Chat reply to time.
  expect(screen.queryByRole("link", { name: `run ${entry.bench.runs[0]!.run_id}` })).toBeNull();
  expect(screen.queryByRole("button", { name: "Time one Chat reply through the lab" })).toBeNull();
  expect(sent(net).some(call => call.includes("/vocab") || call.includes(entry.bench.id))).toBe(false);
  // The replies are written out from the recorded vocabulary, not as token numbers.
  const reply = screen.getByRole("list", { name: "32-bit (as trained)’s greedy reply" });
  const vocab = recorded.vocab[entry.bench.runs[0]!.run_id]!;
  const quality = entry.bench.quality[entry.bench.runs[0]!.run_id] as { variants: { f32: { greedy_ids: number[] } } };
  expect(within(reply).getAllByRole("listitem")[0]).toHaveTextContent(vocab[quality.variants.f32.greedy_ids[0]!]!.text.replace(/\n/g, "⏎"));
  // The bench's path as a flow, from the recorded record, one figure a box.
  expect(screen.getAllByText(/^The path 32-bit \(as trained\) took through the bench/).length).toBeGreaterThan(0);
  expectEveryControlExplained();
});

it("names each recorded run by its size: Small, with Tiny and Medium beside it for the size comparison", async () => {
  mount({ "/api/edge/benches": { body: [] } });
  const entry = recorded.benches[0]!;
  const presets = entry.bench.runs.map(run => recorded.training.find(row => row.run_id === run.run_id)!.preset);
  expect(presets).toEqual(["small", "tiny", "medium"]);
  expect(recordedLabel(entry)).toMatch(/^Recorded example: Small GPT on the CPU, compared for size with Tiny and Medium \(/);
  expect(recordedLabel(recorded.benches[1]!)).toMatch(/^Recorded example: Small GPT on the MPS device \(/);
  const heading = await screen.findByRole("heading", { name: new RegExp(`^Recorded on ${recorded.machine.label}`) });
  expect(heading.closest("section")!).toHaveTextContent(
    "from a Small, a Tiny and a Medium GPT, each trained for 500 updates on the built-in sample");
  // What the runs were, so a loss that rose with size is read as these runs on this sample.
  expect(heading.closest("section")!).toHaveTextContent(
    "What these runs were: each learned from the same 17,802 training tokens of the built-in sample (one token a character), with 1,977 held back. "
    + "A larger size reads longer windows, so in 500 updates the Tiny GPT went over the training text about 58 times, the Small GPT about 115 "
    + "and the Medium GPT about 230. At its last evaluation each run’s loss on the text it trained on, against the text held back, was: "
    + "Tiny 1.785 against 1.885, Small 1.794 against 1.984 and Medium 0.794 against 2.518.");
  expect(heading.closest("section")!).toHaveTextContent("not how a model’s size changes its loss in general");
  const runs = screen.getByRole("list", { name: "The runs this bench measured" });
  expect(within(runs).getAllByRole("listitem").map(item => item.textContent?.split(":")[0])).toEqual(
    ["Chosen run, the Small GPT", "Run 2, the Tiny GPT", "Run 3, the Medium GPT"]);
  const table = screen.getByRole("table", { name: /^Size against quality, by run/ });
  expect(within(table).getAllByRole("rowheader").map(cell => cell.textContent)).toEqual(
    entry.bench.runs.map((run, index) => `${["Chosen run", "Run 2", "Run 3"][index]}, the ${["Small", "Tiny", "Medium"][index]} GPT (${run.run_id})`));
  // The Ollama reply, timed at a load of 73.69 against the bench's 41 to 44, is not set beside the GPT's speeds.
  const ollama = screen.getByRole("heading", { name: "The Ollama reference, recorded the same day" }).closest("section")!;
  expect(ollama).toHaveTextContent("It is another model, run by another program in another number format, under a higher load than the bench, so its figures are not a speed comparison with the GPT’s above.");
  const scatter = screen.getByRole("img", { name: /^Scatter of each run's 32-bit file size/ });
  expect(scatter).toHaveTextContent(/Small GPT.*Tiny GPT.*Medium GPT/);
  // The largest file's point is at the right edge: its name is drawn to its left, not cut off.
  expect(within(scatter).getByText("Medium GPT")).toHaveAttribute("text-anchor", "end");
});

it("lists the recorded examples after the person's own benches and opens one when chosen", async () => {
  const user = userEvent.setup();
  mount();
  const picker = await screen.findByRole("combobox", { name: "Saved bench" });
  expect(picker).toHaveValue(bench.id);
  await user.selectOptions(picker, recordedKey(0));
  expect(await screen.findByRole("heading", { name: new RegExp(`^Recorded on ${recorded.machine.label}`) })).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Delete this bench" })).toBeNull();
});

it("moves focus to the line that says what happened after Start and after Stop", async () => {
  const user = userEvent.setup();
  mount({
    "/api/edge/benches": { body: [] },
    "POST /api/edge/benches": { body: { job_id: "job1" } },
    "/api/edge/jobs/job1": { body: fixture.job_running },
    "POST /api/edge/jobs/job1/cancel": { body: { ...fixture.job_running, state: "cancelled" } },
  });
  await user.click(await screen.findByRole("button", { name: "Start the bench" }));
  const line = await screen.findByText(/^Opening the saved steps/);
  await waitFor(() => expect(line.closest("[role=status]")).toHaveFocus());
  await user.click(screen.getByRole("button", { name: "Stop the bench" }));
  const stopped = await screen.findByText("Stopped. Nothing was kept.");
  await waitFor(() => expect(stopped).toHaveFocus());
});

it("follows the worked example on the person's own bench, beside the recorded one, and says how they were not measured alike", async () => {
  mount();
  const section = (await screen.findByRole("heading", { name: "The worked example, on your bench" })).closest("section")!;
  const table = within(section).getByRole("table", { name: /^The worked example’s stages/ });
  const entry = recorded.benches.find(item => item.device === bench.settings.device)!;
  const params = within(table).getByRole("rowheader", { name: "Parameters in the chosen run" }).closest("tr")!;
  expect(params).toHaveTextContent(`${first!.parameters.toLocaleString("en-GB")}${entry.bench.runs[0]!.parameters.toLocaleString("en-GB")}Counted from the save`);
  expect(within(table).getByRole("columnheader", { name: `Recorded (${recorded.machine.label}, ${longDate(recorded.recorded_on)})` })).toBeInTheDocument();
  // The fixture's run is another shape with fewer repetitions: both are said, with what they change.
  const how = within(section).getByRole("list", { name: "How your bench and the recorded one were measured" });
  expect(how).toHaveTextContent(/The model’s shape: yours 2 layers.*Another shape has other parameters/);
  expect(how).toHaveTextContent("Device the ladder was timed on: the same (CPU)");
  expect(within(section).getByRole("list", { name: "Read off your bench" })).toHaveTextContent(/Size: the 8-bit storage file is \d+\.\d% of the 32-bit file/);
  await expectGlossaryAtFirstUseSoon();
});

it("does not draw the worked example inside the recorded example itself", async () => {
  mount({ "/api/edge/benches": { body: [] } });
  expect(await screen.findByRole("heading", { name: new RegExp(`^Recorded on ${recorded.machine.label}`) })).toBeInTheDocument();
  expect(screen.queryByRole("heading", { name: "The worked example, on your bench" })).toBeNull();
});

it("keeps focus on the same status line while polls bring new stages and counts", async () => {
  const user = userEvent.setup();
  let polls = 0;
  const later = { ...fixture.job_running, stage: "making variants", done: 2, total: 6, elapsed_seconds: 3 };
  mount({
    "/api/edge/benches": { body: [] },
    "POST /api/edge/benches": { body: { job_id: "job1" } },
    "/api/edge/jobs/job1": () => ({ body: polls++ < 1 ? fixture.job_running : later }),
  });
  await user.click(await screen.findByRole("button", { name: "Start the bench" }));
  const line = (await screen.findByText(/^Opening the saved steps/)).closest("[role=status]")!;
  await waitFor(() => expect(line).toHaveFocus());
  await screen.findByText(/^Making the variants/, {}, { timeout: 5000 });
  // The same element, not a new one drawn by the refresh, and it still has focus.
  expect(screen.getByText(/^Making the variants/).closest("[role=status]")).toBe(line);
  expect(line).toHaveFocus();
});

it("moves focus to the line that says the bench was measured when it finishes", async () => {
  const user = userEvent.setup();
  mount({
    "/api/edge/benches": { body: [] },
    "POST /api/edge/benches": { body: { job_id: "job1" } },
    "/api/edge/jobs/job1": { body: fixture.job_completed },
  });
  await user.click(await screen.findByRole("button", { name: "Start the bench" }));
  const done = await screen.findByText(/^Measured in \d+ s on this computer/);
  await waitFor(() => expect(done).toHaveFocus());
});

it("lists Ollama's models and times one reply only when asked, labelled as Ollama reported it", async () => {
  const user = userEvent.setup();
  const net = mount({ "POST /api/agents/connect": { body: fixture.connect }, "POST /api/edge/ollama-reference": { body: fixture.ollama_reference } });
  await user.click(await screen.findByText("Time one reply in a model Ollama runs"));
  expect(sent(net).some(call => call.includes("/api/agents"))).toBe(false);
  await user.click(screen.getByRole("button", { name: "List Ollama’s models" }));
  await user.selectOptions(await screen.findByRole("combobox", { name: "Ollama model" }), "qwen3:1.7b");
  await user.click(screen.getByRole("button", { name: "Time one reply in Ollama" }));
  const table = await screen.findByRole("table", { name: /^One reply from qwen3:0\.6b/ });
  const load = within(table).getByRole("rowheader", { name: "Load time (load_duration)" }).closest("tr")!;
  expect(load).toHaveTextContent("600 ms. Ollama did not list the model as loaded before the reply");
  expect(load).toHaveTextContent("Reported by Ollama");
  const call = net.mock.calls.find(([input]) => String(input).endsWith("/api/edge/ollama-reference"))!;
  expect(JSON.parse(String(call[1]!.body))).toEqual({ model: "qwen3:1.7b", prompt: "Being ready means" });
  expect(screen.getByText(/^Not saved: this reply is kept on this page only, and the saved bench is unchanged\./)).toBeInTheDocument();
  expectEveryControlExplained();
});

it("when the lab was not started local-only, says what a reference reply needs in a sentence that agrees (state review, 28 December 2026)", async () => {
  const user = userEvent.setup();
  mount({ "POST /api/agents/connect": { body: { ...fixture.connect, local_only_attested: false } } });
  await user.click(await screen.findByText("Time one reply in a model Ollama runs"));
  await user.click(screen.getByRole("button", { name: "List Ollama’s models" }));
  expect(await screen.findByRole("heading", { name: "Reference replies need one setting first" })).toBeVisible();
  expect(screen.queryByRole("combobox", { name: "Ollama model" })).not.toBeInTheDocument();
});
