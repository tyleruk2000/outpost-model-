import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { afterEach, expect, it, vi } from "vitest";
import { formatBytes } from "../../components/format";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch, type Routes as Replies } from "../../test/fakes";
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import { renderWithApp } from "../../test/render";
import fixture from "./inferenceFixture.json";
import { InsideAReplyScreen } from "./InsideAReplyScreen";

// Every reply is the server's own (server/tests/test_inference_fixture.py), made on tiny GPTs
// trained in the tests: none of its numbers is about a real model.
expect(fixture.real_model).toBe(false);
const RUN = fixture.runs.char;
const STEP = fixture.records["3"].run.step;
const records = fixture.record_list.filter(entry => entry.run_id === RUN);
const vocab = fixture.distribution.token_texts.map((text, id) => ({ id, text }));
const recordRoutes = Object.fromEntries(Object.values(fixture.records).map(record => [`/api/inference/records/${record.id}`, { body: record }]));
const noRecords = { [`/api/inference/records?run_id=${RUN}&step=${STEP}`]: { body: [] } };

// The run is named in the address: the setup lists runs by ID, and the fixture's IDs are new each time it is made.
function mount(routes: Replies = {}, path = `/inference?run=${RUN}`) {
  const net = fakeFetch({
    "/api/datasets": { body: [] }, "/api/tokenisers": { body: [] },
    "/api/inference/setup": { body: fixture.setup },
    [`/api/inference/records?run_id=${RUN}&step=${STEP}`]: { body: records },
    [`/api/runs/${RUN}/vocab?step=${STEP}`]: { body: vocab },
    "POST /api/inference/plan": { body: fixture.plan },
    ...recordRoutes,
    ...routes,
  });
  renderWithApp(<Routes><Route path="/inference" element={<InsideAReplyScreen />} /></Routes>, { path });
  return net;
}

const sent = (net: ReturnType<typeof fakeFetch>) => net.mock.calls.map(([input, init]) =>
  `${(init?.method ?? "GET").toUpperCase()} ${String(input).replace(/^https?:\/\/[^/]+/, "")}`);
const section = (name: string) => screen.getByRole("region", { name });

afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); });

it("shows a loading state while the setup is read", async () => {
  mount({ "/api/inference/setup": () => new Promise(() => undefined) });
  expect(await screen.findByText("Reading your saved GPT runs…", {}, { timeout: 5000 })).toBeInTheDocument();
});

it("says what to do with no saved GPT, and every Measure waits for one", async () => {
  mount({ "/api/inference/setup": { body: { ...fixture.setup, runs: [] } } });
  expect(await screen.findByText("No saved GPT yet", {}, { timeout: 5000 })).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Train a GPT" })).toHaveAttribute("href", "/train/lesson");
  expect(screen.getByRole("button", { name: "Measure section 2" })).toBeDisabled();
  expect(screen.getAllByText("Choose a saved GPT first.").length).toBe(3);
});

it("shows the server's words with a retry when the setup cannot be read", async () => {
  mount({ "/api/inference/setup": { status: 500, body: { error: { code: "broken", message: "The inference folder is unreadable.", hint: "Try again." } } } });
  expect(await screen.findByText("The inference folder is unreadable.", {}, { timeout: 5000 })).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Try again" })).toBeInTheDocument();
});

it("says plainly, per section, when there is no measurement yet, and draws section 1 as the plan", async () => {
  mount(noRecords);
  expect(await screen.findByText("No measurement of section 2 yet", {}, { timeout: 5000 })).toBeInTheDocument();
  expect(screen.getByText("No measurement of section 3 yet")).toBeInTheDocument();
  expect(screen.getByText("No measurement of section 5 yet")).toBeInTheDocument();
  expect(screen.getByText("Measure section 3 to see what the cache held, layer by layer.")).toBeInTheDocument();
  const journey = section("1. One token’s journey");
  expect(within(journey).getAllByText(/Nothing has run yet/).length).toBeGreaterThan(0);
});

it("opens without running the model: only the setup, records, vocabulary and plans are read", async () => {
  const net = mount();
  await screen.findByText(/^2 layers, 2 heads, 64 wide, context 64, a vocabulary of 57 tokens/, {}, { timeout: 5000 });
  await waitFor(() => expect(sent(net).filter(call => call === "POST /api/inference/plan").length).toBe(3));
  expect(sent(net).filter(call => call.startsWith("POST ") && call !== "POST /api/inference/plan")).toEqual([]);
  // The plan before a run: what it will cost and its limit, in the server's numbers.
  expect(screen.getAllByText(/is stopped, and nothing kept, if its measuring passes/)[0]).toHaveTextContent("71 s");
  expectEveryControlExplained();
  await expectGlossaryAtFirstUseSoon();
});

it("shows each saved record with its device, threads, repetitions, load, and never a ratio from one repetition", async () => {
  mount();
  const two = section("2. The first token and the second");
  expect(await within(two).findByText(/ Measured on the CPU at 1 thread, PyTorch/, {}, { timeout: 5000 })).toHaveTextContent("1 kept repetition of each way, after one warm-up");
  expect(within(two).getByText(/^The 1-minute load average was/)).toBeInTheDocument();
  expect(within(two).getByText(/kept fewer than 3 repetitions at each length, so each repetition is drawn as a dot/)).toBeInTheDocument();
  expect(within(two).getAllByText(/the second step: not compared: one kept repetition each way/).length).toBe(fixture.records["2"].result.lengths.length);
  // The fixture keeps one repetition: no line is fitted through it.
  expect(within(two).getByText(/^No straight line is fitted: with fewer than 3 kept repetitions/)).toBeInTheDocument();
  expect(within(two).getByRole("link", { name: "Open this record’s JSON" })).toHaveAttribute("href", `/api/inference/records/${fixture.records["2"].id}`);
});

it("compares cached and uncached by the gap beside the largest score and the tokens, never as identical", async () => {
  mount();
  const three = section("3. Every step of one reply, both ways");
  const same = await within(three).findByText(/^Both drew the same token at every step\. The largest gap/, {}, { timeout: 5000 });
  const worst = fixture.records["3"].result.same.worst_gap;
  expect(same).toHaveTextContent(`at step ${worst.step}, where the largest score was`);
  expect(document.body.textContent?.toLowerCase()).not.toContain("identical");
  const four = section("4. What the cache holds");
  expect(within(four).getByText(/^Bytes per token, measured from the tensors/)).toHaveTextContent("The two are equal.");
  expect(within(four).getByRole("table", { name: /The cache after the last cached repetition/ })).toBeInTheDocument();
  // The chart's reading prints the bytes as the table does, not rounded to three figures.
  const held = fixture.records["3"].result.repetitions.filter(rep => rep.cache && !rep.warmup).at(-1)!.steps.at(-1)!.cache_bytes!;
  expect(four.textContent).toContain(`Bytes held, measured ${held.toLocaleString("en-GB")}`);
  // The weights are beside the cache as bars, each labelled measured or worked out.
  const bars = within(four).getByRole("list", { name: "The cache’s bytes beside the weights’ bytes" });
  expect(bars).toHaveTextContent(formatBytes(fixture.records["3"].result.cache.weights_bytes));
  expect(within(four).getByText(/the weights from the model’s parameters/)).toBeInTheDocument();
  expect(bars).toHaveTextContent("Weights");
});

it("draws a space token as ␣, as the tokeniser screens do, never as empty quotes", async () => {
  mount();
  const three = section("3. Every step of one reply, both ways");
  const table = await within(three).findByRole("table", { name: /^Each step/ }, { timeout: 5000 });
  expect(within(table).getAllByText("“␣”").length).toBeGreaterThan(0);
  expect(within(table).queryByText("“ ”")).toBeNull();
});

it("draws one step both ways in section 1 and moves through the steps with Back, Next and the number field", async () => {
  const user = userEvent.setup();
  mount();
  const journey = section("1. One token’s journey");
  const field = await within(journey).findByRole("spinbutton", { name: "Step of the reply" }, { timeout: 5000 });
  expect(field).toHaveValue(1);
  const P = fixture.records["3"].result.prompt.length;
  expect(within(journey).getByText(/^Step 1, the token after position/)).toHaveTextContent(`without the cache the model computes ${P + 1} positions again; with it, 1`);
  await user.click(within(journey).getByRole("button", { name: "Back" }));
  expect(within(journey).getByText(/^Step 0, the first new token: both ways send all/)).toBeInTheDocument();
  expect(within(journey).getByRole("button", { name: "Back" })).toBeDisabled();
  await user.click(within(journey).getByRole("button", { name: "Next" }));
  await user.click(within(journey).getByRole("button", { name: "Next" }));
  expect(field).toHaveValue(2);
});

it("reads each layer's changed positions in section 5, with the keys and values on their own tab", async () => {
  const user = userEvent.setup();
  mount();
  const five = section("5. Change one token of the prompt");
  expect(await within(five).findByText(/^Layer 0: only position 6 changed/, {}, { timeout: 5000 })).toHaveTextContent("before position 6 the largest difference was exactly 0.");
  expect(within(five).getByText(/^Layer 1: every position from 6 on changed/)).toBeInTheDocument();
  await user.click(within(five).getByRole("button", { name: "Values" }));
  expect(within(five).getByRole("button", { name: "Values" })).toHaveAttribute("aria-pressed", "true");
});

it("measures a section: stage by stage, Stop, and the line that says what happened takes the focus; reading stops at the end", async () => {
  const user = userEvent.setup();
  const stages = [fixture.job_stages.opening, fixture.job_stages["reading held-back text"], fixture.job_stages.measuring];
  let reads = 0;
  const net = mount({
    "POST /api/inference/jobs": { body: { job_id: "job1" } },
    "/api/inference/jobs/job1": () => ({ body: stages[Math.min(reads++, stages.length - 1)] }),
    "POST /api/inference/jobs/job1/stop": { body: fixture.job_stopped },
  });
  const three = section("3. Every step of one reply, both ways");
  const measure = await within(three).findByRole("button", { name: "Measure section 3" }, { timeout: 5000 });
  await waitFor(() => expect(measure).toBeEnabled());
  await user.click(measure);
  const line = within(three).getAllByRole("status").find(node => node.classList.contains("inside-status"))!;
  expect(line).toHaveFocus();
  expect(await within(three).findByText(/^Opening the saved step/)).toBeInTheDocument();
  expect(await within(three).findByText(/^Measuring in a process of its own · .* stopped at 71 s of measuring\.$/, {}, { timeout: 3000 })).toBeInTheDocument();
  // Every other section waits: one section runs at a time.
  expect(within(section("2. The first token and the second")).getByText("Section 3 is being measured; one section runs at a time.")).toBeInTheDocument();
  await user.click(within(three).getByRole("button", { name: "Stop" }));
  expect(await within(three).findByText("Stopped. Nothing was kept.")).toBeInTheDocument();
  expect(line).toHaveFocus();
  const count = sent(net).filter(call => call === "GET /api/inference/jobs/job1").length;
  await act(() => new Promise(resolve => setTimeout(resolve, 1200)));
  expect(sent(net).filter(call => call === "GET /api/inference/jobs/job1").length).toBe(count);
});

it("opens the new record once the job has finished, and says so", async () => {
  const user = userEvent.setup();
  mount({
    "POST /api/inference/jobs": { body: { job_id: "job2" } },
    "/api/inference/jobs/job2": { body: fixture.job_completed },
  });
  const two = section("2. The first token and the second");
  const measure = await within(two).findByRole("button", { name: "Measure section 2" }, { timeout: 5000 });
  await waitFor(() => expect(measure).toBeEnabled());
  await user.click(measure);
  const done = await within(two).findByText(/^Section 2 was measured and saved in/);
  expect(done).toHaveFocus();
  expect(within(two).getByRole("combobox", { name: "Measurement of section 2 shown" })).toHaveValue(fixture.job_completed.record_id);
});

it.each([["busy", "The machine was busy"], ["not_busy", "The machine was not busy"]] as const)("says, in the server's words, that a timed-out section was %s", async (name, words) => {
  const user = userEvent.setup();
  mount({
    "POST /api/inference/jobs": { body: { job_id: "job3" } },
    "/api/inference/jobs/job3": { body: { ...fixture.job_timed_out[name], section: 2 } },
  });
  const two = section("2. The first token and the second");
  const measure = await within(two).findByRole("button", { name: "Measure section 2" }, { timeout: 5000 });
  await waitFor(() => expect(measure).toBeEnabled());
  await user.click(measure);
  expect(await within(two).findByText(new RegExp(`${words}`))).toHaveTextContent(fixture.job_timed_out[name].error.message);
  expect(within(two).getByText(fixture.job_timed_out[name].error.hint)).toBeInTheDocument();
  expect(within(two).getByText(/^Section 2 did not finish; nothing was kept/)).toHaveFocus();
});

it("says a run's held-back text is gone, in the server's words, when a section fails on it", async () => {
  const user = userEvent.setup();
  mount({
    "POST /api/inference/jobs": { body: { job_id: "job4" } },
    "/api/inference/jobs/job4": { body: fixture.job_failed.no_held_back },
  });
  const three = section("3. Every step of one reply, both ways");
  const measure = await within(three).findByRole("button", { name: "Measure section 3" }, { timeout: 5000 });
  await waitFor(() => expect(measure).toBeEnabled());
  await user.click(measure);
  expect(await within(three).findByText(fixture.job_failed.no_held_back.error.message)).toBeInTheDocument();
});

it("shows a refused plan in the server's words and offers no Measure; a plan with no room says so without refusing", async () => {
  const refusal = fixture.plan_refused.past_the_context;
  mount({ "POST /api/inference/plan": { status: refusal.status, body: { error: refusal.error } } });
  const three = section("3. Every step of one reply, both ways");
  expect(await within(three).findByText(refusal.error.message, {}, { timeout: 5000 })).toBeInTheDocument();
  expect(within(three).getByText(refusal.error.hint)).toBeInTheDocument();
  expect(within(three).getByRole("button", { name: "Measure section 3" })).toBeDisabled();
});

it("starts nothing from a stale plan: a changed choice waits for its own plan before Measure", async () => {
  const user = userEvent.setup();
  let release: (() => void) | null = null;
  let plans = 0;
  const net = mount({ "POST /api/inference/plan": () => (++plans <= 3 ? { body: fixture.plan }
    : new Promise(resolve => { release = () => resolve({ body: { ...fixture.plan, settings: { ...fixture.plan.settings, seed: 7 } } }); })) });
  const three = section("3. Every step of one reply, both ways");
  const measure = await within(three).findByRole("button", { name: "Measure section 3" }, { timeout: 5000 });
  await waitFor(() => expect(measure).toBeEnabled());
  await user.type(within(three).getByRole("spinbutton", { name: "Seed" }), "7");
  // The choice changed: the plan on screen is for the old one, so Measure waits.
  expect(measure).toBeDisabled();
  await waitFor(() => expect(release).not.toBeNull(), { timeout: 3000 });
  expect(measure).toBeDisabled();
  release!();
  await waitFor(() => expect(measure).toBeEnabled());
  await user.click(measure);
  const started = net.mock.calls.find(([input, init]) => String(input).endsWith("/api/inference/jobs") && init?.method === "POST");
  expect(JSON.parse(String(started?.[1]?.body)).settings).toEqual({ seed: 7 });
});

it("follows a section that was already running when the page opened, with its stage and Stop", async () => {
  let reads = 0;
  mount({
    "/api/inference/setup": { body: { ...fixture.setup, busy: { section: true, job: { id: "jobR", section: 3 }, excluded: null } } },
    "/api/inference/jobs/jobR": () => ({ body: reads++ < 2 ? fixture.job_stages.measuring : { ...fixture.job_completed, section: 3, record_id: fixture.records["3"].id } }),
  });
  const three = section("3. Every step of one reply, both ways");
  expect(await within(three).findByText(/^Measuring in a process of its own/, {}, { timeout: 5000 })).toBeInTheDocument();
  expect(within(three).getByRole("button", { name: "Stop" })).toBeInTheDocument();
  expect(within(section("2. The first token and the second")).getByText("Section 3 is being measured; one section runs at a time.")).toBeInTheDocument();
  expect(await within(three).findByText(/^Section 3 was measured and saved in/, {}, { timeout: 5000 })).toHaveFocus();
});

it("says no record can be kept when the plan's room names the oldest", async () => {
  mount({ "POST /api/inference/plan": { body: fixture.plan_refused.no_room } });
  const three = section("3. Every step of one reply, both ways");
  expect(await within(three).findByText(`No new record can be kept: ${fixture.plan_refused.no_room.room}`, {}, { timeout: 5000 })).toBeInTheDocument();
});

it("names other work that is running, refuses a start in the server's words, and leaves out MPS where it is absent", async () => {
  const user = userEvent.setup();
  const busy = fixture.start_refused.busy;
  mount({
    "/api/inference/setup": { body: { ...fixture.setup_without_mps, busy: fixture.start_refused.excluded_setup } },
    "POST /api/inference/jobs": { status: busy.status, body: { error: busy.error } },
  });
  expect(await screen.findByText(/MPS, the Mac’s graphics processor, is not available on this computer/, {}, { timeout: 5000 })).toBeInTheDocument();
  expect(screen.queryByRole("combobox", { name: "Device" })).toBeNull();
  const two = section("2. The first token and the second");
  expect(within(two).getByText("A speed, size and quality bench is running, so a section cannot be measured now.")).toBeInTheDocument();
  expect(within(two).getByRole("button", { name: "Measure section 2" })).toBeDisabled();
  void user;
});

it("refuses a second start in the server's words", async () => {
  const user = userEvent.setup();
  const busy = fixture.start_refused.busy;
  mount({ "POST /api/inference/jobs": { status: busy.status, body: { error: busy.error } } });
  const five = section("5. Change one token of the prompt");
  const measure = await within(five).findByRole("button", { name: "Measure section 5" }, { timeout: 5000 });
  await waitFor(() => expect(measure).toBeEnabled());
  await user.click(measure);
  expect(await within(five).findByText(busy.error.message)).toBeInTheDocument();
});

it("asks before opening a private run's records, and sends the confirmation once given", async () => {
  const user = userEvent.setup();
  const setup = { ...fixture.setup, runs: fixture.setup.runs.map(run => run.run_id === RUN ? { ...run, private: true } : run) };
  const net = mount({ "/api/inference/setup": { body: setup },
    ...Object.fromEntries(Object.values(fixture.records).map(record => [`/api/inference/records/${record.id}?confirm_private=true`, { body: record }])) });
  expect((await screen.findAllByText("Confirm the private run above to open its saved measurements.", {}, { timeout: 5000 })).length).toBe(3);
  expect(within(section("3. Every step of one reply, both ways")).getByRole("button", { name: "Measure section 3" })).toBeDisabled();
  await user.click(screen.getByRole("checkbox", { name: "Use this run’s private data here" }));
  await waitFor(() => expect(sent(net)).toContain(`GET /api/inference/records/${fixture.records["3"].id}?confirm_private=true`));
});

it("reads the prompt's tokens only when asked, and changes the chosen one", async () => {
  const user = userEvent.setup();
  const net = mount({ "POST /api/inference/distribution": { body: fixture.distribution } });
  const five = section("5. Change one token of the prompt");
  await user.click(await within(five).findByRole("button", { name: "Read the prompt’s tokens" }, { timeout: 5000 }));
  expect(sent(net)).toContain("POST /api/inference/distribution");
  const strip = await within(five).findByRole("listbox", { name: /The prompt’s tokens/ });
  await user.click(within(strip).getAllByRole("option")[3]!);
  expect(within(five).getByText(/^Position 3 \(“/)).toBeInTheDocument();
});

it("says a run's held-back text is gone when its tokens are asked for", async () => {
  const user = userEvent.setup();
  const refused = fixture.distribution_refused.no_held_back;
  mount({ "POST /api/inference/distribution": { status: refused.status, body: { error: refused.error } } });
  const five = section("5. Change one token of the prompt");
  await user.click(await within(five).findByRole("button", { name: "Read the prompt’s tokens" }, { timeout: 5000 }));
  expect(await within(five).findByText(refused.error.message)).toBeInTheDocument();
});
