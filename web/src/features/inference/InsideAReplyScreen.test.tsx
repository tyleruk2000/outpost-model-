import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { afterEach, expect, it, vi } from "vitest";
import { formatBytes } from "../../components/format";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch, type Routes as Replies } from "../../test/fakes";
import { expectGlossaryAtFirstUseSoon, undefinedAtFirstUse } from "../../test/glossaryFirstUse";
import { renderWithApp, testQueryClient } from "../../test/render";
import fixture from "./inferenceFixture.json";
import { InsideAReplyScreen } from "./InsideAReplyScreen";
import { nats, percent, probability } from "./samplingMath";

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
function mount(routes: Replies = {}, path = `/inference?run=${RUN}`, client = testQueryClient()) {
  const net = fakeFetch({
    "/api/datasets": { body: [] }, "/api/tokenisers": { body: [] },
    "/api/inference/setup": { body: fixture.setup },
    [`/api/inference/records?run_id=${RUN}&step=${STEP}`]: { body: records },
    [`/api/runs/${RUN}/vocab?step=${STEP}`]: { body: vocab },
    "POST /api/inference/plan": { body: fixture.plan },
    ...recordRoutes,
    ...routes,
  });
  renderWithApp(<Routes><Route path="/inference" element={<InsideAReplyScreen />} /></Routes>, { path, client });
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
  expect(screen.getAllByText("Choose a saved GPT first.").length).toBe(7);
  // With no run there are no measurements to read: no section says it is reading them.
  expect(screen.queryByText("Reading this run’s saved measurements…")).not.toBeInTheDocument();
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
  await waitFor(() => expect(sent(net).filter(call => call === "POST /api/inference/plan").length).toBe(6));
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
  const net = mount({ "POST /api/inference/plan": () => (++plans <= 6 ? { body: fixture.plan }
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
  expect((await screen.findAllByText("Confirm the private run above to open its saved measurements.", {}, { timeout: 5000 })).length).toBe(5);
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

// Sections 6 to 9 (phase 6).

const BPE = fixture.runs.bpe;
const BPE_STEP = fixture.records["9"].run.step;
function mountBpe(routes: Replies = {}) {
  return mount({
    [`/api/inference/records?run_id=${BPE}&step=${BPE_STEP}`]: { body: fixture.record_list.filter(entry => entry.run_id === BPE) },
    [`/api/runs/${BPE}/vocab?step=${BPE_STEP}`]: { body: [] },
    ...routes,
  }, `/inference?run=${BPE}`);
}

it("compares batched and alone in section 6 by the gap and the tokens, with no ratio from one repetition, and draws the batch's path", async () => {
  mount();
  const six = section("6. Several prompts at once");
  expect(await within(six).findByText(/^Batch of 4: Every reply written alone drew the same greedy token/, {}, { timeout: 5000 })).toHaveTextContent("where the largest score was");
  expect(within(six).getByText(/kept fewer than 3 repetitions of each batch size, so each repetition is drawn as a dot/)).toBeInTheDocument();
  expect(within(six).getByText(/^Batch of 2: not compared: one kept repetition each way/)).toBeInTheDocument();
  expect(within(six).getByText(/^Batch of 1: one prompt, so nothing is batched or padded, but the two ways run different code .*: not compared: one kept repetition/)).toBeInTheDocument();
  expect(within(six).getByText(/ Measured on the CPU at 1 thread, PyTorch/)).toHaveTextContent("1 kept repetition of each way, after one warm-up");
  // The flow: padding on the left, per-row positions and the key mask, each with the record's own count.
  expect(within(six).getAllByText("Pad the prompts on the left to the longest").length).toBeGreaterThan(0);
  expect(within(six).getAllByText("Hide every pad key from every query: the key mask").length).toBeGreaterThan(0);
  const bars = within(six).getByRole("list", { name: "Work no reply reads, batch of 4" });
  expect(bars).toHaveTextContent("37.5%");
  expect(within(six).getByText(/ends each reply after its own number of tokens/)).toBeInTheDocument();
  expect(document.body.textContent?.toLowerCase()).not.toContain("identical");
});

it("redraws section 6's flow and padding for the batch size chosen", async () => {
  const user = userEvent.setup();
  mount();
  const six = section("6. Several prompts at once");
  await user.selectOptions(await within(six).findByRole("combobox", { name: "Batch drawn" }, { timeout: 5000 }), "1");
  expect(within(six).getByRole("list", { name: "Work no reply reads, batch of 1" })).toHaveTextContent("Pad positions in the prefill0%");
});

it("sends section 6's batch sizes and lengths as chosen, and re-plans when a choice changes", async () => {
  const user = userEvent.setup();
  const net = mount({ "POST /api/inference/jobs": { body: { job_id: "job6" } }, "/api/inference/jobs/job6": { body: fixture.job_stages.measuring } });
  const six = section("6. Several prompts at once");
  const measure = await within(six).findByRole("button", { name: "Measure section 6" }, { timeout: 5000 });
  await waitFor(() => expect(measure).toBeEnabled());
  await user.click(within(six).getByRole("checkbox", { name: "16" }));
  await user.click(within(six).getByRole("checkbox", { name: "Uneven reply lengths" }));
  expect(measure).toBeDisabled();
  await waitFor(() => expect(measure).toBeEnabled(), { timeout: 3000 });
  await user.click(measure);
  const started = net.mock.calls.find(([input, init]) => String(input).endsWith("/api/inference/jobs") && init?.method === "POST");
  expect(JSON.parse(String(started?.[1]?.body))).toMatchObject({ section: 6, settings: { batch_sizes: [1, 2, 4, 8], uneven_prompts: false, uneven_replies: true } });
  expect(within(section("8. A whole reply, many seeds")).getByText("Section 6 is being measured; one section runs at a time.")).toBeInTheDocument();
});

it("says a timed-out section 6 could not tell whether the machine was busy, in the server's words", async () => {
  const user = userEvent.setup();
  mount({ "POST /api/inference/jobs": { body: { job_id: "job7" } }, "/api/inference/jobs/job7": { body: fixture.job_timed_out.load_unknown } });
  const six = section("6. Several prompts at once");
  const measure = await within(six).findByRole("button", { name: "Measure section 6" }, { timeout: 5000 });
  await waitFor(() => expect(measure).toBeEnabled());
  await user.click(measure);
  expect(await within(six).findByText(fixture.job_timed_out.load_unknown.error.message)).toBeInTheDocument();
  expect(within(six).getByText(/^Section 6 did not finish; nothing was kept/)).toHaveFocus();
});

it("reads one distribution only when asked and shows the server's numbers for the three default settings, step by step", async () => {
  const user = userEvent.setup();
  const net = mount({ "POST /api/inference/distribution": { body: fixture.distribution } });
  const seven = section("7. One distribution, three ways");
  expect(await within(seven).findByText(/^Nothing read yet/, {}, { timeout: 5000 })).toBeInTheDocument();
  expect(sent(net)).not.toContain("POST /api/inference/distribution");
  const readButton = () => within(seven).getByRole("button", { name: "Read the next-token scores" });
  await waitFor(() => expect(readButton()).toBeEnabled(), { timeout: 5000 });
  await user.click(readButton());
  const compared = await within(seven).findByRole("table", { name: /^The same scores under three settings/ });
  const rows = within(compared).getAllByRole("row").slice(1);
  fixture.sampling_reference.columns.forEach((column, index) => {
    expect(rows[index]).toHaveTextContent(`${column.tokens_left} of ${fixture.distribution.vocab_size}`);
    expect(rows[index]).toHaveTextContent(probability(column.top_probability));
    expect(rows[index]).toHaveTextContent(nats(column.entropy));
    expect(rows[index]).toHaveTextContent(percent(column.mass_cut));
  });
  // Setting B, step by step: top-k off, then the temperature, then top-p's cut.
  await user.click(within(seven).getByRole("button", { name: "Setting B" }));
  const steps = within(within(seven).getByRole("region", { name: "Setting B, step by step" })).getByRole("table");
  expect(within(steps).getByRole("row", { name: /^3\. Top-p/ })).toHaveTextContent(String(fixture.sampling_reference.columns[1]!.tokens_left));
  expect(within(seven).getByRole("list", { name: "Setting B: the 30 likeliest tokens" })).toBeInTheDocument();
  expectEveryControlExplained();
});

it("works section 7 out again when a setting changes, and says why a setting cannot be used", async () => {
  const user = userEvent.setup();
  mount({ "POST /api/inference/distribution": { body: fixture.distribution } });
  const seven = section("7. One distribution, three ways");
  // The section is drawn afresh once the run's step is known, so the button is found again each time.
  const readButton = () => within(seven).getByRole("button", { name: "Read the next-token scores" });
  await waitFor(() => expect(readButton()).toBeEnabled(), { timeout: 5000 });
  await user.click(readButton());
  const topK = await within(seven).findByRole("spinbutton", { name: "Top-k" });
  await user.type(topK, "1");
  const compared = within(seven).getByRole("table", { name: /^The same scores under three settings/ });
  expect(within(compared).getAllByRole("row")[1]).toHaveTextContent(`1 of ${fixture.distribution.vocab_size}`);
  const topP = within(seven).getByRole("spinbutton", { name: "Top-p" });
  await user.clear(topP);
  await user.type(topP, "0");
  expect(within(seven).getByRole("alert")).toHaveTextContent("Top-p must be above 0 and at most 1.");
});

it("shows section 7's refusal in the server's words", async () => {
  const user = userEvent.setup();
  const refused = fixture.distribution_refused.no_held_back;
  mount({ "POST /api/inference/distribution": { status: refused.status, body: { error: refused.error } } });
  const seven = section("7. One distribution, three ways");
  // The section is drawn afresh once the run's step is known, so the button is found again each time.
  const readButton = () => within(seven).getByRole("button", { name: "Read the next-token scores" });
  await waitFor(() => expect(readButton()).toBeEnabled(), { timeout: 5000 });
  await user.click(readButton());
  expect(await within(seven).findByText(refused.error.message)).toBeInTheDocument();
  expect(within(seven).getByRole("button", { name: "Try again" })).toBeInTheDocument();
});

it("shows section 8's measures with their definitions, and the replies with their seeds", async () => {
  mount();
  const eight = section("8. A whole reply, many seeds");
  const table = await within(eight).findByRole("table", { name: /^Each setting’s measures/ }, { timeout: 5000 });
  const record = fixture.records["8"].result;
  expect(within(table).getAllByRole("row")[1]).toHaveTextContent(`${record.by_setting[0]!.summary.distinct_replies} of ${record.seeds}`);
  expect(within(table).getAllByRole("row")[1]).toHaveTextContent("never (greedy ignores the seed)");
  expect(within(eight).getByText(/the different pairs of neighbouring tokens over all the replies’ pairs/)).toBeInTheDocument();
  expect(within(eight).getByText(/These are tokens, not words, so the number depends on the/)).toBeInTheDocument();
  expect(within(eight).getByRole("list", { name: "Mean surprise of each setting, median" })).toBeInTheDocument();
  const replies = within(eight).getByRole("table", { name: /^The first four replies of each setting/ });
  expect(within(replies).getAllByRole("row").length).toBe(1 + record.by_setting.length * Math.min(4, record.seeds));
  await new Promise(resolve => setTimeout(resolve, 300));
  expect(undefinedAtFirstUse()).toEqual([]);
});

it("draws each reply as a dot and compares nothing in section 8 with fewer than 3 seeds", async () => {
  const two = structuredClone(fixture.records["8"]);
  two.result.seeds = 2;
  for (const entry of two.result.by_setting) entry.replies = entry.replies.slice(0, 2);
  mount({ [`/api/inference/records/${two.id}`]: { body: two } });
  const eight = section("8. A whole reply, many seeds");
  expect(await within(eight).findByText(/fewer than 3 seeds, so each reply is drawn as a dot, with no median, no range and no comparison/, {}, { timeout: 5000 })).toBeInTheDocument();
  expect(within(eight).getByRole("heading", { name: "Mean surprise, each reply" })).toBeInTheDocument();
  expect(within(eight).queryByRole("list", { name: "Mean surprise of each setting, median" })).toBeNull();
});

it("sends section 8's settings as typed, leaving out a row not in use", async () => {
  const user = userEvent.setup();
  const net = mount({ "POST /api/inference/jobs": { body: { job_id: "job8" } }, "/api/inference/jobs/job8": { body: fixture.job_stages.measuring } });
  const eight = section("8. A whole reply, many seeds");
  const measure = await within(eight).findByRole("button", { name: "Measure section 8" }, { timeout: 5000 });
  await user.click(within(eight).getAllByRole("checkbox", { name: "Use this setting" })[3]!);
  await user.type(within(eight).getByRole("spinbutton", { name: "Seeds" }), "4");
  await waitFor(() => expect(measure).toBeEnabled(), { timeout: 3000 });
  await user.click(measure);
  const started = net.mock.calls.find(([input, init]) => String(input).endsWith("/api/inference/jobs") && init?.method === "POST");
  expect(JSON.parse(String(started?.[1]?.body)).settings).toEqual({ seeds: 4, settings: [
    { temperature: 0, top_k: null, top_p: 1 }, { temperature: 0.7, top_k: null, top_p: 1 }, { temperature: 1, top_k: null, top_p: 1 }] });
});

it("counts section 9's replies nested, valid for the lesson's grammar, shaped and right, and shows a valid reply that is not correct", async () => {
  mountBpe();
  const nine = section("9. Forcing output to a grammar");
  expect(await within(nine).findByText(/^Valid is not correct\. Reply 1, forced/, {}, { timeout: 5000 })).toBeInTheDocument();
  const tally = fixture.records["9"].result.tally;
  const forced = within(nine).getByRole("heading", { name: "Forced" }).parentElement!;
  expect(forced).toHaveTextContent(`Valid for this lesson’s grammar: ${tally.forced.valid} of ${tally.replies}`);
  expect(forced).toHaveTextContent(`and right: ${tally.forced.right} of ${tally.replies}`);
  // Nested: right inside shaped inside valid.
  const right = within(forced).getByText(/^and right/);
  expect(right.closest("ul")!.closest("li")).toHaveTextContent(/^and shaped/);
  expect(document.body.textContent).not.toMatch(/valid JSON/i);
  expect(within(nine).getByText(/needs at least 20 tokens/)).toBeInTheDocument();
  expect(within(nine).getByText(/Every shape writes ASCII only/)).toHaveTextContent("one space after a colon or a comma");
});

it("steps through one forced reply: the allowed set, the budget rule's removals, wanted against allowed", async () => {
  const user = userEvent.setup();
  mountBpe();
  const nine = section("9. Forcing output to a grammar");
  const field = await within(nine).findByRole("spinbutton", { name: "Step of the reply" }, { timeout: 5000 });
  expect(within(nine).getByText(/^Step 0: writing the fixed text/)).toHaveTextContent("(forced: only one)");
  expect(within(nine).getByRole("heading", { name: /^What the model wanted: its five likeliest, temperature 1, no cuts/ })).toBeInTheDocument();
  expect(within(nine).getByRole("heading", { name: /^What it was allowed: the five likeliest after the mask and the settings/ })).toBeInTheDocument();
  await user.clear(field);
  await user.type(field, "19");
  expect(within(nine).getByText(/^Step 19: /)).toHaveTextContent("the budget rule took away 137 more");
  await user.click(within(nine).getByRole("button", { name: "Next" }));
  expect(field).toHaveValue(20);
  const steps = within(nine).getByRole("table", { name: /^Every step of forced reply 1/ });
  expect(within(steps).getAllByRole("row").length).toBe(fixture.records["9"].result.replies[0]!.forced.steps.length + 1);
  expectEveryControlExplained();
});

it("says plainly when the vocabulary cannot write the shape, in the server's words", async () => {
  const stuck = structuredClone(fixture.records["9"]) as unknown as { id: string; result: Record<string, unknown> };
  stuck.result.feasibility = { feasible: false, fewest_tokens: null, stuck_after: null, missing: "{", message: "No token of this vocabulary begins with `{`, so no reply from this model can be JSON." };
  stuck.result.replies = [];
  stuck.result.tally = null;
  mountBpe({ [`/api/inference/records/${stuck.id}`]: { body: stuck } });
  const nine = section("9. Forcing output to a grammar");
  expect(await within(nine).findByText(/^This vocabulary cannot write the shape in these tokens, so nothing was written: No token of this vocabulary begins with/, {}, { timeout: 5000 })).toBeInTheDocument();
  expect(within(nine).queryByRole("heading", { name: "Free and forced, counted" })).toBeNull();
});

it("sends section 9's own keys only with a shape of your own", async () => {
  const user = userEvent.setup();
  const net = mountBpe({ "POST /api/inference/jobs": { body: { job_id: "job9" } }, "/api/inference/jobs/job9": { body: fixture.job_stages.measuring } });
  const nine = section("9. Forcing output to a grammar");
  const measure = await within(nine).findByRole("button", { name: "Measure section 9" }, { timeout: 5000 });
  await user.selectOptions(within(nine).getByRole("combobox", { name: "Shape" }), "fields");
  await user.type(within(nine).getAllByRole("textbox", { name: "Key" })[0]!, "ok");
  await user.selectOptions(within(nine).getAllByRole("combobox", { name: "Kind" })[0]!, "true or false");
  await waitFor(() => expect(measure).toBeEnabled(), { timeout: 3000 });
  await user.click(measure);
  const started = net.mock.calls.find(([input, init]) => String(input).endsWith("/api/inference/jobs") && init?.method === "POST");
  expect(JSON.parse(String(started?.[1]?.body)).settings).toEqual({ shape: "fields", fields: [{ key: "ok", kind: "true or false" }] });
});

it("leaves out the closing caption that said sections 6 to 9 were still to come", async () => {
  mount();
  await screen.findByText(/^2 layers, 2 heads, 64 wide/, {}, { timeout: 5000 });
  expect(document.body.textContent).not.toMatch(/still to be built/);
});

// Section 9's Ollama row (phase 7). The fixture's replies are the tests' scripted stand-in for
// Ollama (server/tests/fakes/ollama.py), not a model's.
const ROW = fixture.ollama.completed;
const rowRegion = () => screen.getByRole("region", { name: /^9\. / });

it("asks Ollama nothing on opening, and nothing but its list on Look for Ollama", async () => {
  const user = userEvent.setup();
  const net = mount({ "POST /api/inference/ollama/look": { body: fixture.ollama.look } });
  const look = await screen.findByRole("button", { name: "Look for Ollama" }, { timeout: 5000 });
  expect(sent(net).some(call => call.includes("/ollama/"))).toBe(false);
  await user.click(look);
  expect(await within(rowRegion()).findByText(/has qwen3:0\.6b and qwen3:1\.7b\./)).toBeInTheDocument();
  expect(sent(net).filter(call => call.includes("/ollama/"))).toEqual(["POST /api/inference/ollama/look"]);
  expect(within(rowRegion()).getByRole("combobox", { name: "Model" })).toHaveValue("qwen3:0.6b");
});

it("says when neither Qwen3 tag is installed, and shows Ollama's refusal with a retry", async () => {
  const user = userEvent.setup();
  let refused = false;
  mount({ "POST /api/inference/ollama/look": () => refused ? { status: 502, body: fixture.ollama.look_refused } : { body: fixture.ollama.look_none } });
  await user.click(await screen.findByRole("button", { name: "Look for Ollama" }, { timeout: 5000 }));
  expect(await screen.findByText(/has neither qwen3:0\.6b nor qwen3:1\.7b installed/)).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Ask Ollama" })).toBeNull();
  refused = true;
  await user.click(screen.getByRole("button", { name: "Look for Ollama" }));
  expect(await screen.findByText(fixture.ollama.look_refused.error.message)).toBeInTheDocument();
  expect(within(rowRegion()).getByRole("button", { name: "Try again" })).toBeInTheDocument();
});

it("asks the row, follows it, and counts both ways through PassRate with the request it sent", async () => {
  const user = userEvent.setup();
  let reads = 0;
  const running = { ...ROW, state: "running", stage: "asking", done: 3, total: 10, result: undefined };
  const net = mount({
    "POST /api/inference/ollama/look": { body: fixture.ollama.look },
    "POST /api/inference/ollama/jobs": { body: { job_id: ROW.id } },
    [`/api/inference/ollama/jobs/${ROW.id}`]: () => ({ body: (reads += 1) < 2 ? running : ROW }),
  });
  await user.click(await screen.findByRole("button", { name: "Look for Ollama" }, { timeout: 5000 }));
  const cards = await within(rowRegion()).findByRole("spinbutton", { name: "Record cards" });
  await user.clear(cards);
  await user.type(cards, "5");
  const temperature = within(rowRegion()).getAllByRole("spinbutton", { name: "Temperature" }).at(-1)!;
  await user.clear(temperature);
  await user.type(temperature, "0");
  await user.click(screen.getByRole("button", { name: "Ask Ollama" }));
  const asking = await screen.findByText(/^Asking qwen3:0\.6b: 3 of 10 replies so far\./);
  // Ask is disabled while the row starts; its "Asking" line takes the focus.
  await waitFor(() => expect(asking).toHaveFocus());
  const done = await screen.findByText(/^The row was asked; it is kept until the lab stops, not saved\./, {}, { timeout: 5000 });
  await waitFor(() => expect(done).toHaveFocus());
  const body = JSON.parse(String(net.mock.calls.find(([input]) => String(input).endsWith("/ollama/jobs"))![1]!.body));
  expect(body).toEqual({ model: "qwen3:0.6b", cards: 5, temperature: 0, num_predict: 64 });
  const region = rowRegion();
  expect(within(region).getByText(/measured from the outside, on one model at one version of Ollama/)).toBeInTheDocument();
  // Each way's counts, as the server tallied them.
  const tally = ROW.result!.tally;
  expect(within(region).getAllByText(new RegExp(`^${tally.schema.right} of ${tally.schema.replies} card`)).length).toBeGreaterThan(0);
  expect(within(region).getAllByText(new RegExp(`^${tally.plain.valid} of ${tally.plain.replies} card`)).length).toBeGreaterThan(0);
  expect(within(region).getByLabelText("The schema sent in format")).toHaveTextContent('"additionalProperties": false');
  expect(within(region).getByRole("table", { name: /Each card’s reply without and with the schema/ })).toBeInTheDocument();
  expect(region.textContent!.toLowerCase()).not.toContain("identical");
  // The server rounds the time to tenths: a row that took less is not said to have taken 0 s.
  expect(ROW.result!.seconds).toBe(0);
  expect(within(region).getByText(/; it took under 0\.1 s\./)).toBeInTheDocument();
});

it("names a row that failed in the server's words, and one refused before it started", async () => {
  const user = userEvent.setup();
  let refuse = true;
  mount({
    "POST /api/inference/ollama/look": { body: fixture.ollama.look },
    "POST /api/inference/ollama/jobs": () => refuse ? { status: 409, body: fixture.ollama.start_refused } : { body: { job_id: fixture.ollama.failed.id } },
    [`/api/inference/ollama/jobs/${fixture.ollama.failed.id}`]: { body: fixture.ollama.failed },
  });
  await user.click(await screen.findByRole("button", { name: "Look for Ollama" }, { timeout: 5000 }));
  await user.click(await screen.findByRole("button", { name: "Ask Ollama" }));
  expect(await screen.findByText(fixture.ollama.start_refused.error.message)).toBeInTheDocument();
  refuse = false;
  await user.click(screen.getByRole("button", { name: "Ask Ollama" }));
  expect(await screen.findByText(fixture.ollama.failed.error!.message)).toBeInTheDocument();
  expect(screen.getByText(/^The row did not finish, and nothing of it is kept\./)).toBeInTheDocument();
});

it("follows the row the server keeps when the page is opened again", async () => {
  mount({
    "/api/inference/setup": { body: { ...fixture.setup, ollama: { ...fixture.setup.ollama, latest: { id: ROW.id, state: "completed" } } } },
    [`/api/inference/ollama/jobs/${ROW.id}`]: { body: ROW },
  });
  const done = await screen.findByText(/^The row was asked; it is kept until the lab stops/, {}, { timeout: 5000 });
  // The person did nothing on this page, so the focus stays where it was.
  await new Promise(resolve => setTimeout(resolve, 50));
  expect(done).not.toHaveFocus();
});

it("follows a running row with one chain of reads when the setup read again names it", async () => {
  const user = userEvent.setup();
  const client = testQueryClient();
  let asked = false;
  const running = { ...ROW, state: "running", stage: "asking", done: 1, total: 10, result: undefined };
  const net = mount({
    "/api/inference/setup": () => ({ body: { ...fixture.setup, ollama: { ...fixture.setup.ollama, latest: asked ? { id: ROW.id, state: "running" } : null } } }),
    "POST /api/inference/ollama/look": { body: fixture.ollama.look },
    "POST /api/inference/ollama/jobs": () => { asked = true; return { body: { job_id: ROW.id } }; },
    [`/api/inference/ollama/jobs/${ROW.id}`]: { body: running },
  }, undefined, client);
  await user.click(await screen.findByRole("button", { name: "Look for Ollama" }, { timeout: 5000 }));
  await user.click(await screen.findByRole("button", { name: "Ask Ollama" }));
  expect(await screen.findByText(/^Asking qwen3:0\.6b: 1 of 10 replies so far\./)).toBeInTheDocument();
  const reads = () => sent(net).filter(call => call === `GET /api/inference/ollama/jobs/${ROW.id}`).length;
  const first = reads();
  await act(async () => { await client.refetchQueries({ queryKey: ["inference", "setup"] }); });
  await new Promise(resolve => setTimeout(resolve, 50));
  // The setup now names the row this page already follows: no second read starts before the next poll.
  expect(reads()).toBe(first);
});

it("lets a whole-row control's help box span the row too, so section 9's Shape is not cut to one column (lab-5os)", async () => {
  const { readFileSync } = await import("node:fs");
  const css = readFileSync("src/features/inference/inference.css", "utf8").replace(/\s+/g, " ");
  // `inside-wide` sits on the label inside `.explained`, which is the item of the fields' grid.
  expect(css).toContain(".inside-wide, .explained:has(> .inside-wide) { grid-column: 1 / -1; }");
});
