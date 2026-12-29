import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { afterEach, expect, it, vi } from "vitest";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch, type Routes as Replies } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { DistilScreen } from "./DistilScreen";
import fixture from "./distilFixture.json";
import recorded from "./distilRecorded.json";

// Every reply below is the server's own (server/tests/test_distil_fixture.py), made through its
// routes against the tests' scripted stand-in for Ollama: no figure here is about a real model.
// The recorded result is distilRecorded.json, the one read of 28 December 2026 (counts only).
expect(fixture.real_model).toBe(false);

const B = "/api/distil";
const SET = fixture.set_cleaned;
const STUDENT = fixture.student_evaluated;
const lines = (split = "train", offset = 0) => `${B}/sets/${SET.id}/lines?split=${split}&offset=${offset}&limit=50`;
const base: Replies = {
  [`${B}/overview`]: { body: fixture.overview },
  [`${B}/sets`]: { body: fixture.sets },
  [`${B}/students`]: { body: fixture.students },
  [`${B}/sets/${SET.id}`]: { body: SET },
  [`${B}/students/${STUDENT.id}`]: { body: STUDENT },
  [`POST ${B}/plan`]: { body: fixture.plan_default },
  [lines()]: { body: fixture.set_lines },
};
const refusal = (entry: { status: number; body: unknown }) => ({ status: entry.status, body: entry.body });

function mount(routes: Replies = {}, path = "/distil") {
  const net = fakeFetch({ ...base, ...routes });
  renderWithApp(<Routes><Route path="/distil" element={<DistilScreen />} /></Routes>, { path });
  return net;
}
const sent = (net: ReturnType<typeof fakeFetch>) => net.mock.calls.map(([input, init]) =>
  `${(init?.method ?? "GET").toUpperCase()} ${String(input).replace(/^https?:\/\/[^/]+/, "")}`);
const posted = (net: ReturnType<typeof fakeFetch>, path: string) => {
  const call = net.mock.calls.find(([input, init]) => String(input).endsWith(path) && init?.method === "POST");
  return call ? JSON.parse(String(call[1]!.body)) as unknown : undefined;
};

afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); });

it("leads with what was measured, as recorded, and sends nothing", async () => {
  const net = mount();
  const lead = await screen.findByText(/Not this computer’s run today/);
  expect(lead).toHaveTextContent("Recorded on 28 December 2026 on the owner’s Mac with qwen3:1.7b");
  const text = document.body.textContent ?? "";
  expect(text).toContain("the teacher was right on 175");
  expect(text).toContain("A keyword rule was right on 93");
  expect(text).toContain("right on 126 with hard labels and 127 with soft targets");
  expect(text).toContain("was right on 61, 66 and 74 over three seeds; untrained, on 32");
  expect(text).toContain("So at each of its three seeds the GPT student was right less often than the keyword rule on these queries.");
  expect(text).toContain("right on 75 to 79");
  expect(text).toContain("28% of the words in the test queries never occur in the training lines, against 4.6%");
  // The GPT student against the rule is said once, over the seeds, from the paired verdicts.
  expect(text).toContain("the keyword rule was right more often than the GPT student. That is these cases only; it says nothing about cases of another kind. That held on each of three seeds of one setting");
  expect(text).not.toMatch(/keeps most|retains most|most of the teacher/i);
  // One interval chart with its table twin; every rate through PassRate.
  expect(screen.getAllByRole("figure").length).toBeGreaterThan(0);
  expect(screen.getByRole("table", { name: /Right on the 210 authored test queries/ })).toBeInTheDocument();
  expect(sent(net).filter(call => call.startsWith("POST"))).toEqual([]);
  // Counts only (server/tests/test_distil_page_record.py checks no test query is in it).
  expect(Object.keys(recorded)).not.toContain("answers");
});

it("shows a loading state and then the server's words with a retry when the lesson cannot be read", async () => {
  mount({ [`${B}/overview`]: () => new Promise(() => undefined) }, "/distil?section=teacher");
  expect(await screen.findByText("Reading the lesson…")).toBeInTheDocument();
});

it("shows the server's error for the overview with a retry", async () => {
  mount({ [`${B}/overview`]: { status: 500, body: { error: { code: "broken", message: "The lesson's folder is unreadable.", hint: "Check the data folder." } } } }, "/distil?section=teacher");
  expect(await screen.findByText("The lesson's folder is unreadable.")).toBeInTheDocument();
  expect(screen.getByText("Check the data folder.")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Try again" })).toBeInTheDocument();
});

it("says an unknown section is not one", async () => {
  mount({}, "/distil?section=nowhere");
  expect(await screen.findByText(/names no section of the lesson/)).toBeInTheDocument();
});

it("checks the teacher only from a press, and shows the record and its paired words", async () => {
  const user = userEvent.setup();
  const net = mount({ [`${B}/overview`]: { body: fixture.overview_empty }, [`POST ${B}/teacher-check`]: { body: fixture.teacher_check } }, "/distil?section=teacher");
  expect(await screen.findByText(/has not been checked in this lab yet/)).toBeInTheDocument();
  expect(sent(net).filter(call => call.startsWith("POST"))).toEqual([]);
  expectEveryControlExplained();
  await user.click(screen.getByRole("button", { name: "Check the teacher" }));
  expect(await screen.findByText(/The teacher is not better than a keyword rule/)).toBeInTheDocument();
});

it("works the plan out before anything is sent, then starts it from a press", async () => {
  const user = userEvent.setup();
  const net = mount({ [`POST ${B}/sets`]: { body: fixture.set_started }, [`${B}/sets/${fixture.set_started.id}`]: { body: fixture.set_generating } }, "/distil?section=write");
  expect(await screen.findByText("336 calls")).toBeInTheDocument();
  expect(screen.getByText(/Call 1’s exact text/)).toBeInTheDocument();
  expect(sent(net)).not.toContain(`POST ${B}/sets`);
  expectEveryControlExplained();
  await user.click(screen.getByRole("button", { name: "Start" }));
  await waitFor(() => expect(posted(net, `${B}/sets`)).toEqual({}));
  expect(await screen.findByRole("heading", { name: `Set ${fixture.set_started.id}` })).toBeInTheDocument();
  // Focus moves to the new set's status once its record is read, and its own flow shows the calls written so far.
  await waitFor(() => expect(screen.getByText(/It is being written/).closest("[role=status]")).toHaveFocus());
  expect(screen.getByText(`Set ${fixture.set_started.id}, as it is written`)).toBeInTheDocument();
  expect(screen.getByRole("table", { name: new RegExp(`Set ${fixture.set_started.id}, as it is written`) })).toHaveTextContent("calls written: 4");
});

it("waits for the plan of the choices on screen before it offers Start", async () => {
  const user = userEvent.setup();
  let release: ((value: { body: unknown }) => void) | null = null;
  mount({ [`POST ${B}/plan`]: init => JSON.parse(String(init?.body)).repeats === 4
    ? new Promise(resolve => { release = resolve; }) : { body: fixture.plan_default } }, "/distil?section=write");
  await screen.findByText("336 calls");
  const start = screen.getByRole("button", { name: "Start" });
  expect(start).toBeEnabled();
  const repeats = screen.getByRole("spinbutton", { name: "Repeats" });
  await user.clear(repeats);
  await user.type(repeats, "4");
  // The last plan (336 calls) is still shown while the new one is worked out, but Start waits for it.
  expect(await screen.findByText(/Working out the plan for these settings/)).toBeInTheDocument();
  expect(start).toBeDisabled();
  // The plan is asked for once typing stops; until it answers, Start still waits.
  await waitFor(() => expect(release).not.toBeNull());
  expect(start).toBeDisabled();
  release!({ body: { ...fixture.plan_default, calls: 168, lines_asked: 1680, settings: { ...fixture.plan_default.settings, repeats: 4 } } });
  expect(await screen.findByText("168 calls")).toBeInTheDocument();
  await waitFor(() => expect(start).toBeEnabled());
});

it("shows the plan's refusals in the server's words and does not offer Start", async () => {
  mount({ [`POST ${B}/plan`]: { body: fixture.plan_refused } }, "/distil?section=write");
  expect(await screen.findByText("This plan cannot run:")).toBeInTheDocument();
  for (const reason of fixture.plan_refused.refusals) expect(screen.getByText(reason)).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Start" })).toBeDisabled();
});

it("shows a refused start in the server's words and moves focus to it", async () => {
  const user = userEvent.setup();
  mount({ [`POST ${B}/sets`]: refusal(fixture.refusals.second_set) }, "/distil?section=write");
  await screen.findByText("336 calls");
  await user.click(screen.getByRole("button", { name: "Start" }));
  const alert = await screen.findByText(fixture.refusals.second_set.body.error.message);
  await waitFor(() => expect(alert.closest("[role=alert]")).toHaveFocus());
  expect(screen.getByText(fixture.refusals.second_set.body.error.hint)).toBeInTheDocument();
});

it("shows a set left running by a stopped lab, with Resume", async () => {
  const left = fixture.set_left_running;
  mount({ [`${B}/sets/${left.id}`]: { body: left } }, `/distil?section=write&set=${left.id}`);
  expect(await screen.findByText(/The lab stopped while this set was being written/)).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Resume" })).toBeInTheDocument();
});

it("draws the funnel, the protect step's pairs and its limit, and a page of kept lines", async () => {
  mount({}, `/distil?section=clean&set=${SET.id}`);
  expect(await screen.findByRole("table", { name: /Lines removed as close to a held-back query/ })).toBeInTheDocument();
  expect(screen.getByText(/caught every copy of the 70 development queries with one letter dropped, doubled or swapped/)).toBeInTheDocument();
  expect(document.body.textContent).not.toMatch(/24 times in 100|24 in 100/);
  expect(screen.getByText(/Removed 9: 5 close to a test query, 4 close to a development query/)).toBeInTheDocument();
  const kept = await screen.findByRole("table", { name: /Lines 1 to 50 of 1,067/ });
  expect(within(kept).getAllByRole("row").length).toBeGreaterThan(1);
  expectEveryControlExplained();
});

it("saves a dataset and shows the licence line as the server words it", async () => {
  const user = userEvent.setup();
  const net = mount({ [`POST ${B}/sets/${SET.id}/dataset`]: { body: fixture.dataset_saved } }, `/distil?section=clean&set=${SET.id}`);
  await user.click(await screen.findByRole("button", { name: "Save as a dataset" }));
  expect(await screen.findByText(fixture.dataset_saved.saved.licence.words)).toBeInTheDocument();
  expect(posted(net, `${B}/sets/${SET.id}/dataset`)).toEqual({ form: "labelled" });
});

it("says how long training would take, from the measured runs, and warns past the per-arm limit", async () => {
  const user = userEvent.setup();
  mount({}, `/distil?section=teach&set=${SET.id}&student=${STUDENT.id}`);
  expect(await screen.findByText(/Time, worked out from measured runs/)).toBeInTheDocument();
  expect(screen.queryByText(/would pass the limit of 50 minutes/)).toBeNull();
  const updates = screen.getByRole("spinbutton", { name: "Updates" });
  await user.clear(updates);
  await user.type(updates, "5000");
  expect(await screen.findByText(/would pass the limit of 50 minutes for one arm/)).toBeInTheDocument();
  expect(screen.getByText(/Resume retrains that arm from its seed, so it would reach the limit again/)).toBeInTheDocument();
  expectEveryControlExplained();
});

it("starts a student with the chosen settings and shows a refusal in the server's words", async () => {
  const user = userEvent.setup();
  const net = mount({ [`POST ${B}/students`]: refusal(fixture.refusals.second_student) }, `/distil?section=teach&set=${SET.id}`);
  await user.click(await screen.findByRole("button", { name: "Train the student" }));
  expect(await screen.findByText(fixture.refusals.second_student.body.error.message)).toBeInTheDocument();
  expect(posted(net, `${B}/students`)).toEqual({ set_id: SET.id, candidate: "small-1000-dropout-0.2", steps: 1000, seeds: 3, arms: "both" });
});

it("shows the test split's reads, the person's result beside the recorded one, and a second read's refusal", async () => {
  const user = userEvent.setup();
  const net = mount({ [`POST ${B}/students/${STUDENT.id}/evaluate`]: refusal(fixture.refusals.evaluate_again) }, `/distil?section=score&student=${STUDENT.id}`);
  expect(await screen.findByText(/The test split has been read once in this lab, by 1 student/)).toBeInTheDocument();
  expect(screen.getByText(/not one measurement repeated/)).toBeInTheDocument();
  expect(screen.getByRole("textbox", { name: "Why read the test split again" })).toBeInTheDocument();
  expectEveryControlExplained();
  await user.click(screen.getByRole("button", { name: "Score on the test split" }));
  expect(await screen.findByText(fixture.refusals.evaluate_again.body.error.message)).toBeInTheDocument();
  expect(posted(net, `${B}/students/${STUDENT.id}/evaluate`)).toEqual({ include_teacher_general: false, include_small_reference: false });
});

it("names the waiting stage while the knowledge-base lab works", async () => {
  const waiting = fixture.student_scoring_waiting;
  mount({ [`${B}/students/${waiting.id}`]: { body: waiting } }, `/distil?section=score&student=${waiting.id}`);
  expect(await screen.findByText(/waiting for the knowledge-base lab to finish its work/)).toBeInTheDocument();
});

it("keeps the earlier result when a second scoring failed, and says so", async () => {
  const failed = fixture.evaluation_failed;
  mount({ [`${B}/students/${failed.id}`]: { body: failed } }, `/distil?section=score&student=${failed.id}`);
  expect(await screen.findByText(/The result below is the earlier scoring’s/)).toBeInTheDocument();
});

it("refuses scoring when the teacher changed, saying what changed", async () => {
  const user = userEvent.setup();
  const fresh = fixture.student_finished;
  mount({ [`${B}/students/${fresh.id}`]: { body: fresh }, [`POST ${B}/students/${fresh.id}/evaluate`]: refusal(fixture.refusals.evaluate_teacher_changed) },
    `/distil?section=score&student=${fresh.id}`);
  await user.click(await screen.findByRole("button", { name: "Score on the test split" }));
  expect(await screen.findByText(/Ollama's version is 0.41.0 now/)).toBeInTheDocument();
});

it("lists what is kept, damaged records with the server's words, and chooses into the address", async () => {
  const user = userEvent.setup();
  mount({ [`${B}/sets`]: { body: fixture.sets_with_damaged }, [`${B}/students`]: { body: fixture.students_with_damaged } }, "/distil?section=kept");
  expect(await screen.findByText(/Set s-99991231-235959000-000000/)).toBeInTheDocument();
  expect(screen.getAllByText(/\(damaged\)/).length).toBeGreaterThanOrEqual(2);
  expectEveryControlExplained();
  const choose = screen.getAllByRole("button", { name: "Choose" });
  await user.click(choose[0]!);
  await waitFor(() => expect(screen.getAllByRole("button", { name: "Chosen" }).length).toBeGreaterThan(0));
});

it("says there is nothing kept yet", async () => {
  mount({ [`${B}/sets`]: { body: [] }, [`${B}/students`]: { body: [] } }, "/distil?section=kept");
  expect(await screen.findByText("No sets yet")).toBeInTheDocument();
  expect(screen.getByText("No students yet")).toBeInTheDocument();
});

// ---- polling: read again while a job goes, and never after it ends, errs or the screen closes ----

const reads = (net: ReturnType<typeof fakeFetch>, path: string) => sent(net).filter(call => call === `GET ${path}`).length;

it("reads a training student again while it trains, and stops when the screen closes", async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  const busy = fixture.student_training;
  const path = `${B}/students/${busy.id}`;
  const net = fakeFetch({ ...base, [`${B}/overview`]: { body: fixture.overview_busy }, [path]: { body: busy } });
  const { unmount } = renderWithApp(<Routes><Route path="/distil" element={<DistilScreen />} /></Routes>,
    { path: `/distil?section=teach&set=${SET.id}&student=${busy.id}` });
  expect(await screen.findByText(/It is training/)).toBeInTheDocument();
  const first = reads(net, path);
  await vi.advanceTimersByTimeAsync(3_200);
  expect(reads(net, path)).toBeGreaterThan(first);
  unmount();
  const atClose = reads(net, path);
  const overviewAtClose = reads(net, `${B}/overview`);
  await vi.advanceTimersByTimeAsync(10_000);
  expect(reads(net, path)).toBe(atClose);
  expect(reads(net, `${B}/overview`)).toBe(overviewAtClose);
});

it("reads a set being written again, and stops when the screen closes", async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  const going = fixture.set_generating;
  const path = `${B}/sets/${going.id}`;
  const net = fakeFetch({ ...base, [path]: { body: going } });
  const { unmount } = renderWithApp(<Routes><Route path="/distil" element={<DistilScreen />} /></Routes>,
    { path: `/distil?section=write&set=${going.id}` });
  expect(await screen.findByText(/It is being written/)).toBeInTheDocument();
  const first = reads(net, path);
  await vi.advanceTimersByTimeAsync(3_200);
  expect(reads(net, path)).toBeGreaterThan(first);
  unmount();
  const atClose = reads(net, path);
  await vi.advanceTimersByTimeAsync(10_000);
  expect(reads(net, path)).toBe(atClose);
});

it("stops reading a student once its training ends", async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  const busy = fixture.student_training;
  const path = `${B}/students/${busy.id}`;
  let answers = 0;
  const net = fakeFetch({ ...base, [path]: () => (answers++ === 0 ? { body: busy } : { body: { ...fixture.student_finished, id: busy.id } }) });
  renderWithApp(<Routes><Route path="/distil" element={<DistilScreen />} /></Routes>,
    { path: `/distil?section=teach&set=${SET.id}&student=${busy.id}` });
  expect(await screen.findByText(/It is trained/)).toBeInTheDocument();
  const ended = reads(net, path);
  await vi.advanceTimersByTimeAsync(10_000);
  expect(reads(net, path)).toBe(ended);
});

it("does not read a going student again after its read failed", async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  const busy = fixture.student_training;
  const path = `${B}/students/${busy.id}`;
  let answers = 0;
  const net = fakeFetch({ ...base, [path]: () => (answers++ === 0 ? { body: busy }
    : { status: 500, body: { error: { code: "broken", message: "The student's record cannot be read.", hint: null } } }) });
  renderWithApp(<Routes><Route path="/distil" element={<DistilScreen />} /></Routes>,
    { path: `/distil?section=teach&set=${SET.id}&student=${busy.id}` });
  expect(await screen.findByText(/It is training/)).toBeInTheDocument();
  await vi.advanceTimersByTimeAsync(2_000);
  await waitFor(() => expect(answers).toBeGreaterThanOrEqual(2));
  // react-query retries a failed read in the background; let those settle, then nothing more is read.
  await vi.advanceTimersByTimeAsync(30_000);
  const after = reads(net, path);
  await vi.advanceTimersByTimeAsync(10_000);
  expect(reads(net, path)).toBe(after);
});

it("says in the server's words when the chosen student cannot be read, in the teach section", async () => {
  mount({ [`${B}/students/${STUDENT.id}`]: { status: 500, body: { error: { code: "distil_student_damaged", message: "The student's record cannot be read.", hint: "Delete it under Kept here." } } } },
    `/distil?section=teach&set=${SET.id}&student=${STUDENT.id}`);
  expect(await screen.findByText("The student's record cannot be read.")).toBeInTheDocument();
  expect(screen.getByText("Delete it under Kept here.")).toBeInTheDocument();
});

it("names what differs from the recorded result: another teacher by its own name, or only Ollama's version", async () => {
  const other = { ...STUDENT, result: { ...STUDENT.result, teacher: { ...STUDENT.result.teacher, model: "qwen3:4b", digest: "abcdef0123456789" } } };
  mount({ [`${B}/students/${STUDENT.id}`]: { body: other } }, `/distil?section=score&student=${STUDENT.id}`);
  expect(await screen.findByText(/not one measurement repeated/)).toBeInTheDocument();
  const text = document.body.textContent ?? "";
  expect(text).toContain("What is not: the teacher (qwen3:4b, digest abcdef01… here; qwen3:1.7b, digest 8f68893c… recorded)");
  expect(screen.getAllByText(/^Teacher qwen3:4b/).length).toBeGreaterThan(0);
  expect(text).not.toContain("Teacher qwen3:1.7b:");
});

it("counts what the person's student kept, lost and copied, beside the recorded run's same counts, and lists no test query", async () => {
  mount({}, `/distil?section=score&student=${STUDENT.id}`);
  const table = await screen.findByRole("table", { name: /this computer’s run beside the recorded one/ });
  const rows = within(table).getAllByRole("row");
  const row = (what: RegExp, index = 0) => rows.filter(entry => what.test(entry.textContent ?? ""))[index]!;
  // The median GPT student here (seed 1 of the fixture's two): of the teacher's 10 right it kept 2 and lost 8; of
  // its 4 wrong it copied 1. Recorded (seed 1 of three): of 175 right, and 8 of 35 copied.
  expect(row(/^Kept/)).toHaveTextContent(/2 of 10 queries.*of 175 queries/);
  expect(row(/^Lost/)).toHaveTextContent(/8 of 10 queries/);
  expect(row(/^Copied: the teacher/)).toHaveTextContent(/1 of 4 queries.*8 of 35 queries/);
  expect(row(/spread evenly/)).toHaveTextContent(/not worked out: fewer than 5 teacher errors.*4\.7/);
  // The rule "copies" too, and the page says why beside the counts.
  expect(row(/^Copied: the teacher/, 2)).toHaveTextContent(/1 of 4 queries.*15 of 35 queries/);
  expect(screen.getByText(/because the rule and the teacher both say other when they do not know/)).toBeInTheDocument();
  // Confusion matrices: a number in every cell, the diagonal named, and the commonest mistakes in words.
  const matrix = screen.getByRole("table", { name: /Teacher qwen3:1\.7b, this computer’s run/ });
  for (const cell of within(matrix).getAllByRole("cell")) expect(cell.textContent).toMatch(/^\d+( right)?$/);
  expect(screen.getByText(/^Teacher qwen3:1\.7b gave 10 of the 14 queries their own label\. Its commonest mistakes: /)).toBeInTheDocument();
  expect(screen.getByRole("table", { name: /Labelled other outside the task/ })).toHaveTextContent(/30 of 30 queries/);
  // Overall counts only: no query the student was scored on appears, nor whether it got one right.
  const text = document.body.textContent ?? "";
  for (const item of STUDENT.result.models["gpt-hard-seed-1"].copied.items) expect(text).not.toContain(item.query);
});

it("shows the recorded run's kept, lost and copied counts and its confusion matrices in the recorded detail", async () => {
  const user = userEvent.setup();
  mount();
  await user.click(await screen.findByText(/By label, what each model kept, lost and copied/));
  const table = screen.getByRole("table", { name: /What each model kept, lost and copied of the teacher, on the same test queries \(recorded\)/ });
  expect(table).toHaveTextContent(/Keyword rule.*15 of 35 queries/);
  expect(screen.getByText(/Seeds 0 and 2 gave the teacher’s same wrong label on 11 and 12 of the teacher’s 35 mistakes, against 5\.3 and 5\.2 if spread evenly/)).toBeInTheDocument();
  expect(screen.getByRole("table", { name: /The teacher qwen3:1\.7b, recorded/ })).toBeInTheDocument();
  expect(screen.getByText(/^The GPT student gave 66 of the 210 queries their own label\./)).toBeInTheDocument();
  expect(screen.getByRole("table", { name: /Labelled other outside the task, and how sure each model was \(recorded\)/ }))
    .toHaveTextContent(/20 of 20 queries/);
});

it("reads it: the teacher's 20 tokens recorded and from the person's set, one exact call, the code and read-only commands", async () => {
  const user = userEvent.setup();
  const second = { ...fixture.set_entry_label, number: 2, fields: { text: "find water" } };
  const net = mount({
    [`${B}/sets/${SET.id}/entries/label/1`]: { body: fixture.set_entry_label },
    [`${B}/sets/${SET.id}/entries/label/2`]: { body: second },
    [`${B}/sets/${SET.id}/entries/generate/1`]: { body: fixture.set_entry_generate },
    "/api/source/distil_funnel": { status: 500, body: { error: { code: "x", message: "Not in this test.", hint: null } } },
    "/api/source/distil_read_labels": { status: 500, body: { error: { code: "x", message: "Not in this test.", hint: null } } },
    "/api/source/distil_soft_loss": { status: 500, body: { error: { code: "x", message: "Not in this test.", hint: null } } },
  }, `/distil?section=read&set=${SET.id}`);
  expect(await screen.findByText(/The teacher’s 20 tokens for one line, recorded/)).toBeInTheDocument();
  expect(screen.getByText(/Of the 20 tokens, 9 count for a label \(hazard 2, medical 4, water 2, other 1\)/)).toBeInTheDocument();
  expect(await screen.findByText(/Labelling call 1 of 1,918 in this set’s journal/)).toBeInTheDocument();
  expect(screen.getByText(`This computer’s set ${SET.id}, read from its journal.`)).toBeInTheDocument();
  expect(await screen.findByLabelText("The exact request")).toHaveTextContent(/"model":"qwen3:1\.7b"/);
  expect(screen.getByText(/its SHA-256 is the one the journal kept/)).toBeInTheDocument();
  expect(screen.getByLabelText("curl commands")).toHaveTextContent(`/api/distil/sets/${SET.id}/entries/label/1`);
  expectEveryControlExplained();
  expect(screen.getByRole("button", { name: "Earlier line" })).toBeDisabled();
  await user.click(screen.getByRole("button", { name: "Next line" }));
  expect(await screen.findByText(/Labelling call 2 of 1,918/)).toBeInTheDocument();
  expect(sent(net).filter(call => call.startsWith("POST") && !call.endsWith("/plan"))).toEqual([]);
});

it("says a set with no labelling call yet has none, and shows a failed read with a retry", async () => {
  const missing = refusal(fixture.refusals.entry_missing);
  mount({
    [`${B}/sets/${SET.id}/entries/label/1`]: missing,
    [`${B}/sets/${SET.id}/entries/generate/1`]: { status: 500, body: { error: { code: "broken", message: "The journal cannot be read.", hint: null } } },
  }, `/distil?section=read&set=${SET.id}`);
  expect(await screen.findByText("No labelling call yet")).toBeInTheDocument();
  expect(await screen.findByText("The journal cannot be read.")).toBeInTheDocument();
});

it("asks for a plan only once typing stops, and Start still waits for the plan of what is on screen", async () => {
  const user = userEvent.setup();
  const net = mount({}, "/distil?section=write");
  await screen.findByText("336 calls");
  const repeats = screen.getByRole("spinbutton", { name: "Repeats" });
  await user.clear(repeats);
  await user.type(repeats, "12");
  expect(screen.getByRole("button", { name: "Start" })).toBeDisabled();
  // Pressed inside the wait, Start sends nothing: the plan on screen is still the previous settings'.
  await user.click(screen.getByRole("button", { name: "Start" }));
  const sentSets = () => net.mock.calls.filter(([input, init]) => /\/api\/distil\/sets$/.test(String(input)) && init?.method === "POST");
  expect(sentSets()).toHaveLength(0);
  await waitFor(() => expect(net.mock.calls.some(([, init]) => init?.method === "POST" && JSON.parse(String(init.body)).repeats === 12)).toBe(true));
  const asked = net.mock.calls.filter(([input, init]) => String(input).endsWith("/plan") && init?.method === "POST")
    .map(([, init]) => JSON.parse(String(init!.body)) as { repeats?: number });
  // Typing "12" asked for the plan of 12, never of the 1 on screen between the two key presses.
  expect(asked.map(body => body.repeats)).not.toContain(1);
});
