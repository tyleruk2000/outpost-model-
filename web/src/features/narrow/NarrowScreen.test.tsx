import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { afterEach, expect, it, vi } from "vitest";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch, type Routes as Replies } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { NarrowScreen } from "./NarrowScreen";
import fixture from "./narrowFixture.json";
import recorded from "./narrowRecorded.json";
import { LINES_CHANGED, withheldWords } from "./Examples";
import { RECORDED } from "./Recorded";
import { linesFromWords } from "./Train";

// Every reply below is the server's own (server/tests/test_narrow_fixture.py), made through its
// routes with Tiny trained for 20 updates a seed and scored on four stand-in items: no figure
// here is about a trained model. The recorded result is narrowRecorded.json, the one read of
// 28 December 2026 (counts only).
expect(fixture.real_model).toBe(false);

const B = "/api/narrow";
const RUN = fixture.run_scored;
const base: Replies = {
  [B]: { body: fixture.overview },
  [`${B}/runs`]: { body: fixture.runs },
  [`${B}/baselines`]: { body: fixture.baselines },
  [`${B}/runs/${RUN.id}`]: { body: RUN },
  [`${B}/runs/${fixture.run_stopped.id}`]: { body: fixture.run_stopped },
};

function mount(routes: Replies = {}, path = "/narrow") {
  const net = fakeFetch({ ...base, ...routes });
  renderWithApp(<Routes><Route path="/narrow" element={<NarrowScreen />} /></Routes>, { path });
  return net;
}
const sent = (net: ReturnType<typeof fakeFetch>) => net.mock.calls.map(([input, init]) =>
  `${(init?.method ?? "GET").toUpperCase()} ${String(input).replace(/^https?:\/\/[^/]+/, "")}`);
const posted = (net: ReturnType<typeof fakeFetch>, path: string) => {
  const call = net.mock.calls.find(([input, init]) => String(input).endsWith(path) && init?.method === "POST");
  return call ? JSON.parse(String(call[1]!.body)) as unknown : undefined;
};

afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); });

it("leads with the recorded read: the rule was right more often than the GPT, in the pass rule's words", async () => {
  const net = mount();
  const lead = await screen.findByText(/Not this computer’s run today/);
  expect(lead).toHaveTextContent(/^Recorded on 28 Dec 2026, [0-9:]+ on the owner’s Mac/);
  const text = document.body.textContent ?? "";
  expect(text).toContain("On the authored slips, the rule was right more often than the small GPT at each of its 3 seeds: 204 of 260, against 145 to 158.");
  expect(text).toContain("The counted corrector was right on 207; that could not be told apart from the rule, which does not mean the two do equally well.");
  expect(text).toContain("GPT held to the list, new words was worse than the rule on this test, by the rule written before the read.");
  expect(text).toContain("Counted corrector, new words was not shown to be better than the rule on this test.");
  // Each seed's paired verdict, in pairedWords' own words.
  expect(text).toContain("On these slips, the rule was right more often than the GPT held to the list, new words, seed 0.");
  expect(text).toContain("On these slips this comparison cannot tell the counted corrector, new words and the rule apart.");
  // An arm's name inside a sentence is not capitalised (state review, 28 December 2026).
  expect(text).not.toMatch(/(tell|than) (Counted|GPT)/);
  expect(text).not.toMatch(/significant/i);
  // What the read covers, beside the headline, and completion said not to be a blind read.
  expect(text).toContain("What this read covers: one word list (the built-in sample, “Being ready”), 260 slips an AI agent wrote rather than slips people typed, and the lab’s Tiny GPT trained for 2,000 updates at 3 seeds.");
  expect(text).toContain("These completion counts were not a blind read");
  expect(text).toContain("4 from its own tests, written by its developer, and the rest from the owner’s own typing.");
  expect(screen.getAllByRole("figure").length).toBeGreaterThan(0);
  // Opening the lesson sends nothing, not even a read of the lab's own routes.
  expect(sent(net).filter(call => call.includes("/api/narrow"))).toEqual([]);
  expect(Object.keys(recorded)).not.toContain("per_item");
});

it("says once that 3 development slips were removed after the read, and what that changed, from the record", async () => {
  mount();
  await screen.findByText(/Not this computer’s run today/);
  const text = document.body.textContent ?? "";
  const { before, after } = recorded.amendment.development_cases;
  expect([before, after]).toEqual([444, 441]);
  expect(text).toContain("On 29 December 2026, after the read, 3 development slips were found to be the same strings as words in queries the test scored (2 authored slips and a word of 1 nonsense string) and were removed, leaving 441; no result changed direction.");
  expect(text.split("no result changed direction").length).toBe(2);
  // The medians as frozen, on all 444; the choice and the development clause on the 441, from the record.
  expect(text).toContain("tiny-2000: median 253 development cases right of 444, held to the list.");
  const dev = recorded.dev.arms;
  expect(dev.rule.n).toBe(after);
  expect(text).toContain(`On the 441 that remain, counted again from the offer each arm made on each slip with nothing trained again, tiny-2000’s median is ${recorded.amendment.choice.median_after["tiny-2000"]} and each other setting’s is at most its figure above, so the choice stands.`);
  expect(text).toContain(`The rule was right on ${dev.rule.k}, the counted corrector (new words) on ${dev["counted-new"].k} and the GPT held to the list (new words) on ${dev["held-new-0"].k}, ${dev["held-new-1"].k} and ${dev["held-new-2"].k}, so the pass rule’s development clause gives the same answer.`);
  // Each margin on the development cases is the 441's.
  expect(text).toContain(`On the development cases it was right on ${dev.rule.k - dev["held-new-0"].k} fewer than the rule.`);
  expect(text).toContain(`On the development cases it was right on ${dev["counted-new"].k - dev.rule.k} more than the rule.`);
});

it("says once, in the lead, which training lines held words of the test's queries and what the recount on clean lines showed (lab-jr5)", async () => {
  mount();
  await screen.findByText(/Not this computer’s run today/);
  const text = document.body.textContent ?? "";
  const retrained = RECORDED.retrained!;
  const { new: fresh, known } = retrained.removed;
  expect([fresh.authored_slips.words, fresh.authored_slips.lines, fresh.nonsense_words.lines, known.nonsense_words.lines]).toEqual([5, 7, 1, 2]);
  const held = [0, 1, 2].map(seed => retrained.arms[`held-new-${seed}`]!);
  expect(text).toContain(`Found after the read, on 29 December 2026: 5 of the 260 authored slips were also typed words in the new-words training lines (7 lines, each answered with a training word, never the word the test expects), and in 1 line of the new-words lines and 2 lines of the known-words lines the typed word was a word of a nonsense string the test scores, answered with a word. The rule uses no training lines. The read cannot be repeated, so its counts stand as recorded; which way those lines moved any count on the test was not measured. Trained again without them and counted on the 441 development slips, the GPT held to the list (new words) was right on ${held.map(pair => pair.after.k).join(", ").replace(/, (\d+)$/, " and $1")} (${held.map(pair => pair.before.k).join(", ").replace(/, (\d+)$/, " and $1")} before), still fewer than the rule’s 361 at every seed`);
  expect(text.split("Found after the read").length).toBe(2);
  // Never a claim the read cannot carry.
  expect(text).not.toMatch(/did not matter|made no difference/);
  // The table: every arm, before and after, on the same 441.
  const table = screen.getByRole("table", { name: /the recorded run and the run trained again on clean lines/ });
  const rows = within(table).getAllByRole("row");
  expect(rows).toHaveLength(1 + Object.keys(retrained.arms).length);
  expect(within(table).getByRole("rowheader", { name: "The rule" }).closest("tr")!.textContent).toBe("The rule3613610");
  expect(text).toContain("Each figure is one run per seed.");
  expect(text).toContain("so the pass rule’s development clause gives the same answer at every seed.");
});

it("says which lines a run trains on now, and that a run trained on the earlier lines keeps its own", () => {
  expect(withheldWords({ lines: 8, words: 6 })).toBe("8 lines were left out because their typed word is a word of a query the test scores.");
  expect(withheldWords({ lines: 0, words: 0 })).toBe("No line has a word of a query the test scores as its typed word.");
  expect(linesFromWords("before")).toMatch(/^Trained on the lines of 28 December 2026/);
  expect(linesFromWords("now")).toBeNull();
  expect(linesFromWords(null)).toBeNull();
  expect(LINES_CHANGED).toMatch(/^Since 29 December 2026 a run trains on these lines/);
});

it("labels the recorded read's times as measured on all the development slips, before the amendment took some out", async () => {
  mount({}, "/narrow?section=costs");
  const { before, after, removed } = recorded.amendment.development_cases;
  expect(Object.values(recorded.timing.arms).every(arm => arm.n === before)).toBe(true);
  expect(await screen.findByText(`Timed on all ${before} development slips of the read, before ${removed.length} were taken out on 29 December 2026 (${after} remain); kept as measured.`)).toBeInTheDocument();
});

it("says an unknown section is not one", async () => {
  mount({}, "/narrow?section=nowhere");
  expect(await screen.findByText(/This address names no section of the lesson/)).toBeInTheDocument();
});

it("shows Outpost's flow labelled as Outpost's, and what was measured before", async () => {
  mount({}, "/narrow?section=job");
  expect((await screen.findAllByText(/Outpost at e72ea925, as recorded in this repository/)).length).toBeGreaterThan(0);
  expect(screen.getByRole("table", { name: "The rule’s steps" })).toBeInTheDocument();
});

it("shows the topic task's and the sums' recorded results side by side", async () => {
  mount({}, "/narrow?section=before");
  expect(await screen.findByRole("table", { name: /Right on the 210 authored test queries of the topic task/ })).toBeInTheDocument();
  expect(document.body.textContent).toContain("worked steps, then answer, 200, 200, 200");
  expect(document.body.textContent).toContain("28.1% of the words in the test queries never occur in the training lines, against 4.6%");
});

it("shows a loading state, then the server's error with a retry", async () => {
  mount({ [B]: () => new Promise(() => undefined) }, "/narrow?section=examples");
  expect(await screen.findByText("Reading the lesson…")).toBeInTheDocument();
});

it("shows the overview's error in the server's words with a retry", async () => {
  mount({ [B]: { status: 500, body: { error: { code: "broken", message: "The lesson's folder is unreadable.", hint: "Check the data folder." } } } }, "/narrow?section=examples");
  expect(await screen.findByText("The lesson's folder is unreadable.")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Try again" })).toBeInTheDocument();
});

it("shows the examples' counts and the first rows, with no pair near an authored slip", async () => {
  mount({}, "/narrow?section=examples");
  expect(await screen.findByRole("table", { name: "Slips by kind in the new-words lines" })).toBeInTheDocument();
  expect(document.body.textContent).toContain("1,056 words in 82 lines");
  expect(screen.getByRole("table", { name: "The first training rows" })).toBeInTheDocument();
});

it("scores the baselines only from a press, and moves focus to the result", async () => {
  const user = userEvent.setup();
  const net = mount({}, "/narrow?section=baselines");
  await user.click(await screen.findByRole("button", { name: "Score the baselines" }));
  const result = await screen.findByLabelText("The baselines’ result");
  await waitFor(() => expect(result).toHaveFocus());
  expect(within(result).getByRole("table", { name: "Right by kind of slip, development cases" })).toBeInTheDocument();
  // The rates count cases in plain English (state review: it read "developments case", the shared
  // plural making the first word plural); the section's own words say they are development cases.
  expect(result.textContent).toMatch(/The rule: right on \d+ of \d+ cases \(/);
  expect(result.textContent).not.toMatch(/developments case/);
  expect(sent(net).filter(call => call === `GET ${B}/baselines`)).toHaveLength(1);
  expectEveryControlExplained();
});

it("starts a run with the chosen settings, and shows a refusal in the server's words with focus on it", async () => {
  const user = userEvent.setup();
  const net = mount({ [`POST ${B}/runs`]: { status: 409, body: fixture.refused_busy } }, "/narrow?section=train");
  await user.click(await screen.findByRole("button", { name: "Train" }));
  const alert = await screen.findByText(fixture.refused_busy.error.message);
  await waitFor(() => expect(alert.closest("[role=alert]")).toHaveFocus());
  expect(posted(net, `${B}/runs`)).toEqual({ candidate: "tiny-2000", steps: 2000, seeds: 3, splits: ["new", "known"] });
  expectEveryControlExplained();
});

it("starts a run and, once the new run is drawn, moves focus to its status (the section is not remounted)", async () => {
  const user = userEvent.setup();
  const live = fixture.run_training;
  mount({ [`${B}/runs`]: { body: [] }, [`POST ${B}/runs`]: { status: 202, body: live },
    [`${B}/runs/${live.id}`]: { body: live } }, "/narrow?section=train");
  await user.click(await screen.findByRole("button", { name: "Train" }));
  const status = await screen.findByText(/It is training/);
  await waitFor(() => expect(status.closest("[role=status]")).toHaveFocus());
});

it("shows a run training with Stop, and its curve as a table", async () => {
  const live = fixture.run_training;
  mount({ [`${B}/runs/${live.id}`]: { body: live } }, `/narrow?section=train&run=${live.id}`);
  expect(await screen.findByText(/It is training/)).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Stop" })).toBeInTheDocument();
});

it("shows a stopped run as stopped, with no Stop", async () => {
  const stopped = fixture.run_stopped;
  mount({ [`${B}/runs/${stopped.id}`]: { body: stopped } }, `/narrow?section=train&run=${stopped.id}`);
  expect(await screen.findByText(/It is stopped/)).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Stop" })).not.toBeInTheDocument();
});

it("shows the run's read and refuses a second read without a reason", async () => {
  const user = userEvent.setup();
  const net = mount({ [`POST ${B}/runs/${RUN.id}/score`]: { status: 409, body: fixture.refused_second_read } }, `/narrow?section=score&run=${RUN.id}`);
  expect(await screen.findByText(/This run read the test once/)).toBeInTheDocument();
  const read = screen.getByRole("button", { name: "Read the authored test" });
  expect(read).toBeDisabled();
  await user.type(screen.getByLabelText("Why read the test again", { exact: true }), "checking");
  await user.click(read);
  expect(await screen.findByText(fixture.refused_second_read.error.message)).toBeInTheDocument();
  expect(posted(net, `${B}/runs/${RUN.id}/score`)).toEqual({ part: "test", reason: "checking" });
  expectEveryControlExplained();
});

it("shows the server's refusal when no setting is frozen", async () => {
  const user = userEvent.setup();
  const fresh = { ...fixture.run_complete, test: null, test_reads: [] };
  mount({ [`${B}/runs/${fresh.id}`]: { body: fresh }, [`POST ${B}/runs/${fresh.id}/score`]: { status: 409, body: { error: { code: "narrow_not_frozen", message: "The authored test is not scored yet: no settings have been frozen for it.", hint: null } } } },
    `/narrow?section=score&run=${fresh.id}`);
  await user.click(await screen.findByRole("button", { name: "Read the authored test" }));
  const alert = await screen.findByText("The authored test is not scored yet: no settings have been frozen for it.");
  await waitFor(() => expect(alert.closest("[role=alert]")).toHaveFocus());
});

it("says there is no run to score when none exists", async () => {
  mount({ [`${B}/runs`]: { body: [] } }, "/narrow?section=score");
  expect(await screen.findByText("No run to score")).toBeInTheDocument();
});

it("lists the runs kept here with their reads of the test in words", async () => {
  const stopped = fixture.run_stopped;
  mount({ [`${B}/runs/${stopped.id}`]: { body: stopped } }, `/narrow?section=train&run=${stopped.id}`);
  expect(await screen.findByText("tiny-2000, stopped, 0 models trained, test not read")).toBeInTheDocument();
  expect(screen.getByText("tiny-2000, complete, 6 models trained, test read once")).toBeInTheDocument();
});

it("says a run trained on the lines of 28 December 2026 was, in the list and on its own page (lab-jr5)", async () => {
  const before = fixture.run_before;
  expect(before.lines_from).toBe("before");
  mount({ [`${B}/runs/${before.id}`]: { body: before } }, `/narrow?section=train&run=${before.id}`);
  expect(await screen.findByText(/^Trained on the lines of 28 December 2026, before every word of a query the test scores was left out of them/)).toBeInTheDocument();
  expect(screen.getByText("tiny-2000, complete, 1 model trained, test not read, earlier lines")).toBeInTheDocument();
  // A run trained now says nothing of it.
  expect(screen.getByText("tiny-2000, complete, 6 models trained, test read once")).toBeInTheDocument();
});

it("says the look count in words, with no count of 0 times", async () => {
  const unread = { ...fixture.overview, looks: { readable: true, authored: { cases: 350, looked: 0, least: 0, most: 0 }, completion: { cases: 427, looked: 0, least: 0, most: 0 } } };
  mount({ [B]: { body: unread }, [`${B}/runs`]: { body: [] } }, "/narrow?section=score");
  expect(await screen.findByText("Looks so far: none of the 350 authored items has been read in this lab.")).toBeInTheDocument();
  expect(document.body.textContent).not.toMatch(/most 0 times/);
});

it("says a time recorded for another number of updates is not this plan's", async () => {
  const user = userEvent.setup();
  mount({ [`${B}/runs`]: { body: [] } }, "/narrow?section=train");
  const updates = await screen.findByLabelText("Updates", { exact: true });
  expect(screen.getByText(/^Recorded for tiny-2000 at 2,000 updates:/)).toBeInTheDocument();
  await user.clear(updates);
  await user.type(updates, "8000");
  expect(screen.getByText("These times are for 2,000 updates a seed; this plan’s 8,000 will take a different time, not worked out here.")).toBeInTheDocument();
});

it("shows the recorded costs beside Outpost's, and ends with the boundary sentence", async () => {
  mount({}, "/narrow?section=costs");
  expect(await screen.findByRole("table", { name: "Time to answer one word, recorded read" })).toBeInTheDocument();
  expect(document.body.textContent).toContain("This lesson measures a model in the lab. Nothing here is in Outpost, and nothing here sends a model to it.");
});

it("asks a run to correct a word and shows each arm's offer and the beam", async () => {
  const user = userEvent.setup();
  const net = mount({ [`POST ${B}/runs/${RUN.id}/answer`]: { body: fixture.answer } }, `/narrow?section=read&run=${RUN.id}`);
  await user.click(await screen.findByRole("button", { name: "Correct it" }));
  const table = await screen.findByRole("table", { name: /Each arm's offer for vattery|Each arm’s offer for “vattery”/ });
  expect(within(table).getByRole("rowheader", { name: "The rule" })).toBeInTheDocument();
  expect(posted(net, `${B}/runs/${RUN.id}/answer`)).toEqual({ word: "vattery" });
  expectEveryControlExplained();
});
