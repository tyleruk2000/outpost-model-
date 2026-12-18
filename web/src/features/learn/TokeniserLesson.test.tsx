import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch, type Route } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { LearningPath } from "./LearningPath";

const endpoint = "POST /api/tokenisers/lesson";
const lessonUrl = "/learn?lesson=text-and-tokenisation";
const corpusWithoutMerges = {
  source_occurrences: [{ group_index: 0, char_start: 0, char_end: 3, byte_start: 0, byte_end: 3 }],
  final_chunks: [{ ids: [97, 98, 99], occurrences: 1 }],
  rounds: [{ chunks: [{ ids: [97, 98, 99], occurrences: 1 }], pairs: [
    { left: 97, right: 98, count: 1 }, { left: 98, right: 99, count: 1 },
  ], replacements: 0 }],
  merges: [], outcome: "no_repeated_pair", encoding: null,
  vocabulary: { char: ["�", "a", "b", "c"].map((text, id) => ({ id, text })), bpe: ["a", "b", "c"].map((text, id) => ({ id: 97 + id, text })) },
};

const a = { id: 97, text: "a" };
const aa = { id: 256, text: "aa" };
const aaa = { id: 257, text: "aaa" };
const space = { id: 32, text: " " };
const groups = (first: number[], second: number[]) => [
  { ids: first, occurrences: 1 }, { ids: second, occurrences: 1 },
];
const pair = (left: number, right: number, count: number) => ({ left, right, count });
const overlapFit = {
  source_occurrences: [
    { group_index: 0, char_start: 0, char_end: 3, byte_start: 0, byte_end: 3 },
    { group_index: 1, char_start: 3, char_end: 7, byte_start: 3, byte_end: 7 },
  ],
  final_chunks: groups([257], [32, 257]),
  merges: [
    { index: 0, left: a, right: a, new: aa, count: 4 },
    { index: 1, left: aa, right: a, new: aaa, count: 2 },
  ],
  rounds: [
    { chunks: groups([97, 97, 97], [32, 97, 97, 97]), pairs: [pair(97, 97, 4), pair(32, 97, 1)], replacements: 2 },
    { chunks: groups([256, 97], [32, 256, 97]), pairs: [pair(256, 97, 2), pair(32, 256, 1)], replacements: 2 },
    { chunks: groups([257], [32, 257]), pairs: [pair(32, 257, 1)], replacements: 0 },
  ],
  outcome: "no_repeated_pair",
  vocabulary: { char: [{ id: 0, text: "�" }, { id: 1, text: " " }, { id: 2, text: "a" }], bpe: [space, a, aa, aaa] },
  encoding: null,
};

it("links a lower-ranked pair to its exact practice bytes and replays measured fitting frames", async () => {
  const user = userEvent.setup();
  let finishRefit: ((route: Route) => void) | undefined;
  const network = fakeFetch({ [endpoint]: ({ body } = {}) => {
    const input = JSON.parse(String(body));
    if (input.corpus === "abc") return new Promise<Route>(resolve => { finishRefit = resolve; });
    expect(input).toEqual({ corpus: "aaa aaa" });
    return { body: overlapFit };
  } });
  renderWithApp(<LearningPath />, { path: lessonUrl });
  const panel = within(screen.getByRole("region", { name: "Build two tokenisers" }));
  await user.clear(panel.getByRole("textbox", { name: "Practice text" }));
  await user.type(panel.getByRole("textbox", { name: "Practice text" }), "aaa aaa");
  expect(screen.getAllByText("Practise this workflow in Terminal")).toHaveLength(1);
  expectEveryControlExplained();
  await user.click(panel.getByRole("button", { name: "Run lesson" }));

  const slider = await panel.findByRole("slider", { name: "Fitting step" });
  expectEveryControlExplained();
  expect(slider).toHaveAttribute("aria-valuemax", "2");
  expect(panel.getByRole("button", { name: /IDs 97 and 97/ })).toHaveAttribute("aria-pressed", "true");
  await user.click(panel.getByRole("button", { name: /IDs 32 and 97/ }));
  expect(panel.getByText(/This pair was counted but not made into a rule at this step/)).toBeVisible();
  expect(panel.getByRole("list", { name: "Exact pair byte ranges" })).toHaveTextContent("[3, 5)");
  await user.click(panel.getByRole("button", { name: "See the winning pair join" }));
  expect(panel.getByRole("button", { name: /IDs 97 and 97/ })).toHaveAttribute("aria-pressed", "true");
  expect(panel.getByRole("region", { name: "Before and after the winning join" })).toHaveTextContent("ID 256");
  await user.click(panel.getByRole("button", { name: /IDs 32 and 97/ }));
  await user.click(panel.getByRole("button", { name: "Back" }));
  await user.click(panel.getByRole("button", { name: "See the winning pair join" }));
  expect(panel.getByRole("button", { name: /IDs 97 and 97/ })).toHaveAttribute("aria-pressed", "true");
  await user.click(panel.getByRole("button", { name: "Back" }));
  const chart = panel.getByRole("img", { name: "Pieces in the practice text" });
  expect(chart).toHaveAccessibleDescription("Step 0: 7. Step 1: 5. Step 2: 3.");
  expect(panel.getByRole("img", { name: "Byte-pair vocabulary entries" }))
    .toHaveAccessibleDescription("Step 0: 256. Step 1: 257. Step 2: 258.");
  await user.click(panel.getByRole("button", { name: "Next fitting step" }));
  expect(slider).toHaveValue("1");
  expect(panel.getByRole("region", { name: "Before and after the winning join" })).toHaveTextContent("ID 257");
  await user.click(panel.getByRole("button", { name: "Next fitting step" }));
  expect(slider).toHaveValue("2");
  expect(panel.getByRole("button", { name: "Next fitting step" })).toBeDisabled();

  await user.clear(panel.getByRole("textbox", { name: "Practice text" }));
  await user.type(panel.getByRole("textbox", { name: "Practice text" }), "abc");
  expect(panel.getByText(/The recording still shows the previous practice text/)).toBeVisible();
  expect(slider).toHaveValue("2");
  expect(network).toHaveBeenCalledTimes(1);
  await user.click(panel.getByRole("button", { name: "Step 0, 7 pieces in the practice text" }));
  await user.click(panel.getByRole("button", { name: "Fit edited practice text" }));
  expect(await panel.findByText(/Fitting both tokenisers/)).toBeVisible();
  await user.click(panel.getByRole("button", { name: "Next fitting step" }));
  expect(slider).toHaveValue("1");
  finishRefit!({ body: corpusWithoutMerges });
  expect(await panel.findByText(/No pair occurs twice/)).toBeVisible();
  expect(panel.getByRole("slider", { name: "Fitting step" })).toHaveValue("0");
  expect(panel.getByRole("heading", { name: "Count neighbouring pairs" })).toHaveFocus();
  expect(network).toHaveBeenCalledTimes(2);
});

it("keeps the recorded rules for new input and distinguishes its bytes from Character ID 0", async () => {
  const user = userEvent.setup();
  const encoding = {
    bpe: { tokens: [aa, aa, ...[240, 159, 153, 130].map(id => ({ id, text: "�" }))], rules: [[0], [0], [], [], [], []], decoded: "aaaa🙂" },
    char: { tokens: [...Array(4).fill(overlapFit.vocabulary.char[2]), overlapFit.vocabulary.char[0]],
      unknown: [4], decoded: "aaaa�" },
  };
  fakeFetch({ [endpoint]: ({ body } = {}) => {
    const input = JSON.parse(String(body));
    expect(input.corpus).toBe("aaa aaa");
    if (input.text) expect(input.text).toBe("aaaa🙂");
    return { body: { ...overlapFit, encoding: input.text ? encoding : null } };
  } });
  renderWithApp(<LearningPath />, { path: lessonUrl });
  const panel = within(screen.getByRole("region", { name: "Build two tokenisers" }));
  await user.clear(panel.getByRole("textbox", { name: "Practice text" }));
  await user.type(panel.getByRole("textbox", { name: "Practice text" }), "aaa aaa");
  await user.click(panel.getByRole("button", { name: "Run lesson" }));
  await user.click(await panel.findByRole("button", { name: "Next fitting step" }));
  await user.click(panel.getByRole("button", { name: "Next fitting step" }));
  await user.click(panel.getByRole("button", { name: "See the vocabulary" }));
  expect(panel.getByRole("listbox", { name: "Character vocabulary" })).toBeVisible();
  expect(panel.getByRole("listbox", { name: "Final pieces in the selected practice group" })).toBeVisible();
  expectEveryControlExplained();
  await user.click(panel.getByRole("button", { name: "Try new text" }));
  expect(panel.getByRole("region", { name: "Rules from practice text" })).toHaveTextContent("256 + 0 = 256");
  const prompt = panel.getByRole("textbox", { name: "New text" });
  expectEveryControlExplained();
  await user.clear(prompt);
  await user.type(prompt, "aaaa🙂");
  await user.click(panel.getByRole("button", { name: "Encode both ways" }));

  const bpe = within(await panel.findByRole("listbox", { name: "Byte-pair tokens" }));
  expect(panel.getByRole("listbox", { name: "Character tokens" })).toBeVisible();
  expectEveryControlExplained();
  await user.click(bpe.getAllByRole("option")[1]!);
  expect(panel.getByRole("region", { name: "Selected piece ancestry" })).toHaveTextContent("Bytes [2, 4)");
  const char = within(panel.getByRole("listbox", { name: "Character tokens" }));
  await user.click(char.getByRole("option", { name: /unknown token/ }));
  expect(panel.getByText(/decoding cannot recover which character it was/)).toBeVisible();
  await user.click(panel.getByText("See the character as numbers"));
  expect(panel.getByText("U+1F642")).toBeVisible();
  expect(panel.getByText("11110000")).toBeVisible();
});

it("waits for explicit action, validates edited text, and shows a fit with no repeated pair", async () => {
  const user = userEvent.setup();
  const network = fakeFetch({ [endpoint]: ({ body } = {}) => {
    expect(JSON.parse(String(body))).toEqual({ corpus: "abc" });
    return { body: corpusWithoutMerges };
  } });
  renderWithApp(<LearningPath />, { path: lessonUrl });
  const panel = screen.getByRole("region", { name: "Build two tokenisers" });
  const input = within(panel).getByRole("textbox", { name: "Practice text" });

  expect(network).not.toHaveBeenCalled();
  await user.clear(input);
  expect(within(panel).getByText("Add some practice text to start.")).toBeVisible();
  const run = within(panel).getByRole("button", { name: "Run lesson" });
  expect(run).toBeDisabled();
  await user.type(input, "abc");
  expect(network).not.toHaveBeenCalled();
  await user.click(run);

  expect(await within(panel).findByText(/No pair occurs twice/)).toBeVisible();
  expect(within(panel).queryByRole("button", { name: "See the winning pair join" })).not.toBeInTheDocument();
  const steps = within(within(panel).getByRole("list", { name: "Steps in this experiment" }));
  expect(steps.getByRole("button", { name: "Merge" })).toBeDisabled();
  expect(steps.getByRole("button", { name: "Decode" })).toBeDisabled();
  await user.click(steps.getByRole("button", { name: "Vocabulary" }));
  expect(within(panel).getByRole("heading", { name: "Read the vocabulary" })).toHaveFocus();
});

it("announces fitting and retries a failed request on the same edited text", async () => {
  const user = userEvent.setup();
  let settle: ((value: Route) => void) | undefined;
  let requests = 0;
  fakeFetch({ [endpoint]: ({ body } = {}) => {
    expect(JSON.parse(String(body))).toEqual({ corpus: "abc" });
    if (++requests === 1) return new Promise<Route>(resolve => { settle = resolve; });
    return { body: corpusWithoutMerges };
  } });
  renderWithApp(<LearningPath />, { path: lessonUrl });
  const panel = screen.getByRole("region", { name: "Build two tokenisers" });
  const input = within(panel).getByRole("textbox", { name: "Practice text" });
  await user.clear(input);
  await user.type(input, "abc");
  await user.click(within(panel).getByRole("button", { name: "Run lesson" }));
  expect(within(panel).getByRole("status")).toHaveTextContent("Fitting both tokenisers");
  settle!({ status: 503, body: { error: { code: "down", message: "Try later" } } });
  expect(await within(panel).findByRole("alert")).toHaveTextContent("Try later");
  await user.click(within(panel).getByRole("button", { name: "Try again" }));
  expect(await within(panel).findByRole("heading", { name: "Count neighbouring pairs" })).toHaveFocus();
});

it("keeps typed practice text when the accent and emoji example replaces it", async () => {
  const user = userEvent.setup();
  fakeFetch({ [endpoint]: () => ({ body: corpusWithoutMerges }) });
  renderWithApp(<LearningPath />, { path: lessonUrl });
  const box = await screen.findByRole("textbox", { name: "Practice text" });
  await user.clear(box);
  await user.type(box, "my own words");
  await user.click(screen.getByRole("button", { name: "Use an accent and emoji example" }));
  expect((box as HTMLTextAreaElement).value).toMatch(/^caf.+🙂\ncaf.+🙂\ncaf.+🙂$/u);
  expect(screen.getByText(/Your previous practice text is kept on this page/)).toBeVisible();
  await user.click(screen.getByRole("button", { name: "Bring back the previous text" }));
  expect(box).toHaveValue("my own words");
  expect(screen.queryByRole("button", { name: "Bring back the previous text" })).toBeNull();
  expectEveryControlExplained();
});

it("keeps an edited example too when the previous text is brought back, so neither is lost", async () => {
  const user = userEvent.setup();
  fakeFetch({ [endpoint]: () => ({ body: corpusWithoutMerges }) });
  renderWithApp(<LearningPath />, { path: lessonUrl });
  const box = await screen.findByRole("textbox", { name: "Practice text" });
  await user.clear(box);
  await user.type(box, "my own words");
  await user.click(screen.getByRole("button", { name: "Use an accent and emoji example" }));
  await user.type(box, " plus mine");
  const edited = (box as HTMLTextAreaElement).value;
  await user.click(screen.getByRole("button", { name: "Bring back the previous text" }));
  expect(box).toHaveValue("my own words");
  // The edited example is set aside in its turn, so pressing again swaps back.
  await user.click(screen.getByRole("button", { name: "Bring back the previous text" }));
  expect(box).toHaveValue(edited);
});

afterEach(() => { vi.restoreAllMocks(); });

it.each([[390, 269, true], [269, 269, false]])("says the join diagram scrolls sideways only when it is wider than its frame (%i in %i)",
  async (scrollWidth, clientWidth, cue) => {
    vi.spyOn(HTMLElement.prototype, "scrollWidth", "get").mockReturnValue(scrollWidth);
    vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(clientWidth);
    const user = userEvent.setup();
    fakeFetch({ [endpoint]: { body: overlapFit } });
    renderWithApp(<LearningPath />, { path: lessonUrl });
    const panel = within(screen.getByRole("region", { name: "Build two tokenisers" }));
    await user.clear(panel.getByRole("textbox", { name: "Practice text" }));
    await user.type(panel.getByRole("textbox", { name: "Practice text" }), "aaa aaa");
    await user.click(panel.getByRole("button", { name: "Run lesson" }));
    await user.click(await panel.findByRole("button", { name: "See the winning pair join" }));
    const join = within(panel.getByRole("region", { name: "Before and after the winning join" }));
    const hint = join.queryByText(/wider than this screen/);
    if (cue) expect(hint).toHaveTextContent("The diagram is wider than this screen: scroll it sideways, or tab to it and use the arrow keys, to see all 3 pieces before the join.");
    else expect(hint).toBeNull();
  });
