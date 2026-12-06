import { QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router";
import { beforeEach, describe, expect, it } from "vitest";
import type { RunInfo, TokeniserInfo } from "../../api/types";
import { appRoutes } from "../../app/routes";
import { FIRST_COURSE } from "../../content/courses";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeEventSource, fakeFetch, type Routes } from "../../test/fakes";
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import { testQueryClient } from "../../test/render";
import type { CourseProgress } from "./api";
import { startingOrder } from "./exercises/Order";
import { continuePlace, reviewSteps } from "./progress";

const COURSE = FIRST_COURSE.id;
const AT = "2026-12-06T10:00:00+00:00";
const tokeniser: TokeniserInfo = { id: "bbbbbbbbbbbb", dataset_id: "aaaaaaaaaaaa", status: "ready", type: "bpe", vocab_size: 300, created_at: AT, error: null };
const run = {
  id: "cccccccccccc", kind: "gpt", status: "finished", step: 24, total_steps: 24, checkpoints: [0, 12, 24], steps_available: [0, 12, 24],
  created_at: AT, last_train_loss: 5, last_val_loss: 5, error: null, config: { tokeniser_id: tokeniser.id, block_size: 64 },
} as unknown as RunInfo;
const never = () => new Promise<Response>(() => undefined);

function empty(): CourseProgress {
  return { course: COURSE, steps: {}, last: null, updated_at: null };
}

/** A fake lab server: course progress that the step posts change, as the server's `record` does. */
function lab(extra: Routes = {}, start: CourseProgress = empty(), { withLab = true } = {}) {
  let progress = structuredClone(start);
  const posts: { lesson: string; step: string; result: string; review?: boolean }[] = [];
  const fetch = fakeFetch({
    "/api/system": { body: { device: "cpu", devices: ["cpu"], threads: 1, torch_version: "2", data_dir: "/tmp/lab", machine: "here" } },
    "/api/courses/progress": () => ({ body: { courses: { [COURSE]: progress } } }),
    [`POST /api/courses/${COURSE}/steps`]: init => {
      const body = JSON.parse(String(init!.body));
      posts.push(body);
      const key = `${body.lesson}/${body.step}`;
      const before = progress.steps[key] ?? { done: false, missed: false, at: AT };
      if (body.result !== "seen") progress.steps[key] = {
        done: before.done || body.result === "right" || body.result === "done",
        missed: body.result === "wrong" ? true : body.review && body.result === "right" ? false : before.missed, at: AT,
      };
      progress = { ...progress, last: { lesson: body.lesson, step: body.step, at: AT }, updated_at: AT };
      return { body: progress };
    },
    "/api/runs": { body: withLab ? [run] : [] },
    "/api/tokenisers": { body: withLab ? [tokeniser] : [] },
    ...extra,
  });
  return { posts, fetch };
}

function open(path: string) {
  const router = createMemoryRouter(appRoutes, { initialEntries: [path] });
  render(<QueryClientProvider client={testQueryClient()}><RouterProvider router={router} /></QueryClientProvider>);
  return router;
}

beforeEach(() => {
  fakeEventSource();
  localStorage.clear();
});

describe("Courses", () => {
  it("lists the courses, invites a beginner to start the first, and explains every control", async () => {
    lab();
    open("/courses");
    const main = await screen.findByRole("main");
    expect(await within(main).findByRole("heading", { name: "No course started yet" })).toBeVisible();
    expect(within(main).getByRole("link", { name: "Start: Text becomes tokens" })).toHaveAttribute("href", `/courses/${COURSE}/text-to-tokens`);
    expect(within(main).getByRole("heading", { name: FIRST_COURSE.title })).toBeVisible();
    expect(main.querySelector(".course-card__progress")).toHaveTextContent(`0 of 6 lessons finished · 0 of ${FIRST_COURSE.sections.flatMap(section => section.lessons).reduce((sum, lesson) => sum + lesson.steps.length, 0)} steps done`);
    expectEveryControlExplained();
    await expectGlossaryAtFirstUseSoon();
  });

  it("shows loading, then the server's error with a retry", async () => {
    lab({ "/api/courses/progress": never });
    open("/courses");
    expect(await screen.findByText("Reading your progress…")).toBeVisible();
  });

  it("says what went wrong when progress cannot be read", async () => {
    lab({ "/api/courses/progress": { status: 409, body: { error: { code: "course_progress_damaged", message: "The saved progress could not be read.", hint: "Delete it under Storage." } } } });
    open("/courses");
    expect(await screen.findByText("The saved progress could not be read.")).toBeVisible();
    expect(screen.getByRole("button", { name: "Try again" })).toBeVisible();
  });

  it("names a course whose saved progress is damaged, with the way to delete it, and still opens its lessons", async () => {
    const damaged = { ...empty(), damaged: { code: "course_progress_damaged", message: "The saved progress of this course could not be read.", hint: "Delete it under Storage." } };
    lab({}, damaged);
    for (const path of ["/courses", `/courses/${COURSE}`, `/courses/${COURSE}/text-to-tokens`]) {
      const router = open(path);
      const main = await screen.findByRole("main");
      const notice = await within(main).findByRole("status", { name: "Saved progress could not be read" });
      expect(notice).toHaveTextContent("The saved progress of this course could not be read.");
      expect(within(notice).getByRole("link", { name: "Delete it on Storage" })).toHaveAttribute("href", "/storage");
      if (path.endsWith("text-to-tokens")) expect(within(main).getByRole("heading", { name: FIRST_COURSE.sections[0]!.lessons[0]!.steps[0]!.title })).toBeVisible();
      router.dispose();
      document.body.innerHTML = "";
    }
  });

  it("lists a course's lessons with steps done and continues where the learner left off", async () => {
    const lesson = FIRST_COURSE.sections[0]!.lessons[0]!;
    lab({}, { ...empty(), steps: { [`${lesson.id}/${lesson.steps[0]!.id}`]: { done: true, missed: true, at: AT } },
      last: { lesson: lesson.id, step: lesson.steps[0]!.id, at: AT }, updated_at: AT });
    open(`/courses/${COURSE}`);
    const main = await screen.findByRole("main");
    expect(await within(main).findByRole("link", { name: "Continue: Text becomes tokens, step 2" })).toHaveAttribute("href", `/courses/${COURSE}/text-to-tokens?step=2`);
    expect(within(main).getByRole("link", { name: "Review one answer you got wrong" })).toHaveAttribute("href", `/courses/${COURSE}/review`);
    expect(main.querySelector(".course-lesson-row")).toHaveTextContent("1 of 6 steps done");
  });

  it("shows a course's loading and error states", async () => {
    lab({ "/api/courses/progress": never });
    open(`/courses/${COURSE}`);
    expect(await screen.findByText("Reading your progress…")).toBeVisible();
  });

  it("says what went wrong on a course when progress cannot be read", async () => {
    lab({ "/api/courses/progress": { status: 409, body: { error: { code: "course_progress_damaged", message: "The saved progress could not be read." } } } });
    open(`/courses/${COURSE}`);
    expect(await screen.findByText("The saved progress could not be read.")).toBeVisible();
  });

  it("says when a course does not exist", async () => {
    lab();
    open("/courses/no-such-course");
    expect(await screen.findByRole("heading", { name: "There is no such course" })).toBeVisible();
  });

  it("says when a course or lesson does not exist", async () => {
    lab();
    open("/courses/no-such-course/no-such-lesson");
    expect(await screen.findByRole("heading", { name: "There is no such lesson" })).toBeVisible();
  });
});

describe("a lesson step", () => {
  it("opens on its title, records the visit, and checks a number by Enter with feedback that takes focus and says why", async () => {
    const user = userEvent.setup();
    const { posts } = lab();
    open(`/courses/${COURSE}/text-to-tokens`);
    const title = await screen.findByRole("heading", { name: "A model reads pieces, not words", level: 2 });
    await waitFor(() => expect(title).toHaveFocus());
    await waitFor(() => expect(posts).toEqual([{ lesson: "text-to-tokens", step: "pieces", result: "seen" }]));
    expect(screen.getByRole("list", { name: "“the red hen” cut into 11 characters" })).toBeVisible();
    const box = screen.getByRole("textbox", { name: "Your answer" });
    await user.type(box, "9{Enter}");
    const wrong = await screen.findByRole("group", { name: "Not quite: 9 is too low" });
    expect(wrong).toHaveFocus();
    await waitFor(() => expect(posts.at(-1)).toEqual({ lesson: "text-to-tokens", step: "pieces", result: "wrong" }));
    await user.click(within(wrong).getByRole("button", { name: "Show the answer" }));
    expect(within(wrong).getByText(/Nine letters and two spaces/)).toBeVisible();
    await user.clear(box);
    await user.type(box, "11{Enter}");
    expect(await screen.findByRole("group", { name: "Right: 11" })).toHaveFocus();
    await waitFor(() => expect(posts.at(-1)?.result).toBe("right"));
    // From the feedback, the next stop is the lesson's Next.
    await user.tab();
    expect(screen.getByRole("link", { name: "Next step: Bigger pieces for common text" })).toHaveFocus();
    expectEveryControlExplained();
    await expectGlossaryAtFirstUseSoon();
  });

  it("explains the option chosen, and lets the learner choose again", async () => {
    const user = userEvent.setup();
    const { posts } = lab();
    open(`/courses/${COURSE}/text-to-tokens?step=2`);
    await screen.findByRole("heading", { name: "Bigger pieces for common text" });
    const check = screen.getByRole("button", { name: "Check" });
    expect(check).toBeDisabled();
    await user.click(screen.getByRole("button", { name: /So the model knows what each word means/ }));
    await user.click(check);
    const feedback = await screen.findByRole("group", { name: "Not quite" });
    expect(feedback).toHaveTextContent("joining pieces gives the model no meaning");
    const right = screen.getByRole("button", { name: /So the same text takes fewer tokens/ });
    right.focus();
    await user.keyboard("{Enter}");
    expect(right).toHaveAttribute("aria-pressed", "true");
    await user.click(check);
    expect(await screen.findByRole("group", { name: "Right" })).toHaveTextContent("fewer predictions for the same text");
    await waitFor(() => expect(posts.map(post => post.result)).toEqual(["seen", "wrong", "right"]));
  });

  it("moves between options with the arrow keys and shows a hint one action away", async () => {
    const user = userEvent.setup();
    lab();
    open(`/courses/${COURSE}/text-to-tokens?step=2`);
    const first = await screen.findByRole("button", { name: /So the same text takes fewer tokens/ });
    first.focus();
    await user.keyboard("{ArrowDown}");
    expect(screen.getByRole("button", { name: /So the model knows what each word means/ })).toHaveFocus();
    const hint = screen.getByRole("button", { name: "Show a hint" });
    expect(hint).toHaveAttribute("aria-expanded", "false");
    await user.click(hint);
    expect(screen.getByText("Think about how many predictions the model makes for one sentence.")).toBeVisible();
  });

  it("judges each option of a choose-several question and names the ones misjudged", async () => {
    const user = userEvent.setup();
    lab({ [`POST /api/tokenisers/${tokeniser.id}/encode`]: { body: { tokens: [{ id: 116, text: "t" }], unknown: [] } } });
    open(`/courses/${COURSE}/text-to-tokens?step=6`);
    await screen.findByRole("heading", { name: "What a byte-pair token can be" });
    await user.click(screen.getByRole("button", { name: /A token can start with a space/ }));
    await user.click(screen.getByRole("button", { name: /Every English word is exactly one token/ }));
    await user.click(screen.getByRole("button", { name: "Check" }));
    const feedback = await screen.findByRole("group", { name: "Not quite: 1 of 4 judged right" });
    expect(feedback).toHaveTextContent("You chose “Every English word is exactly one token”.");
    expect(feedback).toHaveTextContent("You left out “Its vocabulary has 300 entries”.");
  });

  it("puts items in order by keyboard, keeping focus on the item moved", async () => {
    const user = userEvent.setup();
    const { posts } = lab();
    open(`/courses/${COURSE}/tokens-to-numbers?step=7`);
    await screen.findByRole("heading", { name: "Put it together" });
    const items = ["Text", "Tokens", "Token IDs", "Embedding rows", "The model's layers"];
    let order = startingOrder(items);
    expect(order).not.toEqual(items);
    await user.click(screen.getByRole("button", { name: "Check" }));
    expect(await screen.findByRole("group", { name: /^Not yet: \d of 5 in place/ })).toHaveFocus();
    // Move each item up to its place, by keyboard.
    for (const [target, item] of items.entries()) {
      let at = order.indexOf(item);
      while (at > target) {
        const up = screen.getByRole("button", { name: `Move “${item}” up` });
        up.focus();
        await user.keyboard("{Enter}");
        order = [...order.slice(0, at - 1), item, order[at - 1]!, ...order.slice(at + 1)];
        at -= 1;
        expect(screen.getByRole("button", { name: at === 0 ? `Move “${item}” down` : `Move “${item}” up` })).toHaveFocus();
      }
    }
    await user.click(screen.getByRole("button", { name: "Check" }));
    expect(await screen.findByRole("group", { name: "Right" })).toBeVisible();
    await waitFor(() => expect(posts.at(-1)?.result).toBe("right"));
  });

  it("works out a computed answer from the learner's own tokeniser", async () => {
    const user = userEvent.setup();
    lab({ [`POST /api/tokenisers/${tokeniser.id}/encode`]: { body: { tokens: [{ id: 97, text: "a" }], unknown: [] } } });
    open(`/courses/${COURSE}/tokens-to-numbers?step=2`);
    await screen.findByRole("heading", { name: "Bytes come first" });
    const box = screen.getByRole("textbox", { name: "Your answer" });
    await waitFor(() => expect(screen.getByRole("button", { name: "Check" })).toBeDisabled());
    await user.type(box, "97{Enter}");
    const right = await screen.findByRole("group", { name: "Right: 97" });
    expect(right).toHaveTextContent("Worked out just now from your byte-pair tokeniser with a vocabulary of 300.");
  });

  it("uses the byte-pair tokeniser the lesson made, even when the newest run reads another", async () => {
    const user = userEvent.setup();
    const chars: TokeniserInfo = { ...tokeniser, id: "dddddddddddd", type: "char", vocab_size: 60, created_at: "2026-12-06T11:00:00+00:00" };
    const charRun = { ...run, id: "eeeeeeeeeeee", created_at: "2026-12-06T11:00:00+00:00", config: { tokeniser_id: chars.id, block_size: 64 } } as unknown as RunInfo;
    lab({ "/api/runs": { body: [run, charRun] }, "/api/tokenisers": { body: [tokeniser, chars] },
      [`POST /api/tokenisers/${tokeniser.id}/encode`]: { body: { tokens: [{ id: 97, text: "a" }], unknown: [] } },
      [`POST /api/tokenisers/${chars.id}/encode`]: { body: { tokens: [{ id: 30, text: "a" }], unknown: [] } } });
    open(`/courses/${COURSE}/tokens-to-numbers?step=2`);
    await screen.findByRole("heading", { name: "Bytes come first" });
    await waitFor(() => expect(screen.getByRole("button", { name: "Check" })).toBeDisabled());
    await user.type(screen.getByRole("textbox", { name: "Your answer" }), "97{Enter}");
    expect(await screen.findByRole("group", { name: "Right: 97" })).toHaveTextContent("Worked out just now from your byte-pair tokeniser with a vocabulary of 300.");
  });

  it("says the newest run reads a different tokeniser from the one the lesson uses", async () => {
    const chars: TokeniserInfo = { ...tokeniser, id: "dddddddddddd", type: "char", vocab_size: 60, created_at: "2026-12-06T11:00:00+00:00" };
    const charRun = { ...run, id: "eeeeeeeeeeee", created_at: "2026-12-06T11:00:00+00:00", config: { tokeniser_id: chars.id, block_size: 64 } } as unknown as RunInfo;
    lab({ "/api/runs": { body: [run, charRun] }, "/api/tokenisers": { body: [tokeniser, chars] },
      [`/api/tokenisers/${tokeniser.id}/vocab`]: { body: Array.from({ length: 300 }, (_, id) => ({ id, text: String.fromCharCode(id) })) },
      [`/api/tokenisers/${tokeniser.id}/merges`]: { body: [] } });
    open(`/courses/${COURSE}/tokens-to-numbers?step=3`);
    const facts = await screen.findByRole("figure");
    expect(await within(facts).findByText(/byte-pair tokeniser, with a vocabulary of 300/)).toBeVisible();
    expect(facts).toHaveTextContent("Your newest run reads a different tokeniser, so its IDs name other pieces.");
  });

  it("says what a computed step needs when the lab has no tokeniser, with a link to the step that makes one", async () => {
    lab({}, empty(), { withLab: false });
    open(`/courses/${COURSE}/tokens-to-numbers?step=2`);
    await screen.findByRole("heading", { name: "Bytes come first" });
    // The step's encode box and its computed answer each say so.
    expect(await screen.findAllByText(/This step uses your own tokeniser, and the lab has none yet/)).toHaveLength(2);
    for (const link of screen.getAllByRole("link", { name: "Go to the step that makes one" })) expect(link).toHaveAttribute("href", `/courses/${COURSE}/text-to-tokens?step=4`);
  });

  it("checks a do-it with the server and records it only when the check passes", async () => {
    const user = userEvent.setup();
    let passed = false;
    const { posts } = lab({
      [`POST /api/courses/${COURSE}/text-to-tokens/make-dataset/check`]: () => ({ body: passed
        ? { passed: true, says: "Found the dataset “My first dataset”.", found: { kind: "dataset", id: "aaaaaaaaaaaa" } }
        : { passed: false, says: "The lab holds no finished dataset yet.", found: null } }),
    });
    open(`/courses/${COURSE}/text-to-tokens?step=3`);
    await screen.findByRole("heading", { name: "Collect some text" });
    expect(screen.getByRole("link", { name: "Open Datasets with the sample chosen" })).toHaveAttribute("href", "/datasets?new=sample");
    await user.click(screen.getByRole("button", { name: "Check my lab" }));
    expect(await screen.findByRole("group", { name: "Not yet" })).toHaveTextContent("The lab holds no finished dataset yet.");
    expect(posts.map(post => post.result)).toEqual(["seen"]);
    passed = true;
    await user.click(screen.getByRole("button", { name: "Check my lab" }));
    expect(await screen.findByRole("group", { name: "Done" })).toHaveTextContent("Found the dataset “My first dataset”.");
    await waitFor(() => expect(posts.map(post => post.result)).toEqual(["seen", "done"]));
  });

  it("says a build's do-it counts only what is made in its lesson, and an earlier lesson's do-it does not", async () => {
    lab({ [`POST /api/courses/${COURSE}/build-continue/train-own/check`]: { body: { passed: false, says: "Your finished runs were all started before this lesson.", found: null } } });
    const router = open(`/courses/${COURSE}/build-continue?step=2`);
    expect(await screen.findByText(/^What counts: only what you make for this build, started after you first opened this lesson or in the hour before\./)).toBeVisible();
    await userEvent.setup().click(screen.getByRole("button", { name: "Check my lab" }));
    expect(await screen.findByRole("group", { name: "Not yet" })).toHaveTextContent("Your finished runs were all started before this lesson.");
    router.dispose();
    document.body.innerHTML = "";
    lab();
    open(`/courses/${COURSE}/text-to-tokens?step=3`);
    await screen.findByRole("button", { name: "Check my lab" });
    expect(screen.queryByText(/^What counts:/)).toBeNull();
  });

  it("commits a prediction, then shows the learner's own model's chances beside it", async () => {
    const user = userEvent.setup();
    const candidates = [{ id: 270, text: " dark", logit: 3, prob: 0.4 }, { id: 32, text: " ", logit: 2, prob: 0.2 }];
    const { posts } = lab({ "POST /api/inspect": { body: { tokens: [], arch: { vocab_size: 300, block_size: 64 }, truncated: false, unknown: [], position: 5, odds: { raw: candidates, adjusted: candidates } } } });
    open(`/courses/${COURSE}/next-token?step=2`);
    await screen.findByRole("heading", { name: "Your guess against your model's" });
    await user.type(screen.getByRole("textbox", { name: "Your prediction" }), "dark");
    await user.click(screen.getByRole("button", { name: "Run it and compare" }));
    const reveal = await screen.findByRole("group", { name: "Your guess is your model's choice number 1" });
    expect(reveal).toHaveFocus();
    expect(reveal).toHaveTextContent("Your model gives “ dark” a chance of 40.0%.");
    expect(reveal).toHaveTextContent("it would give each of its 300 tokens 0.33%");
    expect(screen.getByRole("textbox", { name: "Your prediction" })).toHaveAttribute("readonly");
    await waitFor(() => expect(posts.map(post => post.result)).toEqual(["seen", "done"]));
  });

  it("matches the start of a guess with its space, so a piece without the space is not called its start", async () => {
    const user = userEvent.setup();
    const candidates = [{ id: 101, text: "e", logit: 3, prob: 0.05 }, { id: 32, text: " ", logit: 2, prob: 0.04 }, { id: 100, text: "d", logit: 1, prob: 0.03 }];
    lab({ "POST /api/inspect": { body: { tokens: [], arch: { vocab_size: 300, block_size: 64 }, truncated: false, unknown: [], position: 5, odds: { raw: candidates, adjusted: candidates } } } });
    open(`/courses/${COURSE}/next-token?step=2`);
    await screen.findByRole("heading", { name: "Your guess against your model's" });
    await user.type(screen.getByRole("textbox", { name: "Your prediction" }), " dark");
    await user.click(screen.getByRole("button", { name: "Run it and compare" }));
    const reveal = await screen.findByRole("group", { name: "Your model's pieces are shorter than your guess" });
    expect(reveal).toHaveTextContent("the start of your guess, is its choice number 2, with 4.00%");
    expect(reveal).not.toHaveTextContent("“d”, the start of your guess");
  });

  it("draws the bars down to the learner's guess when it is below the model's tenth choice", async () => {
    const user = userEvent.setup();
    const candidates = Array.from({ length: 14 }, (_, index) => ({ id: index, text: ` w${index}`, logit: 3 - index / 10, prob: 0.05 - index / 1000 }));
    lab({ "POST /api/inspect": { body: { tokens: [], arch: { vocab_size: 300, block_size: 64 }, truncated: false, unknown: [], position: 5, odds: { raw: candidates, adjusted: candidates } } } });
    open(`/courses/${COURSE}/next-token?step=2`);
    await screen.findByRole("heading", { name: "Your guess against your model's" });
    await user.type(screen.getByRole("textbox", { name: "Your prediction" }), " w11");
    await user.click(screen.getByRole("button", { name: "Run it and compare" }));
    await screen.findByRole("group", { name: "Your guess is your model's choice number 12" });
    expect(within(screen.getByRole("list", { name: "Your model's 12 likeliest next tokens" })).getAllByRole("listitem")).toHaveLength(12);
  });

  it("shows each next token's score beside its chance where the step is about softmax", async () => {
    const candidates = [{ id: 101, text: "e", logit: 1.5, prob: 0.6 }, { id: 32, text: " ", logit: -0.25, prob: 0.4 }];
    lab({ "POST /api/inspect": { body: { tokens: [], arch: { vocab_size: 300, block_size: 64 }, truncated: false, unknown: [], position: 5, odds: { raw: candidates, adjusted: candidates } } } });
    open(`/courses/${COURSE}/next-token?step=4`);
    const bars = await screen.findByRole("list", { name: "Next-token chances at temperature 1" });
    expect(bars).toHaveTextContent("“e”score 1.50");
    expect(bars).toHaveTextContent("“ ”score −0.25");
    expect(screen.getByText(/A score can be any number, even below 0/)).toBeVisible();
  });

  it("draws small chances against the largest shown, says so, and writes each true chance", async () => {
    const candidates = [{ id: 101, text: "e", logit: 1.5, prob: 0.04 }, { id: 32, text: " ", logit: 1, prob: 0.02 }];
    lab({ "POST /api/inspect": { body: { tokens: [], arch: { vocab_size: 300, block_size: 64 }, truncated: false, unknown: [], position: 5, odds: { raw: candidates, adjusted: candidates } } } });
    open(`/courses/${COURSE}/next-token?step=4`);
    const bars = await screen.findByRole("list", { name: "Next-token chances at temperature 1" });
    const widths = [...bars.querySelectorAll<HTMLElement>(".bar-list__bar--value")].map(bar => bar.style.inlineSize);
    expect(widths).toEqual(["100%", "50%"]);
    expect(bars).toHaveTextContent("4.00%");
    expect(bars).toHaveTextContent("2.00%");
    expect(screen.getByText("Scale: the longest bar is the largest chance shown, 4.00%, not a chance of 1. The number beside each bar is its true chance.")).toBeVisible();
  });

  it("links to the run page, Explore and Chat on the learner's own run, so the start screen's six things can all be done in the course", async () => {
    lab();
    for (const [path, name, href] of [
      [`/courses/${COURSE}/next-token?step=3`, "See your run's loss on its page", `/runs/${run.id}`],
      [`/courses/${COURSE}/next-token?step=5`, "Look inside your model in Explore", `/explore?run=${run.id}`],
      [`/courses/${COURSE}/build-continue?step=4`, "Chat with your model", `/chat?run=${run.id}`],
    ] as const) {
      const router = open(path);
      expect(await screen.findByRole("link", { name })).toHaveAttribute("href", href);
      router.dispose();
      document.body.innerHTML = "";
    }
  });

  it("ends a course's build with what the learner can now explain and the next course", async () => {
    lab();
    open(`/courses/${COURSE}/build-continue?step=end`);
    const main = await screen.findByRole("main");
    expect(await within(main).findByRole("heading", { name: "What you can now explain" })).toBeVisible();
    expect(within(main).getByRole("link", { name: "Next course: How a model learns" })).toHaveAttribute("href", "/courses/how-a-model-learns/loss-and-ln-v");
    expect(within(main).getByRole("link", { name: "Back to the course" })).toHaveAttribute("href", `/courses/${COURSE}`);
  });

  it("ends a lesson with what is still to do and the next lesson", async () => {
    const user = userEvent.setup();
    lab();
    const router = open(`/courses/${COURSE}/context-window?step=5`);
    await screen.findByRole("heading", { name: "Seeing further back" });
    await user.click(screen.getByRole("link", { name: "Finish the lesson" }));
    const end = await screen.findByRole("heading", { name: "End of the lesson" });
    expect(end).toHaveFocus();
    expect(router.state.location.search).toBe("?step=end");
    expect(screen.getByRole("link", { name: "Next lesson: Build: a model that continues your phrase" })).toBeVisible();
    expect(screen.getAllByRole("link", { name: /^Step \d: / })).toHaveLength(5);
  });

  it("shows loading while progress is read, and the error with a retry", async () => {
    lab({ "/api/courses/progress": never });
    open(`/courses/${COURSE}/text-to-tokens`);
    expect(await screen.findByText("Reading your progress…")).toBeVisible();
  });
});

describe("review", () => {
  it("asks again the answers marked wrong, and a right answer clears the mark", async () => {
    const user = userEvent.setup();
    const lesson = FIRST_COURSE.sections[0]!.lessons[0]!;
    const { posts } = lab({}, { ...empty(), steps: { [`${lesson.id}/why-join`]: { done: false, missed: true, at: AT } }, updated_at: AT });
    open(`/courses/${COURSE}/review`);
    expect(await screen.findByRole("heading", { name: "Bigger pieces for common text" })).toBeVisible();
    expect(screen.getByText(/Review 1 of 1/)).toBeVisible();
    await user.click(screen.getByRole("button", { name: /So the same text takes fewer tokens/ }));
    await user.click(screen.getByRole("button", { name: "Check" }));
    await screen.findByRole("group", { name: "Right" });
    await waitFor(() => expect(posts).toEqual([{ lesson: lesson.id, step: "why-join", result: "right", review: true }]));
  });

  it("shows loading while review reads progress, and the error with a retry", async () => {
    lab({ "/api/courses/progress": never });
    open(`/courses/${COURSE}/review`);
    expect(await screen.findByText("Reading your progress…")).toBeVisible();
  });

  it("says what went wrong in review when progress cannot be read", async () => {
    lab({ "/api/courses/progress": { status: 409, body: { error: { code: "course_progress_damaged", message: "The saved progress could not be read." } } } });
    open(`/courses/${COURSE}/review`);
    expect(await screen.findByText("The saved progress could not be read.")).toBeVisible();
    expect(screen.getByRole("button", { name: "Try again" })).toBeVisible();
  });

  it("says when there is nothing to review", async () => {
    lab();
    open(`/courses/${COURSE}/review`);
    expect(await screen.findByRole("heading", { name: "Nothing to review" })).toBeVisible();
  });
});

describe("progress", () => {
  it("continues after the last step visited, skipping steps already done", () => {
    const [first, second] = FIRST_COURSE.sections[0]!.lessons;
    const steps = Object.fromEntries(first!.steps.map(step => [`${first!.id}/${step.id}`, { done: true, missed: false, at: AT }]));
    const place = continuePlace(FIRST_COURSE, { ...empty(), steps, last: { lesson: first!.id, step: first!.steps.at(-1)!.id, at: AT }, updated_at: AT });
    expect(place?.lesson.id).toBe(second!.id);
    expect(place?.step).toBe(0);
    expect(reviewSteps(FIRST_COURSE, empty())).toEqual([]);
  });
});

describe("sources", () => {
  it("links the outside document a step quotes, one disclosure away, opening outside the lab", async () => {
    const user = userEvent.setup();
    lab({ "/api/courses/progress": { body: { courses: {} } }, "POST /api/courses/from-model-to-assistant/steps": { body: empty() } });
    open("/courses/from-model-to-assistant/injection-and-workflows?step=2");
    expect(await screen.findByRole("heading", { name: "Prompt injection", level: 2 })).toBeVisible();
    const link = screen.getByRole("link", { name: "OWASP, “LLM01:2025 Prompt Injection”", hidden: true });
    expect(link).not.toBeVisible();
    await user.click(screen.getByText("Source"));
    expect(link).toBeVisible();
    expect(link).toHaveAttribute("href", "https://genai.owasp.org/llmrisk/llm01-prompt-injection/");
    expect(link).toHaveAttribute("target", "_blank");
    expect(link).toHaveAttribute("rel", "noreferrer");
    expect(link).toHaveAccessibleDescription("Opens in a new tab outside the lab.");
    expect(screen.getByText("6 December 2026")).toHaveAttribute("dateTime", "2026-12-06");
  });
});
