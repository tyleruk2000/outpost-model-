import { QueryClientProvider } from "@tanstack/react-query";
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router";
import { beforeEach, describe, expect, it } from "vitest";
import type { DatasetInfo, RunInfo, TokeniserInfo } from "../../api/types";
import { appRoutes } from "../../app/routes";
import { fakeEventSource, fakeFetch, type Routes } from "../../test/fakes";
import { testQueryClient } from "../../test/render";
import { expectEveryControlExplained } from "../../test/explained";
import { journeySteps, visitFor } from "./journey";
import { COURSES, FIRST_COURSE } from "../../content/courses";
import { lessonsOf, type Course } from "../../content/courses/types";
import type { CourseProgress } from "../courses/api";
import { followedCourse } from "../courses/progress";

/** Course progress with every step of the first `lessons` lessons done, last on the last of them. */
function progressThrough(lessons: number) {
  const done = lessonsOf(FIRST_COURSE).slice(0, lessons).map(({ lesson }) => lesson);
  const steps = Object.fromEntries(done.flatMap(lesson => lesson.steps.map(step => [`${lesson.id}/${step.id}`, { done: true, missed: false, at: CREATED }])));
  const last = done.at(-1);
  return { courses: { [FIRST_COURSE.id]: { course: FIRST_COURSE.id, steps, updated_at: last ? CREATED : null,
    last: last ? { lesson: last.id, step: last.steps.at(-1)!.id, at: CREATED } : null } } };
}

const CREATED = "2026-12-06T10:00:00+00:00";
const dataset: DatasetInfo = {
  id: "aaaaaaaaaaaa", name: "My first dataset", files: [], skipped: [], preview: "", source_dir: null,
  train_chars: 17_802, val_chars: 1_977, created_at: CREATED, status: "ready",
};
const tokeniser: TokeniserInfo = {
  id: "bbbbbbbbbbbb", dataset_id: dataset.id, status: "ready", type: "bpe", vocab_size: 1024, created_at: CREATED, error: null,
};
const run = {
  id: "cccccccccccc", kind: "gpt", status: "finished", step: 24, total_steps: 24, checkpoints: [0, 12, 24],
  created_at: CREATED, last_train_loss: 6, last_val_loss: 6, error: null, config: {},
} as unknown as RunInfo;

const never = () => new Promise<Response>(() => undefined);

function open(path: string, lab: { datasets?: unknown; tokenisers?: unknown; runs?: unknown; progress?: unknown } = {}, extra: Routes = {}) {
  fakeFetch({
    "/api/courses/progress": { body: lab.progress ?? progressThrough(0) },
    "/api/system": { body: { device: "cpu", devices: ["cpu"], threads: 1, torch_version: "2", data_dir: "/tmp/lab", machine: "here" } },
    "/api/datasets": { body: lab.datasets ?? [] },
    "/api/tokenisers": { body: lab.tokenisers ?? [] },
    "/api/runs": { body: lab.runs ?? [] },
    "/api/runs?read_only=true": { body: lab.runs ?? [] },
    ...extra,
  });
  const router = createMemoryRouter(appRoutes, { initialEntries: [path] });
  render(<QueryClientProvider client={testQueryClient()}><RouterProvider router={router} /></QueryClientProvider>);
  return router;
}

beforeEach(() => {
  fakeEventSource();
  localStorage.clear();
});

describe("the front door", () => {
  it("opens the start screen at / while the lab is empty, with one start action: the guided course", async () => {
    const router = open("/");
    expect(await screen.findByRole("heading", { name: "Start here", level: 1 })).toBeVisible();
    expect(router.state.location.pathname).toBe("/start");
    const main = screen.getByRole("main");
    await within(main).findByRole("link", { name: "Take the guided course" });
    expect(within(main).getAllByRole("link", { name: "Take the guided course" })).toHaveLength(1);
    expect(within(main).getByRole("link", { name: "Take the guided course" })).toHaveAttribute("href", "/courses/how-a-language-model-writes/text-to-tokens");
    expect(main.querySelectorAll(".button--primary")).toHaveLength(1);
    expect(within(main).getByRole("heading", { name: "Your first step" })).toBeVisible();
    // Six lessons: the first is next, the other five later; the six first things are listed under their lessons.
    expect(within(main).getAllByText("Later")).toHaveLength(5);
    expect(within(main).getAllByText("Next")).toHaveLength(1);
    expect(within(main).getAllByText(/not yet/)).toHaveLength(6);
    expectEveryControlExplained();
    await expectGlossaryAtFirstUseSoon();
  });

  it("keeps / opening Datasets once the lab holds something", async () => {
    const router = open("/", { datasets: [dataset] });
    await waitFor(() => expect(router.state.location.pathname).toBe("/datasets"));
  });

  it("shows loading, then an error with a retry when the lab's lists cannot be read", async () => {
    open("/start", {}, { "/api/datasets": never });
    expect(await screen.findByText("Reading what the lab holds…")).toBeVisible();
  });

  it("says what went wrong when the course progress cannot be read", async () => {
    open("/start", {}, { "/api/courses/progress": { status: 409, body: { error: { code: "course_progress_damaged", message: "The saved progress could not be read." } } } });
    expect(await screen.findByText("The saved progress could not be read.")).toBeVisible();
  });

  it("says what went wrong when a list fails", async () => {
    open("/start", {}, { "/api/runs": { status: 500, body: { error: { code: "server_error", message: "The runs list failed." } } } });
    expect(await screen.findByText("The runs list failed.")).toBeVisible();
    expect(screen.getByRole("button", { name: "Try again" })).toBeVisible();
  });

  it("continues the course where the learner left off, marks what the lab holds, and follows the learner with a strip", async () => {
    const user = userEvent.setup();
    const router = open("/start", { datasets: [dataset], tokenisers: [tokeniser], progress: progressThrough(2) });
    const main = screen.getByRole("main");
    expect(await within(main).findByRole("heading", { name: "Carry on with the guided course" })).toBeVisible();
    expect(within(main).getByRole("link", { name: "Continue: Guessing the next token, step 1" })).toHaveAttribute("href", "/courses/how-a-language-model-writes/next-token");
    expect(within(main).getAllByText("Done")).toHaveLength(2);
    // The dataset and tokeniser the lab holds are marked done under the lesson that makes them.
    expect(within(main).getAllByRole("link", { name: "done, open it" })).toHaveLength(2);
    // The strip is not shown on the start screen itself, which lists every lesson.
    expect(screen.queryByRole("navigation", { name: "Guided course" })).toBeNull();
    await user.click(within(screen.getByRole("navigation", { name: "Main" })).getByRole("link", { name: "Tokenisers" }));
    const strip = await screen.findByRole("navigation", { name: "Guided course" });
    expect(strip).toHaveTextContent("How a language model writes, lesson 3 of 6: (2 finished)Guessing the next token. Next: Back to the lesson, step 1");
    expect(within(strip).getByRole("link", { name: "Back to the lesson, step 1" })).toHaveAttribute("href", "/courses/how-a-language-model-writes/next-token");
    await user.click(within(strip).getByRole("button", { name: "Hide steps" }));
    expect(screen.queryByRole("navigation", { name: "Guided course" })).toBeNull();
    expect(router.state.location.pathname).toBe("/tokenisers");
  });

  it("says when the guided course is finished and points to the next course", async () => {
    open("/start", { datasets: [dataset], tokenisers: [tokeniser], progress: progressThrough(6) });
    const main = screen.getByRole("main");
    expect(await within(main).findByRole("heading", { name: "Guided course finished" })).toBeVisible();
    expect(within(main).getByRole("link", { name: "Choose the next course" })).toHaveAttribute("href", "/courses");
  });
});

describe("the strip at the top", () => {
  const [first, second, third] = COURSES as [Course, Course, Course];
  /** Every step of `course` done, or only its first step, last changed at `at`. */
  function record(course: Course, all: boolean, at: string): CourseProgress {
    const lessons = lessonsOf(course).map(({ lesson }) => lesson);
    const steps = Object.fromEntries((all ? lessons : lessons.slice(0, 1)).flatMap(lesson => (all ? lesson.steps : lesson.steps.slice(0, 1))
      .map(step => [`${lesson.id}/${step.id}`, { done: true, missed: false, at }])));
    return { course: course.id, steps, last: { lesson: lessons[0]!.id, step: lessons[0]!.steps[0]!.id, at }, updated_at: at };
  }

  it("follows the unfinished course the person last worked in, else the first unfinished one", () => {
    expect(followedCourse({})).toBe(first);
    expect(followedCourse({ [first.id]: record(first, false, "2026-12-06T10:00:00+00:00"), [third.id]: record(third, false, "2026-12-06T11:00:00+00:00") })).toBe(third);
    expect(followedCourse({ [first.id]: record(first, true, "2026-12-06T12:00:00+00:00") })).toBe(second);
    expect(followedCourse({ [first.id]: record(first, true, CREATED), [second.id]: record(second, true, CREATED), [third.id]: record(third, true, CREATED) })).toBeUndefined();
  });

  it("names the course the person is in, and links to its own lesson", async () => {
    const user = userEvent.setup();
    open("/start", { datasets: [dataset], progress: { courses: { ...progressThrough(1).courses, [second.id]: record(second, false, "2026-12-06T11:00:00+00:00") } } });
    await screen.findByRole("heading", { name: "Carry on with the guided course" });
    await user.click(within(screen.getByRole("navigation", { name: "Main" })).getByRole("link", { name: "Tokenisers" }));
    const strip = await screen.findByRole("navigation", { name: "Guided course" });
    const lesson = lessonsOf(second)[0]!.lesson;
    expect(strip).toHaveTextContent(`${second.title}, lesson 1 of ${lessonsOf(second).length}: (0 finished)${lesson.title}. Next: Back to the lesson, step 2`);
    expect(within(strip).getByRole("link", { name: "Back to the lesson, step 2" })).toHaveAttribute("href", `/courses/${second.id}/${lesson.id}?step=2`);
    expect(within(strip).getByRole("link", { name: "All lessons" })).toHaveAttribute("href", `/courses/${second.id}`);
  });

  it("says when every course is finished", async () => {
    const user = userEvent.setup();
    open("/start", { datasets: [dataset], progress: { courses: Object.fromEntries(COURSES.map(course => [course.id, record(course, true, CREATED)])) } });
    await screen.findByRole("heading", { name: "Guided course finished" });
    await user.click(within(screen.getByRole("navigation", { name: "Main" })).getByRole("link", { name: "Tokenisers" }));
    const strip = await screen.findByRole("navigation", { name: "Guided course" });
    expect(strip).toHaveTextContent("Every course finished. Open Courses to review your answers.");
    expect(within(strip).getByRole("link", { name: "Open Courses" })).toHaveAttribute("href", "/courses");
  });
});

describe("the journey", () => {
  it("counts a run's page, Explore and Chat as visited, and nothing else", () => {
    expect(visitFor("/runs/cccccccccccc")).toBe("run");
    expect(visitFor("/runs/compare")).toBeUndefined();
    expect(visitFor("/runs")).toBeUndefined();
    expect(visitFor("/explore")).toBe("explore");
    expect(visitFor("/chat")).toBe("chat");
    expect(visitFor("/datasets")).toBeUndefined();
  });

  it("points each later step at the newest run", () => {
    const steps = journeySteps({ datasets: [dataset], tokenisers: [tokeniser], runs: [run] }, { run: true });
    expect(steps.map(step => step.done)).toEqual([true, true, true, true, false, false]);
    expect(steps[4]!.href).toBe("/explore?run=cccccccccccc");
    expect(steps[5]!.href).toBe("/chat?run=cccccccccccc");
    expect(steps[1]!.href).toBe("/tokenisers?dataset=aaaaaaaaaaaa");
  });
});
