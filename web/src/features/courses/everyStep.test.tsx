/**
 * Every step of every course, drawn on a lab that holds a tokeniser and a run: each must
 * draw its title and exercise without an error, link the beginner's words to the
 * glossary at first use, and explain every control it shows.
 */
import { QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen } from "@testing-library/react";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";
import { appRoutes } from "../../app/routes";
import { COURSES } from "../../content/courses";
import { lessonsOf } from "../../content/courses/types";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeEventSource, fakeFetch } from "../../test/fakes";
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import { testQueryClient } from "../../test/render";
import { EVERY_STEP_FAKES } from "./everyStepFakes";

// The lesson screen is a lazy route and glossary links load the glossary on demand. Under
// Vitest the first load of each transforms and evaluates its module graph in this worker
// (about 0.35 s here, alone), which was charged to the first step's one-second wait for its
// heading and failed it under a full parallel run. Loading both once here keeps each step's
// wait for what the screen itself does.
beforeAll(async () => {
  await import("./LessonScreen");
  await import("../../content/guideGlossary");
});
beforeEach(() => {
  fakeEventSource();
  localStorage.clear();
  fakeFetch(EVERY_STEP_FAKES);
});
afterEach(cleanup);

describe.each(COURSES.map(course => [course.title, course] as const))("%s", (_, course) => {
  const steps = lessonsOf(course).flatMap(({ lesson }) => lesson.steps.map((step, index) => [`${lesson.id} step ${index + 1}: ${step.title}`, lesson, step, index] as const));
  it.each(steps)("%s", async (_name, lesson, step, index) => {
    const router = createMemoryRouter(appRoutes, { initialEntries: [`/courses/${course.id}/${lesson.id}?step=${index + 1}`] });
    render(<QueryClientProvider client={testQueryClient()}><RouterProvider router={router} /></QueryClientProvider>);
    expect(await screen.findByRole("heading", { name: step.title, level: 2 })).toBeVisible();
    // Let the step's widgets and computed answers settle.
    await new Promise(resolve => setTimeout(resolve, 30));
    expect(screen.queryByRole("alert")).toBeNull();
    await expectGlossaryAtFirstUseSoon();
    expectEveryControlExplained();
  });
});
