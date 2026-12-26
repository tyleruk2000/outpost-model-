/**
 * Which tokeniser and run a lesson reads in a lab that holds several: the one the course's
 * do-it passed on, not whichever the lab made last, and a truthful step (never a lookup in
 * a tokeniser of another kind) when the lab holds none the lesson can use.
 */
import { QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";
import type { RunInfo, TokeniserInfo } from "../../api/types";
import { appRoutes } from "../../app/routes";
import { fakeEventSource, fakeFetch } from "../../test/fakes";
import { testQueryClient } from "../../test/render";
import type { CourseProgress } from "./api";
import { EVERY_STEP_FAKES, FAKE_RUN, FAKE_TOKENISER } from "./everyStepFakes";
import { madeTokeniser, pickLab } from "./labData";

const WRITES = "/courses/how-a-language-model-writes";
const BYTE_PAIR = { tokeniser: { type: "bpe" as const, vocab_size: 300 } };
const at = (minute: number) => `2026-12-06T10:${String(minute).padStart(2, "0")}:00+00:00`;
const tok = (id: string, type: string, vocab: number, minute: number) => ({ id, type, vocab_size: vocab, status: "ready", created_at: at(minute) }) as unknown as TokeniserInfo;
const gpt = (id: string, minute: number, tokeniser: string) => ({
  id, kind: "gpt", status: "finished", step: 24, total_steps: 24, checkpoints: [0, 24], steps_available: [0, 24], created_at: at(minute),
  config: { tokeniser_id: tokeniser, block_size: 64 },
}) as unknown as RunInfo;
const progress = (steps: CourseProgress["steps"]): CourseProgress => ({ course: "how-a-language-model-writes", steps, last: null, updated_at: null });

// The course's byte-pair tokeniser and its run, then a newer byte-pair tokeniser of the
// same size on other data, a newer character tokeniser from the Train tab and a newer run on it.
const course = tok("b1b1b1b1b1b1", "bpe", 300, 1), other = tok("b2b2b2b2b2b2", "bpe", 300, 3), char = tok("c1c1c1c1c1c1", "char", 32, 4);
const courseRun = gpt("r1r1r1r1r1r1", 2, course.id), newerRun = gpt("r2r2r2r2r2r2", 5, char.id);
const made = progress({ "text-to-tokens/make-tokeniser": { done: true, missed: false, at: at(1), found: { kind: "tokeniser", id: course.id } } });

describe("the tokeniser a lesson that names one reads", () => {
  it("is the one the course's do-it passed on, as the progress records it", () => {
    expect(madeTokeniser(made)).toBe(course.id);
    expect(madeTokeniser(undefined)).toBeUndefined();
    const later = progress({ ...made.steps, "build-continue/checklist": { done: true, missed: false, at: at(9), found: { kind: "tokeniser", id: other.id } } });
    expect(madeTokeniser(later)).toBe(other.id);
  });

  it("stays the course's when a character tokeniser is newer", () => {
    const lab = pickLab([courseRun], [course, char], BYTE_PAIR, course.id);
    expect(lab.tokeniser?.id).toBe(course.id);
    expect(lab.tokeniserWanted).toBeUndefined();
    // Without a record (the do-it not taken in this browser's lab), the newest of the lesson's kind and size.
    expect(pickLab([courseRun], [course, char], BYTE_PAIR).tokeniser?.id).toBe(course.id);
  });

  it("stays the course's when a byte-pair tokeniser of the same size is newer, and moves on only once it is gone", () => {
    expect(pickLab([courseRun], [course, other, char], BYTE_PAIR, course.id).tokeniser?.id).toBe(course.id);
    expect(pickLab([courseRun], [other, char], BYTE_PAIR, course.id).tokeniser?.id).toBe(other.id);
  });

  it("is no other kind when the lab holds none of the lesson's: the lesson says what it needs", () => {
    const lab = pickLab([newerRun], [char], BYTE_PAIR, course.id);
    expect(lab.tokeniser).toBeUndefined();
    expect(lab.tokeniserWanted).toEqual({ type: "bpe", vocab_size: 300 });
    // A lab with no tokeniser at all says only that it has none yet.
    expect(pickLab([], [], BYTE_PAIR).tokeniserWanted).toBeUndefined();
    // A lesson that names none still reads the run's own tokeniser.
    expect(pickLab([newerRun], [char]).tokeniser?.id).toBe(char.id);
  });

  it("stays the course's when a run on another tokeniser is newer, and says the run reads another", () => {
    const lab = pickLab([courseRun, newerRun], [course, char], BYTE_PAIR, course.id);
    // The live views of the model say "your newest run", as the run_finished check reads it.
    expect(lab.run?.id).toBe(newerRun.id);
    expect(lab.tokeniser?.id).toBe(course.id);
    expect(lab.tokeniserIsRuns).toBe(false);
  });
});

describe("the token ID lookup in a lab with several tokenisers", () => {
  function open(path: string) {
    const router = createMemoryRouter(appRoutes, { initialEntries: [path] });
    render(<QueryClientProvider client={testQueryClient()}><RouterProvider router={router} /></QueryClientProvider>);
  }
  const charVocab = Array.from({ length: 32 }, (_, id) => ({ id, text: String.fromCharCode(97 + (id % 26)) }));
  const CHAR = { ...FAKE_TOKENISER, id: "dddddddddddd", type: "char", vocab_size: 32, created_at: "2026-12-06T11:00:00+00:00" };
  const CHAR_RUN = { ...FAKE_RUN, id: "eeeeeeeeeeee", created_at: "2026-12-06T11:05:00+00:00", config: { ...FAKE_RUN.config, tokeniser_id: CHAR.id } };
  // The lesson screen is a lazy route: load it once here so its first load is not charged to the test's wait (as in everyStep.test.tsx).
  beforeAll(async () => { await import("./LessonScreen"); await import("../../content/guideGlossary"); });
  beforeEach(() => { fakeEventSource(); localStorage.clear(); });
  afterEach(cleanup);

  it("reads the course's byte-pair tokeniser, not a newer character one, and says the newest run reads another", async () => {
    fakeFetch({
      ...EVERY_STEP_FAKES,
      "/api/courses/progress": { body: { courses: { "how-a-language-model-writes": progress({
        "text-to-tokens/make-tokeniser": { done: true, missed: false, at: at(1), found: { kind: "tokeniser", id: FAKE_TOKENISER.id } } }) } } },
      "/api/tokenisers": { body: [CHAR, FAKE_TOKENISER] },
      "/api/runs": { body: [CHAR_RUN, FAKE_RUN] },
      [`/api/tokenisers/${CHAR.id}/vocab`]: { body: charVocab },
    });
    open(`${WRITES}/tokens-to-numbers?step=4`);
    const box = await screen.findByRole("textbox", { name: "Token ID to look up" });
    const figure = box.closest("figure")!;
    await waitFor(() => expect(figure.querySelector(".course-vocab__answer")).toHaveTextContent(/^ID 260 is “j260”, join number 5/));
    expect(figure).toHaveTextContent("Read from your byte-pair tokeniser, with a vocabulary of 300.");
    expect(figure).toHaveTextContent("Your newest run reads a different tokeniser, so its IDs name other tokens.");
  });

  it("with only a character tokeniser, says the lesson needs a byte-pair one instead of looking 260 up in it", async () => {
    fakeFetch({ ...EVERY_STEP_FAKES, "/api/tokenisers": { body: [CHAR] }, "/api/runs": { body: [CHAR_RUN] }, [`/api/tokenisers/${CHAR.id}/vocab`]: { body: charVocab } });
    open(`${WRITES}/tokens-to-numbers?step=4`);
    expect(await screen.findByText(/^This lesson reads a byte-pair tokeniser with a vocabulary of 300, the one its course has you make, and the lab holds no ready tokeniser of that kind and size\./)).toBeVisible();
    expect(screen.getByRole("link", { name: "Go to the step that makes one" })).toHaveAttribute("href", `${WRITES}/text-to-tokens?step=4`);
    expect(screen.queryByRole("textbox", { name: "Token ID to look up" })).toBeNull();
    expect(screen.queryByText(/has no ID 260/)).toBeNull();
  });
});
