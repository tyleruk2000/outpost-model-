/**
 * The hands-on steps: each live widget on the person's own tokeniser, model and run (or
 * the recorded overfitting run), the computed answer each step asks for, and the
 * predictions revealed by running the person's model.
 */
import { QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";
import { appRoutes } from "../../app/routes";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeEventSource, fakeFetch, type Routes } from "../../test/fakes";
import { testQueryClient } from "../../test/render";
import { EVERY_STEP_FAKES, FAKE_RUN } from "./everyStepFakes";
import { windowPlaces } from "./widgets/Window";
import { shade } from "./widgets/Embedding";
import { schedulePoints } from "./widgets/Schedule";

const WRITES = "/courses/how-a-language-model-writes";
const LEARNS = "/courses/how-a-model-learns";
const posts: { lesson: string; step: string; result: string }[] = [];

function lab(extra: Routes = {}) {
  posts.length = 0;
  const progress = (course: string) => ({ course, steps: {}, last: null, updated_at: null });
  fakeFetch({
    ...EVERY_STEP_FAKES,
    "POST /api/courses/how-a-language-model-writes/steps": init => { posts.push(JSON.parse(String(init!.body))); return { body: progress("how-a-language-model-writes") }; },
    "POST /api/courses/how-a-model-learns/steps": init => { posts.push(JSON.parse(String(init!.body))); return { body: progress("how-a-model-learns") }; },
    ...extra,
  });
}

function open(path: string) {
  const router = createMemoryRouter(appRoutes, { initialEntries: [path] });
  render(<QueryClientProvider client={testQueryClient()}><RouterProvider router={router} /></QueryClientProvider>);
  return router;
}

async function answer(text: string) {
  const user = userEvent.setup();
  const box = screen.getByRole("textbox", { name: "Your answer" });
  await user.clear(box);
  await user.type(box, `${text}{Enter}`);
}

// The lesson screen is a lazy route: load it once here so its first load is not charged to the first test's wait (as in everyStep.test.tsx).
beforeAll(async () => { await import("./LessonScreen"); await import("../../content/guideGlossary"); });
beforeEach(() => { fakeEventSource(); localStorage.clear(); });
afterEach(cleanup);

describe("the context window, on the learner's own text and model", () => {
  // 100 tokens of text and a window of 64: the first 36 are never read.
  const tokens = Array.from({ length: 100 }, (_, index) => ({ id: 100 + index, text: `t${index} ` }));
  const read: number[][] = [];
  const steps: unknown[] = [];
  const odds = (top: number) => ({ raw: [{ id: top, text: ` w${top}`, logit: 2, prob: 0.3 }, { id: 32, text: " ", logit: 1, prob: 0.1 }], adjusted: [] });
  const routes: Routes = {
    [`POST /api/runs/${FAKE_RUN.id}/encode`]: { body: { tokens, unknown: [] } },
    "POST /api/inspect": init => {
      const ids: number[] = JSON.parse(String(init!.body)).ids;
      read.push(ids);
      steps.push(JSON.parse(String(init!.body)).step);
      const kept = ids.slice(-64);
      return { body: { tokens: kept.map(id => ({ id, text: `t${id - 100} ` })), arch: { vocab_size: 300, block_size: 64 }, truncated: ids.length > 64, unknown: [], position: kept.length - 1,
        odds: odds(kept[0]! === 136 ? 7 : kept[0]!) } };
    },
  };

  it("marks each token dropped, outside the window or read", () => {
    expect(windowPlaces(5, 1, 3)).toEqual(["dropped", "outside", "read", "read", "read"]);
    expect(windowPlaces(5, 3, 3)).toEqual(["dropped", "dropped", "dropped", "read", "read"]);
  });

  it("drops tokens from the start with a slider: the chances stay the same until a token the model read is gone", async () => {
    lab(routes);
    open(`${WRITES}/context-window?step=2`);
    const slider = await screen.findByRole("slider", { name: "Tokens dropped from the start" });
    expect(screen.getByText(/Dropped/).textContent).toContain("Dropped 0, outside the window 36, read 64.");
    expect(await screen.findByText("The same chances as with nothing dropped: every token it reads is still there.")).toBeVisible();
    fireEvent.change(slider, { target: { value: "36" } });
    await waitFor(() => expect(screen.getByText(/Dropped/).textContent).toContain("Dropped 36, outside the window 0, read 64."));
    await waitFor(() => expect(read.some(ids => ids.length === 64 && ids[0] === 136)).toBe(true));
    expect(await screen.findByText("The same chances as with nothing dropped: every token it reads is still there.")).toBeVisible();
    fireEvent.change(slider, { target: { value: "37" } });
    expect(await screen.findByText(/^Different from the chances with nothing dropped: a token it read is gone\./)).toHaveTextContent(
      "Its top token is now “ w137” at 30.0%; with nothing dropped it was “ w7” at 30.0%.");
    expect(screen.getByRole("list", { name: /five likeliest next tokens with 37 dropped/ })).toBeVisible();
    // Every reading names the run's latest saved step, so a run still training cannot save a
    // new step between two readings and make them differ for that reason alone.
    expect(new Set(steps)).toEqual(new Set([500]));
    expectEveryControlExplained();
    // The answer is the text's tokens less the context: 36.
    await answer("37");
    expect(await screen.findByRole("group", { name: /^Not quite/ })).toBeVisible();
    await answer("36");
    expect(await screen.findByRole("group", { name: "Right: 36" })).toBeVisible();
  });

  it("runs the first and the last window-full of tokens and shows which gives the whole text's chances", async () => {
    const user = userEvent.setup();
    lab(routes);
    open(`${WRITES}/context-window?step=3`);
    await user.click(await screen.findByRole("button", { name: "Only its first tokens" }));
    await user.click(screen.getByRole("button", { name: "Run it and compare" }));
    const reveal = await screen.findByRole("group", { name: "Your prediction does not match: your model reads the last tokens" });
    expect(reveal).toHaveTextContent("You predicted “Only its first tokens”.");
    expect(reveal).toHaveTextContent("The text is 100 tokens; your model's window is 64.");
    expect(reveal).toHaveTextContent("Only its last 64 tokens: the same chances as the whole text.");
    expect(reveal).toHaveTextContent("Only its first 64 tokens: different: its top token is “ w100”, 30.0%.");
    expect(reveal).toHaveTextContent("Keeping the start would throw away");
    expect(read.some(ids => ids.length === 64 && ids[0] === 100)).toBe(true);
    await waitFor(() => expect(posts.map(post => post.result)).toEqual(["seen", "done"]));
  });
});

describe("top-k, on the learner's own model", () => {
  it("asks for the chances picking would use with top-k, and draws every token past the k likeliest at 0", async () => {
    const user = userEvent.setup();
    const asked: (number | undefined)[] = [];
    const raw = [{ id: 1, text: " be", logit: 2, prob: 0.3 }, { id: 2, text: " go", logit: 1, prob: 0.1 }];
    lab({ "POST /api/inspect": init => {
      const topK = JSON.parse(String(init!.body)).top_k as number | undefined;
      asked.push(topK);
      const adjusted = topK === 1 ? [{ ...raw[0]!, prob: 1 }, { ...raw[1]!, prob: 0 }] : raw;
      return { body: { tokens: [], arch: { vocab_size: 300, block_size: 64 }, truncated: false, unknown: [], position: 0, odds: { raw, adjusted } } };
    } });
    open(`${WRITES}/sampling?step=5`);
    expect(await screen.findByRole("list", { name: "Next-token chances at temperature 1" })).toHaveTextContent("30.0%");
    await user.click(screen.getByRole("button", { name: "Top-k 1" }));
    const bars = await screen.findByRole("list", { name: "Next-token chances with top-k 1" });
    expect(bars).toHaveTextContent("100.0%");
    expect(bars).toHaveTextContent("0.0%");
    expect(screen.getByText("Scale: the longest bar is a chance of 1. The number beside each bar is its true chance.")).toBeVisible();
    expect(asked).toEqual([undefined, 1]);
    expectEveryControlExplained();
  });
});

describe("IDs and rows, in the learner's own tokeniser and model", () => {
  it("looks up an ID: a byte, a learned join, and an ID past the end", async () => {
    const user = userEvent.setup();
    lab();
    open(`${WRITES}/tokens-to-numbers?step=4`);
    const box = await screen.findByRole("textbox", { name: "Token ID to look up" });
    const answer = () => box.closest("figure")!.querySelector(".course-vocab__answer")!;
    await waitFor(() => expect(answer()).toHaveTextContent("ID 260 is “j260”, join number 5 that fitting learned: “t” + “h”, side by side 46 times in the text when it was chosen."));
    await user.clear(box);
    await user.type(box, "97");
    expect(answer()).toHaveTextContent("ID 97 is “a”, a single byte.");
    await user.clear(box);
    await user.type(box, "300");
    expect(answer()).toHaveTextContent("Your tokeniser has no ID 300: its IDs run from 0 to 299.");
    expectEveryControlExplained();
  });

  it("asks for the largest ID, worked out from the learner's vocabulary", async () => {
    lab();
    open(`${WRITES}/tokens-to-numbers?step=3`);
    await screen.findByRole("textbox", { name: "Token ID to look up" });
    await answer("300");
    expect(await screen.findByRole("group", { name: /^Not quite/ })).toBeVisible();
    await answer("299");
    expect(await screen.findByRole("group", { name: "Right: 299" })).toBeVisible();
  });

  it("draws a token's row as coloured numbers, with its nearest rows, and asks for the model's width", async () => {
    lab();
    open(`${WRITES}/tokens-to-numbers?step=6`);
    const row = await screen.findByRole("list", { name: /^The 64 numbers of row/ });
    const cells = within(row).getAllByRole("listitem");
    expect(cells).toHaveLength(64);
    expect(cells[0]).toHaveTextContent("−0.80");
    expect(cells[0]).toHaveAttribute("data-shade", "-4");
    expect(await screen.findByText("“ wet”")).toBeVisible();
    expect(shade(0.1, 0.8)).toBe(1);
    expect(shade(-0.8, 0.8)).toBe(-4);
    await answer("64");
    expect(await screen.findByRole("group", { name: "Right: 64" })).toBeVisible();
    expectEveryControlExplained();
  });
});

describe("one training step and the schedule, on the learner's own run", () => {
  it.each([false, true])("keeps keyboard focus in place when one update arrives (moved elsewhere: %s)", async moved => {
    const user = userEvent.setup();
    let release!: () => void;
    const ready = new Promise<void>(resolve => { release = resolve; });
    lab({ [`POST /api/runs/${FAKE_RUN.id}/one-step`]: async () => {
      await ready;
      return EVERY_STEP_FAKES[`POST /api/runs/${FAKE_RUN.id}/one-step`] as { body: unknown };
    } });
    open(`${LEARNS}/one-training-step?step=2`);
    const take = await screen.findByRole("button", { name: "Take one real update" });
    take.focus();
    await user.keyboard("{Enter}");
    const other = screen.getByRole("button", { name: "Lower" });
    if (moved) other.focus();
    release();
    const part = await screen.findByText((_, element) => element?.className === "course-update__where" && element.textContent === "Part 1 of 3: The batch");
    expect(moved ? other : part).toHaveFocus();
    if (!moved) {
      await user.tab();
      expect(screen.getByRole("button", { name: "Next part" })).toHaveFocus();
      await user.keyboard("{Enter}");
      expect(screen.getByText(/Loss on the whole batch/)).toBeVisible();
    }
  });

  it("takes one real update only when asked, steps through its parts, then reveals the batch's loss afterwards", async () => {
    const user = userEvent.setup();
    let taken = 0;
    lab({ [`POST /api/runs/${FAKE_RUN.id}/one-step`]: init => { taken += 1; expect(JSON.parse(String(init!.body))).toEqual({ step: 250, seed: null, steps: 1, weight: "largest" }); return EVERY_STEP_FAKES[`POST /api/runs/${FAKE_RUN.id}/one-step`] as { body: unknown }; } });
    open(`${LEARNS}/one-training-step?step=2`);
    const take = await screen.findByRole("button", { name: "Take one real update" });
    expect(taken).toBe(0);
    expectEveryControlExplained();
    await user.click(take);
    expect(await screen.findByText((_, element) => element?.className === "course-update__where" && element.textContent === "Part 1 of 3: The batch")).toBeVisible();
    expect(screen.getByRole("list", { name: /first window: each input token/ })).toHaveTextContent("“K”");
    // The run's own update (from the checkpoint before its last), so its own batch: not one it "would have drawn".
    expect(screen.getByText(/windows of .* tokens of your training text/)).toHaveTextContent("the batch your run drew for this update");
    await user.click(screen.getByRole("button", { name: "Next part" }));
    expect(screen.getByText(/Loss on the whole batch/)).toHaveTextContent("2.31");
    await user.click(screen.getByRole("button", { name: "Next part" }));
    expect(screen.getByRole("list", { name: "Gradient size of each tensor, largest first" })).toBeVisible();
    // The weight's update is a later step's prediction, so this widget stops at the gradients.
    expect(screen.getByRole("button", { name: "Next part" })).toBeDisabled();
    expect(screen.queryByText("lm_head.weight[3, 7]")).toBeNull();
    expect(screen.queryByText(/2\.28/)).toBeNull();
    await user.click(screen.getByRole("button", { name: "Lower" }));
    await user.click(screen.getByRole("button", { name: "Run it and compare" }));
    const reveal = await screen.findByRole("group", { name: "Your prediction matches: the loss went lower" });
    expect(reveal).toHaveTextContent("before the update 2.3, after it 2.28: lower by 0.02.");
    expect(taken).toBe(1);
  });

  it("shows one real weight and its gradient, then reveals it moved against the gradient, with AdamW's own sum", async () => {
    const user = userEvent.setup();
    let taken = 0;
    lab({ [`POST /api/runs/${FAKE_RUN.id}/one-step`]: () => { taken += 1; return EVERY_STEP_FAKES[`POST /api/runs/${FAKE_RUN.id}/one-step`] as { body: unknown }; } });
    open(`${LEARNS}/one-training-step?step=5`);
    await user.click(await screen.findByRole("button", { name: "Take one real update" }));
    expect(await screen.findByText("lm_head.weight[3, 7]")).toBeVisible();
    expect(screen.getByText(/^The gradient is positive/)).toHaveTextContent("raising this weight a little would raise this batch's loss");
    expect(screen.queryByText(/0\.1197/)).toBeNull();
    await user.click(screen.getByRole("button", { name: /^With its gradient/ }));
    await user.click(screen.getByRole("button", { name: "Run it and compare" }));
    const reveal = await screen.findByRole("group", { name: "Your prediction does not match: it moved against its gradient" });
    expect(reveal).toHaveTextContent("the weight went from 0.12 to 0.1197, down by 0.0003");
    // AdamW's step is lr × m̂ / (√v̂ + ε), not lr × gradient, and weight decay takes a little more.
    expect(reveal).toHaveTextContent("It takes the learning rate × m̂ ÷ (√v̂ + ε) off it");
    expect(reveal).toHaveTextContent("here 0.05, the same sign as this gradient");
    expect(reveal).toHaveTextContent("0.12 − (0.0000036) − (0.0003) = 0.119696");
    expect(reveal).toHaveTextContent("AdamW's steps are usually near the learning rate or below it");
    expect(taken).toBe(1);
  });

  it("finds the update where the recorded learning rate peaked", async () => {
    const points = schedulePoints([{ step: 1, lr: 1 }, { step: 2, lr: 3 }, { step: 3, lr: 3 }, { step: 4, lr: 0.3 }]);
    expect(points.peak).toEqual({ step: 2, lr: 3 });
    expect(points.share).toBeCloseTo(0.1, 12);
    lab();
    open(`${LEARNS}/one-training-step?step=6`);
    expect(await screen.findByText(/its warm-up setting is/)).toBeVisible();
    expect(screen.queryByText(/Its peak/)).toBeNull();
    await answer("5");
    expect(await screen.findByRole("group", { name: /^Not quite/ })).toBeVisible();
    await answer("4");
    expect(await screen.findByRole("group", { name: "Right: 4" })).toBeVisible();
    cleanup();
    lab();
    open(`${LEARNS}/descent-on-your-run?step=4`);
    expect(await screen.findByText(/Its peak/)).toHaveTextContent("Its peak, 0.003, was at update 4; at its last update, 5, it was 0.0003, 0.1 of the peak.");
  });
});

describe("overfitting, on a recorded run", () => {
  it("reads both losses at each evaluation, says where they came from, and asks where validation was lowest", async () => {
    lab();
    open(`${LEARNS}/held-back-text?step=3`);
    const slider = await screen.findByRole("slider", { name: "Evaluation to read" });
    const reading = () => document.querySelector(".course-overfit__reading")!;
    expect(reading()).toHaveTextContent("At update 50: training 2.571, validation 2.605, gap 0.034.");
    fireEvent.change(slider, { target: { value: "14" } });
    expect(reading()).toHaveTextContent("At update 750: training 1.314, validation 1.792, gap 0.478.");
    expect(screen.getByText(/Recorded on 29 November 2026 by the lab's overfitting experiment/)).toBeVisible();
    expectEveryControlExplained();
    await answer("750");
    expect(await screen.findByRole("group", { name: "Right: 750" })).toBeVisible();
  });
});

describe("the loss, worked out on the learner's own first batch", () => {
  // Two windows of two positions: penalties 2, 4, 6, 8, so their average is 5, and the run recorded 5 for update 1.
  const FIRST = {
    ...(EVERY_STEP_FAKES[`POST /api/runs/${FAKE_RUN.id}/one-step`] as { body: Record<string, unknown> }).body,
    from_step: 0, step: 1, batch_size: 2,
    batch: [{ inputs: [{ id: 1, text: "T" }, { id: 2, text: "h" }], targets: [{ id: 2, text: "h" }, { id: 3, text: "e" }] },
      { inputs: [{ id: 4, text: "a" }, { id: 5, text: "b" }], targets: [{ id: 5, text: "b" }, { id: 6, text: "c" }] }],
    forward: { loss: 5, per_position: [[2, 4], [6, 8]] },
  };
  const sent: unknown[] = [];
  const routes: Routes = {
    [`POST /api/runs/${FAKE_RUN.id}/one-step`]: init => { sent.push(JSON.parse(String(init!.body))); return { body: FIRST }; },
    [`/api/runs/${FAKE_RUN.id}/metrics`]: { body: { steps: [{ type: "run.step", step: 1, loss: 5.0000001, lr: 0.001 }, { type: "run.step", step: 2, loss: 4.9, lr: 0.002 }], evals: [] } },
  };

  it("scores the first batch only when asked, from saved step 0, and checks the penalty the learner works out", async () => {
    const user = userEvent.setup();
    sent.length = 0;
    lab(routes);
    open(`${LEARNS}/loss-and-ln-v?step=2`);
    const score = await screen.findByRole("button", { name: "Score your run's first batch" });
    expect(sent).toEqual([]);
    expectEveryControlExplained();
    await user.click(score);
    expect(sent).toEqual([{ step: 0, seed: null, steps: 1, weight: "largest" }]);
    await user.click(await screen.findByRole("button", { name: /^Position 1: ?“h”$/ }));
    // The chance behind a penalty of 4 is e^−4 = 0.01832 (to four figures).
    expect(screen.getByText(/^After /)).toHaveTextContent("After “Th”, the real next token was “e”. Your run gave it a chance of p = 0.01832.");
    const box = screen.getByRole("textbox", { name: "Its penalty, −ln p" });
    await user.type(box, "1.737{Enter}");
    expect(await screen.findByRole("group", { name: "Not quite: 1.737 is too low" })).toBeVisible();
    expect(posts.filter(post => post.step === "your-penalty" && post.result === "done")).toEqual([]);
    await user.clear(box);
    await user.type(box, "4.0{Enter}");
    expect(await screen.findByRole("group", { name: "Right: −ln 0.01832 = 4" })).toBeVisible();
    await waitFor(() => expect(posts).toContainEqual({ lesson: "loss-and-ln-v", step: "your-penalty", result: "done" }));
    expect(screen.getByText(/saved step 0 \(its random starting weights\)/)).toBeVisible();
  });

  it("draws every penalty, then shows the recorded loss is their average", async () => {
    const user = userEvent.setup();
    lab(routes);
    open(`${LEARNS}/loss-and-ln-v?step=4`);
    await user.click(await screen.findByRole("button", { name: "Score your run's first batch" }));
    expect(await screen.findByText(/Every one of the batch's 4 penalties/)).toHaveTextContent("2 windows of 2 positions, from 2 to 8.");
    await user.click(screen.getByRole("button", { name: "Their sum" }));
    await user.click(screen.getByRole("button", { name: "Run it and compare" }));
    const reveal = await screen.findByRole("group", { name: "Your prediction does not match: the loss is the average of the penalties" });
    expect(reveal).toHaveTextContent("Average of the 4 penalties, worked out here: 5");
    expect(reveal).toHaveTextContent("Their sum: 20");
    expect(reveal).toHaveTextContent("The loss your run recorded for update 1 as it trained: 5");
  });

  it("judges a batch larger than the windows the lab sends by the replay's loss on the whole batch", async () => {
    // The lab sends 2 of 8 windows (penalties 2, 4, 6, 8, average 5); the replay's loss on all 8 was 5.5, as the run recorded.
    const user = userEvent.setup();
    lab({ ...routes,
      [`POST /api/runs/${FAKE_RUN.id}/one-step`]: { body: { ...FIRST, batch_size: 8, forward: { loss: 5.5, per_position: [[2, 4], [6, 8]] } } },
      [`/api/runs/${FAKE_RUN.id}/metrics`]: { body: { steps: [{ type: "run.step", step: 1, loss: 5.5000001, lr: 0.001 }], evals: [] } } });
    open(`${LEARNS}/loss-and-ln-v?step=4`);
    await user.click(await screen.findByRole("button", { name: "Score your run's first batch" }));
    expect(await screen.findByText(/The penalties of the first 2 of its 8 windows/)).toBeVisible();
    await user.click(screen.getByRole("button", { name: "Their average" }));
    await user.click(screen.getByRole("button", { name: "Run it and compare" }));
    const reveal = await screen.findByRole("group", { name: "Your prediction matches: the loss is the average of the penalties" });
    expect(reveal).toHaveTextContent("Average of the shown 4 penalties, worked out here: 5");
    expect(reveal).toHaveTextContent("The replay's loss on the whole batch, the average of all 8 windows' 16 penalties: 5.5");
    expect(reveal).toHaveTextContent("The loss your run recorded for update 1 as it trained: 5.5");
  });
});

describe("held-back text and two runs, from the learner's own lab", () => {
  it("shows the dataset's size, then reveals the lab's own split and the opening of the held-back text", async () => {
    const user = userEvent.setup();
    lab();
    open(`${LEARNS}/held-back-text?step=1`);
    expect(await screen.findByText("19,779")).toBeVisible();
    expect(screen.queryByText(/1,977/)).toBeNull();
    const box = screen.getByRole("textbox", { name: "Your prediction" });
    await user.type(box, "500{Enter}");
    const reveal = await screen.findByRole("group", { name: "The lab held back 1,977 characters" });
    expect(reveal).toHaveTextContent("Training text: 17,802 characters");
    expect(reveal).toHaveTextContent("Held back for validation: 1,977 characters, 10.0% of 19,779");
    expect(reveal).toHaveTextContent("The held-back text begins: “aves power and stops the news…”");
  });

  const older = { ...FAKE_RUN, id: "dddddddddddd", step: 24, total_steps: 24, created_at: "2026-12-06T09:00:00+00:00", config: { ...FAKE_RUN.config, steps: 24 } };
  const losses = (val: number) => ({ body: { steps: [], tokens_per_step: 256, evals: [{ step: 0, train_loss: 5.7, val_loss: 5.7, sample: "" }, { step: 24, train_loss: val - 0.1, val_loss: val, sample: "" }] } });
  const two: Routes = {
    "/api/runs": { body: [FAKE_RUN, older] },
    [`/api/runs/${FAKE_RUN.id}/losses`]: losses(2.4),
    [`/api/runs/${older.id}/losses`]: losses(4.2),
  };

  it("sets the two newest finished runs' settings side by side, the one that differs first, and reveals which ended lower", async () => {
    const user = userEvent.setup();
    lab(two);
    open(`${LEARNS}/held-back-text?step=5`);
    const table = await screen.findByRole("table", { name: "The two runs' settings, the ones that differ first" });
    const first = within(table).getAllByRole("row")[1]!;
    expect(first).toHaveTextContent("Updates · differs50024");
    expect(screen.getByText(/They differ in one setting: updates\./)).toBeVisible();
    await user.click(screen.getByRole("button", { name: "Run B, the older one" }));
    await user.click(screen.getByRole("button", { name: "Run it and compare" }));
    const reveal = await screen.findByRole("group", { name: "Your prediction does not match: run A ends lower" });
    expect(reveal).toHaveTextContent("validation loss 2.400 at update 24");
    expect(reveal).toHaveTextContent("validation loss 4.200 at update 24");
    expect(reveal).not.toHaveTextContent("not like for like");
  });

  it("writes the two runs' learning rates as plain decimals, never rounded away to 0 (lab-1tt)", async () => {
    const slower = { ...older, config: { ...older.config, steps: FAKE_RUN.config.steps, learning_rate: 0.0003 } };
    lab({ ...two, "/api/runs": { body: [{ ...FAKE_RUN, config: { ...FAKE_RUN.config, learning_rate: 0.00006 } }, slower] }, [`/api/runs/${slower.id}/losses`]: losses(4.2) });
    open(`${LEARNS}/held-back-text?step=5`);
    const table = await screen.findByRole("table", { name: "The two runs' settings, the ones that differ first" });
    const rate = within(table).getAllByRole("row")[1]!;
    expect(within(rate).getAllByRole("cell").map(cell => cell.textContent)).toEqual(["0.00006", "0.0003"]);
  });

  it("writes every other differing setting with all its digits, so two different values never both read 0", async () => {
    const decayed = { ...older, config: { ...older.config, steps: FAKE_RUN.config.steps, weight_decay: 0.0002 } };
    lab({ ...two, "/api/runs": { body: [{ ...FAKE_RUN, config: { ...FAKE_RUN.config, weight_decay: 0.0001 } }, decayed] }, [`/api/runs/${decayed.id}/losses`]: losses(4.2) });
    open(`${LEARNS}/held-back-text?step=5`);
    const table = await screen.findByRole("table", { name: "The two runs' settings, the ones that differ first" });
    const decay = within(table).getAllByRole("row")[1]!;
    expect(within(decay).getAllByRole("cell").map(cell => cell.textContent)).toEqual(["0.0001", "0.0002"]);
  });

  it("counts every setting that changes training or its measurement, clipping and batch drawing among them", async () => {
    const clipped = { ...older, config: { ...older.config, steps: FAKE_RUN.config.steps, grad_clip: 0.5, sampling: "epochs", eval_iters: 7 } };
    lab({ ...two, "/api/runs": { body: [FAKE_RUN, clipped] }, [`/api/runs/${clipped.id}/losses`]: losses(4.2) });
    open(`${LEARNS}/held-back-text?step=5`);
    expect(await screen.findByText(/They differ in 3 settings: gradient clipping, batches drawn, evaluation batches\./)).toBeVisible();
  });

  it("says what is missing when the lab holds one finished run, and draws both runs' curves when it holds two", async () => {
    lab();
    open(`${LEARNS}/held-back-text?step=5`);
    expect(await screen.findByText(/the lab holds one\. The step before this one says how to make another\./)).toBeVisible();
    cleanup();
    lab(two);
    open(`${LEARNS}/held-back-text?step=6`);
    expect(await screen.findByText(/^A at update 24: training 2\.300, validation 2\.400, gap 0\.100\./)).toBeVisible();
  });
});

describe("fine-tuning and adapters, on a model tree's real measurements", () => {
  const LESSON = `${LEARNS}/fine-tuning-and-adapters`;
  const none: Routes = { "/api/model-tree/trees": { body: [] } };

  it("reads the recorded tree, labelled with its machine and date, when the lab has none", async () => {
    const user = userEvent.setup();
    lab(none);
    open(`${LESSON}?step=1`);
    expect(await screen.findByText(/^Recorded on 6 December 2026 on the owner's Mac \(Apple M2 Max.*Your lab has no model tree yet/)).toBeVisible();
    expect(screen.getByText("28,480")).toBeVisible();
    await user.click(screen.getByRole("button", { name: "Only the attention layers' numbers" }));
    await user.click(screen.getByRole("button", { name: "Run it and compare" }));
    const reveal = await screen.findByRole("group", { name: "Your prediction does not match: the full fine-tune changed 28,480 of 28,480 numbers" });
    expect(reveal).toHaveTextContent("its file is as large as the base's: 116,320 bytes");
    expect(reveal).toHaveTextContent("The adapter, for comparison, learned 1,536 numbers");
  });

  it("says why it reads the recorded tree when every tree of the lab's is private", async () => {
    lab({ "/api/model-tree/trees": { body: [{ id: "0123456789abcdef0123456789abcdef", made_at: "2026-12-06T10:00:00+00:00", fine_tune_run: "dddddddddddd", private: true, dataset: null, rank: 4 }] } });
    open(`${LESSON}?step=1`);
    expect(await screen.findByText(/^Recorded on 6 December 2026 .* Your model trees were grown from private data, so they are shown only on the Model tree screen, after you confirm\.$/)).toBeVisible();
  });

  it("reads the learner's own newest tree when there is one, and asks r × (inputs + outputs) for its real layer", async () => {
    lab();
    open(`${LESSON}?step=4`);
    expect(await screen.findByText(/^From your newest model tree, grown .* on “A dry summer”\./)).toBeVisible();
    expect(screen.getByText("32 outputs × 32 inputs")).toBeVisible();
    await answer("1024");
    expect(await screen.findByRole("group", { name: "Not quite: 1024 is too high" })).toBeVisible();
    await answer("256");
    const right = await screen.findByRole("group", { name: "Right: 256" });
    // The source ends with one full stop, not the tree source's and Fill's both.
    expect(right).toHaveTextContent(/A dry summer”\.Next step/);
  });

  it("reveals the merge's loss, the quantised files' sizes and the lowest held-back loss", async () => {
    const user = userEvent.setup();
    lab(none);
    open(`${LESSON}?step=5`);
    await user.click(await screen.findByRole("button", { name: "The same, up to rounding" }));
    await user.click(screen.getByRole("button", { name: "Run it and compare" }));
    const merged = await screen.findByRole("group", { name: "Your prediction matches: the same, up to rounding" });
    expect(merged).toHaveTextContent("On 5,120 held-back positions their scores differed by at most 0.00000143, within the lab's tolerance of 0.0001.");
    expect(merged).toHaveTextContent("Merging changed 8,192 of the base's numbers");
    cleanup();
    lab(none);
    open(`${LESSON}?step=6`);
    const box = await screen.findByRole("textbox", { name: "Your prediction" });
    await user.type(box, "12.5{Enter}");
    const quant = await screen.findByRole("group", { name: "The 4-bit file is 21.4% of the merged model's" });
    expect(quant).toHaveTextContent("4-bit copy: 24,934 bytes (21.4%), loss 3.0782");
    expect(quant).toHaveTextContent("the held-back loss moved by +0.0005 at 8 bits and +0.0026 at 4 bits");
    expect(quant).toHaveTextContent("8-bit copy: 38,758 bytes (33.3%), loss 3.0761");
    cleanup();
    lab(none);
    open(`${LESSON}?step=7`);
    await user.click(await screen.findByRole("button", { name: "The adapter" }));
    await user.click(screen.getByRole("button", { name: "Run it and compare" }));
    const lowest = await screen.findByRole("group", { name: "Your prediction does not match: the full fine-tune scored lowest" });
    expect(within(lowest).getByRole("list", { name: "Every model in the tree, lowest held-back loss first" })).toHaveTextContent(/^the full fine-tune: 1\.6484the average/);
  });
});

describe("a system line and a message, laid out as the lab's chat lays them out", () => {
  const ASSISTANT_COURSE = "/courses/from-model-to-assistant";
  const tokens = (text: string) => [...text].map(char => ({ id: char.charCodeAt(0), text: char }));
  const script = (system: string, message: string) => {
    const lines = [...(system.trim() ? [`${system}\n`] : []), `You: ${message.replace(/\n/g, " ")}\n`, "Model:"];
    let start = 0;
    const segments = lines.map((line, index) => { const segment = { kind: index === lines.length - 1 ? "cue" : system.trim() && index === 0 ? "system" : "you", turn: 0, start, tokens: line.length }; start += line.length; return segment; });
    return { run_id: FAKE_RUN.id, prompt: lines.join(""), tokens: tokens(lines.join("")), segments, unknown_id: null };
  };
  const sent: { system: string; message: string; run_id: string }[] = [];
  const routes: Routes = { "POST /api/courses/chat-script": init => { const body = JSON.parse(String(init!.body)); sent.push(body); return { body: script(body.system, body.message) }; } };

  it("shows the exact text and token IDs for the learner's own lines, only when asked, then reveals that only the system line's tokens change", async () => {
    const user = userEvent.setup();
    sent.length = 0;
    lab({ ...routes, "POST /api/courses/from-model-to-assistant/steps": () => ({ body: { course: "from-model-to-assistant", steps: {}, last: null, updated_at: null } }) });
    open(`${ASSISTANT_COURSE}/conversations-as-text?step=4`);
    const system = await screen.findByRole("textbox", { name: "System line" });
    expectEveryControlExplained();
    await user.clear(system);
    await user.type(system, "Be kind.");
    expect(sent).toEqual([]);
    await user.click(screen.getByRole("button", { name: "Show the script" }));
    expect(sent).toEqual([{ run_id: FAKE_RUN.id, system: "Be kind.", message: "Where is the torch?" }]);
    const lines = await screen.findByRole("list", { name: "The script line by line, each token with its ID" });
    expect(within(lines).getAllByRole("listitem").map(item => item.firstChild?.textContent)).toEqual(["System line, tokens 0 to 8", "Your message, tokens 9 to 33", "Where the reply begins, tokens 34 to 39"]);
    await user.click(screen.getByRole("button", { name: "Every token's ID changes" }));
    await user.click(screen.getByRole("button", { name: "Run it and compare" }));
    const reveal = await screen.findByRole("group", { name: "Your prediction does not match: only the system line's tokens changed" });
    expect(reveal).toHaveTextContent("The system line went from 30 tokens to 25. Your message and the “Model:” cue kept every ID; they start 5 places earlier.");
    expect(screen.queryByText(/has no entry for/)).toBeNull();
  });

  it("says what “�” is when a character tokeniser has no entry for some of the script's characters", async () => {
    // A character tokeniser made from lower-case text: “Y” and “M” are its unknown token, ID 0, as in the lab.
    const user = userEvent.setup();
    const unknown = (body: { system: string; message: string }) => {
      const made = script(body.system, body.message);
      return { ...made, unknown_id: 0, tokens: made.tokens.map(token => /[A-Z]/.test(token.text) ? { id: 0, text: "\uFFFD" } : token) };
    };
    lab({ "POST /api/courses/chat-script": init => ({ body: unknown(JSON.parse(String(init!.body))) }) });
    open(`${ASSISTANT_COURSE}/conversations-as-text?step=4`);
    await user.click(await screen.findByRole("button", { name: "Show the script" }));
    expect(await screen.findByText("“�” is your tokeniser's unknown token, ID 0: 4 of the script's tokens are text it has no entry for, and your model reads each of them as that one ID.")).toBeVisible();
  });
});
