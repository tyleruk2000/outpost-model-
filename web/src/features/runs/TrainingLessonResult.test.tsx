import { screen, within } from "@testing-library/react";
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import { Route, Routes } from "react-router";
import { beforeEach, expect, it } from "vitest";
import type { RunInfo, RunMetrics } from "../../api/types";
import { limitsQuery } from "../../api/limits";
import { fakeEventSource, fakeFetch, LIMITS } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp, testQueryClient } from "../../test/render";
import { RunView } from "./RunView";

const RUN = "585858585858";
const CREATED = "2026-11-30T12:00:00+00:00";
const run: RunInfo = {
  id: RUN, kind: "gpt", status: "finished", step: 24, total_steps: 24, error: null,
  created_at: CREATED, checkpoints: [0, 12, 24], last_train_loss: 2, last_val_loss: 4,
  config: { training_lesson: 1, trained_on: { training_lesson: 1 } },
};
const metrics: RunMetrics = {
  steps: [],
  evals: [0, 12, 24].map(step => ({ type: "run.eval", run_id: RUN, step, sample: `sample at ${step}`, train_loss: 2, val_loss: 3, layers: [] })),
};

beforeEach(fakeEventSource);

// Upper bounds for the run's page to draw on a heavily loaded machine (the first render
// loads the whole run view). A page that draws is not waited for any longer; one that
// never shows the lesson still fails, naming what it looked for.
const DRAWN = { timeout: 15_000 };
const TEST_SECONDS = 30_000;

it("explains the two checkpoints, the text and the compare button of a training lesson", async () => {
  fakeFetch({
    "/api/kinds": { body: [] },
    [`/api/runs/${RUN}`]: { body: run },
    [`/api/runs/${RUN}/metrics`]: { body: metrics },
    [`/api/runs/${RUN}/hardware`]: { body: [] },
  });
  renderWithApp(<Routes><Route path="/runs/:id" element={<RunView />} /></Routes>, { path: `/runs/${RUN}` });
  const form = await screen.findByRole("region", { name: "From saved starting weights to trained weights" }, DRAWN);
  expect(within(form).getByRole("combobox", { name: "Earlier checkpoint" })).toHaveValue("0");
  expect(within(form).getByRole("combobox", { name: "Later checkpoint" })).toHaveValue("24");
  expect(within(form).getByRole("textbox", { name: "Text to continue" })).toHaveAccessibleDescription(/0 of 1024 bytes/);
  expectEveryControlExplained();
  await expectGlossaryAtFirstUseSoon();
}, TEST_SECONDS);

it("reads the prompt's byte limit from the server's limits", async () => {
  const client = testQueryClient();
  client.setQueryData(limitsQuery.queryKey, { ...LIMITS, text: { ...LIMITS.text, training_lesson_prompt: { bytes: 10, characters: null } } });
  fakeFetch({
    "/api/kinds": { body: [] },
    [`/api/runs/${RUN}`]: { body: run },
    [`/api/runs/${RUN}/metrics`]: { body: metrics },
    [`/api/runs/${RUN}/hardware`]: { body: [] },
  });
  renderWithApp(<Routes><Route path="/runs/:id" element={<RunView />} /></Routes>, { path: `/runs/${RUN}`, client });
  const form = await screen.findByRole("region", { name: "From saved starting weights to trained weights" }, DRAWN);
  const box = within(form).getByRole("textbox", { name: "Text to continue" });
  await screen.findByText(/0 of 10 bytes/, {}, DRAWN);
  expect(box).toHaveAccessibleDescription(/0 of 10 bytes/);
}, TEST_SECONDS);
