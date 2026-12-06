/**
 * A lab for `everyStep.test.tsx`: one byte-pair tokeniser and one finished Tiny GPT run,
 * with answers for every request a course step makes. A course that adds a widget or a
 * check that asks the server something new adds its fake here.
 */
import { COURSES } from "../../content/courses";
import { lessonsOf } from "../../content/courses/types";
import type { Routes } from "../../test/fakes";

const AT = "2026-12-06T10:00:00+00:00";
export const FAKE_TOKENISER = { id: "bbbbbbbbbbbb", dataset_id: "aaaaaaaaaaaa", status: "ready", type: "bpe", vocab_size: 300, created_at: AT, error: null };
export const FAKE_RUN = {
  id: "cccccccccccc", kind: "gpt", status: "finished", step: 500, total_steps: 500, checkpoints: [0, 250, 500], steps_available: [0, 250, 500],
  created_at: AT, last_train_loss: 2.1, last_val_loss: 2.4, error: null,
  config: { dataset_id: "aaaaaaaaaaaa", tokeniser_id: "bbbbbbbbbbbb", block_size: 64, n_layer: 2, n_head: 2, n_embd: 64, steps: 500 },
};
const candidates = [{ id: 270, text: " dark", logit: 3, prob: 0.4 }, { id: 32, text: " ", logit: 2, prob: 0.2 }];
const inspect = { tokens: [{ id: 75, text: "K" }], arch: { kind: "gpt", vocab_size: 300, block_size: 64, n_layer: 2, n_head: 2, n_embd: 64 },
  truncated: false, unknown: [], position: 0, odds: { raw: candidates, adjusted: candidates } };

export const EVERY_STEP_FAKES: Routes = {
  "/api/system": { body: { device: "cpu", devices: ["cpu"], threads: 1, torch_version: "2", data_dir: "/tmp/lab", machine: "here" } },
  "/api/courses/progress": { body: { courses: {} } },
  "/api/runs": { body: [FAKE_RUN] },
  "/api/tokenisers": { body: [FAKE_TOKENISER] },
  "/api/datasets": { body: [] },
  [`POST /api/tokenisers/${FAKE_TOKENISER.id}/encode`]: { body: { tokens: [{ id: 97, text: "a" }], unknown: [] } },
  "POST /api/inspect": { body: inspect },
  [`POST /api/runs/${FAKE_RUN.id}/encode`]: { body: { tokens: [{ id: 75, text: "K" }], unknown: [] } },
};

// Every do-it and checklist line answers "not yet", as a lab that has not done it would.
for (const course of COURSES) for (const { lesson } of lessonsOf(course)) for (const step of lesson.steps) {
  const path = `POST /api/courses/${course.id}/${lesson.id}/${step.id}/check`;
  const notYet = { body: { passed: false, says: "Not found in the lab yet.", found: null } };
  if (step.exercise?.kind === "doit") EVERY_STEP_FAKES[path] = notYet;
  if (step.widget?.kind === "checklist") step.widget.items.forEach((_, index) => { EVERY_STEP_FAKES[`${path}?item=${index}`] = notYet; });
}
