/**
 * Own Qwen examples' steps 4 to 6 and the export, for the browser checks, in a lab whose
 * switch is off and that has no Qwen weights. The examples themselves are saved through
 * the real page; preparation, training, the comparison and the export status are answered
 * here, each in the state `stage` names, so a spec can see a running and a finished state.
 * The finished export status is the one the server returned for a real export (the web
 * tests' `exportStatus.test.json`). Test data only, not measurements: the real flow on a
 * practice lab is in server/tests/test_qwen_examples_end_to_end_real.py.
 */
import { readFileSync } from "node:fs";
import type { Page } from "@playwright/test";

const root = "/api/fine-tuning/qwen";
const sha = (c: string) => c.repeat(64);
const id = /[0-9a-f-]{36}/;
const realExport = JSON.parse(readFileSync(new URL("../web/src/features/tuning/exportStatus.test.json", import.meta.url), "utf8"));

export type OwnQwenStage = { training: "running" | "completed"; comparison: "running" | "completed"; export: "running" | "completed" };

const update = (step: number) => ({ step, loss: 0.4 / step, gradient_norm_before_clip: 6.906 / step, target_tokens: 6, seconds: 0.61 });
const saves = Object.fromEntries(["0", "1", "4", "8", "12"].map(s => [s, { sha256: sha("b"), bytes: s === "0" ? 4_620_152 : 13_812_904 }]));
const base = { file: "model.safetensors", expected_sha256: sha("a"), before_sha256: sha("a"), after_sha256: sha("a") };

function training(operation: string, state: OwnQwenStage["training"]) {
  const running = { operation_id: operation, state: "running", job_state: "running", progress: [update(1), update(2), update(3)],
    stop_requested: false, failure: null, run: null, reopened: null };
  if (state === "running") return running;
  return { ...running, state: "completed", job_state: "completed", progress: Array.from({ length: 12 }, (_, i) => update(i + 1)),
    run: { preparation_id: "prepared", stopped: false, planned_updates: 12, train_rows: 2, frozen_parameters_digest: sha("c"), adapter_digest: sha("d"),
      updates: Array.from({ length: 12 }, (_, i) => ({ ...update(i + 1), row_id: i % 2 ? "harbour-lighthouse-flash-interval" : "harbour-breakwater-length", input_tokens: 61, sha256: sha("e") })),
      saves, base },
    reopened: Object.fromEntries(Object.keys(saves).map(s => [s, { ok: true, step: Number(s), adapter_tensors: 112, adapter_elements: 1_146_880,
      optimiser_tensors: s === "0" ? 0 : 336, bytes: saves[s]!.bytes, sha256: sha("b") }])) };
}

const reply = (row: string, split: string, text: string, match: boolean, nll: number) => ({ index: 0, id: row, split, prompt_ids: [1, 2, 3],
  output_ids: [7, 8, 9], output_text: text, reference_ids: [5, 6], reference_text: "Every four seconds, through the whole night.",
  finish: match ? "end_of_turn" : "max_new_tokens", output_tokens: 3, literal_match: match, reference_mean_nll: nll, reference_positions: 3, seconds: 0.58 });
const rows = [
  { id: "northern-breakwater-lighthouse-interval", split: "validation", prompt_ids: [1, 2, 3], reference_text: "Every four seconds, through the whole night.", changed: true,
    base: reply("northern-breakwater-lighthouse-interval", "validation", "The northern breakwater lighthouse flashes green at regular intervals throughout the night, every four seconds or so.", false, 0.8),
    tuned: reply("northern-breakwater-lighthouse-interval", "validation", "Every four seconds, through the whole night.", true, 0.227) },
  { id: "southern-pier-bell-count", split: "final", prompt_ids: [1, 2], reference_text: "Eight.", changed: false,
    base: reply("southern-pier-bell-count", "final", "Eight.", true, 1.519), tuned: reply("southern-pier-bell-count", "final", "Eight.", true, 0.367) },
];

function comparison(operation: string, state: OwnQwenStage["comparison"]) {
  const running = { operation_id: operation, state: "running", job_state: "running", stop_requested: false, failure: null, summary: null,
    progress: [{ arm: "base", index: 0, finish: "max_new_tokens", literal_match: false, seconds: 0.58, reference_mean_nll: 0.8 }] };
  if (state === "running") return running;
  return { ...running, state: "completed", job_state: "completed", summary: { operation_id: operation, training_run_id: "trained",
    adapter: { step: 12, sha256: sha("b") }, stopped: false, base, rows: 2, compared: 2, changed: 1, literal_matches: { base: 1, tuned: 2 },
    lower_reference_nll: 2, complete: true, not_attempted: 0, omitted: 0, ended: { base: null, tuned: null } } };
}

function exportStatus(run: string, state: OwnQwenStage["export"]) {
  if (state === "completed") return { ...realExport, run_id: run, step: 12, job: null, actions: {
    merge: { available: false, reason: "Done and checked." }, convert: { available: false, reason: "Done and checked." },
    reference: { available: false, reason: "Done and checked." } } };
  return { ...realExport, run_id: run, step: 12, verified: false, merge: { state: "absent", reason: null }, convert: { state: "absent", reason: null },
    reference: { state: "absent", reason: null }, ollama_check: { state: "absent", reason: null }, ollama: { ...realExport.ollama, imported: null },
    actions: { merge: { available: false, reason: null }, convert: { available: false, reason: "Merge first." }, reference: { available: false, reason: "Convert first." } },
    job: { id: "f".repeat(32), action: "merge", state: "running", stage: "merging", seconds: 12.5, output_bytes: 1_234_567_890, error: null, stop_requested: false } };
}

/** Answer preparation, training, comparison and export as if the switch were on; `stage` is read on every request. */
export async function ownQwenSteps(page: Page, stage: OwnQwenStage) {
  const available = { switch: true, available: true, reasons: [] };
  await page.route(url => url.pathname.startsWith(`${root}/preparation`) || url.pathname.startsWith(`${root}/training`) || url.pathname.startsWith(`${root}/evaluations`), route => {
    const request = route.request(), path = new URL(request.url()).pathname, post = request.method() === "POST";
    const operation = path.match(id)?.[0] ?? "";
    if (path === `${root}/preparation`) return route.fulfill(post ? { status: 202, json: { operation_id: JSON.parse(request.postData() ?? "{}").operation_id, state: "queued" } }
      : { json: { ...available, preparations: [], active: [], maximum_preview_rows: 8 } });
    if (path.startsWith(`${root}/preparation/`)) return route.fulfill({ json: { operation_id: operation, state: "completed", job_state: "completed", preparation_revision: sha("f"), failure: null } });
    if (path === `${root}/training`) return route.fulfill(post ? { status: 202, json: { operation_id: JSON.parse(request.postData() ?? "{}").operation_id, state: "queued" } }
      : { json: { ...available, runs: [] } });
    if (path.endsWith("/export")) return route.fulfill({ json: exportStatus(operation, stage.export) });
    if (path.startsWith(`${root}/training/`)) return route.fulfill({ json: training(operation, stage.training) });
    if (path === `${root}/evaluations`) return route.fulfill(post ? { status: 202, json: { operation_id: JSON.parse(request.postData() ?? "{}").operation_id, state: "queued" } }
      : { json: { ...available, evaluations: [] } });
    if (path.endsWith("/rows")) return route.fulfill({ json: { operation_id: operation, rows } });
    if (path.startsWith(`${root}/evaluations/`)) return route.fulfill({ json: comparison(operation, stage.comparison) });
    return route.abort();
  });
}
