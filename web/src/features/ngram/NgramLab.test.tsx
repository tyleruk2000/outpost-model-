import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { expect, it, vi } from "vitest";
import { fakeFetch, streamResponse, type Routes as Replies } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { holdFrames } from "../../test/frames";
import { renderWithApp } from "../../test/render";
import { Layout } from "../../app/Layout";
import { eventSources, fakeEventSource } from "../../test/fakes";
import { undefinedAtFirstUse } from "../../test/glossaryFirstUse";
import { NgramLab, seconds } from "./NgramLab";

const id = "a".repeat(32);
const other = "b".repeat(32);
const base = "/api/ngram/models";
const path = base + "/" + id;
const split = { text_sha256: "d".repeat(64), ids_sha256: "e".repeat(64), tokens: 50 };
const evidence = { version: 1, dataset_id: "123456abcdef", tokeniser_id: "abcdef123456", dataset_fingerprint: "1".repeat(64),
  tokeniser_sha256: "2".repeat(64), splits: { train: split, val: split } };
const model = { ...evidence, id, dataset_name: "Birds", dataset_private: false, input_evidence: evidence, tokeniser_type: "bpe",
  token_location_id: "local", order: 3, alpha: 1, vocab_size: 257, training_tokens: 50, contexts: 4, pairs: 6, fit_seconds: 0.04, saved_bytes: 1234 };
const limits = { max_training_tokens: 1300000, max_validation_tokens: 500000, max_source_bytes: 4194304, max_vocab_size: 8192,
  max_tokeniser_bytes: 1048576, max_token_piece_bytes: 256, max_expanded_token_bytes: 1048576, max_artifact_bytes: 100663296, max_prompt_bytes: 4096, max_prompt_ids: 8192, max_new_tokens: 4096, default_new_tokens: 256 };
const damaged = { id: other, error: { code: "damaged_model", message: "This model header is unreadable.", hint: "Delete the damaged model or restore its export." } };
const inspection = { history_ids: [97], tokens: [{ id: 97, text: "a" }], row_total: 3, candidate_id: 256, candidate_text: "é", candidate_count: 0,
  alpha: 1, vocab_size: 257, numerator: 1, denominator: 260, probability: 1 / 260, candidates: [{ id: 32, text: " ", count: 3, probability: 4 / 260 }] };
const getBody = (init?: RequestInit) => JSON.parse(String(init?.body));
function mount(routes: Replies = {}, url = "/ngram/" + id, shell = false) {
  const net = fakeFetch({
    ...Object.fromEntries(["ngram_fit", "ngram_probability", "ngram_score"].map(name => ["/api/source/" + name, {
      body: { name, title: name, file: "server/modellab/ngram/core.py", start_line: 10, code: "value = 1" },
    }])),
    [base]: { body: { models: [model, damaged], limits } },
    "/api/datasets": { body: [{ id: evidence.dataset_id, name: "Birds", train_chars: 100, status: "ready" }] },
    "/api/tokenisers": { body: [{ id: evidence.tokeniser_id, dataset_id: evidence.dataset_id, type: "bpe", vocab_size: 257, status: "ready" }] },
    "/api/storage/locations": { body: { locations: [] } },
    "/api/runs?read_only=true": { body: [] }, ...routes,
  });
  const route = <Route path="/ngram/:modelId?" element={<NgramLab />} />;
  renderWithApp(<Routes>{shell ? <Route element={<Layout />}>{route}</Route> : route}</Routes>, { path: url });
  return net;
}
const button = (name: string) => screen.getByRole("button", { name });
it("says where the N-gram lab sits: a dataset and a tokeniser in, a baseline for a trained GPT out (lab-sf8.2)", async () => {
  mount();
  const lede = (await screen.findByText(/^Build a language model by counting/)).closest("p")!;
  expect(within(lede).getByRole("link", { name: "dataset" })).toHaveAttribute("href", "/datasets");
  expect(within(lede).getByRole("link", { name: "tokeniser" })).toHaveAttribute("href", "/tokenisers");
  expect(within(lede).getByRole("link", { name: "GPT you train" })).toHaveAttribute("href", "/train");
});
it("links fit and export to the runnable guide without requesting either operation", async () => {
  const user = userEvent.setup();
  const net = mount();
  const lesson = "/guides/concepts-ngram-baseline#reproduce-outside-the-app";
  expect(await screen.findByRole("link", { name: "Fit a count table in the terminal" })).toHaveAttribute("href", lesson);
  const help = screen.getByRole("button", { name: "Help with using the exported model" });
  help.focus();
  await user.keyboard("{Enter}");
  const panel = screen.getByRole("region", { name: "About using the exported model" });
  expect(within(panel).getByRole("link", { name: "Open the exported table in the terminal" })).toHaveAttribute("href", lesson);
  expect(within(panel).getByText(/absolute path to the original lab data folder/)).toBeVisible();
  expect(panel).toHaveTextContent("New tokens as --draws");
  expect(panel).toHaveTextContent("both encoded splits against the recorded fingerprints");
  expect(panel).toHaveTextContent("computes the score using target IDs from the verified validation split");
  await user.keyboard("{Escape}");
  expect(help).toHaveFocus();
  expect(net.mock.calls.some(([path, init]) => String(path).endsWith("/export") || init?.method === "POST")).toBe(false);
});

it("reads metadata only on entry and selection, names a damaged file, reloads it and deletes explicitly", async () => {
  let deleted = false;
  const net = mount({ [base]: () => ({ body: { models: deleted ? [model] : [model, damaged], limits } }),
    ["/api/deletions/ngram-model/" + other]: { body: { items: [{ id: other, kind: "n-gram model", name: "Saved n-gram model (its header could not be read)",
      path: `ngram/${other}.json`, files: 1, bytes: 15 }], files: 1, bytes: 15, used_by: [], working: null, token: "1.n", finished: [] } },
    ["POST /api/deletions/ngram-model/" + other]: () => { deleted = true; return { body: { deleted: [], files: 1, bytes: 15 } }; } });
  const select = await screen.findByLabelText("Saved model");
  await userEvent.selectOptions(select, other);
  expect(await screen.findByRole("alert")).toHaveTextContent(damaged.error.hint);
  await userEvent.click(button("Reload saved models"));
  expect(net.mock.calls.every(([, init]) => init?.method === "GET")).toBe(true);
  await userEvent.click(button("Delete model"));
  expect(deleted).toBe(false);
  await userEvent.click(button("Confirm deletion"));
  await waitFor(() => expect(screen.queryByText(damaged.error.message)).toBeNull());
  expect(deleted).toBe(true);
  await waitFor(() => expect(select).toHaveFocus());
});
it("keeps focus on the saved-model choice once a deletion has settled", async () => {
  // On a slow shared runner the deletion question took focus for its closing line after the
  // choice had it, and was then removed with the model, leaving focus on nothing. This harness
  // redraws in one step, so it checks the settled state; the end-to-end n-gram spec checks the browser.
  let deleted = false;
  mount({ [base]: () => ({ body: { models: deleted ? [model] : [model, damaged], limits } }),
    ["/api/deletions/ngram-model/" + other]: { body: { items: [{ id: other, kind: "n-gram model", name: "Saved n-gram model (its header could not be read)",
      path: `ngram/${other}.json`, files: 1, bytes: 15 }], files: 1, bytes: 15, used_by: [], working: null, token: "1.n", finished: [] } },
    ["POST /api/deletions/ngram-model/" + other]: () => { deleted = true; return { body: { deleted: [], files: 1, bytes: 15 } }; } });
  const select = await screen.findByLabelText("Saved model");
  await userEvent.selectOptions(select, other);
  await userEvent.click(button("Delete model"));
  await userEvent.click(button("Confirm deletion"));
  expect(await screen.findByText("Saved model deleted.")).toBeVisible();
  await waitFor(() => expect(screen.queryByRole("button", { name: "Delete model" })).toBeNull());
  await waitFor(() => expect(select).toHaveFocus());
  await new Promise(resolve => setTimeout(resolve, 50));
  expect(select).toHaveFocus();
});
// Focus that followed a change by waiting for the next frame raced the change itself on a slow
// machine (the deletion above). These hold every frame: the focus must move once the change is
// drawn, and stay there when the late frames run.
it("gives the export button focus after a retried export succeeds, without waiting for a frame", async () => {
  let tries = 0;
  const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
  const make = vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:export");
  const frames = holdFrames();
  try {
    mount({ [path + "/export"]: () => ++tries === 1 ? { status: 409, body: { error: { code: "busy", message: "Export busy." } } } : { text: "{}" } });
    await userEvent.click(await screen.findByRole("button", { name: "Export model" }));
    const retry = await screen.findByRole("button", { name: "Try again" });
    retry.focus();
    await userEvent.keyboard("{Enter}");
    expect(await screen.findByText("Model export is ready.")).toBeVisible();
    expect(screen.queryByRole("button", { name: "Try again" })).toBeNull();
    await waitFor(() => expect(button("Export model")).toHaveFocus());
    frames.run();
    expect(button("Export model")).toHaveFocus();
  } finally { frames.release(); make.mockRestore(); click.mockRestore(); }
});
it("gives the saved-model choice focus once a new fit has opened, without waiting for a frame", async () => {
  let published = false;
  const frames = holdFrames();
  try {
    mount({ [base]: () => ({ body: { models: published ? [model] : [], limits } }),
      "POST /api/ngram/fit": { body: { job_id: "new" } },
      "/api/ngram/jobs/new": () => {
        published = true;
        return { body: { state: "completed", stage: "saving", done: 50, total: 50, elapsed_seconds: 0.3, result: { model_id: id } } };
      },
    }, "/ngram");
    await userEvent.click(await screen.findByRole("button", { name: "Fit counts" }));
    await screen.findByRole("heading", { name: "Birds · trigram" });
    await waitFor(() => expect(screen.getByLabelText("Saved model")).toHaveFocus());
    frames.run();
    expect(screen.getByLabelText("Saved model")).toHaveFocus();
  } finally { frames.release(); }
});
it("gives Continue text focus after Stop, without waiting for a frame", async () => {
  mount({ ["POST " + path + "/continue"]: () => new Response(new ReadableStream({ start(controller) {
    controller.enqueue(new TextEncoder().encode('data: {"prompt_ids":[97]}\n\n'));
  } })) });
  await userEvent.type(await screen.findByLabelText("Prompt"), "a");
  await userEvent.click(button("Continue text"));
  const stop = await screen.findByRole("button", { name: "Stop" });
  const frames = holdFrames();
  try {
    await userEvent.click(stop);
    expect(screen.queryByRole("button", { name: "Stop" })).toBeNull();
    await waitFor(() => expect(button("Continue text")).toHaveFocus());
    frames.run();
    expect(button("Continue text")).toHaveFocus();
  } finally { frames.release(); }
});
it("looks up an off-chart zero count only when requested, with a retained history and readable arithmetic", async () => {
  const calls: unknown[] = [];
  mount({ ["POST " + path + "/inspect"]: init => { calls.push(getBody(init)); return { body: inspection }; } });
  const prompt = await screen.findByLabelText("Prompt");
  expect(button("Inspect counts")).toBeDisabled();
  await userEvent.type(prompt, "a");
  await userEvent.type(screen.getByLabelText("Candidate token ID"), "256");
  await userEvent.click(button("Inspect counts"));
  expect(await screen.findByRole("figure", { name: "Chance of é (ID 256)" })).toHaveTextContent(/1 \/ 260/);
  const bars = screen.getByRole("list", { name: "Fitted next-token probabilities" });
  const space = within(bars).getByRole("button", { name: /␣ · ID 32 · count 3/ });
  expect(space).toHaveAttribute("aria-pressed", "false");
  space.focus();
  await userEvent.keyboard("{Enter}");
  expect(space).toHaveAttribute("aria-pressed", "true");
  expect(space).toHaveFocus();
  expect(space).toHaveTextContent("(3 + 1) ÷ 260");
  expect(screen.getByRole("figure", { name: "Chance of ␣ (ID 32)" })).toHaveTextContent(/4 \/ 260/);
  expect(screen.getByRole("table", { name: "Selected count and chance" })).toHaveTextContent(/97.*32.*3.*3.*4 \/ 260/);
  expect(calls).toEqual([{ text: "a", candidate_id: 256 }]);
});
it("says once, not 1 times, when a token followed the history once", async () => {
  const once = { ...inspection, row_total: 6, candidate_id: 44, candidate_text: ",", candidate_count: 1, numerator: 2, denominator: 263,
    probability: 2 / 263, candidates: [{ id: 44, text: ",", count: 1, probability: 2 / 263 }] };
  mount({ ["POST " + path + "/inspect"]: () => ({ body: once }) });
  await userEvent.type(await screen.findByLabelText("Prompt"), "a");
  await userEvent.click(button("Inspect counts"));
  const figure = await screen.findByRole("figure", { name: "Chance of , (ID 44)" });
  expect(figure).toHaveTextContent("This token followed the history once out of 6 observed next tokens.");
  expect(screen.getByText(/The selected token occurred once after this history\./)).toBeInTheDocument();
});
function events(...rows: unknown[]) {
  return streamResponse(rows.map(row => "data: " + JSON.stringify(row) + "\n\n"));
}
function draw(id: number, history: number[]) {
  return { index: 0, history_ids: history, token: { id, text: "�" }, fitted_probability: 0.4, sampled_probability: 0.5 };
}
it("keeps split-byte sampled IDs, applies the service’s Unicode edit and inspects the exact sequence", async () => {
  const calls: Record<string, unknown>[] = [];
  const inspected: unknown[] = [];
  mount({
    ["POST " + path + "/continue"]: init => {
      calls.push(getBody(init));
      return calls.length === 1
        ? events({ prompt_ids: [97] }, draw(195, [97]), { done: true, ids: [97, 195], text: "a�", text_edit: { remove_chars: 0, append_from: 1 } })
        : events({ prompt_ids: [97, 195] }, draw(169, [97, 195]), { done: true, ids: [97, 195, 169], text: "aé", text_edit: { remove_chars: 1, append_from: 1 } });
    },
    ["POST " + path + "/inspect"]: init => { inspected.push(getBody(init)); return { body: inspection }; },
  });
  await userEvent.type(await screen.findByLabelText("Prompt"), "a");
  await userEvent.clear(screen.getByLabelText("New tokens"));
  await userEvent.type(screen.getByLabelText("New tokens"), "1");
  await userEvent.clear(screen.getByLabelText("Seed"));
  await userEvent.type(screen.getByLabelText("Seed"), "17");
  await userEvent.click(button("Continue text"));
  expect(await screen.findByLabelText("Decoded text")).toHaveTextContent("a�");
  await userEvent.click(button("Continue text"));
  await waitFor(() => expect(screen.getByLabelText("Decoded text")).toHaveTextContent("aé"));
  expect(calls[0]).toMatchObject({ text: "a", seed: 17, max_new_tokens: 1, confirm_private: false });
  expect(calls[1]).toMatchObject({ ids: [97, 195], seed: 17, max_new_tokens: 1 });
  expect(calls[1]).not.toHaveProperty("text");
  await userEvent.click(button("Inspect counts"));
  await userEvent.click(button("Inspect this draw’s counts"));
  expect(inspected).toEqual([{ ids: [97, 195, 169] }, { ids: [97, 195], candidate_id: 169 }]);
  expectEveryControlExplained();
});
it("requires private consent each time a model is reopened and aborts a stopped or obsolete stream", async () => {
  const calls: RequestInit[] = [];
  const privateModel = { ...model, dataset_private: true };
  mount({ [base]: { body: { models: [privateModel, { ...privateModel, id: other }], limits } },
    ["POST " + path + "/continue"]: init => {
      calls.push(init!);
      return new Response(new ReadableStream({ start(controller) { controller.enqueue(new TextEncoder().encode('data: {"prompt_ids":[97]}\n\n')); } }));
    } });
  await userEvent.type(await screen.findByLabelText("Prompt"), "private");
  expect(button("Continue text")).toBeDisabled();
  await userEvent.click(screen.getByLabelText("Use this private model"));
  await userEvent.click(button("Continue text"));
  await userEvent.click(await screen.findByRole("button", { name: "Stop" }));
  expect(calls[0]?.signal?.aborted).toBe(true);
  expect(getBody(calls[0]).confirm_private).toBe(true);
  await userEvent.click(button("Continue text"));
  await userEvent.selectOptions(screen.getByLabelText("Saved model"), other);
  expect(calls[1]?.signal?.aborted).toBe(true);
  expect(screen.getByLabelText("Use this private model")).not.toBeChecked();
  expect(screen.getByLabelText("Prompt")).toHaveValue("");
  await userEvent.selectOptions(screen.getByLabelText("Saved model"), id);
  expect(screen.getByLabelText("Use this private model")).not.toBeChecked();
});
it("keeps cancellation available during a slow fit poll and ignores its late completion", async () => {
  let finish!: () => void;
  const hanging = new Promise<void>(r => { finish = r; });
  let polls = 0;
  const state = { stage: "counting", state: "running", done: 5, total: 10, elapsed_seconds: 0.25, contexts: 2, pairs: 3 };
  const started: unknown[] = [];
  mount({ "POST /api/ngram/fit": init => { started.push(getBody(init)); return { body: { job_id: "j" } }; },
    "/api/ngram/jobs/j": async () => {
      if (++polls === 1) return { body: state };
      await hanging; return { body: { ...state, state: "completed", result: { model_id: id } } };
    },
    "POST /api/ngram/jobs/j/cancel": { body: { ...state, state: "cancelled" } },
  }, "/ngram");
  await userEvent.click(await screen.findByRole("button", { name: "Fit counts" }));
  expect(await screen.findByText(/5 of 10/)).toHaveTextContent("2 histories");
  await waitFor(() => expect(polls).toBe(2));
  expectEveryControlExplained();
  await userEvent.click(button("Cancel fit"));
  await screen.findByText(/cancelled/);
  await act(async () => { finish(); await hanging; });
  expect(screen.getByLabelText("Saved model")).toHaveValue("");
  expect(started).toEqual([{ dataset_id: model.dataset_id, tokeniser_id: model.tokeniser_id, token_location_id: "local", order: 2, alpha: 1 }]);
});
it("preserves a manual model change while a fit is running", async () => {
  let complete!: () => void;
  const pending = new Promise<void>(r => { complete = r; });
  mount({ "POST /api/ngram/fit": { body: { job_id: "j" } }, "/api/ngram/jobs/j": async () => {
    await pending; return { body: { stage: "saving", state: "completed", done: 50, total: 50, elapsed_seconds: 0.25, result: { model_id: id } } };
  } }, "/ngram");
  await userEvent.click(await screen.findByRole("button", { name: "Fit counts" }));
  await userEvent.selectOptions(screen.getByLabelText("Saved model"), other);
  await act(async () => { complete(); await pending; });
  await screen.findByText(/saving the model · completed/i);
  expect(screen.getByLabelText("Saved model")).toHaveValue(other);
  await userEvent.click(button("Fit counts"));
  await waitFor(() => expect(button("Fit counts")).toBeEnabled());
});
it("says beside the export that the lab cannot read an exported file back in", async () => {
  mount({});
  await screen.findByRole("button", { name: "Export model" });
  expect(screen.getByText(/The lab cannot read an exported file back in/)).toBeVisible();
});
it("downloads validated bytes after an explicit retry of an export error", async () => {
  let tries = 0;
  const makeUrl = vi.fn().mockReturnValue("blob:export");
  const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
  const make = vi.spyOn(URL, "createObjectURL").mockImplementation(makeUrl);
  try {
    mount({ [path + "/export"]: () => ++tries === 1 ? { status: 409, body: { error: { code: "damaged", message: "Bad count row.", hint: "Restore your export." } } } : { text: '{"actual":true}' } });
    await userEvent.click(await screen.findByRole("button", { name: "Export model" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Restore your export.");
    expect(makeUrl).not.toHaveBeenCalled();
    await userEvent.click(button("Try again"));
    await waitFor(() => expect(click).toHaveBeenCalledOnce());
    expect(await (makeUrl.mock.calls[0]![0] as Blob).text()).toBe('{"actual":true}');
  } finally { make.mockRestore(); click.mockRestore(); }
});
it("measures solo and paired policies on identical targets and names their evidence and step", async () => {
  const run = { id: "123123123123", kind: "gpt", config: { dataset_id: model.dataset_id, tokeniser_id: model.tokeniser_id, input_evidence: evidence }, checkpoints: [4, 8] };
  const references: unknown[] = [];
  const digest = "f".repeat(64);
  const common = { model_id: id, input_evidence: evidence, target_count: 2, first_index: 1, last_index: 2, target_id_sha256: digest };
  const short = { history_rule: "Up to 2 preceding tokens", max_history: 2, mean_nats_per_target: 0.7 };
  const solo = { ...common, scores: { ngram_short: short }, reference: null,
    examples: [{ index: 1, target_id: 97, losses: { ngram_short: 0.4 }, history_lengths: { ngram_short: 1 } }] };
  const paired = { ...common, scores: { ngram_short: short, gpt_short: { ...short, mean_nats_per_target: 1.2 },
    gpt_native: { history_rule: "Up to 32 preceding tokens", max_history: 32, mean_nats_per_target: 1.1 } },
    reference: { run_id: run.id, step: 4 }, examples: [{ index: 1, target_id: 97, losses: { ngram_short: 0.4, gpt_short: 0.8, gpt_native: 0.8 },
      history_lengths: { ngram_short: 1, gpt_short: 1, gpt_native: 1 } }] };
  mount({ "/api/runs?read_only=true": { body: [run, { ...run, id: "older", config: { dataset_id: model.dataset_id, tokeniser_id: model.tokeniser_id } }] },
    ["POST " + path + "/evaluate"]: init => { references.push(getBody(init).reference); return { body: { job_id: "eval" } }; },
    "/api/ngram/jobs/eval": () => ({ body: { state: "completed", stage: "scoring", done: 2, total: 2, elapsed_seconds: 0.2, result: references.length === 1 ? solo : paired } }),
  });
  await screen.findByLabelText("GPT run");
  expect(screen.getByRole("link", { name: /set up a reference GPT/i })).toHaveAttribute("href", `/train?dataset_id=${model.dataset_id}&tokeniser_id=${model.tokeniser_id}&token_location_id=local`);
  await userEvent.click(screen.getByText("Unavailable GPT runs"));
  expect(screen.getByText(/lacks recorded training evidence/)).toBeVisible();
  await userEvent.click(button("Score N-gram"));
  expect(await screen.findByRole("heading", { name: "N-gram · short history" })).toBeVisible();
  expect(screen.queryByRole("heading", { name: "GPT · same short history" })).toBeNull();
  expect(screen.getByText(/ln\(4\).*perplexity of 4/i)).toBeVisible();
  expect(screen.queryByText(/first two policies/)).toBeNull();
  expect(screen.getByText(digest)).toBeVisible();
  await userEvent.selectOptions(screen.getByLabelText("Saved step"), "4");
  await userEvent.click(button("Compare on the same targets"));
  const result = await screen.findByLabelText("Measured scores");
  for (const name of ["N-gram · short history", "GPT · same short history", "GPT · saved context window"]) expect(within(result).getByRole("heading", { name })).toBeVisible();
  expect(result).toHaveTextContent("first two policies");
  expect(result).toHaveTextContent("indices 1 to 2 inclusive");
  expect(result).toHaveTextContent("saved step 4");
  expect(within(result).getByText(digest)).toBeVisible();
  await userEvent.click(within(result).getByText("Per-target examples"));
  expect(within(result).getByText(/Index 1 · target ID 97/)).toBeVisible();
  await userEvent.click(within(result).getByText("Input fingerprints"));
  expect(within(result).getByText(evidence.dataset_fingerprint)).toBeVisible();
  expect(references).toEqual([null, { run_id: run.id, step: 4 }]);
  expectEveryControlExplained();
});
it("names saved models and reference runs with a short id, never the full id (lab-bnc)", async () => {
  const run = { id: "123123123123", kind: "gpt", config: { dataset_id: model.dataset_id, tokeniser_id: model.tokeniser_id, input_evidence: evidence }, checkpoints: [4, 8] };
  mount({ "/api/runs?read_only=true": { body: [run, { ...run, id: "456456456456", config: { dataset_id: model.dataset_id, tokeniser_id: model.tokeniser_id } }] } });
  const models = await screen.findByLabelText("Saved model");
  const modelNames = within(models).getAllByRole("option").map(option => option.textContent);
  expect(modelNames).toContain("Birds · trigram · aaaaaa");
  expect(modelNames).toContain("Unavailable · bbbbbb");
  expect(modelNames.some(name => name?.includes(id) || name?.includes(other))).toBe(false);
  const runs = await screen.findByLabelText("GPT run");
  await waitFor(() => expect(within(runs).getByRole("option")).toHaveTextContent("Birds · byte-pair tokeniser · 123123"));
  expect(within(runs).getByRole("option")).toHaveValue(run.id);
  await userEvent.click(screen.getByText("Unavailable GPT runs"));
  const unavailable = screen.getByRole("link", { name: /456456/ });
  expect(unavailable).toHaveTextContent("Birds · byte-pair tokeniser · 456456");
  expect(unavailable).toHaveAttribute("href", "/runs/456456456456");
});
it("links nats and perplexity to the glossary where the scores first show them, and says what each is (lab-1tt)", async () => {
  const digest = "f".repeat(64);
  const result = { model_id: id, input_evidence: evidence, target_count: 2, first_index: 1, last_index: 2, target_id_sha256: digest, reference: null,
    scores: { ngram_short: { history_rule: "Up to 2 preceding tokens", max_history: 2, mean_nats_per_target: 0.7 } },
    examples: [{ index: 1, target_id: 97, losses: { ngram_short: 0.4 }, history_lengths: { ngram_short: 1 } }] };
  mount({ ["POST " + path + "/evaluate"]: { body: { job_id: "eval" } },
    "/api/ngram/jobs/eval": { body: { state: "completed", stage: "scoring", done: 2, total: 2, elapsed_seconds: 0.2, result } } });
  await userEvent.click(await screen.findByRole("button", { name: "Score N-gram" }));
  const scores = await screen.findByLabelText("Measured scores");
  await waitFor(() => expect(undefinedAtFirstUse(scores).filter(word => /^(Nat|Perplexity) /.test(word))).toEqual([]));
  expect(within(scores).getAllByRole("link", { name: /^nat$/i })[0]).toHaveAttribute("href", expect.stringContaining("/guides/glossary"));
  expect(within(scores).getAllByRole("link", { name: /^perplexity$/i })[0]).toHaveAttribute("href", expect.stringContaining("/guides/glossary"));
  expect(scores).toHaveTextContent(/A nat is the unit of loss/);
  expect(scores).toHaveTextContent(/Perplexity is e raised to the mean loss/);
});
it("serves loading, recoverable catalogue errors, missing and individually disconnected inputs", async () => {
  let loads = 0;
  let resolve!: () => void;
  const waiting = new Promise<void>(r => { resolve = r; });
  mount({ [base]: async () => {
    await waiting;
    return ++loads === 1 ? { status: 503, body: { error: { code: "offline", message: "Catalogue busy.", hint: "Try the list again." } } }
      : { body: { models: [], limits } };
  }, "/api/datasets": { body: [{ id: "offline", name: "Notes", train_chars: 10, source_availability: { connected: false } }] } }, "/ngram");
  expect(screen.getByText(/Loading saved count models/)).toBeVisible();
  await act(async () => { resolve(); await waiting; });
  expect(await screen.findByRole("alert")).toHaveTextContent("Try the list again.");
  await userEvent.click(button("Try again"));
  expect(await screen.findByRole("heading", { name: "No saved count models" })).toBeVisible();
  expect(await screen.findByRole("heading", { name: "No ready datasets" })).toBeVisible();
  expect(screen.getByRole("link", { name: /Notes \(Source unavailable\)/ })).toBeVisible();
});
it("clears an obsolete inspection and leaves the new model free of the earlier result", async () => {
  let release!: () => void;
  const pending = new Promise<void>(r => { release = r; });
  mount({ [base]: { body: { models: [model, { ...model, id: other }], limits } },
    ["POST " + path + "/inspect"]: async () => { await pending; return { body: inspection }; } });
  await userEvent.type(await screen.findByLabelText("Prompt"), "a");
  await userEvent.click(button("Inspect counts"));
  await userEvent.selectOptions(screen.getByLabelText("Saved model"), other);
  await act(async () => { release(); await pending; });
  expect(screen.queryByRole("heading", { name: "What the model looked up" })).toBeNull();
  expect(screen.getByLabelText("Prompt")).toHaveValue("");
});
it("opens a newly published fit only after its metadata is available", async () => {
  let published = false;
  mount({ [base]: () => ({ body: { models: published ? [model] : [], limits } }),
    "POST /api/ngram/fit": { body: { job_id: "new" } },
    "/api/ngram/jobs/new": () => {
      published = true;
      return { body: { state: "completed", stage: "saving", done: 50, total: 50, elapsed_seconds: 0.3, result: { model_id: id } } };
    },
  }, "/ngram");
  await userEvent.click(await screen.findByRole("button", { name: "Fit counts" }));
  await screen.findByRole("heading", { name: "Birds · trigram" });
  expect(screen.getByLabelText("Saved model")).toHaveValue(id);
});
it("applies a suffix edit by Unicode character index after a longer transcript", async () => {
  const bodies: Record<string, unknown>[] = [];
  const prompt = "🐦";
  const firstIDs = [1, 2, 3, 4, 5, 6, 195];
  mount({ ["POST " + path + "/continue"]: init => {
    bodies.push(getBody(init));
    return bodies.length === 1
      ? events({ prompt_ids: firstIDs.slice(0, -1) }, draw(195, [5, 6]), { done: true, ids: firstIDs, text: "🐦ab🦉�", text_edit: { remove_chars: 0, append_from: 1 } })
      : events({ prompt_ids: [4, 5, 6, 195] }, draw(169, [6, 195]), { done: true, ids: [4, 5, 6, 195, 169], text: "b🦉é", text_edit: { remove_chars: 1, append_from: 2 } });
  } });
  await userEvent.type(await screen.findByLabelText("Prompt"), prompt);
  await userEvent.click(button("Continue text"));
  await screen.findByLabelText("Decoded text");
  await userEvent.click(button("Continue text"));
  await waitFor(() => expect(screen.getByLabelText("Decoded text")).toHaveTextContent("🐦ab🦉é"));
  expect(bodies[1]?.ids).toEqual([4, 5, 6, 195]);
  expect(screen.getByText("1, 2, 3, 4, 5, 6, 195, 169")).toBeInTheDocument();
});
it("retries a failed score status read without starting a second job", async () => {
  let starts = 0;
  let reads = 0;
  mount({ ["POST " + path + "/evaluate"]: () => { starts++; return { body: { job_id: "score" } }; },
    "/api/ngram/jobs/score": () => ++reads === 1
      ? { status: 503, body: { error: { code: "unreachable", message: "Could not read progress.", hint: "Check the connection." } } }
      : { body: { state: "running", stage: "scoring", done: 8, total: 20, elapsed_seconds: 1 } },
    "POST /api/ngram/jobs/score/cancel": { body: { state: "cancelled", stage: "scoring", done: 8, total: 20, elapsed_seconds: 1.2 } } });
  await userEvent.click(await screen.findByRole("button", { name: "Score N-gram" }));
  const alert = await screen.findByRole("alert");
  expect(alert).toHaveTextContent("Check the connection.");
  await userEvent.click(within(alert).getByRole("button", { name: "Try again" }));
  await screen.findByText(/8 of 20/);
  await userEvent.click(button("Cancel scoring"));
  expect(await screen.findByText(/scoring held-back predictions · cancelled/i)).toBeVisible();
  expect(screen.queryByLabelText("Measured scores")).toBeNull();
  expect(starts).toBe(1);
});
it("keeps the mounted lesson, header, hardware and live updates on a read-only run catalogue", async () => {
  fakeEventSource();
  const run = { id: "123123123123", kind: "gpt", status: "running", step: 1, total_steps: 4, checkpoints: [1],
    checkpoint_operation_pending: true, config: { dataset_id: model.dataset_id, tokeniser_id: model.tokeniser_id, input_evidence: evidence } };
  const net = mount({
    "/api/system": { body: { devices: ["cpu"], device: "cpu", threads: 1 } },
    "/api/hardware": { body: { cpu_percent: 3, rss_bytes: 3000 } },
    "/api/runs?read_only=true": { body: [run] },
  }, "/ngram/" + id, true);
  await screen.findByRole("group", { name: "Hardware now" });
  await userEvent.click(screen.getByText("Unavailable GPT runs"));
  expect(screen.getByText(/pending saved-weight operation/i)).toBeVisible();
  expect(screen.getByRole("link", { name: /123123$/ })).toHaveAttribute("href", "/runs/" + run.id);
  act(() => eventSources[0]?.emit({ type: "run.step", run_id: run.id, step: 2, loss: 1, lr: .003, grad_norm: 1, tokens_per_s: 9000 }));
  await screen.findByText("step 2 / 4");
  const count = () => net.mock.calls.filter(([url]) => url === "/api/runs?read_only=true").length;
  const initial = count();
  act(() => eventSources[0]?.emit({ type: "run.checkpoint", run_id: run.id, step: 3 }));
  await waitFor(() => expect(count()).toBeGreaterThan(initial));
  expect(net.mock.calls.some(([url]) => url === "/api/runs")).toBe(false);
});
it("requires fresh confirmation after withdrawing a failed deletion", async () => {
  let attempts = 0;
  const id = path.split("/").at(-1)!;
  mount({ ["/api/deletions/ngram-model/" + id]: { body: { items: [{ id, name: "Saved n-gram model", path: `ngram/${id}.json`, files: 1, bytes: 15 }],
      files: 1, bytes: 15, used_by: [], working: null, token: "1.n", finished: [] } },
    ["POST /api/deletions/ngram-model/" + id]: () => { attempts++; return { status: 409, body: { error: { code: "busy", message: "Model busy." } } }; } });
  await userEvent.click(await screen.findByRole("button", { name: "Delete model" }));
  await userEvent.click(button("Confirm deletion"));
  await screen.findByText("Model busy.");
  await userEvent.click(button("Keep it"));
  expect(screen.queryByRole("button", { name: "Try again" })).toBeNull();
  expect(attempts).toBe(1);
  await userEvent.click(button("Delete model"));
  await userEvent.click(button("Confirm deletion"));
  expect(attempts).toBe(2);
});
it("finishes tracking a superseded job and permits a new explicit score", async () => {
  let starts = 0;
  mount({ ["POST " + path + "/evaluate"]: () => { starts++; return { body: { job_id: "old" } }; },
    "/api/ngram/jobs/old": { status: 404, body: { error: { code: "ngram_job_not_found", message: "This job is no longer available." } } } });
  await userEvent.click(await screen.findByRole("button", { name: "Score N-gram" }));
  await screen.findByText("This job is no longer available.");
  expect(button("Score N-gram")).toBeEnabled();
  expect(screen.queryByRole("button", { name: "Cancel scoring" })).toBeNull();
  await userEvent.click(button("Try again"));
  expect(starts).toBe(2);
});
it("keeps keyboard focus on retry when an export is refused twice", async () => {
  const net = mount({ [path + "/export"]: { status: 409, body: { error: { code: "busy", message: "Export busy." } } } });
  await userEvent.click(await screen.findByRole("button", { name: "Export model" }));
  const retry = await screen.findByRole("button", { name: "Try again" });
  retry.focus();
  await userEvent.keyboard("{Enter}");
  await waitFor(() => expect(net.mock.calls.filter(([url]) => url === path + "/export")).toHaveLength(2));
  expect(screen.getByRole("button", { name: "Try again" })).toHaveFocus();
});
it("links to the selected tokeniser and offers creation only for missing vocabulary", async () => {
  mount({ "/api/datasets": { body: [{ id: model.dataset_id, name: "Birds", status: "ready", train_chars: 100 }, { id: other, name: "New", status: "ready", train_chars: 20 }] } });
  expect(await screen.findByRole("link", { name: "Explore the tokeniser" })).toHaveAttribute("href", "/tokenisers/" + model.tokeniser_id);
  await userEvent.selectOptions(screen.getByLabelText("Dataset"), other);
  expect(screen.getByRole("link", { name: "Make a ready tokeniser for this dataset" })).toHaveAttribute("href", "/tokenisers?dataset=" + other);
});
it("releases a fit when cancellation finds the job has gone, ignoring its delayed poll", async () => {
  let release!: () => void;
  const pending = new Promise<void>(r => { release = r; });
  mount({ "POST /api/ngram/fit": { body: { job_id: "old" } }, "/api/ngram/jobs/old": async () => {
    await pending;
    return { body: { state: "completed", stage: "saving", done: 50, total: 50, elapsed_seconds: 1, result: { model_id: id } } };
  }, "POST /api/ngram/jobs/old/cancel": { status: 404, body: { error: { code: "ngram_job_not_found", message: "The old fit is gone." } } } }, "/ngram");
  await userEvent.click(await screen.findByRole("button", { name: "Fit counts" }));
  await userEvent.click(await screen.findByRole("button", { name: "Cancel fit" }));
  await screen.findByText("The old fit is gone.");
  expect(button("Fit counts")).toBeEnabled();
  await act(async () => { release(); await pending; });
  expect(screen.getByLabelText("Saved model")).toHaveValue("");
});

it("reads a fit time in milliseconds and names histories as the rest of the page does", async () => {
  mount();
  expect(await screen.findByText("40 ms")).toBeVisible();
  expect(screen.getByText("Observed histories")).toBeVisible();
  expect(seconds(0.003612374886870384)).toBe("3.6 ms");
  expect(seconds(2.5)).toBe("2.50 s");
});

it("puts an open model before the fit form", async () => {
  mount();
  const saved = await screen.findByRole("heading", { name: "Saved count models" });
  const fit = screen.getByRole("heading", { name: "Fit a count table" });
  expect(saved.compareDocumentPosition(fit) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  const links = within(screen.getByRole("navigation", { name: "Lesson sections" })).getAllByRole("link").map(link => link.textContent);
  expect(links).toEqual(["Saved models", "Look up counts", "Draw tokens", "Test predictions", "Fit a model"]);
});

it("puts the fit form first when no model is open", async () => {
  mount({}, "/ngram");
  const fit = await screen.findByRole("heading", { name: "Fit a count table" });
  const saved = screen.getByRole("heading", { name: "Saved count models" });
  expect(fit.compareDocumentPosition(saved) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
});

it("shows chances to three significant figures, never rounding a possible token to 0% or an uncertain one to 100%", async () => {
  const { percentage } = await import("./api");
  expect(percentage(0.8242424242)).toBe("82.4%");
  expect(percentage(1 / 3)).toBe("33.3%");
  expect(percentage(0.00606060606)).toBe("0.606%");
  expect(percentage(0.9999962)).toBe("99.9996%");
  expect(percentage(1)).toBe("100%");
  expect(percentage(0)).toBe("0%");
});
it("sets continued text aside when the prompt is edited or reset, and brings it back", async () => {
  mount({ ["POST " + path + "/continue"]: () =>
    events({ prompt_ids: [97] }, draw(98, [97]), { done: true, ids: [97, 98], text: "ab", text_edit: { remove_chars: 0, append_from: 0 } }) });
  const prompt = await screen.findByLabelText("Prompt");
  await userEvent.type(prompt, "a");
  await userEvent.click(button("Continue text"));
  expect(await screen.findByLabelText("Decoded text")).toHaveTextContent("ab");
  await userEvent.type(prompt, "x");
  expect(screen.queryByLabelText("Decoded text")).toBeNull();
  expect(screen.getByText(/The continued text from the prompt “a” was set aside/)).toBeVisible();
  await userEvent.click(button("Bring back the continued text"));
  expect(screen.getByLabelText("Decoded text")).toHaveTextContent("ab");
  expect(prompt).toHaveValue("a");
  // The prompt that was on screen is set aside in its turn.
  expect(screen.getByText(/The prompt “ax” was set aside/)).toBeVisible();
  await userEvent.click(button("Return to the original prompt"));
  expect(screen.queryByLabelText("Decoded text")).toBeNull();
  await userEvent.click(button("Bring back the continued text"));
  expect(screen.getByLabelText("Decoded text")).toHaveTextContent("ab");
  expectEveryControlExplained();
});
it("says at once that a smoothing amount of 0 or less is refused, and keeps Fit counts unavailable", async () => {
  mount({}, "/ngram");
  const box = await screen.findByLabelText("Smoothing amount");
  expect(box).not.toHaveAttribute("min", "0");
  await userEvent.clear(box);
  await userEvent.type(box, "0");
  expect(box).toHaveAttribute("aria-invalid", "true");
  expect(screen.getByText("Choose an amount above 0: with 0, a token never seen after a history would get no chance at all, and the lab refuses it.")).toBeVisible();
  expect(button("Fit counts")).toBeDisabled();
  await userEvent.clear(box);
  await userEvent.type(box, "0.5");
  expect(box).not.toHaveAttribute("aria-invalid");
});
it("works through an unseen two-token history with this model's numbers and says it does not back off", async () => {
  const unseen = { ...inspection, history_ids: [97, 98], tokens: [{ id: 97, text: "a" }, { id: 98, text: "b" }], row_total: 0,
    candidate_id: 32, candidate_text: " ", candidate_count: 0, numerator: 1, denominator: 257, probability: 1 / 257,
    candidates: [{ id: 0, text: "\u0000", count: 0, probability: 1 / 257 }] };
  mount({ ["POST " + path + "/inspect"]: { body: unseen } });
  await userEvent.type(await screen.findByLabelText("Prompt"), "ab");
  await userEvent.click(button("Inspect counts"));
  const note = await screen.findByText(/The history 97, 98 never occurred in the training text/);
  expect(note).toHaveTextContent("so its row is empty and every one of the 257 tokens gets (0 + 1) ÷ (0 + 1 × 257) = 1/257 ≈ 0.389%.");
  expect(note).toHaveTextContent("It does not fall back to the row for the last token alone, 98, even if that row has counts. Using a shorter history like that is called backoff; this lab does not do it.");
  expect(screen.getByRole("link", { name: "backoff" })).toHaveAttribute("href", expect.stringContaining("backoff"));
});
it("writes its figures as en-GB on a computer set to another language (lab-hhq.11)", async () => {
  // A German system: a number written without a locale reads 1.300.000. The lab writes
  // every number the same way on any system, so the figures stay 1,300,000.
  const original = Number.prototype.toLocaleString;
  const german = vi.spyOn(Number.prototype, "toLocaleString").mockImplementation(function (this: number, locales?: Intl.LocalesArgument, options?: Intl.NumberFormatOptions) {
    return original.call(this, locales ?? "de-DE", options);
  });
  vi.stubGlobal("navigator", { ...navigator, language: "de-DE", languages: ["de-DE"] });
  try {
    mount({ [base]: { body: { models: [{ ...model, training_tokens: 1300000, contexts: 12345, pairs: 23456, saved_bytes: 4194304 }], limits } } });
    expect(await screen.findByText("1,300,000")).toBeVisible();
    expect(screen.getByText("12,345")).toBeVisible();
    expect(screen.getByText("23,456")).toBeVisible();
    expect(screen.getByText("4,194,304 bytes")).toBeVisible();
    expect(document.body.textContent).not.toMatch(/\d\.\d{3}\.\d{3}/);
  } finally {
    german.mockRestore();
    vi.unstubAllGlobals();
  }
});
