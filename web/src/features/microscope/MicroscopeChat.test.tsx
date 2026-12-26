import { QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, beforeAll, beforeEach, expect, it, vi } from "vitest";
import { appRoutes } from "../../app/routes";
import type { RunInfo } from "../../api/types";
import { privateModelConsentScope, runPrivacyWarning } from "../../components/PrivateModelConsent";
import { fakeEventSource, fakeFetch, type Route, type Routes } from "../../test/fakes";
import { testQueryClient } from "../../test/render";
import { requireAccess } from "../../api/accessSession";
import { clearChatHandoff, getChatHandoff, openChatHandoff } from "../chat/chatHandoff";
import { RecordedChatEvidence } from "../chat/RecordedChatEvidence";
import type { Reply } from "../chat/conversation";
import type { ModelManifest } from "./modelState";
import { expectEveryControlExplained } from "../../test/explained";

const id = "121212ababab";
const rev = "a".repeat(64);
const digest = "b".repeat(64);
const statePath = `POST /api/runs/${id}/model-state`;
const observePath = "POST /api/model-prompt/observe";

const run: RunInfo = {
  id, kind: "gpt", status: "finished", step: 4, total_steps: 4, checkpoints: [0, 4], snapshots: [],
  steps_available: [0, 4], created_at: "2026-12-01T10:00:00Z", last_train_loss: null,
  last_val_loss: null, error: null, config: { trained_on: { dataset_private: true, dataset_id: "authored", dataset_name: "Test tide notes" } },
};

function saved(step: number): ModelManifest {
  return {
    run_id: id, step, revision: step === 0 ? rev : "c".repeat(64), kind: "gpt", format: "checkpoint", file_bytes: 120_000,
    architecture: {
      vocab_size: 34, n_layer: 2, n_head: 2, n_embd: 16, block_size: 8, head_size: 8, dropout: 0,
      use_position: true, use_causal_mask: true, use_residual: true, use_layer_norm: true,
      use_mlp: true, tie_weights: true, parameter_count: 202, parameter_bytes: 808,
    },
    settings: { seed: 1, batch_size: 2, steps: 4, learning_rate: 0.01, weight_decay: 0.1, warmup_steps: 0, grad_clip: 1, sampling: "random" },
    tokeniser: { id: "authored-tokeniser", type: "bpe", sha256: digest }, capabilities: [],
  };
}

function open(revision: string | null = rev) {
  const reply: Reply = {
    status: "done", prompt: "You: text\nModel:", promptIds: [1, 2, 3], context: { segments: [], window: 3, total: 3, dropped: 0 },
    text: "b", ids: [8], seed: 3, maxNewTokens: 2, error: null, stopReason: "newline",
    generation: { run_id: id, step: 0, revision, seed: 3, temperature: 1, top_k: 5, use_cache: true, max_new_tokens: 2, forced: {} },
    steps: [{ index: 0, token: { id: 8, text: "b" }, candidates: [], cache_used: false, computed_positions: 3, reused_positions: 0, ms: 0.01 },
      { index: 1, token: { id: 4, text: "\n" }, candidates: [], cache_used: false, computed_positions: 3, reused_positions: 0, ms: 0.02 }],
  };
  const receipt = openChatHandoff({ runId: id, step: 0, selected: { turn: 1, step: 1 },
    consent: { scope: privateModelConsentScope(id, runPrivacyWarning(run)), confirmed: true },
    turns: [{ role: "you", text: "Authored tide" }, { role: "model", reply }],
  });
  if (!("key" in receipt)) throw Error(receipt.error);
  return receipt.key;
}

function setup(key: string, specific: Routes = {}, browse = "") {
  const fetch = fakeFetch({
    "/api/system": { body: { device: "cpu", devices: ["cpu"] } },
    "/api/runs?read_only=true": { body: [run] },
    "/api/runs": { body: [run] },
    [statePath]: init => ({ body: saved(JSON.parse(String(init?.body)).step) }),
    ...specific,
  });
  const router = createMemoryRouter(appRoutes, {
    initialEntries: ["/chat?" + new URLSearchParams({ run: id, step: "0", reply: key }), `/microscope?reply=${key}${browse}`], initialIndex: 1,
  });
  render(<QueryClientProvider client={testQueryClient()}><RouterProvider router={router} /></QueryClientProvider>);
  return { fetch, router };
}

function delayed() {
  let resolve!: (route: Route | Response) => void;
  const response = new Promise<Route | Response>(done => { resolve = done; });
  return { response, resolve };
}

// The route's screen and the glossary its terms link to are loaded on demand. Under Vitest
// each first load transforms and evaluates the module graph in this worker, which took over
// a second under load: charged to the first test's wait, or, for a load a finished test
// started, to whichever test the worker was running when it settled. Loading both once here
// keeps every test's wait for what the screen itself does.
beforeAll(async () => {
  await Promise.all([import("./MicroscopeScreen"), import("../../content/guideGlossary")]);
});

beforeEach(() => fakeEventSource());
afterEach(() => { clearChatHandoff(); requireAccess(false); vi.restoreAllMocks(); });

function passDeadline() {
  const deadline = getChatHandoff()!.expires;
  // A machine can resume with a new wall time before its old timeout runs.
  vi.spyOn(Date, "now").mockReturnValue(deadline + 1);
}

it("pins the very first check and preserves the recorded choice when the original save was replaced", async () => {
  const key = open();
  const { fetch } = setup(key, {
    [statePath]: { status: 409, body: { error: { code: "checkpoint_changed", message: "The original weights have changed." } } },
  });
  const banner = await screen.findByRole("region", { name: "Recorded reply" });
  expect(banner).toHaveTextContent("Reply 1 · token 2");
  expect(banner).toHaveTextContent("This new line ended the reply.");
  expect(await screen.findByText("The original weights have changed.")).toBeVisible();
  const calls = fetch.mock.calls.filter(([url]) => String(url).endsWith("/model-state"));
  expect(calls).toHaveLength(1);
  expect(JSON.parse(String(calls[0]![1]?.body))).toEqual({ step: 0, confirm_private: true, expected_revision: rev });
  expect(screen.queryByRole("button", { name: "Reopen step 0" })).toBeNull();
  expect(screen.getByRole("link", { name: "Leave recorded reply" })).toBeVisible();
  expect(within(banner).getByRole("link", { name: "Return to recorded reply" })).toHaveAttribute("href", `/chat?reply=${key}`);
});

it("uses the actual pre-choice IDs only on explicit CPU action, then revokes a late result on private withdrawal", async () => {
  const key = open();
  const pending = delayed();
  const operations: { body: unknown; signal?: AbortSignal }[] = [];
  const { router } = setup(key, { [observePath]: init => {
    operations.push({ body: JSON.parse(String(init?.body)), signal: init?.signal ?? undefined });
    return pending.response;
  } });
  const calculate = await screen.findByRole("button", { name: "Calculate recorded input" });
  expectEveryControlExplained();
  expect(operations).toEqual([]);
  expect(screen.queryByRole("textbox", { name: "Text for the model" })).toBeNull();
  expect(screen.queryByRole("spinbutton", { name: "Token position" })).toBeNull();
  expect(screen.queryByRole("button", { name: "Play saved steps" })).toBeNull();
  expect(router.state.location.state).toBeNull();
  fireEvent.click(calculate);
  expect(operations[0]?.body).toEqual({
    input: { kind: "ids", ids: [2, 3, 8], tokeniser_sha256: digest, supplied_window: { first: 1, total: 4 } },
    position: null, window_policy: "require_fit", view: { kind: "prediction" },
    primary: { run_id: id, step: 0, expected_revision: rev, confirm_private: true },
  });
  fireEvent.click(screen.getByRole("checkbox", { name: "Use this private model" }));
  await waitFor(() => expect(operations[0]?.signal?.aborted).toBe(true));
  await act(async () => pending.resolve({ body: { leaked: "late" } }));
  expect(await screen.findByRole("heading", { name: "Recorded reply unavailable" })).toBeVisible();
  expect(screen.queryByRole("region", { name: "Recorded reply" })).toBeNull();
  expect(getChatHandoff()).toBeNull();
});

it("keeps recorded evidence for a legacy reply without opening the latest or checking any model", async () => {
  const { fetch } = setup(open(null));
  expect(await screen.findByRole("region", { name: "Recorded reply" })).toBeVisible();
  expect(await screen.findByRole("heading", { name: "Exact saved model unavailable" })).toBeVisible();
  expect(fetch.mock.calls.filter(([url]) => String(url).endsWith("/model-state"))).toHaveLength(0);
});

it("clears an active receipt when the access gate closes", async () => {
  setup(open());
  expect(await screen.findByRole("region", { name: "Recorded reply" })).toBeVisible();
  act(() => requireAccess(true));
  expect(screen.queryByRole("region", { name: "Recorded reply" })).toBeNull();
  expect(getChatHandoff()).toBeNull();
});

it("clears the receipt if the current private warning belongs to different data", async () => {
  const { fetch } = setup(open(), {
    "/api/runs?read_only=true": { body: [{ ...run, config: {
      trained_on: { dataset_private: true, dataset_id: "different", dataset_name: "Other data" },
    } }] },
  });
  expect(await screen.findByRole("heading", { name: "Recorded reply unavailable" })).toBeVisible();
  expect(screen.queryByRole("region", { name: "Recorded reply" })).toBeNull();
  expect(fetch.mock.calls.filter(([url]) => String(url).endsWith("/model-state"))).toHaveLength(0);
  expect(getChatHandoff()).toBeNull();
});

it("drops a late A response before publishing it or asking for B", async () => {
  const pending = delayed();
  const steps: number[] = [];
  setup(open(), { [statePath]: init => {
    const { step } = JSON.parse(String(init?.body));
    steps.push(step);
    return step === 0 ? pending.response : { body: saved(step) };
  } }, "&compare=4");
  await waitFor(() => expect(steps).toEqual([0]));
  passDeadline();
  await act(async () => pending.resolve({ body: saved(0) }));
  expect(steps).toEqual([0]);
  expect(await screen.findByRole("heading", { name: "Recorded reply unavailable" })).toBeVisible();
  expect(screen.queryByRole("region", { name: "Saved model state" })).toBeNull();
});

it.each(["native", "explicit"] as const)("shows a cold %s return before read-only metadata settles", async route => {
  const key = open();
  const pending = delayed();
  const placement = { ...run, checkpoint_operation_pending: true };
  const recovering = vi.fn(() => ({ body: [placement] }));
  const { router, fetch } = setup(key, {
    "/api/runs?read_only=true": () => pending.response, "/api/runs": recovering,
  });
  await screen.findByRole("region", { name: "Recorded reply" });
  await act(async () => {
    if (route === "native") await router.navigate(-1);
    else await router.navigate("/chat?reply=" + key);
  });
  expect(screen.getByRole("heading", { name: "Chat", level: 1 })).toBeVisible();
  expect(screen.getByRole("region", { name: "Recorded reply" })).toHaveTextContent("Reply 1 · token 2");
  expect(fetch.mock.calls.some(([url]) => url === "/api/runs?read_only=true")).toBe(true);
  expect(recovering).not.toHaveBeenCalled();
  await act(async () => pending.resolve({ body: [placement] }));
  expect(screen.getByRole("region", { name: "Recorded reply" })).toHaveTextContent("Reply 1 · token 2");
  expect(recovering).not.toHaveBeenCalled();
});

it.each(["native", "explicit"] as const)("keeps a missing %s return on the read-only catalogue", async route => {
  const key = open();
  const { router, fetch } = setup(key);
  await screen.findByRole("region", { name: "Recorded reply" });
  act(() => clearChatHandoff());
  await act(async () => {
    if (route === "native") await router.navigate(-1);
    else await router.navigate("/chat?reply=" + key);
  });
  expect(await screen.findByRole("heading", { name: "Recorded reply unavailable" })).toBeVisible();
  expect(fetch.mock.calls.some(([url]) => url === "/api/runs")).toBe(false);
});

it.each(["window", "download"] as const)("withholds a late tensor %s after the receipt deadline", async operation => {
  const tensor = { name: "tok_emb.weight", shape: [2, 2], dtype: "float32", elements: 4,
    payload_bytes: 16, aliases: [], role: "Token embeddings" };
  const pending = delayed();
  const windowBody = {
    name: tensor.name, tensor, array: "weight", axes: ["row", "column"], scope: "parameter_window", order: "row-major",
    window: { row: 0, column: 0, rows: 2, columns: 2 },
    primary: { source: saved(0), values: [1, 2, 3, 4], optimiser_step: null,
      statistics: { scope: "full_tensor", finite: 4, nonfinite: 0, minimum: 1, maximum: 4, mean: 2.5,
        population_stddev: 1, histogram: { edges: [1, 4], counts: [4] } } },
    comparison: null, difference: null,
  };
  const readWindow = vi.fn(() => operation === "window" ? pending.response : { body: windowBody });
  const download = vi.fn(() => pending.response);
  setup(open(), {
    "POST /api/model-tensors/catalogue": { body: { manifest: saved(0), tensors: [tensor],
      optimiser: { status: "empty", states: [], reason: null, algorithm: "AdamW", group_learning_rates: [] } } },
    "POST /api/model-tensors/window": readWindow,
    "POST /api/model-tensors/export": download,
  }, "&view=tensors");
  fireEvent.click(await screen.findByRole("button", { name: "Show values" }));
  expect(readWindow).toHaveBeenCalledOnce();
  if (operation === "download") {
    const createObjectURL = vi.fn(() => "blob:expired");
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
    vi.stubGlobal("URL", Object.assign(class extends URL {}, { createObjectURL, revokeObjectURL: vi.fn() }));
    try {
      fireEvent.click(await screen.findByRole("button", { name: "Download window" }));
      expect(download).toHaveBeenCalledOnce();
      passDeadline();
      await act(async () => pending.resolve(new Response("Late private archive")));
      expect(createObjectURL).not.toHaveBeenCalled();
      expect(click).not.toHaveBeenCalled();
    } finally {
      vi.unstubAllGlobals();
    }
  } else {
    passDeadline();
    await act(async () => pending.resolve({ body: windowBody }));
  }
  expect(await screen.findByRole("heading", { name: "Recorded reply unavailable" })).toBeVisible();
  expect(screen.queryByRole("button", { name: "Download window" })).toBeNull();
});

it("cancels a projection ticket arriving after expiry without polling its evidence", async () => {
  const pending = delayed();
  const ticket = "q".repeat(32);
  const start = vi.fn(() => pending.response);
  const status = vi.fn(() => ({ body: { ticket, phase: "cancelled" } }));
  const cancel = vi.fn(() => ({ body: { ticket, phase: "cancelled" } }));
  setup(open(), {
    "POST /api/model-projections/start": start, "POST /api/model-projections/status": status,
    "POST /api/model-projections/cancel": cancel,
  }, "&view=embeddings");
  fireEvent.click(await screen.findByRole("button", { name: "Analyse saved embeddings" }));
  expect(start).toHaveBeenCalledOnce();
  passDeadline();
  await act(async () => pending.resolve({ body: { ticket, phase: "queued" } }));
  expect(status).not.toHaveBeenCalled();
  await waitFor(() => expect(cancel).toHaveBeenCalledOnce());
  expect(await screen.findByRole("heading", { name: "Recorded reply unavailable" })).toBeVisible();
});

it("leaves absent cache facts and sampling settings unavailable", () => {
  open();
  const point = getChatHandoff()!.point;
  const { cache_used, computed_positions, reused_positions, ...event } = point.event;
  const generation = { run_id: id, step: 0, revision: rev } as typeof point.generation;
  const { rerender } = render(<RecordedChatEvidence point={{ ...point, generation, event: event as typeof point.event }} actions={null} />);
  expect(screen.getByText("Cache use for this choice is unavailable.")).toBeVisible();
  expect(screen.queryByText(/Seed |Temperature |Top-k |Limit /)).toBeNull();
  rerender(<RecordedChatEvidence point={{ ...point, generation, event: { ...event, cache_used: false } as typeof point.event }} actions={null} />);
  expect(screen.getByText("This choice ran without the cache.")).toBeVisible();
  expect(screen.queryByText(/positions calculated/)).toBeNull();
});
