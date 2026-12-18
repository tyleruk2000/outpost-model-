import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api, ApiError } from "../../../api/client";
import { MicroscopeSelectionContext } from "../selection";
import { PromptPanel } from "./PromptPanel";
import { generatePrompt, type GeneratePrompt, type ObservePrompt, type Piece, type PromptGeneration, type PromptObservation } from "./promptApi";
import { expectEveryControlExplained } from "../../../test/explained";
import { QueryClientProvider } from "@tanstack/react-query";
import { testQueryClient } from "../../../test/render";

const source = { runId: "0123456789ab", step: 0, revision: "a".repeat(64), confirmPrivate: true };
const timeout = 15 * 60 * 1000;
const unknown: Piece = { id: 0, text: "�", kind: "unknown", bytes_hex: null };
const partial: Piece = { id: 195, text: "�", kind: "partial_utf8", bytes_hex: "c3" };

function evidence(piece: Piece = unknown): PromptObservation {
  return {
    version: 1, mode: "cpu_eval_uncached", dtype: "float32",
    input: { kind: "text", ids: [piece.id], pieces: [piece], first: 0, total: 1,
      position: 0, absolute_position: 0, inspector_crop: 0 },
    primary: {
      source: {
        run_id: source.runId, step: source.step, revision: source.revision, format: "checkpoint",
        tokeniser: { id: source.runId, type: piece.kind === "partial_utf8" ? "bpe" : "char", sha256: "b".repeat(64) },
        architecture: { n_layer: 1, n_head: 1, n_embd: 1, block_size: 4, vocab_size: 256, dropout: 0.1,
          use_position: false, use_causal_mask: true, use_residual: true, use_layer_norm: true, use_mlp: true, tie_weights: true },
      },
      embedding: { token: [1], position: null, combined: [1] },
      evidence: { kind: "prediction", logits: Array(256).fill(0), probabilities: Array(256).fill(1 / 256), top: [piece] },
    },
    comparison: null,
    candidates: { ids: [piece.id], pieces: [piece], primary_omitted_mass: 255 / 256, comparison_omitted_mass: null },
  };
}

function generated(piece: Piece = unknown): PromptGeneration {
  const from = evidence(piece);
  return {
    version: 1, mode: "cpu_eval_uncached", dtype: "float32", source: from.primary.source, input: from.input,
    settings: { mode: "sample", steps: 1, seed: "71", temperature: 0.7, top_k: 4 },
    accumulated_ids: [piece.id, piece.id],
    steps: [{ index: 0, ids: [piece.id], first: 0, total: 1, token: piece,
      logits: Array(256).fill(0), probabilities: Array(256).fill(1 / 256), adjusted: Array(256).fill(1 / 256),
      selected_probability: 1 / 256, selected_base_probability: 1 / 256,
      draw: { point: 0.1, lower: 0, upper: 1, sampled_id: piece.id }, candidates: [piece] }],
  };
}

function panel(read: ObservePrompt, generate?: GeneratePrompt, onReopen?: (step: number) => void) {
  // The panel reads the server's limits (`GET /api/limits`), which the test client holds.
  return render(<QueryClientProvider client={testQueryClient()}><MemoryRouter><MicroscopeSelectionContext.Provider value={{ primary: source }}>
    <PromptPanel read={read} generate={generate} onReopen={onReopen} />
  </MicroscopeSelectionContext.Provider></MemoryRouter></QueryClientProvider>);
}
const text = () => screen.getByRole("textbox", { name: "Text for the model" });

async function submit() {
  fireEvent.change(text(), { target: { value: "Authored private prompt" } });
  await act(async () => fireEvent.click(screen.getByRole("button", { name: "Follow the input" })));
}

async function generateOnce() {
  fireEvent.change(screen.getByRole("combobox", { name: "Choose how to generate" }), { target: { value: "sample" } });
  expectEveryControlExplained();
  await act(async () => fireEvent.click(screen.getByRole("button", { name: "Generate pieces" })));
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.useRealTimers();
});

describe("submitted prompt expiry", () => {
  it.each(["stopped", "failed", "control edit", "working"] as const)("expires the original input after %s", async state => {
    vi.useFakeTimers();
    let signal: AbortSignal | undefined;
    const read: ObservePrompt = (_pair, _body, stop) => {
      signal = stop;
      if (state === "failed") return Promise.reject(new ApiError({ status: 503, code: "prompt_timeout", message: "Timed out." }));
      if (state === "control edit") return Promise.resolve(evidence());
      return new Promise(() => {});
    };
    panel(read);
    await submit();
    expect(text()).toHaveValue("Authored private prompt");
    if (state === "stopped") fireEvent.click(screen.getByRole("button", { name: "Stop reading" }));
    if (state === "failed") expect(screen.getByRole("alert")).toHaveTextContent("Timed out.");
    if (state === "control edit") {
      expect(screen.getByRole("heading", { name: "Scores and chances" })).toBeVisible();
      fireEvent.change(screen.getByRole("spinbutton", { name: "Token position" }), { target: { value: "0" } });
    }
    act(() => vi.advanceTimersByTime(timeout - 1));
    expect(text()).toHaveValue("Authored private prompt");
    act(() => vi.advanceTimersByTime(1));
    expect(text()).toHaveValue("");
    if (state === "working" || state === "stopped") expect(signal?.aborted).toBe(true);
  });

  it("aborts in-flight generation when the originating input expires", async () => {
    vi.useFakeTimers();
    let signal: AbortSignal | undefined;
    panel(async () => evidence(), (_source, _request, stop) => {
      signal = stop;
      return new Promise(() => {});
    });
    await submit();
    await generateOnce();
    expect(screen.getByRole("button", { name: "Stop generation" })).toBeVisible();
    act(() => vi.advanceTimersByTime(timeout));
    expect(text()).toHaveValue("");
    expect(signal?.aborted).toBe(true);
    expect(screen.queryByRole("button", { name: "Stop generation" })).not.toBeInTheDocument();
  });

  it("expires a fresh draft by its own deadline after replacing a submitted prompt", async () => {
    vi.useFakeTimers();
    panel(async () => evidence());
    await submit();
    expect(screen.getByRole("heading", { name: "Scores and chances" })).toBeVisible();
    act(() => vi.advanceTimersByTime(timeout - 1));
    fireEvent.change(text(), { target: { value: "A fresh draft" } });
    expect(screen.queryByRole("heading", { name: "Scores and chances" })).not.toBeInTheDocument();
    act(() => vi.advanceTimersByTime(timeout - 1));
    expect(text()).toHaveValue("A fresh draft");
    act(() => vi.advanceTimersByTime(1));
    expect(text()).toHaveValue("");
  });
});

it("removes previous data and reopens the saved selection after generation reports deletion", async () => {
  const reopen = vi.fn();
  const generate = vi.fn<GeneratePrompt>()
    .mockResolvedValueOnce(generated())
    .mockRejectedValueOnce(new ApiError({ status: 404, code: "checkpoint_not_found", message: "The saved step disappeared." }));
  panel(async () => evidence(), generate, reopen);
  await submit();
  await generateOnce();
  expect(screen.getByText("Pieces actually generated")).toBeVisible();
  await act(async () => fireEvent.click(screen.getByRole("button", { name: "Continue from these pieces" })));
  expect(screen.getByRole("alert")).toHaveTextContent("The saved step disappeared.");
  expect(screen.queryByText("Pieces actually generated")).not.toBeInTheDocument();
  expect(screen.queryByRole("heading", { name: "Scores and chances" })).not.toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Continue from these pieces" })).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Reopen step 0" }));
  expect(reopen).toHaveBeenCalledWith(0);
});

it("uses the same reopen flow if the successful HTTP response cannot verify the generated source", async () => {
  vi.spyOn(api, "postJsonText").mockResolvedValueOnce("Invalid response");
  panel(async () => evidence(), generatePrompt, vi.fn());
  await submit();
  await generateOnce();
  expect(screen.getByRole("alert")).toHaveTextContent("The generated pieces could not be verified");
  expect(screen.getByRole("button", { name: "Reopen step 0" })).toBeVisible();
  expect(screen.queryByRole("heading", { name: "Scores and chances" })).not.toBeInTheDocument();
});

it.each([
  { code: "checkpoint_revision_unavailable", invalidates: true },
  { code: "run_metadata_too_large", invalidates: true },
  { code: "prompt_budget", invalidates: false },
])("handles a generation 413 with $code", async ({ code, invalidates }) => {
  const generate = vi.fn<GeneratePrompt>()
    .mockResolvedValueOnce(generated())
    .mockRejectedValueOnce(new ApiError({ status: 413, code, message: "The request exceeds its size limit." }))
    .mockResolvedValueOnce(generated());
  panel(async () => evidence(), generate, vi.fn());
  await submit();
  await generateOnce();
  const continuation = () => screen.queryByRole("button", { name: "Continue from these pieces" });
  await act(async () => fireEvent.click(continuation()!));
  expect(screen.getByRole("alert")).toHaveTextContent("The request exceeds its size limit.");
  const reopen = screen.queryByRole("button", { name: "Reopen step 0" });
  const scores = screen.queryByRole("heading", { name: "Scores and chances" });
  const choices = screen.queryByRole("heading", { name: "Pieces actually generated" });
  if (invalidates) {
    expect(reopen).toBeVisible();
    expect(scores).not.toBeInTheDocument();
    expect(choices).not.toBeInTheDocument();
    expect(continuation()).not.toBeInTheDocument();
  } else {
    expect(reopen).not.toBeInTheDocument();
    expect(scores).toBeVisible();
    expect(choices).toBeVisible();
    await act(async () => fireEvent.click(continuation()!));
    expect(generate).toHaveBeenCalledTimes(3);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  }
});

it.each([unknown, partial])("distinguishes $kind and keeps the recorded generation settings", async piece => {
  panel(async () => evidence(piece), async () => generated(piece));
  await submit();
  await generateOnce();
  fireEvent.change(screen.getByRole("textbox", { name: "Seed" }), { target: { value: "88" } });
  expect(screen.getByText("Seed 71 · temperature 0.7 · top-k 4", { exact: false })).toBeVisible();
  const strip = screen.getByRole("listbox", { name: "Generated pieces" });
  const generatedPiece = within(strip).getByRole("option", {
    name: piece.kind === "unknown" ? /generated, the unknown token/ : /generated, starts or ends inside a Unicode code point/,
  });
  expect(generatedPiece).toBeVisible();
  expectEveryControlExplained();
  const inputPiece = screen.getByRole("list", { name: "Retained input pieces" });
  expect(inputPiece).toHaveTextContent(piece.kind === "unknown" ? "unknown token" : "inside a Unicode code point");
  expect(inputPiece).not.toHaveTextContent(piece.kind === "unknown" ? "inside a Unicode code point" : "unknown token");
  const scores = screen.getByRole("region", { name: "Scores and chances" });
  expect(within(scores).getByText(piece.kind === "unknown" ? "Unknown token" : "Partial Unicode piece", { exact: false })).toBeVisible();
});

it("selects an actual attention connection without retagging the lookup, then recalculates from the same IDs", async () => {
  const observation = evidence();
  const pieces = ["a", "b"].map((text, id): Piece => ({ text, id, kind: "piece", bytes_hex: null }));
  observation.input = { ...observation.input, ids: [0, 1], pieces, total: 2, position: 1, absolute_position: 1 };
  observation.primary.evidence = { kind: "attention", layer: 0, head: 0, weights: [[1, 0], [0.375, 0.625]], row_sums: [1, 1], visible_counts: [1, 2] };
  const read = vi.fn<ObservePrompt>().mockResolvedValue(observation);
  panel(read);
  fireEvent.change(screen.getByRole("combobox", { name: "What to inspect" }), { target: { value: "attention" } });
  expect(screen.getByText(/Positions, layers and heads count from 0/)).toHaveTextContent("layer 0 is blocks.0");
  await submit();
  const matrix = screen.getByRole("table", { name: "Saved step attention percentages" });
  const connection = within(matrix).getByRole("button", { name: /Query 1.*Key 0/i });
  expect(connection).toHaveTextContent("37.5%");
  fireEvent.click(connection);
  expect(screen.getByRole("button", { name: /Key position 0:.*weight 0.375/ })).toHaveAttribute("aria-pressed", "true");
  fireEvent.click(within(matrix).getByRole("button", { name: /Query 0.*Key 0/i }));
  expect(screen.queryByText("Read the embedding for position 1")).not.toBeInTheDocument();
  expect(read).toHaveBeenCalledTimes(1);
  expect(screen.getByRole("listbox", { name: "Retained input pieces" })).toBeVisible();
  expectEveryControlExplained();
  await act(async () => fireEvent.click(screen.getByRole("button", { name: "Calculate position 0 using these IDs" })));
  expect(read.mock.calls[1]?.[1]).toMatchObject({ position: 0, input: { kind: "ids", ids: [0, 1] } });
});

it("works the selected position's softmax and loss through with the readout's own numbers", async () => {
  const a: Piece = { id: 0, text: "a", kind: "piece", bytes_hex: null };
  const b: Piece = { id: 1, text: "b", kind: "piece", bytes_hex: null };
  const base = evidence(a);
  const observation: PromptObservation = {
    ...base,
    input: { ...base.input, ids: [0, 1], pieces: [a, b], total: 2, position: 0 },
    primary: { ...base.primary, evidence: { kind: "prediction", logits: [0, Math.log(3)], probabilities: [0.25, 0.75], top: [b, a] } },
    candidates: { ids: [1, 0], pieces: [b, a], primary_omitted_mass: 0, comparison_omitted_mass: null },
  };
  panel(() => Promise.resolve(observation));
  await submit();
  const worked = screen.getByRole("heading", { name: "Worked example with these numbers" }).parentElement!;
  expect(worked).toHaveTextContent("In your text the piece after position 0 is b (ID 1).");
  expect(worked).toHaveTextContent("Its score (logit) is 1.0986.");
  expect(worked).toHaveTextContent("e1.0986 = 3 · total over all IDs = 4 · 3 ÷ 4 = 75%");
  expect(worked).toHaveTextContent("Cross-entropy, the loss training uses, scores this guess as −ln(0.75) = 0.28768 nats of loss.");
});

it("counts the text in UTF-8 bytes, as the server does, and waits when it is over (lab-15p)", () => {
  const read = vi.fn<ObservePrompt>();
  panel(read);
  // 1,366 kana are 1,366 characters but 4,098 bytes: the server refuses them.
  fireEvent.change(text(), { target: { value: "あ".repeat(1366) } });
  expect(screen.getByRole("alert")).toHaveTextContent("4,098 of 4,096 bytes. Shorten it by 2 bytes");
  expect(text()).toHaveAttribute("aria-invalid", "true");
  expect(screen.getByRole("button", { name: "Follow the input" })).toBeDisabled();
  fireEvent.change(text(), { target: { value: "あ".repeat(1365) + "a" } });
  expect(screen.getByText("4,096 of 4,096 bytes")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Follow the input" })).toBeEnabled();
  expect(read).not.toHaveBeenCalled();
});
