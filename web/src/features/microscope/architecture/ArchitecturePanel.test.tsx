import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { queryWrapper } from "../../../test/render";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { describe, expect, it, vi } from "vitest";
import { fakeFetch, type Routes } from "../../../test/fakes";
import { MicroscopeSelectionContext, type MicroscopeSelectionPair } from "../selection";
import { ArchitecturePanel } from "./ArchitecturePanel";
import { catalogueFixture, revision, runId } from "./architectureFixtures";
import { expectEveryControlExplained } from "../../../test/explained";

const endpoint = "POST /api/model-tensors/catalogue";
const primary = { runId, step: 0, revision, confirmPrivate: true };
const comparison = { ...primary, step: 3, revision: "c".repeat(64) };

function setup(selection: MicroscopeSelectionPair | null, routes: Routes = {}) {
  const onReopen = vi.fn();
  const onPrivateRefusal = vi.fn();
  const fetch = fakeFetch({ [endpoint]: { body: catalogueFixture() }, ...routes });
  const contents = (pair: MicroscopeSelectionPair | null) => <MemoryRouter>
    <MicroscopeSelectionContext.Provider value={pair}>
      <ArchitecturePanel onReopen={onReopen} onPrivateRefusal={onPrivateRefusal} />
    </MicroscopeSelectionContext.Provider>
  </MemoryRouter>;
  // The panel reads the server's limits (`GET /api/limits`), which the test client holds.
  const view = render(contents(selection), { wrapper: queryWrapper() });
  return { ...view, fetch, onReopen, onPrivateRefusal, replace: (pair: MicroscopeSelectionPair | null) => view.rerender(contents(pair)) };
}

describe("architecture panel", () => {
  it("carries an explicit snapshot through the catalogue read", async () => {
    const saved = catalogueFixture();
    const { fetch } = setup({ primary: { ...primary, format: "snapshot" } }, {
      [endpoint]: { body: { ...saved, manifest: { ...saved.manifest, format: "snapshot" } } },
    });
    await screen.findByRole("region", { name: "Architecture map" });
    expect(JSON.parse(String(fetch.mock.calls[0]?.[1]?.body)).primary.format).toBe("snapshot");
  });

  it("only reads the exact catalogue and links to the output table without starting a calculation", async () => {
    const user = userEvent.setup();
    const { fetch, replace } = setup(null);
    expect(fetch).not.toHaveBeenCalled();
    replace({ primary, comparison });

    const map = await screen.findByRole("region", { name: "Architecture map" });
    await user.click(within(map).getByRole("button", { name: "Inspect Vocabulary scores" }));
    const component = screen.getByText("Vocabulary scores", { selector: "summary" });
    expect(component).toHaveFocus();
    expect(component.parentElement).toHaveAttribute("open");
    const tensor = await screen.findByRole("link", { name: "Open tok_emb.weight in Saved tensors" });
    expect(tensor).toHaveAttribute("href", `/microscope?run=${runId}&step=0&compare=3&view=tensors&tensor=tok_emb.weight`);
    const alias = screen.getByText("head.weight", { selector: "summary code" });
    await user.click(alias);
    expect(within(tensor.closest("li")!).getByText(/Alias for/)).toBeVisible();
    expect(screen.getByRole("link", { name: "Calculate scores in Explore" })).toHaveAttribute("href", `/explore?run=${runId}&step=0&panel=odds`);
    expect(screen.getByRole("link", { name: "Inspect this component with a prompt" })).toHaveAttribute("href", `/microscope?run=${runId}&step=0&compare=3&panel=predictions&view=prompt`);
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(JSON.parse(String(fetch.mock.calls[0]?.[1]?.body))).toEqual({
      primary: { run_id: runId, step: 0, expected_revision: revision, confirm_private: true },
    });
  });

  it("opens and closes layer disclosures independently", async () => {
    const user = userEvent.setup();
    setup({ primary });
    const map = await screen.findByRole("region", { name: "Architecture map" });
    const layerOne = within(map).getByRole("button", { name: "Inspect Layer 0" });
    const layerTwo = within(map).getByRole("button", { name: "Inspect Layer 1" });
    await user.click(layerOne);
    const first = screen.getByText("Layer 0", { selector: "summary" });
    await user.click(layerTwo);
    const second = screen.getByText("Layer 1", { selector: "summary" });
    expect(first.parentElement).toHaveAttribute("open");
    expect(second.parentElement).toHaveAttribute("open");
    await user.click(second);
    expect(first.parentElement).toHaveAttribute("open");
    expect(second.parentElement).not.toHaveAttribute("open");
  });

  it("links a layer to Swap one activation with the run and step kept", async () => {
    const user = userEvent.setup();
    setup({ primary });
    const map = await screen.findByRole("region", { name: "Architecture map" });
    await user.click(within(map).getByRole("button", { name: "Inspect Layer 1" }));
    const layer = screen.getByText("Layer 1", { selector: "summary" }).parentElement!;
    expect(within(layer).getByRole("link", { name: "Swap one activation" })).toHaveAttribute("href", `/intervene?run=${runId}&step=0`);
    await user.click(within(map).getByRole("button", { name: "Inspect Vocabulary scores" }));
    const scores = screen.getByText("Vocabulary scores", { selector: "summary" }).parentElement!;
    expect(within(scores).queryByRole("link", { name: "Swap one activation" })).toBeNull();
  });

  it("opens every ancestor and focuses the selected head with its own saved layer", async () => {
    const user = userEvent.setup();
    const { fetch } = setup({ primary });
    const map = await screen.findByRole("region", { name: "Architecture map" });
    await user.click(within(map).getByRole("button", { name: "Inspect Layer 1" }));
    await user.click(screen.getByRole("button", { name: "Inspect Attention" }));
    await user.click(screen.getByRole("button", { name: "Inspect Attention heads" }));
    await user.click(screen.getByRole("button", { name: "Inspect Head 1" }));
    const head = screen.getByText("Head 1", { selector: "summary" });
    expect(head).toHaveFocus();
    expect(head.parentElement).toHaveAttribute("open");
    expect(within(head.parentElement!).getByRole("link", { name: "Open blocks.1.attn.qkv.weight in Saved tensors" })).toBeVisible();
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it("keeps the exact link visible with each array's independent native disclosure", async () => {
    const user = userEvent.setup();
    setup({ primary });
    const map = await screen.findByRole("region", { name: "Architecture map" });
    await user.click(within(map).getByRole("button", { name: "Inspect Final normalisation" }));
    const arrays = await screen.findByRole("list", { name: "Saved arrays" });
    const weight = within(arrays).getByText("ln_f.weight", { selector: "summary code" });
    const bias = within(arrays).getByText("ln_f.bias", { selector: "summary code" });
    const weightDetails = weight.closest("details");
    const biasDetails = bias.closest("details");
    expect(weightDetails).not.toHaveAttribute("open");
    expect(biasDetails).not.toHaveAttribute("open");
    expect(within(arrays).getByRole("link", { name: "Open ln_f.weight in Saved tensors" })).toBeVisible();
    await user.click(weight);
    expect(weightDetails).toHaveAttribute("open");
    expect(biasDetails).not.toHaveAttribute("open");
    await user.click(bias);
    expect(biasDetails).toHaveAttribute("open");
    await user.click(bias);
    expect(biasDetails).not.toHaveAttribute("open");
    expect(weightDetails).toHaveAttribute("open");
  });

  it("returns focus to Expand map when activation leaves focus on the map", async () => {
    const { container } = setup({ primary });
    const map = await screen.findByRole("region", { name: "Architecture map" });
    const expand = screen.getByRole("button", { name: "Expand map" });
    const dialog = container.querySelector("dialog")!;
    // jsdom lacks native dialog methods. Keep the actual button, state and close event.
    Object.assign(dialog, {
      showModal() { dialog.open = true; },
      close() { dialog.open = false; dialog.dispatchEvent(new Event("close")); },
    });
    map.focus();
    fireEvent.click(expand);
    expect(dialog).toHaveAttribute("open");
    await act(() => dialog.close());
    expect(expand).toHaveFocus();
  });

  it("leaves focus where the person moved it when the close event arrives late", async () => {
    const { container } = setup({ primary });
    await screen.findByRole("region", { name: "Architecture map" });
    const expand = screen.getByRole("button", { name: "Expand map" });
    const dialog = container.querySelector("dialog")!;
    // The browser closes the dialog and returns focus at once, but queues the close event.
    Object.assign(dialog, {
      showModal() { dialog.open = true; },
      close() { dialog.open = false; expand.focus(); },
    });
    expand.focus();
    fireEvent.click(expand);
    dialog.close();
    const elsewhere = screen.getByRole("button", { name: "Inspect Layer 1" });
    elsewhere.focus();
    await act(() => { dialog.dispatchEvent(new Event("close")); });
    expect(elsewhere).toHaveFocus();
    expect(dialog).not.toHaveAttribute("open");
  });

  it("explains the parameter count and weight bytes beside their displayed values", async () => {
    const user = userEvent.setup();
    setup({ primary });
    const parameters = await screen.findByRole("button", { name: "Help with unique parameters" });
    parameters.focus();
    await user.keyboard("{Enter}");
    expect(screen.getByRole("region", { name: "About unique parameters" })).toHaveTextContent(/shared.*once/i);
    await user.keyboard("{Escape}");
    expect(parameters).toHaveFocus();
    expect(screen.queryByRole("region", { name: "About unique parameters" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Help with weight data" }));
    expect(screen.getByRole("region", { name: "About weight data" })).toHaveTextContent(/four bytes per parameter/i);
    await user.click(screen.getByText("How to read this build"));
    expect(screen.getByRole("link", { name: "Inspect the architecture and saved numbers from the terminal" }))
      .toHaveAttribute("href", "/guides/inspect-model-numbers");
  });

  it("ignores a late catalogue after consent is revoked", async () => {
    let finish!: (res: { body: unknown }) => void;
    let sent: AbortSignal | null | undefined;
    const delayed = new Promise<{ body: unknown }>(done => { finish = done; });
    const { replace } = setup({ primary }, {
      [endpoint]: init => { sent = init?.signal; return delayed; },
    });
    await screen.findByRole("status");
    expect(sent?.aborted).toBe(false);
    replace(null);
    expect(sent?.aborted).toBe(true);
    await act(() => { finish({ body: catalogueFixture() }); });
    expect(screen.queryByRole("region", { name: "Architecture map" })).not.toBeInTheDocument();
  });

  it("offers an explicit reopen on a revision conflict", async () => {
    const user = userEvent.setup();
    const { onReopen } = setup({ primary }, { [endpoint]: {
      status: 409, body: { error: { code: "checkpoint_changed", message: "The saved step changed." } },
    } });
    await user.click(await screen.findByRole("button", { name: "Reopen step 0" }));
    expect(onReopen).toHaveBeenCalledWith(0);
    expect(screen.queryByRole("button", { name: "Try again" })).not.toBeInTheDocument();
  });
});

it("rotates a spatial map of the same two-layer catalogue without reading new evidence", async () => {
  const user = userEvent.setup();
  const { fetch } = setup({ primary }, { [endpoint]: { body: catalogueFixture({ n_layer: 2 }) } });
  const map = await screen.findByRole("region", { name: "Architecture map" });
  await user.click(within(map).getByRole("button", { name: "Inspect Layer 1" }));
  await user.click(screen.getByRole("button", { name: "3D view" }));
  const diagram = screen.getByRole("img", { name: "Three-dimensional architecture" });
  const vertices = () => [...diagram.querySelectorAll("polygon")].map(face => face.getAttribute("points"));
  const initial = vertices();
  expect(initial.length).toBeGreaterThan(12);
  expectEveryControlExplained();
  await user.click(screen.getByRole("button", { name: "Rotate right" }));
  expect(vertices()).not.toEqual(initial);
  await user.click(screen.getByRole("button", { name: "Reset camera" }));
  expect(vertices()).toEqual(initial);
  await user.click(screen.getByRole("button", { name: "Fit map" }));
  await user.click(screen.getByRole("button", { name: "Inspect Attention" }));
  expect(screen.getByText("Attention", { selector: "summary" })).toHaveFocus();
  await user.click(screen.getByRole("button", { name: "2D view" }));
  expect(screen.getByRole("region", { name: "Architecture map" })).toBeVisible();
  expect(screen.getByRole("button", { name: "Inspect Layer 1" })).toHaveAttribute("aria-pressed", "true");
  expect(fetch).toHaveBeenCalledTimes(1);
});

function operationFixture() {
  const catalogue = catalogueFixture();
  return {
    version: 1, mode: "cpu_eval_uncached", dtype: "float32",
    input: { kind: "text", ids: [1, 1], pieces: [
      { id: 1, text: "a", kind: "piece", bytes_hex: null },
      { id: 1, text: "a", kind: "piece", bytes_hex: null },
    ], first: 0, total: 2, position: 0, absolute_position: 0, inspector_crop: 0 },
    primary: { source: catalogue.manifest, embedding: { token: [], position: null, combined: [] }, evidence: {
      kind: "operation", view: { kind: "operation", operation: "vocabulary_logit", coordinate: 1, start: 0 },
      state: "active", observed: 0.75, reconstructed: 0.75000003,
      facts: { probability: 0.14, vocabulary_size: 12, row_maximum: 1, shifted_denominator: 4 },
      terms: [{ index: 0, left: 1, right: 0.5, contribution: 0.5 }], omitted_count: 39, omitted_contribution: 0.25000003,
      weight: { name: "tok_emb.weight", row: 1, column: 0 }, bias: null, attention_weights: null,
    } }, comparison: null, candidates: null,
  };
}

async function chooseOccurrence(user: ReturnType<typeof userEvent.setup>) {
  const map = await screen.findByRole("region", { name: "Architecture map" });
  await user.click(within(map).getByRole("button", { name: "Inspect Vocabulary scores" }));
  await user.type(screen.getByRole("textbox", { name: "Input text" }), "aa");
  await user.type(screen.getByRole("spinbutton", { name: "Position in the retained input" }), "0");
  await user.clear(screen.getByRole("spinbutton", { name: "Vocabulary ID" }));
  await user.type(screen.getByRole("spinbutton", { name: "Vocabulary ID" }), "1");
}

const observe = "POST /api/model-prompt/observe";

it("calculates a selected occurrence explicitly and explains the native cell and omitted operands", async () => {
  const user = userEvent.setup();
  const { fetch } = setup({ primary }, { [observe]: { body: operationFixture() } });
  await chooseOccurrence(user);
  expect(fetch).toHaveBeenCalledTimes(1);
  await user.click(screen.getByRole("button", { name: "Calculate this cell" }));
  expect(await screen.findByText("Observed FP32 output")).toBeVisible();
  expect(screen.getByText("0.75", { exact: true })).toBeVisible();
  expect(screen.getByText(/39 unshown terms/)).toBeVisible();
  expectEveryControlExplained();
  expect(screen.getByRole("link", { name: "Open saved weight at row 1 · column 0" })).toBeVisible();
  expect(JSON.parse(String(fetch.mock.calls[1]?.[1]?.body))).toMatchObject({
    input: { kind: "text", text: "aa" }, position: 0,
    view: { kind: "operation", operation: "vocabulary_logit", coordinate: 1, start: 0 },
  });
});

it.each(["coordinate", "occurrence"] as const)("refuses a receipt for a different %s", async mismatch => {
  const user = userEvent.setup();
  const receipt = operationFixture();
  if (mismatch === "coordinate") receipt.primary.evidence.view.coordinate = 0;
  else receipt.input.position = receipt.input.absolute_position = 1;
  const { onReopen } = setup({ primary }, { [observe]: { body: receipt } });
  await chooseOccurrence(user);
  await user.click(screen.getByRole("button", { name: "Calculate this cell" }));
  expect(await screen.findByText("The operation receipt does not match the requested cell and input.")).toBeVisible();
  expect(screen.queryByText("Observed FP32 output")).not.toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "Reopen step 0" }));
  expect(onReopen).toHaveBeenCalledWith(0);
});

it("discards an in-flight receipt after an operation edit or a source refusal", async () => {
  const user = userEvent.setup();
  let finish!: (result: { body: unknown }) => void;
  let sent: AbortSignal | null | undefined;
  const delayed = new Promise<{ body: unknown }>(done => { finish = done; });
  const { replace } = setup({ primary }, { [observe]: init => { sent = init?.signal; return delayed; } });
  await chooseOccurrence(user);
  await user.click(screen.getByRole("button", { name: "Calculate this cell" }));
  expect(sent?.aborted).toBe(false);
  await user.clear(screen.getByRole("spinbutton", { name: "Vocabulary ID" }));
  expect(sent?.aborted).toBe(true);
  await user.type(screen.getByRole("spinbutton", { name: "Vocabulary ID" }), "1");
  await user.click(screen.getByRole("button", { name: "Calculate this cell" }));
  expect(sent?.aborted).toBe(false);
  replace(null);
  expect(sent?.aborted).toBe(true);
  await act(() => finish({ body: operationFixture() }));
  expect(screen.queryByText("Observed FP32 output")).not.toBeInTheDocument();
});
