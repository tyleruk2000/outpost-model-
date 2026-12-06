import { act, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { describe, expect, it, vi } from "vitest";
import { api } from "../../../api/client";
import { fakeFetch, jsonResponse, type Routes } from "../../../test/fakes";
import { MicroscopeSelectionContext, type MicroscopeSelectionPair } from "../selection";
import { TensorPanel, type TensorWindowDraft } from "./TensorPanel";
import { cellMeaning } from "./TensorReadout";
import { expectEveryControlExplained } from "../../../test/explained";

const base = "/api/model-tensors";
const id = "0123456789ab";
const revision = "a".repeat(64);
const other = "b".repeat(64);
const primary = { runId: id, step: 0, revision, confirmPrivate: true };
const comparison = { runId: id, step: 3, revision: other, confirmPrivate: true };
const tensor = { name: "tok_emb.weight", shape: [2, 2], dtype: "float32", elements: 4,
  payload_bytes: 16, aliases: ["head.weight"], role: "Token embeddings and output projection" };
const vector = { name: "ln_f.weight", shape: [2], dtype: "float32", elements: 2, payload_bytes: 8,
  aliases: [], role: "Final layer normalisation scale" };
const stats = { scope: "full_tensor", minimum: -3, maximum: 4, mean: 1,
  population_stddev: 2, finite: 4, nonfinite: 0, histogram: { edges: [-3, 0, 4], counts: [1, 3] } };
function identity(step: number) {
  return { run_id: id, step, revision: step === 0 ? revision : other, format: "checkpoint" };
}
const catalogue = {
  tensors: [tensor, vector],
  optimiser: { status: "empty", states: [], reason: null, algorithm: "AdamW", group_learning_rates: [0, 0] },
  manifest: { ...identity(0), kind: "gpt", settings: { seed: "SEED" } },
};

function contents(pair: MicroscopeSelectionPair | null, onReopen = vi.fn()) {
  return <MemoryRouter><MicroscopeSelectionContext.Provider value={pair}>
    <TensorPanel onReopen={onReopen} />
  </MicroscopeSelectionContext.Provider></MemoryRouter>;
}

function setup(pair: MicroscopeSelectionPair | null, routes: Routes = {}) {
  const fetch = fakeFetch({
    [`POST ${base}/catalogue`]: init => ({
      text: JSON.stringify({ ...catalogue, manifest: { ...catalogue.manifest,
        ...identity(JSON.parse(String(init?.body)).primary.step) } }).replace('"SEED"', "4611686018427387903"),
    }),
    ...routes,
  });
  const onReopen = vi.fn();
  const view = render(contents(pair, onReopen));
  return { ...view, fetch, onReopen };
}

function observed(paired: boolean) {
  return {
    name: tensor.name, tensor, axes: ["row", "column"], scope: "parameter_window", order: "row-major", array: "weight",
    window: { row: 0, column: 0, rows: 2, columns: 2 },
    primary: { source: identity(0), values: [-3, 1, 2, 4], statistics: stats, optimiser_step: null },
    comparison: paired ? { source: identity(3), values: [-2, 2, 1, 4], statistics: stats, optimiser_step: null } : null,
    difference: paired ? { operation: "B-A", values: [1, 1, -1, 0] } : null,
  };
}

describe("saved tensor panel", () => {
  it("names each token-table row with its vocabulary piece from the same pinned save", async () => {
    const user = userEvent.setup();
    const pieces = [{ id: 0, text: "a", kind: "piece", bytes_hex: null }, { id: 1, text: " ", kind: "piece", bytes_hex: null }];
    const { fetch } = setup({ primary }, {
      [`POST ${base}/window`]: { body: observed(false) },
      [`POST ${base}/vocabulary`]: { body: { source: identity(0), pieces } },
    });
    await user.click(await screen.findByRole("button", { name: "Show values" }));
    const a = await screen.findByRole("group", { name: /A · saved step 0: 2 by 2/ });
    expect(await within(screen.getByRole("region", { name: "A · saved step 0" })).findByRole("status"))
      .toHaveTextContent("Row 0 (a), column 0 = -3");
    a.focus();
    await user.keyboard("{ArrowDown}{Enter}");
    expect(within(screen.getByRole("region", { name: "A · saved step 0" })).getByRole("status")).toHaveTextContent("Row 1 (␣), column 0 = 2");
    expect(screen.getByText(/Row 1 is the learned vector for token ID 1, the piece “␣”\./)).toBeVisible();
    expect(cellMeaning(observed(false) as never, { row: 0, col: 0 }, [{ id: 0, text: "\ufffd", kind: "unknown", bytes_hex: null }]))
      .toMatch(/^Row 0 is the learned vector for token ID 0, the unknown token, used for anything outside the vocabulary\./);
    await user.click(screen.getByText("Exact window values"));
    const table = await screen.findByRole("table", { name: "Exact window values" });
    expect(within(table).getAllByRole("columnheader").map(header => header.textContent)).toEqual(["Row", "Piece", "Column", "Value"]);
    const vocabulary = fetch.mock.calls.find(([url]) => String(url).endsWith(`${base}/vocabulary`));
    expect(JSON.parse(String(vocabulary?.[1]?.body))).toEqual({
      primary: { run_id: id, step: 0, expected_revision: revision, confirm_private: true } });
  });

  it("keeps the numbers when the vocabulary cannot be read", async () => {
    const user = userEvent.setup();
    setup({ primary }, { [`POST ${base}/window`]: { body: observed(false) } });
    await user.click(await screen.findByRole("button", { name: "Show values" }));
    expect(await within(await screen.findByRole("region", { name: "A · saved step 0" })).findByRole("status"))
      .toHaveTextContent("Row 0, column 0 = -3");
  });

  it("carries an explicit snapshot through the catalogue read", async () => {
    const { fetch } = setup({ primary: { ...primary, format: "snapshot" } }, {
      [`POST ${base}/catalogue`]: { body: { ...catalogue, manifest: { ...catalogue.manifest, format: "snapshot" } } },
    });
    await screen.findByRole("button", { name: "Show values" });
    expect(JSON.parse(String(fetch.mock.calls[0]?.[1]?.body)).primary.format).toBe("snapshot");
  });

  it("waits for a verified selection, then preserves native aliases and the exact original seed", async () => {
    const user = userEvent.setup();
    const { fetch, rerender } = setup(null);
    expect(fetch).not.toHaveBeenCalled();
    expect(screen.getByText("Choose a verified saved model to inspect its tensors.")).toBeVisible();
    rerender(contents({ primary }));
    expect(await screen.findByRole("combobox", { name: "Tensor" })).toBeVisible();
    expect(screen.getByText("Also saved as head.weight")).toBeVisible();
    expect(screen.getByText(/Before the first update|No moment arrays are saved/)).toBeVisible();
    expect(screen.queryByRole("combobox", { name: "Array" })).not.toBeInTheDocument();
    await user.click(screen.getByText("Safe saved metadata"));
    expect(screen.getByText(/4611686018427387903/)).toBeVisible();
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it("uses one paired request and makes identical coordinates and signed values readable by keyboard", async () => {
    const user = userEvent.setup();
    const { fetch } = setup({ primary, comparison }, { [`POST ${base}/window`]: { body: observed(true) } });
    await user.click(await screen.findByRole("button", { name: "Show values" }));
    const a = await screen.findByRole("group", { name: /A · saved step 0: 2 by 2/ });
    a.focus();
    await user.keyboard("{ArrowRight}");
    expect(within(screen.getByRole("region", { name: "A · saved step 0" })).getByRole("status")).toHaveTextContent("Row 0, column 1 = 1");
    await user.keyboard("{Enter}");
    expect(within(screen.getByRole("region", { name: "B · saved step 3" })).getByRole("status")).toHaveTextContent("Row 0, column 1 = 2");
    expect(screen.getByText("Shared signed scale for A and B")).toBeVisible();
    expect(screen.getByText("Signed difference scale for this window")).toBeVisible();
    await user.click(screen.getByText("Exact window values"));
    const table = await screen.findByRole("table", { name: "Exact window values" });
    expect(within(table).getAllByRole("row")).toHaveLength(5);
    await user.click(within(table).getByRole("button", { name: "Select row 1, column 0" }));
    expect(within(screen.getByRole("region", { name: "A · saved step 0" })).getByRole("status")).toHaveTextContent("Row 1, column 0 = 2");
    expect(within(screen.getByRole("region", { name: "B · saved step 3" })).getByRole("status")).toHaveTextContent("Row 1, column 0 = 1");
    expect(screen.getByText(/Row 1 is the learned vector for token ID 1\. Column 0 is one of its 2 features/))
      .toHaveTextContent("The same table is saved as head.weight, so it also scores token ID 1 as a possible next piece.");
    expect(within(table).getByRole("cell", { name: "-3" })).toBeVisible();
    expect(within(table).getAllByRole("columnheader").map(header => header.textContent))
      .toEqual(["Row", "Column", "A", "B", "B − A"]);
    expect(JSON.parse(String(fetch.mock.calls[1]?.[1]?.body))).toMatchObject({
      primary: { run_id: id, step: 0, expected_revision: revision, confirm_private: true },
      comparison: { run_id: id, step: 3, expected_revision: other, confirm_private: true },
      name: tensor.name, row: 0, column: 0, rows: 2, columns: 2, array: "weight",
    });
    // Catalogue, the one paired window, then the piece names for the token-table rows (answered 404 here).
    expect(fetch.mock.calls.map(([url]) => String(url).split("/").at(-1))).toEqual(["catalogue", "window", "vocabulary"]);
  });

  it("aborts a pending window on consent or saved step change and ignores a late response", async () => {
    const user = userEvent.setup();
    let finish!: (res: Response) => void;
    let sent!: AbortSignal;
    const delayed = new Promise<Response>(done => { finish = done; });
    const { rerender } = setup({ primary }, {
      [`POST ${base}/window`]: init => { sent = init?.signal as AbortSignal; return delayed; },
    });
    await user.click(await screen.findByRole("button", { name: "Show values" }));
    expect(screen.getByText(/Reading the saved window/)).toBeVisible();
    rerender(contents({ primary: { ...comparison, confirmPrivate: false } }));
    expect(sent.aborted).toBe(true);
    await act(() => finish(jsonResponse(200, observed(false))));
    expect(screen.queryByRole("group", { name: /A · saved step 0/ })).not.toBeInTheDocument();
    expect(await screen.findByRole("button", { name: "Show values" })).toBeVisible();
  });

  it("recovers stale exports by reopening the exact step and removes old values", async () => {
    const user = userEvent.setup();
    const { onReopen } = setup({ primary }, {
      [`POST ${base}/window`]: { body: observed(false) },
      [`POST ${base}/export`]: { status: 409, body: { error: { code: "checkpoint_changed",
        message: "The saved step changed.", hint: "Reopen it." } } },
    });
    await user.click(await screen.findByRole("button", { name: "Show values" }));
    await screen.findByRole("button", { name: "Download window" });
    expectEveryControlExplained();
    await user.click(await screen.findByRole("button", { name: "Download window" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("The saved step changed.");
    expect(screen.queryByRole("group", { name: /A · saved step 0/ })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Reopen step 0" }));
    expect(onReopen).toHaveBeenCalledWith(0);
  });
});

describe("saved tensor links", () => {
  function open(requestedTensor: string) {
    const fetch = fakeFetch({ [`POST ${base}/catalogue`]: { body: catalogue } });
    render(<MemoryRouter>
      <MicroscopeSelectionContext.Provider value={{ primary, comparison }}>
        <TensorPanel onReopen={vi.fn()} requestedTensor={requestedTensor} />
      </MicroscopeSelectionContext.Provider>
    </MemoryRouter>);
    return fetch;
  }

  it("selects the linked exact tensor and waits for a deliberate value read", async () => {
    const fetch = open("ln_f.weight");
    expect(await screen.findByRole("combobox", { name: "Tensor" })).toHaveValue("ln_f.weight");
    expect(screen.getByRole("button", { name: "Show values" })).toBeEnabled();
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it("identifies a missing linked tensor and preserves the verified pair on the browse link", async () => {
    open("pos_emb.weight");
    expect(await screen.findByRole("heading", { name: "Requested tensor unavailable" })).toBeVisible();
    expect(screen.queryByRole("button", { name: "Show values" })).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Browse saved tensors" })).toHaveAttribute("href", `/microscope?run=${id}&step=0&compare=3&view=tensors`);
  });
});

it("preselects one full native token row and waits for an explicit exact read", async () => {
  const user = userEvent.setup();
  const { fetch, rerender, onReopen } = setup(null, {
    [`POST ${base}/window`]: { body: { ...observed(false),
      window: { row: 1, column: 0, rows: 1, columns: 2 },
      primary: { ...observed(false).primary, values: [2, 4] } } },
  });
  rerender(<MemoryRouter><MicroscopeSelectionContext.Provider value={{ primary }}>
    <TensorPanel onReopen={onReopen} requestedTensor="tok_emb.weight" requestedRow={1} />
  </MicroscopeSelectionContext.Provider></MemoryRouter>);
  expect(await screen.findByRole("spinbutton", { name: "Start row" })).toHaveValue(1);
  expect(fetch).toHaveBeenCalledTimes(1);
  await user.click(screen.getByRole("button", { name: "Show values" }));
  await screen.findByRole("group", { name: /A · saved step 0: 1 by 2/ });
  expect(JSON.parse(String(fetch.mock.calls[1]?.[1]?.body))).toMatchObject({
    primary: { run_id: id, step: 0, expected_revision: revision, confirm_private: true },
    name: "tok_emb.weight", row: 1, column: 0, rows: 1, columns: 2, array: "weight",
  });
});

it("refuses an out-of-range linked token row before any numerical window request", async () => {
  const { fetch, rerender, onReopen } = setup(null);
  rerender(<MemoryRouter><MicroscopeSelectionContext.Provider value={{ primary }}>
    <TensorPanel onReopen={onReopen} requestedTensor="tok_emb.weight" requestedRow={2} />
  </MicroscopeSelectionContext.Provider></MemoryRouter>);
  expect(await screen.findByRole("heading", { name: "Requested tensor row unavailable" })).toBeVisible();
  expect(screen.queryByRole("button", { name: "Show values" })).toBeNull();
  expect(fetch).toHaveBeenCalledTimes(1);
});

it("keeps the chosen tensor coordinates across exact saves without reading unrequested windows", async () => {
  const user = userEvent.setup();
  const draft = { current: undefined as TensorWindowDraft | undefined };
  const fetch = fakeFetch({
    [`POST ${base}/catalogue`]: init => ({ body: { ...catalogue, manifest: { ...catalogue.manifest,
      ...identity(JSON.parse(String(init?.body)).primary.step) } } }),
  });
  const panel = (pair: MicroscopeSelectionPair) => <MemoryRouter>
    <MicroscopeSelectionContext.Provider value={pair}>
      <TensorPanel onReopen={vi.fn()} playbackDraft={draft} />
    </MicroscopeSelectionContext.Provider>
  </MemoryRouter>;
  const { rerender } = render(panel({ primary }));
  const row = await screen.findByRole("spinbutton", { name: "Start row" });
  await user.clear(row);
  await user.type(row, "1");
  const column = screen.getByRole("spinbutton", { name: "Start column" });
  await user.clear(column);
  await user.type(column, "1");

  rerender(panel({ primary: comparison }));
  expect(await screen.findByRole("spinbutton", { name: "Start row" })).toHaveValue(1);
  expect(screen.getByRole("spinbutton", { name: "Start column" })).toHaveValue(1);
  expect(fetch.mock.calls.map(([path]) => path)).toEqual([`${base}/catalogue`, `${base}/catalogue`]);
});

it("restores the matching window and table coordinate only inside their original source and deadline", async () => {
  const user = userEvent.setup();
  const draft = { current: undefined as TensorWindowDraft | undefined };
  const fetch = fakeFetch({
    [`POST ${base}/catalogue`]: { body: catalogue },
    [`POST ${base}/window`]: { body: observed(true) },
  });
  const mount = (compare = true) => <MemoryRouter><MicroscopeSelectionContext.Provider value={{ primary, comparison: compare ? comparison : undefined }}>
    <TensorPanel onReopen={vi.fn()} playbackDraft={draft} />
  </MicroscopeSelectionContext.Provider></MemoryRouter>;
  const view = render(mount());
  await user.click(await screen.findByRole("button", { name: "Show values" }));
  await user.click(await screen.findByText("Exact window values"));
  await user.click(await screen.findByRole("button", { name: "Select row 1, column 0" }));
  view.rerender(<></>);
  view.rerender(mount());
  await screen.findByRole("region", { name: "Difference · B − A" });
  expect(within(screen.getByRole("region", { name: "Difference · B − A" })).getByRole("status")).toHaveTextContent("Row 1, column 0 = -1");
  expect(fetch.mock.calls.filter(([url]) => String(url).endsWith("/window"))).toHaveLength(1);
  const original = draft.current!;
  view.rerender(mount(false));
  await screen.findByRole("button", { name: "Show values" });
  expect(screen.queryByText("Exact window values")).toBeNull();
  view.rerender(<></>);
  draft.current = { ...original, expires: Date.now() - 1 };
  view.rerender(mount());
  await screen.findByRole("button", { name: "Show values" });
  expect(screen.queryByText("Exact window values")).toBeNull();
});

it("discards a finished export when the tensor deadline passed before its timer ran", async () => {
  const user = userEvent.setup();
  fakeFetch({
    [`POST ${base}/catalogue`]: { body: catalogue },
    [`POST ${base}/window`]: { body: observed(false) },
  });
  const draft = { current: undefined as TensorWindowDraft | undefined };
  let finish!: (blob: Blob) => void;
  const exportRead = vi.spyOn(api, "postBlob").mockReturnValue(new Promise(resolve => { finish = resolve; }));
  const link = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
  const createObjectURL = vi.fn(() => "blob:late");
  vi.stubGlobal("URL", Object.assign(class extends URL {}, { createObjectURL, revokeObjectURL: vi.fn() }));
  const now = vi.spyOn(Date, "now");
  try {
    render(<MemoryRouter><MicroscopeSelectionContext.Provider value={{ primary }}>
      <TensorPanel onReopen={vi.fn()} playbackDraft={draft} onDeadline={vi.fn()} />
    </MicroscopeSelectionContext.Provider></MemoryRouter>);
    await user.click(await screen.findByRole("button", { name: "Show values" }));
    await user.click(await screen.findByRole("button", { name: "Download window" }));
    expect(exportRead).toHaveBeenCalledOnce();
    now.mockReturnValue(draft.current!.expires! + 1);
    await act(async () => finish(new Blob(["late private window"])));
    expect(createObjectURL).not.toHaveBeenCalled();
    expect(link).not.toHaveBeenCalled();
    expect(screen.queryByText("Window download started")).toBeNull();
  } finally {
    now.mockRestore();
    exportRead.mockRestore();
    link.mockRestore();
    vi.unstubAllGlobals();
  }
});

describe("selected tensor cell meaning", () => {
  const window = (name: string, array: "weight" | "first_moment" = "weight") => ({
    name, axes: ["row", "column"], array, window: { row: 2, column: 1, rows: 2, columns: 2 },
    tensor: { name, shape: [8, 4], dtype: "float32", elements: 32, payload_bytes: 128, aliases: [], role: "" },
  }) as unknown as Parameters<typeof cellMeaning>[0];
  it("names the row and column of the embedding tables and linear weights from the GPT build", () => {
    expect(cellMeaning(window("pos_emb.weight"), { row: 1, col: 0 })).toBe(
      "Row 3 is the learned vector added at input position 3, counted from 0. Column 1 is one of its 4 features.");
    expect(cellMeaning(window("blocks.0.mlp.fc.weight"), { row: 0, col: 1 })).toMatch(
      /Row 2 makes output value 2; column 2 is the input feature it multiplies\. So output 2 gets this number times input feature 2, added to the products from the other columns and then to the bias\./);
    expect(cellMeaning(window("blocks.0.ln_1.weight"), { row: 0, col: 0 })).toBeUndefined();
    expect(cellMeaning(window("tok_emb.weight", "first_moment"), { row: 0, col: 0 })).toBeUndefined();
  });
});
