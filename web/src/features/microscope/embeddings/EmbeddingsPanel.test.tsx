import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { expect, it, vi } from "vitest";
import { fakeFetch, type Routes } from "../../../test/fakes";
import { MicroscopeSelectionContext, type MicroscopeSelectionPair } from "../selection";
import { EmbeddingsPanel } from "./EmbeddingsPanel";
import { expectEveryControlExplained } from "../../../test/explained";

const runId = "a".repeat(12);
const primary = { runId, step: 0, revision: "b".repeat(64), confirmPrivate: true };
const comparison = { ...primary, step: 2, revision: "c".repeat(64) };
const sources = [
  { run_id: runId, step: 0, revision: primary.revision, format: "checkpoint" },
  { run_id: runId, step: 2, revision: comparison.revision, format: "snapshot" },
] as const;
const ticket = "d".repeat(32);
const spread = { total: 4, shown: 3, fraction: 0.75 };
const receipt = {
  method: "fixed_reference_pca_v1", reference: sources[0], tensor: "tok_emb.weight",
  shape: [3, 3], tokeniser: { id: "e".repeat(12), type: "char", sha256: "f".repeat(64) },
  pieces: [{ id: 0, text: "�", kind: "unknown" }, { id: 1, text: " ", kind: "piece" }, { id: 2, text: "a", kind: "piece" }],
  basis: { mean: [0, 0, 0], axes: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], rank: 3, eigenvalue_threshold: 0, tied_blocks: [] },
  frames: [
    { source: sources[0], coordinates: [[0, 0, 0], [1, 2, 3], [-1, 0, 0]], spread_2d: spread, spread_3d: spread },
    { source: sources[1], coordinates: [[0, 0, 0], [4, 5, 6], [-1, 0, 0]], spread_2d: spread, spread_3d: spread },
  ],
  radius_2d: 7, radius_3d: 10,
};
const tokenFrames = sources.map((source, index) => ({
  source, row: index === 0 ? [1, 2, 3] : [4, 5, 6], norm: 4, cosine_defined: true,
  vocabulary: 3, candidates: 2, scored: 2, undefined: 0, returned: 1, neighbours: [{ token_id: 2, cosine: 0 }],
}));
const route = (operation: string) => `POST /api/model-projections/${operation}`;

function setup(overrides: Routes = {}) {
  const fetch = fakeFetch({
    [route("start")]: { status: 202, body: { ticket, phase: "queued" } },
    [route("status")]: { body: { ticket, phase: "ready", expires_in_ms: 120_000, receipt } },
    [route("verify")]: { body: { sources, expires_in_ms: 119_000 } },
    [route("token")]: init => {
      const request = JSON.parse(String(init?.body));
      return { body: { tensor: "tok_emb.weight", token_id: request.token_id,
        frames: request.steps.map((step: number) => tokenFrames.find(frame => frame.source.step === step)) } };
    },
    [route("cancel")]: { body: { ticket, phase: "cancelled" } },
    ...overrides,
  });
  const onPrivateRefusal = vi.fn();
  const openTensorRow = vi.fn();
  const onFrames = vi.fn();
  const pause = vi.fn();
  const availableSteps = [{ step: 0, label: "Before training — saved step 0" }, { step: 2, label: "Saved step 2" }];
  const view = (selection: MicroscopeSelectionPair | null, choices = availableSteps, checking = false) => <MemoryRouter>
    <MicroscopeSelectionContext.Provider value={selection}>
    <EmbeddingsPanel availableSteps={choices} onPrivateRefusal={onPrivateRefusal} openTensorRow={openTensorRow}
      workspace={{ visit: Symbol(), checking, invalid: false, onFrames, pause }} />
    </MicroscopeSelectionContext.Provider>
  </MemoryRouter>;
  const rendered = render(view({ primary, comparison }));
  return { ...rendered, fetch, onPrivateRefusal, openTensorRow,
    replace: (selection: MicroscopeSelectionPair | null, checking = false) =>
      rendered.rerender(view(selection, availableSteps, checking)),
    replaceSteps: (steps: typeof availableSteps) => rendered.rerender(view({ primary, comparison }, steps)), availableSteps };
}

it("analyses explicitly, shows raw saved coordinates and opens the exact native rows", async () => {
  const user = userEvent.setup();
  const { fetch, openTensorRow, replace } = setup();
  expect(fetch).not.toHaveBeenCalled();
  expectEveryControlExplained();
  await user.click(screen.getByRole("button", { name: "Analyse saved embeddings" }));
  await screen.findByText("Reference revision", { exact: true, selector: "dt" });
  const request = JSON.parse(String(fetch.mock.calls[0]?.[1]?.body));
  expect(request.sources).toEqual([
    { run_id: runId, step: 0, expected_revision: primary.revision, confirm_private: true },
    { run_id: runId, step: 2, expected_revision: comparison.revision, confirm_private: true },
  ]);
  expect(screen.getByText(/Each dot is one token: its row of 3 learned numbers, flattened onto the two directions/)).toBeVisible();
  expect(screen.getByText(/These directions keep 75% of this save’s spread around its own average/)).toBeVisible();
  const map = screen.getAllByRole("img", { name: /2D map/ })[0]!;
  expect([...map.querySelectorAll(".embedding-plot__label")].map(label => label.textContent)).toEqual(["Unknown", "␣", "a"]);
  expectEveryControlExplained();
  await user.type(screen.getByRole("searchbox", { name: "Find a token" }), "ID 1");
  await user.click(screen.getByRole("button", { name: "Select token ID 1, ␣" }));
  await screen.findByRole("heading", { name: "Saved row for ID 1" });
  await user.click(screen.getByRole("button", { name: "Open saved tensor row 1 at step 2" }));
  await waitFor(() => expect(openTensorRow).toHaveBeenCalledWith(sources[1], 1));
  expect(screen.getByText(/perpendicular numerical directions/)).toBeVisible();
  await user.click(screen.getByRole("button", { name: "Add selected token to group 1" }));
  expect(screen.getByRole("button", { name: "Remove ID 1 from group 1" })).toBeVisible();
  await user.click(screen.getByRole("button", { name: "Show raw coordinates" }));
  const table = await screen.findByRole("table", { name: "Raw projected coordinates" });
  expect(within(table).getByRole("row", { name: /ID 1.*1.*2/ })).toBeVisible();
  replace({ primary: comparison, comparison: primary });
  await screen.findByText("Active frame: Saved step 2");
  expect(within(table).getByRole("row", { name: /ID 1.*4.*5/ })).toBeVisible();
  expect(screen.getByRole("button", { name: "Remove ID 1 from group 1" })).toBeVisible();
  expect(fetch.mock.calls.map(([path]) => path)).toEqual([
    "/api/model-projections/start", "/api/model-projections/status", "/api/model-projections/token",
    "/api/model-projections/verify", "/api/model-projections/verify", "/api/model-projections/verify",
  ]);
});

it("keeps the last map of public saves in the page when the lab's analysis expires, and drops a private one", async () => {
  const user = userEvent.setup();
  const { replace, fetch } = setup({ [route("status")]: { body: { ticket, phase: "ready", expires_in_ms: 50, receipt } } });
  replace({ primary: { ...primary, confirmPrivate: false }, comparison: { ...comparison, confirmPrivate: false } });
  await user.click(screen.getByRole("button", { name: "Analyse saved embeddings" }));
  await screen.findByRole("searchbox", { name: "Find a token" });
  expect(await screen.findByText(/The lab keeps a finished analysis for two minutes/)).toHaveTextContent(
    "The map below is the last one read, kept in this page only");
  await waitFor(() => expect(fetch.mock.calls.map(([path]) => path)).toContain("/api/model-projections/cancel"));
  expect(screen.getAllByRole("img", { name: /2D map/ }).length).toBeGreaterThan(0);
  expect(screen.queryByRole("searchbox", { name: "Find a token" })).not.toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Analyse saved embeddings" })).toBeEnabled();
  expectEveryControlExplained();
  replace({ primary, comparison });
  await user.click(screen.getByRole("button", { name: "Analyse saved embeddings" }));
  expect(await screen.findByText(/read from a private model, so it is not kept/)).toBeInTheDocument();
  expect(screen.queryAllByRole("img", { name: /2D map/ })).toHaveLength(0);
});

it("rotates the 3D camera by key, resets the exact camera and returns dialog focus", async () => {
  const user = userEvent.setup();
  const { container } = setup();
  await user.click(screen.getByRole("button", { name: "Analyse saved embeddings" }));
  await screen.findByRole("button", { name: "3D" });
  await user.click(screen.getByRole("button", { name: "3D" }));
  const graph = await screen.findByRole("img", { name: "3D map, Before training — saved step 0" });
  const marker = () => graph.querySelector("[data-token-id='1']")?.getAttribute("transform");
  const initial = marker();
  graph.focus();
  fireEvent.keyDown(graph, { key: "ArrowLeft" });
  expect(marker()).not.toBe(initial);
  fireEvent.keyDown(graph, { key: "Home" });
  expect(marker()).toBe(initial);

  const opener = screen.getByRole("button", { name: "Expand embedding map" });
  const dialog = container.querySelector("dialog")!;
  Object.assign(dialog, {
    showModal() { dialog.open = true; },
    close() { dialog.open = false; dialog.dispatchEvent(new Event("close")); },
  });
  await user.click(opener);
  await screen.findByRole("dialog", { name: "Expanded embedding map" });
  await act(() => dialog.close());
  expect(opener).toHaveFocus();
});

it("drops all evidence when a cached frame loses private authorisation", async () => {
  const user = userEvent.setup();
  const { onPrivateRefusal } = setup({
    [route("verify")]: { status: 403, body: { error: { code: "private_training_data", message: "Private consent is required." } } },
  });
  await user.click(screen.getByRole("button", { name: "Analyse saved embeddings" }));
  await screen.findByRole("button", { name: "3D" });
  await user.click(screen.getByRole("button", { name: "3D" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("Private consent is required.");
  expect(screen.queryAllByRole("img")).toHaveLength(0);
  expect(onPrivateRefusal).toHaveBeenCalledWith(true);
});

it("permanently discards cached coordinates when a chosen frame leaves the saved catalogue", async () => {
  const user = userEvent.setup();
  const { fetch, replaceSteps, availableSteps } = setup();
  await user.click(screen.getByRole("button", { name: "Analyse saved embeddings" }));
  await screen.findByRole("img", { name: "2D map, Before training — saved step 0" });
  replaceSteps(availableSteps.slice(0, 1));
  expect(screen.queryAllByRole("img")).toHaveLength(0);
  replaceSteps(availableSteps);
  expect(screen.queryAllByRole("img")).toHaveLength(0);
  expect(fetch.mock.calls.at(-1)?.[0]).toBe("/api/model-projections/cancel");
});

it("waits for a cohort check when the shared saved step changes", async () => {
  const user = userEvent.setup();
  const result = held<{ body: { sources: typeof sources; expires_in_ms: number } }>();
  const { fetch, replace } = setup({ [route("verify")]: () => result.result });
  await user.click(screen.getByRole("button", { name: "Analyse saved embeddings" }));
  await screen.findByText("Active frame: Before training — saved step 0");
  replace({ primary: comparison, comparison: primary });
  expect(screen.queryAllByRole("img")).toHaveLength(0);
  expect(screen.getByText(/Checking the selected embedding frame/)).toBeVisible();
  await act(async () => { result.finish({ body: { sources, expires_in_ms: 119_000 } }); });
  expect(await screen.findByText("Active frame: Saved step 2")).toBeVisible();
  expect(fetch.mock.calls.map(([path]) => path)).toEqual([
    "/api/model-projections/start", "/api/model-projections/status", "/api/model-projections/verify",
  ]);
});

function held<T>() {
  let finish!: (value: T) => void;
  const result = new Promise<T>(resolve => { finish = resolve; });
  return { result, finish };
}

it("waits for checked claims before showing a new coordinate page, filter, or off-plot point", async () => {
  const user = userEvent.setup();
  const pieces = Array.from({ length: 1024 }, (_, id) => ({ id, text: `Token ${id}`, kind: "piece" }));
  const larger = { ...receipt, shape: [pieces.length, 3], pieces,
    frames: receipt.frames.map((frame, step) => ({
      ...frame, coordinates: pieces.map(piece => [piece.id, step, 0]),
    })), radius_2d: 1024, radius_3d: 1024 };
  const checked = { body: { sources, expires_in_ms: 119_000 } };
  const pageCheck = held<typeof checked>();
  const filterCheck = held<typeof checked>();
  const token = { body: { tensor: "tok_emb.weight", token_id: 1,
    frames: tokenFrames.map(frame => ({ ...frame, vocabulary: pieces.length })) } };
  const pointCheck = held<typeof token>();
  let checks = 0;
  const { fetch } = setup({
    [route("status")]: { body: { ticket, phase: "ready", expires_in_ms: 120_000, receipt: larger } },
    [route("verify")]: () => [checked, pageCheck.result, filterCheck.result][checks++]!,
    [route("token")]: () => pointCheck.result,
  });
  await user.click(screen.getByRole("button", { name: "Analyse saved embeddings" }));
  await user.click(await screen.findByRole("button", { name: "Show raw coordinates" }));
  const data = await screen.findByRole("table", { name: "Raw projected coordinates" });
  await user.click(screen.getByRole("button", { name: "Next rows" }));
  expect(within(data).queryByText("ID 12", { exact: true })).toBeNull();
  expect(screen.getByRole("button", { name: "Next rows" })).toBeDisabled();
  await act(async () => { pageCheck.finish(checked); });
  expect(await within(data).findByText("ID 12", { exact: true })).toBeVisible();

  await user.type(screen.getByRole("searchbox", { name: "Find a token" }), "ID 1");
  expect(screen.queryByRole("table", { name: "Raw projected coordinates" })).toBeNull();
  expect(checks).toBe(2);
  await user.click(screen.getByRole("button", { name: "Show raw coordinates" }));
  expect(screen.queryByRole("table", { name: "Raw projected coordinates" })).toBeNull();
  await act(async () => { filterCheck.finish(checked); });
  expect(await screen.findByRole("table", { name: "Raw projected coordinates" })).toBeVisible();

  const graph = screen.getByRole("img", { name: "2D map, Before training — saved step 0" });
  expect(graph.querySelector('[data-token-id="1"]')).toBeNull();
  await user.click(screen.getByRole("button", { name: "Select token ID 1, Token␣1" }));
  expect(graph.querySelector('[data-token-id="1"]')).toBeNull();
  expect(screen.queryByRole("heading", { name: "Saved row for ID 1" })).toBeNull();
  expect(fetch.mock.calls.at(-1)?.[0]).toBe("/api/model-projections/token");
  await act(async () => { pointCheck.finish(token); });
  expect(graph.querySelector('[data-token-id="1"]')).toBeVisible();
  expect(await screen.findByRole("heading", { name: "Saved row for ID 1" })).toBeVisible();
});

it("checks the cohort before revealing cached calculation metadata or native values", async () => {
  const user = userEvent.setup();
  const verified = { body: { sources, expires_in_ms: 119_000 } };
  const method = held<typeof verified>();
  const raw = held<typeof verified>();
  let calls = 0;
  setup({ [route("verify")]: () => [method.result, raw.result][calls++]! });
  await user.click(screen.getByRole("button", { name: "Analyse saved embeddings" }));
  await user.click(await screen.findByText("How the map was calculated"));
  expect(screen.queryByText(/Reference rank 3/)).not.toBeInTheDocument();
  await act(async () => { method.finish(verified); });
  expect(await screen.findByText(/Reference rank 3/)).toBeVisible();

  await user.click(screen.getByRole("button", { name: "Select token ID 1, ␣" }));
  await user.click((await screen.findAllByRole("button", { name: "Show all 3 saved values" }))[0]!);
  expect(screen.queryByRole("table", { name: "Native row at step 0" })).toBeNull();
  await act(async () => { raw.finish(verified); });
  expect(await screen.findByRole("table", { name: "Native row at step 0" })).toBeVisible();
});

it("keeps retry disabled until a cancelled native read actually releases its slot", async () => {
  const user = userEvent.setup();
  const stopped = { body: { ticket, phase: "cancelled" } };
  const settling = held<typeof stopped>();
  let cancels = 0;
  const { fetch } = setup({
    [route("status")]: { body: { ticket, phase: "reading", ordinal: 1, total: 2 } },
    [route("cancel")]: () => ++cancels === 1 ? { body: { ticket, phase: "cancelling" } } : settling.result,
  });
  const analyse = screen.getByRole("button", { name: "Analyse saved embeddings" });
  await user.click(analyse);
  await screen.findByText(/Reading saved frame 1 of 2/);
  await user.click(screen.getByRole("button", { name: "Cancel analysis" }));
  expect(await screen.findByText(/Cancelling saved embedding analysis/)).toBeVisible();
  expect(analyse).toBeDisabled();
  await waitFor(() => expect(cancels).toBe(2));
  expect(analyse).toBeDisabled();
  expect(fetch.mock.calls.filter(([path]) => String(path).endsWith("/start"))).toHaveLength(1);
  await act(async () => { settling.finish(stopped); });
  expect(await screen.findByText("The analysis was cancelled.")).toBeVisible();
  expect(analyse).toBeEnabled();
});

it("allows a new analysis after a held start is refused while cancelling", async () => {
  const user = userEvent.setup();
  const busy = { status: 409, body: { error: { code: "projection_busy", message: "A saved embedding analysis is still working." } } };
  const first = held<typeof busy>();
  const accepted = { status: 202, body: { ticket, phase: "queued" } };
  let starts = 0;
  const { fetch } = setup({ [route("start")]: () => ++starts === 1 ? first.result : accepted });
  const analyse = screen.getByRole("button", { name: "Analyse saved embeddings" });
  await user.click(analyse);
  await user.click(screen.getByRole("button", { name: "Cancel analysis" }));
  expect(analyse).toBeDisabled();
  await act(async () => { first.finish(busy); });
  expect(await screen.findByRole("alert")).toHaveTextContent(busy.body.error.message);
  expect(analyse).toBeEnabled();
  expect(screen.queryByText("The analysis was cancelled.")).not.toBeInTheDocument();
  expect(fetch.mock.calls.map(([path]) => path)).toEqual(["/api/model-projections/start"]);

  await user.click(analyse);
  expect(await screen.findByRole("img", { name: "2D map, Before training — saved step 0" })).toBeVisible();
  expect(fetch.mock.calls.map(([path]) => path)).toEqual([
    "/api/model-projections/start", "/api/model-projections/start", "/api/model-projections/status",
  ]);
});

it("allows a fresh admission check when a cancelled start's network outcome is unknown", async () => {
  const user = userEvent.setup();
  const failure = held<void>();
  const accepted = { status: 202, body: { ticket, phase: "queued" } };
  let starts = 0;
  const { fetch } = setup({
    [route("start")]: () => ++starts === 1 ? failure.result.then(() => { throw new TypeError("connection lost"); }) : accepted,
  });
  const analyse = screen.getByRole("button", { name: "Analyse saved embeddings" });
  await user.click(analyse);
  await user.click(screen.getByRole("button", { name: "Cancel analysis" }));
  await act(async () => { failure.finish(); });
  const alert = await screen.findByRole("alert");
  expect(alert).toHaveTextContent("The lab did not confirm whether the analysis started.");
  expect(alert).toHaveTextContent("The lab will check whether it can start another.");
  expect(analyse).toBeEnabled();
  expect(screen.queryByText("The analysis was cancelled.")).not.toBeInTheDocument();
  expect(fetch.mock.calls.map(([path]) => path)).toEqual(["/api/model-projections/start"]);

  await user.click(analyse);
  expect(await screen.findByRole("img", { name: "2D map, Before training — saved step 0" })).toBeVisible();
  expect(starts).toBe(2);
});

it("cancels a late accepted ticket and retries a refused cancellation with that same ticket", async () => {
  const user = userEvent.setup();
  const accepted = { status: 202, body: { ticket, phase: "queued" } };
  const first = held<typeof accepted>();
  let cancels = 0;
  const { fetch } = setup({
    [route("start")]: () => first.result,
    [route("cancel")]: () => ++cancels === 1
      ? { status: 503, body: { error: { code: "server_error", message: "Temporarily unavailable." } } }
      : { body: { ticket, phase: "cancelled" } },
  });
  const analyse = screen.getByRole("button", { name: "Analyse saved embeddings" });
  await user.click(analyse);
  await user.click(screen.getByRole("button", { name: "Cancel analysis" }));
  expect(fetch.mock.calls.map(([path]) => path)).toEqual(["/api/model-projections/start"]);
  await act(async () => { first.finish(accepted); });
  expect(await screen.findByRole("alert")).toHaveTextContent("The lab has not confirmed that the analysis stopped.");
  expect(analyse).toBeDisabled();
  await user.click(screen.getByRole("button", { name: "Try again" }));
  expect(await screen.findByText("The analysis was cancelled.")).toBeVisible();
  expect(analyse).toBeEnabled();
  expect(fetch.mock.calls.map(([path]) => path)).toEqual([
    "/api/model-projections/start", "/api/model-projections/cancel", "/api/model-projections/cancel",
  ]);
  expect(fetch.mock.calls.slice(1).map(([, init]) => JSON.parse(String(init?.body)))).toEqual([{ ticket }, { ticket }]);
});

it("rechecks the whole cohort when Back returns to an earlier verified entry", async () => {
  const user = userEvent.setup();
  const first = held<{ body: { sources: typeof sources; expires_in_ms: number } }>();
  const repeated = held<{ body: { sources: typeof sources; expires_in_ms: number } }>();
  let checks = 0;
  const { replace } = setup({ [route("verify")]: () => (++checks === 1 ? first : repeated).result });
  await user.click(screen.getByRole("button", { name: "Analyse saved embeddings" }));
  await screen.findByText("Active frame: Before training — saved step 0");
  replace({ primary: comparison, comparison: primary });
  await waitFor(() => expect(checks).toBe(1));

  replace({ primary, comparison });
  expect(screen.queryAllByRole("img")).toHaveLength(0);
  await act(async () => { first.finish({ body: { sources, expires_in_ms: 119_000 } }); });
  await waitFor(() => expect(checks).toBe(2));
  expect(screen.queryAllByRole("img")).toHaveLength(0);
  await act(async () => { repeated.finish({ body: { sources, expires_in_ms: 119_000 } }); });
  expect(await screen.findByRole("img", { name: "2D map, Before training — saved step 0" })).toBeVisible();
});

it("requires a new cohort claim on Back even if the abandoned entry never started checking", async () => {
  const user = userEvent.setup();
  const verification = held<{ body: { sources: typeof sources; expires_in_ms: number } }>();
  const { replace, fetch } = setup({ [route("verify")]: () => verification.result });
  await user.click(screen.getByRole("button", { name: "Analyse saved embeddings" }));
  await screen.findByText("Active frame: Before training — saved step 0");
  replace({ primary: comparison, comparison: primary }, true);
  expect(fetch.mock.calls.filter(([path]) => String(path).endsWith("/verify"))).toHaveLength(0);

  replace({ primary, comparison });
  expect(screen.queryAllByRole("img")).toHaveLength(0);
  expect(fetch.mock.calls.filter(([path]) => String(path).endsWith("/verify"))).toHaveLength(1);
  await act(async () => { verification.finish({ body: { sources, expires_in_ms: 119_000 } }); });
  expect(await screen.findByRole("img", { name: "2D map, Before training — saved step 0" })).toBeVisible();
});
