import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { expect, it } from "vitest";
import { fakeFetch, type Routes as Replies } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { KnowledgeScreen } from "./KnowledgeScreen";
import { catalogue, comparison, datasetId, digest, ids, job, model, preview, search, snapshot } from "./testEvidence";

const base = "/api/knowledge";
const saved = (collection: string, id: string) => base + "/" + collection + "/" + id;
const button = (name: string | RegExp) => screen.getByRole("button", { name });
const requestBody = (init?: RequestInit) => JSON.parse(String(init?.body));

function mount(replies: Replies = {}, path = "/knowledge") {
  const net = fakeFetch({
    [base + "?limit=20"]: { body: catalogue },
    [saved("snapshots", ids.snapshot)]: { body: snapshot },
    [saved("searches", ids.search)]: { body: search },
    [saved("comparisons", ids.comparison)]: { body: comparison },
    "/api/datasets": { body: [{ id: datasetId, name: "Falcon notes", status: "ready", private: false }] },
    "/api/runs?read_only=true": { body: [
      { id: model.run_id, kind: "gpt", step: 2, checkpoints: [0, 2], config: { name: "Tiny" }, status: "finished" },
      { id: "b".repeat(12), kind: "embedding", step: 2, checkpoints: [2], config: {}, status: "finished" },
    ] },
    ...replies,
  });
  renderWithApp(<Routes><Route path="/knowledge/*" element={<KnowledgeScreen />} /></Routes>, { path });
  return net;
}

it("previews and saves a snapshot, retrieves the same question, pins a saved step and runs the exact reviewed input", async () => {
  const user = userEvent.setup();
  const net = mount({
    ["POST " + base + "/preview"]: { body: snapshot },
    ["POST " + base + "/prepare"]: { body: job("prepare", "complete", ids.snapshot) },
    ["POST " + base + "/search"]: { body: job("search", "complete", ids.search) },
    ["POST " + base + "/models/pin"]: { body: { ...model, revision: digest, architecture: { block_size: 512 } } },
    ["POST " + base + "/prompt-preview"]: { body: preview },
    ["POST " + base + "/compare"]: { body: job("compare", "complete", ids.comparison) },
  });
  expect(await screen.findByRole("link", { name: /Import documents/ })).toHaveAttribute("href", "/datasets");
  await user.selectOptions(await screen.findByLabelText("Ready dataset"), datasetId);
  await user.click(button("Preview document snapshot"));
  expect(await screen.findByText(/1 prepared record/)).toBeVisible();
  await user.click(button("Save document snapshot"));

  await user.click(await screen.findByRole("button", { name: /Find passages stage/ }));
  await user.type(screen.getByLabelText("Question"), search.question);
  await user.click(button("Find passages"));
  expect(within(await screen.findByRole("region", { name: "Search only" })).getByText("Falcon 🪶 uses three servers.")).toBeVisible();
  await user.click(button(/Build model input stage/));
  await user.selectOptions(await screen.findByLabelText("Answer model run"), model.run_id);
  await user.selectOptions(screen.getByLabelText("Answer model saved step"), "0");
  await user.click(button("Pin answer model"));
  await user.click(await screen.findByRole("button", { name: "Preview model input" }));
  expect(await screen.findByText(/Exact model input/)).toBeVisible();
  await user.click(button("Compare answers"));

  const result = await screen.findByRole("region", { name: "Answer comparison" });
  expect(within(result).getByText("Three servers [1].")).toBeVisible();
  await user.click(within(result).getByRole("button", { name: "Read passage [1]" }));
  expect(within(result).getByLabelText("Source passage 1")).toHaveTextContent("Falcon 🪶 uses three servers.");
  const posts = net.mock.calls.filter(([, init]) => init?.method === "POST");
  expect(posts.map(([url]) => String(url))).toEqual(["/preview", "/prepare", "/search", "/models/pin", "/prompt-preview", "/compare"].map(suffix => base + suffix));
  expect(requestBody(posts[1]?.[1])).toMatchObject({ expected_digest: snapshot.digest });
  expect(requestBody(posts[3]?.[1])).toMatchObject({ kind: "native", step: 0 });
  expect(requestBody(posts[5]?.[1])).toEqual({ ...requestBody(posts[4]?.[1]), expected_prompt_digest: preview.digest });
});

it("opens history read-only and retains the search after an experimental question changes", async () => {
  const user = userEvent.setup();
  const net = mount({}, "/knowledge/comparisons/" + ids.comparison);
  expect(await screen.findByRole("region", { name: "Answer comparison" })).toHaveTextContent("Three servers [1].");
  await user.click(button(/Find passages stage/));
  const question = await screen.findByLabelText("Question");
  expect(question).toHaveValue(search.question);
  await user.type(question, " again");
  expect(await screen.findByText(/This search is from an earlier setup/)).toBeVisible();
  await user.click(button(/Build model input stage/));
  expect(button("Preview model input")).toBeDisabled();
  await user.click(button(/Answer and check stage/));
  expect(screen.getByRole("region", { name: "Answer comparison" })).toHaveTextContent("Three servers [1].");
  expect(net.mock.calls.every(([, init]) => init?.method === "GET")).toBe(true);
});

it.each(["model", "budget", "passages"])("labels the original answer when %s changes", async change => {
  const user = userEvent.setup();
  mount({ ["POST " + base + "/models/pin"]: { body: { ...model, step: 2, revision: digest, architecture: { block_size: 512 } } } },
    "/knowledge/comparisons/" + ids.comparison);
  await screen.findByRole("region", { name: "Answer comparison" });
  if (change === "passages") {
    await user.click(button(/Find passages stage/));
    await user.click(await screen.findByRole("checkbox", { name: /Include/ }));
  } else {
    await user.click(button(/Build model input stage/));
    if (change === "model") {
      await user.selectOptions(await screen.findByLabelText("Answer model saved step"), "2");
      await user.click(button("Pin answer model"));
      await screen.findByText(/Pinned GPT run.*step 2/);
    } else {
      await user.clear(screen.getByLabelText("New token budget"));
      await user.type(screen.getByLabelText("New token budget"), "4");
    }
  }
  await user.click(button(/Answer and check stage/));
  expect(screen.getByText(/This saved answer keeps its original inputs/)).toBeVisible();
  expect(screen.getByRole("region", { name: "Answer comparison" })).toHaveTextContent("Three servers [1].");
});

it.each([false, true])("a late encoder pin preserves the current question and search method (switch=%s)", async switchMethod => {
  const user = userEvent.setup();
  let finish!: (value: { body: unknown }) => void;
  const pending = new Promise<{ body: unknown }>(resolve => { finish = resolve; });
  mount({ ["POST " + base + "/models/pin"]: () => pending }, "/knowledge/searches/" + ids.search);
  await user.selectOptions(await screen.findByLabelText("Search method"), "scratch_encoder");
  await user.selectOptions(await screen.findByLabelText("Search encoder run"), "b".repeat(12));
  await user.click(button("Pin search encoder"));
  await screen.findByText(/Checking the saved search encoder/);
  await user.type(screen.getByLabelText("Question"), " changed");
  if (switchMethod) await user.selectOptions(screen.getByLabelText("Search method"), "bm25");
  await act(async () => { finish({ body: { run_id: "b".repeat(12), step: 2, revision: digest, context: 64, dimensions: 32, private: false } }); });
  expect(screen.getByLabelText("Question")).toHaveValue(search.question + " changed");
  expect(screen.getByLabelText("Search method")).toHaveValue(switchMethod ? "bm25" : "scratch_encoder");
  if (switchMethod) expect(screen.getByLabelText("Current experiment setup")).toHaveTextContent("Word search (BM25)");
});

it("stops an active comparison and reopens its saved partial result without polling a terminal job", async () => {
  const user = userEvent.setup();
  const workPath = saved("work", ids.work);
  const net = mount({
    [workPath]: { body: job("compare", "running", null) },
    ["DELETE " + workPath]: { body: job("compare", "cancelled", ids.comparison) },
    [saved("comparisons", ids.comparison)]: { body: { ...comparison, state: "cancelled" } },
  }, "/knowledge/work/" + ids.work);
  await user.click(await screen.findByRole("button", { name: "Stop" }));
  await user.click(await screen.findByRole("link", { name: "Open saved attempt" }));
  expect(await screen.findByRole("region", { name: "Answer comparison" })).toHaveTextContent("Cancelled");
  await waitFor(() => expect(net.mock.calls.filter(([url]) => url === workPath).map(([, init]) => init?.method)).toEqual(["GET", "DELETE"]));
});

it("uses saved PCA points to select a real negative-ranked passage and reveal its matching cosine evidence", async () => {
  const user = userEvent.setup();
  const other = "1".repeat(32);
  const selected = search.candidates[0]!;
  const encoding = { encoded_prefix: "How", token_ids: [2, 3, 4], unknown_positions: [2], original_count: 7,
    omitted_count: 4, pooled_norm: 1, coordinates: [1, ...Array(31).fill(0)], invalid_reason: null };
  const net = mount({
    [saved("searches", ids.search)]: { body: { ...search,
      retrieval: { kind: "scratch_encoder", run_id: "b".repeat(12), step: 2, revision: digest, context: 64, dimensions: 32, private: false },
      encoded_query: encoding,
      candidates: [selected, { chunk_id: other, rank: 2, score: -0.8, reason: null, bm25: null,
        dense: { encoding: { ...encoding, coordinates: [-0.8, ...Array(31).fill(0)] }, dot_product: -0.8,
          query_norm: 1, chunk_norm: 1, coordinate_products: [-0.8, ...Array(31).fill(0)] } }],
      projection: { method: "pca", dimensions: 2, source_dimensions: 32, fit: "valid_passages", valid_passage_count: 3,
        explained_variance_ratio: [0.85, 0.1], points: [{ chunk_id: ids.chunk, x: 1.2, y: -0.1 }, { chunk_id: other, x: -1.2, y: 0.2 }],
        query: { x: 0.6, y: 0.85 }, unavailable_reason: null, query_unavailable_reason: null },
    } },
    [saved("snapshots", ids.snapshot)]: { body: { ...snapshot, chunks: [
      snapshot.chunks[0], { ...snapshot.chunks[0], id: other, text: "Other passage" },
    ] } },
  }, "/knowledge/searches/" + ids.search);
  const point = await screen.findByRole("button", { name: "Passage at rank 2 on the map" });
  point.focus();
  await user.keyboard("{Enter}");
  expect(point).toHaveAttribute("aria-pressed", "true");
  expect(button("Inspect rank 2")).toHaveAttribute("aria-pressed", "true");
  await user.click(button("Technical"));
  expect(await screen.findByRole("table", { name: "Saved vector coordinates" })).toBeVisible();
  expect(await screen.findByText(/Dot product -0.8.+cosine -0.8/)).toBeVisible();
  expect(net.mock.calls.every(([, init]) => init?.method === "GET")).toBe(true);
});

it("keeps a no-match search and requires choosing model-only deliberately", async () => {
  const user = userEvent.setup();
  const noMatch = { ...search, no_match_reason: "no_matching_terms", selected_chunk_ids: [],
    candidates: [{ ...search.candidates[0], rank: null, score: 0, reason: "no_matching_terms" }] };
  const net = mount({
    [saved("searches", ids.search)]: { body: noMatch },
    ["POST " + base + "/models/pin"]: { body: { ...model, revision: digest, architecture: { block_size: 512 } } },
    ["POST " + base + "/prompt-preview"]: { body: { ...preview, mode: "model_only" } },
  }, "/knowledge/searches/" + ids.search);
  expect(await screen.findByText("No ranked passages")).toBeVisible();
  await user.click(button(/Build model input stage/));
  await user.selectOptions(await screen.findByLabelText("Answer model run"), model.run_id);
  await user.click(button("Pin answer model"));
  await screen.findByText(/Pinned GPT run/);
  expect(button("Preview model input")).toBeDisabled();
  await user.selectOptions(screen.getByLabelText("Answer experiment"), "model_only");
  await user.click(button("Preview model input"));
  await screen.findByRole("region", { name: "Reviewed model input" });
  const call = net.mock.calls.find(([url]) => url === base + "/prompt-preview");
  expect(requestBody(call?.[1])).toMatchObject({ mode: "model_only", selected_chunk_ids: [] });
});

it("connects to local Ollama only when asked and clears a checked preview when settings change", async () => {
  const user = userEvent.setup();
  const ollama = { kind: "ollama", model: "qwen:test", digest };
  const net = mount({
    ["POST " + base + "/ollama/connect"]: { body: { version: "0.24.0", endpoint: "http://127.0.0.1:11434",
      local_only_attested: true, listing_truncated: false, models: [{ ...ollama, architecture: "qwen", context_length: 2048 }] } },
    ["POST " + base + "/prompt-preview"]: { body: { ...preview, model: ollama } },
  }, "/knowledge/searches/" + ids.search);
  await screen.findByRole("region", { name: "Search only" });
  await user.click(button(/Build model input stage/));
  await user.selectOptions(screen.getByLabelText("Answer provider"), "ollama");
  expect(net.mock.calls.every(([, init]) => init?.method === "GET")).toBe(true);
  await user.click(button("Connect to local Ollama"));
  await user.selectOptions(await screen.findByLabelText("Installed Ollama model"), ollama.model);
  expect(button("Preview model input")).toBeDisabled();
  await user.click(screen.getByLabelText(/I agree to send/));
  await user.click(button("Preview model input"));
  await screen.findByRole("region", { name: "Reviewed model input" });
  expect(button("Compare answers")).toBeEnabled();
  await user.type(screen.getByLabelText("New token budget"), "2");
  expect(button("Compare answers")).toBeDisabled();
  expect(net.mock.calls.filter(([, init]) => init?.method === "POST").map(([url]) => url)).toEqual([
    base + "/ollama/connect", base + "/prompt-preview",
  ]);
});

it("pages history and compares two original attempts without sending model requests", async () => {
  const user = userEvent.setup();
  const otherId = "1".repeat(32);
  const summary = { id: ids.comparison, digest, private: true, state: "complete", model_kind: "native", bytes: 20 };
  const net = mount({
    [base + "?limit=20"]: { body: { ...catalogue, comparisons: { items: [summary], next: ids.comparison } } },
    [base + "?limit=20&comparison_after=" + ids.comparison]: {
      body: { ...catalogue, comparisons: { items: [{ ...summary, id: otherId }], next: null } },
    },
    [saved("comparisons", otherId)]: { body: { ...comparison, id: otherId,
      preview: { ...preview, model: { ...model, step: 2 } }, arms: [{ ...comparison.arms[0], output: "Two servers." }] } },
  });
  await user.click(await screen.findByText("Saved evidence and model comparisons"));
  await user.click(await screen.findByRole("checkbox", { name: "Compare attempt cccccccc" }));
  await user.click(button("Next answer attempts"));
  await user.click(await screen.findByRole("checkbox", { name: "Compare attempt 11111111" }));
  await user.click(button("Compare two saved attempts"));
  const pair = await screen.findByRole("region", { name: "Comparison of two saved attempts" });
  expect(pair).toHaveTextContent("Three servers [1].");
  expect(pair).toHaveTextContent("Two servers.");
  expect(within(pair).getByRole("row", { name: /Model revision/ })).toHaveTextContent("Changed");
  expect(net.mock.calls.every(([, init]) => init?.method === "GET")).toBe(true);
});

it("shows the exact dependency list before explicitly deleting", async () => {
  const user = userEvent.setup();
  const path = saved("snapshots", ids.snapshot);
  const net = mount({
    [path + "/delete-preview"]: { body: { dependants: [{ collection: "comparisons", id: ids.comparison }, { collection: "searches", id: ids.search }] } },
    ["POST " + path + "/delete"]: { body: { deleted: true } },
  }, "/knowledge/snapshots/" + ids.snapshot);
  await user.click(await screen.findByRole("button", { name: "Review deletion" }));
  expect(await screen.findByText(ids.comparison)).toBeVisible();
  expect(screen.getByText(ids.search)).toBeVisible();
  expect(net.mock.calls.every(([, init]) => init?.method === "GET")).toBe(true);
  await user.click(button("Permanently delete listed copies"));
  await waitFor(() => expect(screen.queryByRole("button", { name: "Review deletion" })).not.toBeInTheDocument());
  const deletion = net.mock.calls.find(([url]) => url === path + "/delete");
  expect(requestBody(deletion?.[1])).toEqual({ cascade: [ids.comparison, ids.search] });
});
