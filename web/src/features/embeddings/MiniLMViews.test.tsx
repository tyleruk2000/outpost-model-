import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Link, Route, Routes } from "react-router";
import { expect, it } from "vitest";
import { fakeEventSource, fakeFetch, type Routes as Fixtures } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { CompareView } from "../runs/CompareRuns";
import { EncoderEvaluate, EncoderInspect } from "./ScratchScreen";

const id = "123456789abc";
const revision = "a".repeat(64);
const data = {
  id, kind: "minilm", config: { pair_bundle_id: "pair-test" }, status: "finished",
  checkpoints: [0, 1], step: 1, total_steps: 1,
};
const saved = {
  run_id: id, base_id: "official", private: true, archived: false, input: { corpus_label: "Private authored notes" },
  steps: [{ step: 0, revision: "0".repeat(64) }, { step: 1, revision }],
};
const url = "/api/embeddings/minilm/runs/" + id;
const inspect = url + "/steps/1/inspect";
const evaluate = url + "/steps/1/evaluate";

function show(path: string, fixtures: Fixtures = {}) {
  fakeEventSource();
  const fetch = fakeFetch({
    "/api/runs": { body: [data] },
    ["/api/runs/" + id]: { body: data },
    "/api/kinds": { body: [] },
    [url]: { body: saved },
    ...fixtures,
  });
  renderWithApp(<>
    <Link to={"/embeddings/inspect?run=" + id + "&step=0"}>Switch to zero</Link>
    <Routes>
      <Route path="/embeddings/inspect" element={<EncoderInspect />} />
      <Route path="/embeddings/evaluate" element={<EncoderEvaluate />} />
      <Route path="/runs/compare" element={<CompareView ids={[id]} />} />
    </Routes>
  </>, { path });
  return fetch;
}

it("explains the local prerequisites without trying to open or download the model", async () => {
  const fetch = show("/embeddings/inspect?base=minilm", {
    "/api/embeddings/minilm/setup": { body: { runtime_present: false, asset_directory_present: false,
      repository: "sentence-transformers/all-MiniLM-L6-v2", licence: "Apache-2.0", revision, total_bytes: 91_578_415 } },
  });
  expect(await screen.findByRole("heading", { name: "Local MiniLM files required" })).toBeVisible();
  expect(screen.getByRole("link", { name: "Open the local setup instructions" })).toHaveAttribute("href",
    "/guides/embedding-training#adapt-the-pinned-minilm-encoder");
  expect(screen.queryByRole("button", { name: "Inspect MiniLM" })).not.toBeInTheDocument();
  expect(fetch.mock.calls.every(([, init]) => init?.method !== "POST")).toBe(true);
});

it("requires private consent and drops the reply after switching the exact saved step", async () => {
  let release: (() => void) | undefined;
  const requests: unknown[] = [];
  const user = userEvent.setup();
  show("/embeddings/inspect?run=" + id + "&step=1", {
    ["POST " + inspect]: init => new Promise(resolve => {
      requests.push(JSON.parse(String(init?.body)));
      release = () => resolve({ status: 409, body: { error: { code: "old", message: "Discard this report" } } });
    }),
  });
  const consent = await screen.findByRole("checkbox", { name: "Use this private model" });
  expect(screen.queryByRole("button", { name: "Inspect MiniLM" })).not.toBeInTheDocument();
  await user.click(consent);
  const check = screen.getByRole("button", { name: "Inspect MiniLM" });
  expect(requests).toEqual([]);
  check.focus();
  await user.keyboard("{Enter}");
  expect(await screen.findByText(/Reading the selected MiniLM states/)).toBeVisible();
  expect(screen.getByRole("textbox", { name: "Text for MiniLM" })).toBeDisabled();
  expect(screen.getByRole("spinbutton", { name: "Vector coordinate" })).toBeDisabled();
  expect(requests).toEqual([
    expect.objectContaining({ expected_revision: revision, confirm_private: true, trace: expect.objectContaining({ position: 1 }) }),
  ]);
  await user.click(screen.getByRole("link", { name: "Switch to zero" }));
  expect(await screen.findByRole("heading", { name: "MiniLM at saved update 0" })).toBeVisible();
  expect(screen.getByRole("button", { name: "Inspect MiniLM" })).toBeDisabled();
  await act(async () => release?.());
  await waitFor(() => expect(screen.getByRole("button", { name: "Inspect MiniLM" })).toBeEnabled());
  expect(screen.queryByText("Discard this report")).not.toBeInTheDocument();
  expect(requests).toHaveLength(1);
});

it("connects measured attention and the selected layer coordinate to their exact numbers", async () => {
  const user = userEvent.setup();
  const pool = { mean: [0.5], norm: 0.5, vector: [1] };
  show("/embeddings/inspect?run=" + id + "&step=1", {
    [url]: { body: { ...saved, private: false } },
    ["POST " + inspect]: { body: {
      revision, step: 1, architecture: { layers: 6, heads: 12, width: 384, max_stretch_tokens: 256 },
      observation: {
        encoding: { pieces: ["[CLS]", "pump", "[SEP]"], omitted_utf16_units: 0,
          stretches: [{ ids: [101, 42, 102], content_start: 0, content_end: 1 }] },
        stretches: [{ pool, attention_mask: [1, 1, 1] }], final: pool,
        trace: { selection: { stretch: 0, layer: 0, head: 0, position: 1, coordinate: 0 },
          attention_row: [0.1, 0.6, 0.3], hidden_coordinates: [0.2, 0.6],
          token_embedding: 0.3, position_embedding: 0.3, type_embedding: 0.3 },
      },
    } },
  });
  expect(await screen.findByRole("figure", { name: "How MiniLM makes a search vector" })).toBeVisible();
  await user.click(screen.getByRole("button", { name: "Inspect MiniLM" }));
  const measured = await screen.findByRole("region", { name: "Measured MiniLM states" });
  const pieces = within(measured).getByRole("table", { name: "MiniLM pieces and attention weights" });
  const selected = within(pieces).getByRole("row", { name: /Selected pump/ });
  expect(within(selected).getByText("0.60000")).toBeVisible();
  expect(selected.querySelector("meter")).toHaveAttribute("value", "0.6");
  expect(within(measured).getByRole("img", { name: /Measured value/ })).toBeVisible();
  await user.click(within(measured).getByText("Read the layer values as numbers"));
  expect(within(measured).getByText("After layer 1 · 0.60000")).toBeVisible();
  expectEveryControlExplained();
});

it("opens the saved MiniLM evaluation instead of a text generator loss comparison", async () => {
  const fetch = show("/runs/compare?ids=" + id);
  expect(await screen.findByRole("heading", { name: "Evaluate an encoder using its own checkpoints" })).toBeVisible();
  expect(screen.getByRole("link", { name: /Evaluate this encoder/ })).toHaveAttribute("href",
    "/embeddings/evaluate?run=" + id + "&step=1");
  expect(fetch.mock.calls.some(([address]) => String(address).endsWith("/losses"))).toBe(false);
});

it("requires an explicit comparison and shows actual coverage and worsened ranks", async () => {
  const user = userEvent.setup();
  const requests: unknown[] = [];
  const validation = {
    examined_queries: 2, known_answer_queries: 2, judged_pairs: 5, candidate_pairs: 9,
    success_at_3: { numerator: 1, denominator: 2, rate: 0.5 },
    queries: [{ query_id: "pump", first_known_answer_rank: 2 }],
  };
  show("/embeddings/evaluate?run=" + id + "&step=1", {
    [url]: { body: { ...saved, private: false } },
    ["POST " + evaluate]: init => {
      requests.push(JSON.parse(String(init?.body)));
      return { body: {
        step: 1, revision, compact: { step: 1, splits: { validation } }, query_id: "pump",
        ranking: { split: "validation", query_version: 1, answer_status: "known_answer",
          rows: [{ id: "first-passage", grade: 3, rank: 1, score: 0.71, reason: null }] },
        evidence: { bundle_id: "immutable-pair", question: "How do I prime the pump?",
          passages: { "first-passage": "Add priming fluid before starting the pump." } },
        reference: { compact: { step: 0, splits: { validation } } }, paired: { validation: { wins: 0, ties: 1, losses: 1 } },
      } };
    },
  });
  const button = await screen.findByRole("button", { name: "Measure saved evaluation" });
  expect(requests).toEqual([]);
  await user.click(button);
  expect(await screen.findByText("Grade coverage · 5 of 9 candidate pairs.")).toBeVisible();
  expect(screen.getByText("Known useful answer rank · 0 improved, 1 unchanged, 1 worsened.")).toBeVisible();
  expect(screen.getByText("How do I prime the pump?")).toBeVisible();
  expect(screen.getByRole("link", { name: "Open the saved question and grades" })).toHaveAttribute("href", "/embeddings/immutable-pair?question=pump");
  expect(screen.getByRole("link", { name: "Open saved passage ranked 1" })).toHaveAttribute("href", "/embeddings/immutable-pair?question=pump&passage=first-passage");
  await user.click(screen.getByText("Read saved passage text"));
  expect(screen.getByText("Add priming fluid before starting the pump.")).toBeVisible();
  expect(requests).toEqual([{ expected_revision: revision, confirm_private: false, compare_base: true, query_id: null }]);
  expectEveryControlExplained();
});
