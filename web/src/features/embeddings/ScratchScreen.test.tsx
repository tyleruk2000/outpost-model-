import { act, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Link, Route, Routes } from "react-router";
import { describe, expect, it, vi } from "vitest";
import { eventSources, fakeEventSource, fakeFetch, type Routes as Fixtures } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import inspected from "./inspectFixture.json";
import { EncoderEvaluate, EncoderInspect } from "./ScratchScreen";

const runId = "encoder-test";
const bundleId = "pair-test";
const testRun = {
  id: runId, kind: "embedding", config: { pair_bundle_id: bundleId,
    embedding_input_evidence: { version: 1, bundle_id: bundleId, corpus_label: "Evidence", private: true } },
  status: "finished", checkpoints: [0, 12, 24], step: 24, total_steps: 24,
};
const question = { id: "priming", text: "How do I prime the pump?", family_id: "pump", answer_status: "known_answer", split: "train" };
const base = `/api/runs/${runId}/embedding`;
const corpus = `/api/embeddings/bundles/${bundleId}`;
function show(path: string, fixtures: Fixtures) {
  fakeEventSource();
  const fetch = fakeFetch({
    "/api/runs": { body: [testRun] },
    [`/api/runs/${runId}/metrics`]: { body: { steps: [], evals: [], embedding_evals: [
      { type: "run.embedding_eval", run_id: runId, step: 12, revision: "published", splits: {} },
    ] } },
    [`${corpus}/queries?limit=12`]: { body: { items: [question], next_after: null } },
    [`${corpus}/queries?split=train&limit=12`]: { body: { items: [question], next_after: null } },
    ...fixtures,
  });
  renderWithApp(<>
    <Link to={`/embeddings/evaluate?run=${runId}&step=default`}>Open an explicit default string</Link>
    <Routes>
      <Route path="/embeddings/inspect" element={<EncoderInspect />} />
      <Route path="/embeddings/evaluate" element={<EncoderEvaluate />} />
    </Routes>
  </>, { path });
  return fetch;
}

describe("scratch checkpoint evidence", () => {
  it.each(["inspect", "evaluate"])("names embedding models and offers training when there is no saved run to %s", async mode => {
    show(`/embeddings/${mode}`, { "/api/runs": { body: [] } });
    expect(await screen.findByRole("heading", { level: 1, name: new RegExp(`${mode} an embedding model`, "i") })).toBeVisible();
    expect(await screen.findByRole("combobox", { name: "Embedding model" })).toHaveValue("");
    expect(screen.getByRole("link", { name: "Train an embedding model from scratch" })).toHaveAttribute("href", "/train?kind=embedding");
  });

  it("requires run-local private consent and discards a pending request after its saved step changes", async () => {
    const user = userEvent.setup();
    let signal: AbortSignal | null | undefined;
    let complete!: () => void;
    const fetch = show(`/embeddings/inspect?run=${runId}&step=0`, {
      [`POST ${base}/inspect`]: init => new Promise(resolve => {
        signal = init?.signal;
        expect(JSON.parse(String(init?.body))).toMatchObject({ step: 0, confirm_private: true, input: { kind: "text", text: "café" } });
        complete = () => resolve({ status: 409, body: { error: { code: "obsolete", message: "Obsolete result" } } });
      }),
    });
    const consent = await screen.findByRole("checkbox", { name: "Use this private model" });
    expect(consent).toHaveAccessibleDescription(/This run uses a private corpus.*starting weights/);
    expect(consent).not.toBeChecked();
    expect(screen.queryByLabelText("Primary input kind")).not.toBeInTheDocument();
    expect(fetch.mock.calls.some(([url]) => String(url).includes(corpus))).toBe(false);
    await user.click(consent);
    await user.selectOptions(screen.getByLabelText("Primary input kind"), "text");
    await user.type(screen.getByLabelText("Text to inspect"), "café");
    await user.click(screen.getByRole("button", { name: "Inspect saved weights" }));
    expect(signal?.aborted).toBe(false);
    await user.selectOptions(screen.getByLabelText("Saved update"), "12");
    expect(signal?.aborted).toBe(true);
    await act(async () => complete());
    expect(screen.queryByText("Obsolete result")).not.toBeInTheDocument();
  });

  it("draws small attention shares visibly and says what an even spread would be, from a measured trace", async () => {
    const user = userEvent.setup();
    show(`/embeddings/inspect?run=${runId}&step=24`, { [`POST ${base}/inspect`]: { body: inspected } });
    await user.click(await screen.findByRole("checkbox", { name: "Use this private model" }));
    await user.selectOptions(screen.getByLabelText("Primary input kind"), "text");
    await user.type(screen.getByLabelText("Text to inspect"), "pump");
    await user.click(screen.getByRole("button", { name: "Inspect saved weights" }));
    const attention = await screen.findByRole("region", { name: "Measured attention" });
    expect(within(attention).getByText(/The 4 weights add up to 1, so an even spread would give each about 0\.25\./)).toBeVisible();
    expect(within(attention).getByRole("img", { name: /^Colour scale, stretched to show small values/ })).toBeVisible();
  });

  it("defines hidden row, attention head, padding, mask, coordinate and unit length in the flow where Inspect first uses them", async () => {
    const user = userEvent.setup();
    show(`/embeddings/inspect?run=${runId}&step=24`, {});
    await user.click(await screen.findByRole("checkbox", { name: "Use this private model" }));
    const flow = await screen.findByRole("figure", { name: "How the encoder reads one text" });
    expect([...flow.querySelectorAll("li > span:not([class])")].map(item => item.textContent)).toEqual([
      "Each retained token gets a hidden row: a list of 32 numbers the encoder works on for that position.",
      "One layer with two attention heads: two separate calculations of how much each position draws on the others.",
      "Average the rows that hold text. Padding, the empty slots that make inputs the same length, is left out by a mask that marks which slots hold text.",
      "A vector of 32 coordinates (one number each), scaled to length 1.",
    ]);
    for (const name of ["hidden row", "attention heads", "Padding", "mask", "coordinates", "scaled to length 1"]) {
      expect(await within(flow).findByRole("link", { name })).toHaveAttribute("href", expect.stringContaining("glossary"));
    }
  });

  it("opens Inspect ready to use: the first saved question chosen, nothing computed, the drawing after the evidence", async () => {
    const user = userEvent.setup();
    const fetch = show(`/embeddings/inspect?run=${runId}&step=24`, { [`POST ${base}/inspect`]: { body: inspected } });
    await user.click(await screen.findByRole("checkbox", { name: "Use this private model" }));
    const chosen = await screen.findByLabelText("Question to inspect");
    await vi.waitFor(() => expect(chosen).toHaveValue(question.id));
    expect(screen.getByRole("button", { name: "Inspect saved weights" })).toBeEnabled();
    // Choosing a question computes nothing until the person presses Inspect.
    expect(fetch.mock.calls.some(([url]) => String(url).endsWith("/embedding/inspect"))).toBe(false);
    const flow = screen.getByRole("figure", { name: "How the encoder reads one text" });
    expect(chosen.compareDocumentPosition(flow) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    // Back to "Choose a question" stays the person's choice; it is not filled in again.
    await user.selectOptions(chosen, "");
    expect(chosen).toHaveValue("");
    expect(screen.getByRole("button", { name: "Inspect saved weights" })).toBeDisabled();
  });

  it("keeps an explicitly unsaved step unavailable instead of using another checkpoint", async () => {
    const fetch = show(`/embeddings/inspect?run=${runId}&step=17`, {});
    expect(await screen.findByText(/Update 17 is unavailable/)).toBeVisible();
    expect(screen.getByLabelText("Saved update")).toHaveValue("17");
    expect(fetch.mock.calls.some(([url]) => String(url).endsWith("/embedding/inspect"))).toBe(false);
  });

  it.each(["", " ", "12junk", "17", "012"])("keeps an explicit rejected step %j in both links until a saved update is chosen", async raw => {
    const user = userEvent.setup();
    const stepQuery = new URLSearchParams({ run: runId, step: raw }).toString();
    const fetch = show(`/embeddings/inspect?${stepQuery}`, {});
    const evaluate = await screen.findByRole("link", { name: "Evaluate" });
    await screen.findByText(/is unavailable. Choose a full saved checkpoint/);
    expect(evaluate).toHaveAttribute("href", `/embeddings/evaluate?${stepQuery}`);
    await user.click(evaluate);
    await user.click(await screen.findByRole("checkbox", { name: "Use this private model" }));
    expect(await screen.findByText(raw === "" ? /requested later update is blank/ : raw === "17" ? /Update 17 is not a full saved checkpoint/ : /Choose a later update from the saved list/)).toBeVisible();
    expect(screen.getByRole("link", { name: "Inspect" })).toHaveAttribute("href", `/embeddings/inspect?${stepQuery}`);
    await user.selectOptions(await screen.findByLabelText("Saved evaluation question"), question.id);
    expect(screen.getByRole("button", { name: "Compare saved ranks" })).toBeDisabled();
    expect(fetch.mock.calls.some(([url, init]) => init?.method === "POST" && String(url).includes(base))).toBe(false);
    await user.selectOptions(screen.getByLabelText("Later saved update"), "24");
    expect(screen.getByRole("button", { name: "Compare saved ranks" })).toBeEnabled();
  });

  it.each([["0", "12"], ["24", "24"], [null, "12"]])("uses the intentional saved-step convention for %j", async (requested, expectedLater) => {
    const user = userEvent.setup();
    const query = new URLSearchParams({ run: runId, ...(requested === null ? {} : { step: requested }) });
    show(`/embeddings/evaluate?${query}`, {});
    await user.click(await screen.findByRole("checkbox", { name: "Use this private model" }));
    expect(await screen.findByLabelText("Earlier saved update")).toHaveValue("0");
    expect(await screen.findByLabelText("Later saved update")).toHaveValue(expectedLater);
    expect(screen.getByRole("link", { name: "Inspect" })).toHaveAttribute("href", `/embeddings/inspect?${query}`);
  });

  it("distinguishes an explicit default string from omission when the address changes in place", async () => {
    const user = userEvent.setup();
    show(`/embeddings/evaluate?run=${runId}`, {});
    await user.click(await screen.findByRole("checkbox", { name: "Use this private model" }));
    expect(await screen.findByLabelText("Later saved update")).toHaveValue("12");
    await user.click(screen.getByRole("link", { name: "Open an explicit default string" }));
    expect(await screen.findByText(/Choose a later update from the saved list/)).toBeVisible();
    expect(screen.getByLabelText("Later saved update")).toHaveValue("default");
  });

  it("reports an unavailable starting save even when a later save exists", async () => {
    const user = userEvent.setup();
    show(`/embeddings/evaluate?run=${runId}&step=0`, { "/api/runs": { body: [{ ...testRun, checkpoints: [12, 24] }] } });
    await user.click(await screen.findByRole("checkbox", { name: "Use this private model" }));
    expect(await screen.findByText(/Update 0 is not a full saved checkpoint/)).toBeVisible();
    await user.selectOptions(await screen.findByLabelText("Saved evaluation question"), question.id);
    expect(screen.getByRole("button", { name: "Compare saved ranks" })).toBeDisabled();
  });

  it("opens the selected ranked pair only on request and refuses a different checkpoint revision", async () => {
    const user = userEvent.setup();
    const passage = { id: "guide", heading_path: ["Pump guide"], source_path: "guide.md", split: "train", family_id: "pump" };
    const rank = { passage_id: passage.id, cosine: 0.25, rank: 1, grade: 3, seen_in_update: true,
      invalid_reason: null, omitted_count: 0, unknown_count: 0, source_id: "guide-source", ...passage };
    const arm = { step: 0, revision: "initial", observation: null, first_known_answer_rank: 1,
      invalid_query_reason: null, unranked_count: 0, rows: [rank] };
    const fetch = show(`/embeddings/evaluate?run=${runId}&step=12`, {
      [`${corpus}/passages?limit=12`]: { body: { items: [passage], next_after: null } },
      [`${corpus}/passages/${passage.id}`]: { body: { ...passage, text: "Guide", ranges: [[0, 5]],
        excerpt: { text: "Guide", byte_start: 0, byte_end: 5 } } },
      [`POST ${base}/evaluate`]: { body: { run_id: runId, bundle_id: bundleId, held_back: false, query: { ...question, coverage: "complete" },
        inventory_count: 1, judged_count: 1, known_answer_count: 1, earlier: arm, later: { ...arm, step: 12, revision: "ranked" } } },
      [`POST ${base}/inspect`]: { body: { run_id: runId, bundle_id: bundleId, step: 12, revision: "republished" } },
    });
    await user.click(await screen.findByRole("checkbox", { name: "Use this private model" }));
    await user.selectOptions(await screen.findByLabelText("Saved evaluation question"), question.id);
    await user.click(screen.getByRole("button", { name: "Compare saved ranks" }));
    await user.click(await screen.findByRole("button", { name: "Read passage: Pump guide" }));
    await user.click(await screen.findByRole("link", { name: "Inspect this score at update 12" }));
    const consent = await screen.findByRole<HTMLInputElement>("checkbox", { name: "Use this private model" });
    if (!consent.checked) await user.click(consent);
    expect(await screen.findByLabelText("Question to inspect")).toHaveValue(question.id);
    expect(await screen.findByLabelText("Comparison passage")).toHaveValue(passage.id);
    expect(fetch.mock.calls.some(([url]) => String(url).endsWith("/embedding/inspect"))).toBe(false);
    await user.click(screen.getByRole("button", { name: "Inspect saved weights" }));
    const submitted = fetch.mock.calls.find(([url]) => String(url).endsWith("/embedding/inspect"));
    expect(JSON.parse(String(submitted?.[1]?.body))).toMatchObject({ step: 12, confirm_private: true,
      input: { kind: "query", id: question.id }, against: { kind: "passage", id: passage.id } });
    expect(await screen.findByText(/The saved weights changed since this rank comparison/)).toBeVisible();
    expect(screen.queryByRole("region", { name: "Measured encoder calculation" })).not.toBeInTheDocument();
    expectEveryControlExplained();
  });

  it("asks again when a selected checkpoint is republished during evaluation", async () => {
    const user = userEvent.setup();
    let release!: () => void;
    let signal: AbortSignal | null | undefined;
    show(`/embeddings/evaluate?run=${runId}`, {
      [`POST ${base}/evaluate`]: init => new Promise(resolve => {
        signal = init?.signal;
        expect(JSON.parse(String(init?.body))).toMatchObject({ earlier_step: 0, later_step: 12, query_id: question.id });
        release = () => resolve({ status: 409, body: { error: { code: "obsolete", message: "Old ranks" } } });
      }),
    });
    await user.click(await screen.findByRole("checkbox", { name: "Use this private model" }));
    expect(await screen.findByLabelText("Later saved update")).toHaveValue("12");
    await user.selectOptions(await screen.findByLabelText("Saved evaluation question"), question.id);
    await user.click(screen.getByRole("button", { name: "Compare saved ranks" }));
    expect(signal?.aborted).toBe(false);
    act(() => eventSources[0]?.emit({ type: "run.checkpoint", run_id: runId, step: 12 }));
    expect(signal?.aborted).toBe(true);
    await act(async () => release());
    expect(await screen.findByText(/Saved evidence changed/)).toBeVisible();
    expect(screen.queryByText("Old ranks")).not.toBeInTheDocument();
  });

  it("shows a worse known-answer rank and keeps ungraded rows and unavailable measurements distinct", async () => {
    const user = userEvent.setup();
    const makeArm = (step: number, rank: number) => ({ step, revision: `revision-${step}`, observation: null,
      first_known_answer_rank: rank, invalid_query_reason: null, unranked_count: 0,
      rows: [{ passage_id: "p", rank: step === 0 ? 2 : 1, cosine: step === 0 ? 0.5 : 0.7, grade: null,
        seen_in_update: false, heading_path: ["Example passage"] }, ...(step === 0 ? [{
        passage_id: "q", rank: 1, cosine: 0.8, grade: 3, seen_in_update: false, heading_path: ["Only earlier"],
      }] : [])] });
    show(`/embeddings/evaluate?run=${runId}`, {
      [`POST ${base}/evaluate`]: { body: { run_id: runId, bundle_id: bundleId,
        query: { ...question, coverage: "partial" }, inventory_count: 4, judged_count: 1, known_answer_count: 1, held_back: false,
        earlier: makeArm(0, 1), later: makeArm(12, 3) } },
    });
    await user.click(await screen.findByRole("checkbox", { name: "Use this private model" }));
    await screen.findByRole("option", { name: question.text });
    await user.selectOptions(screen.getByLabelText("Saved evaluation question"), question.id);
    await user.click(screen.getByRole("button", { name: "Compare saved ranks" }));
    expect(await screen.findByText(/Moved down from rank 1 to 3/)).toBeVisible();
    const paired = screen.getByRole("table", { name: "Same passages at two saved updates" });
    expect(within(paired).getByRole("row", { name: /Example passage/ })).toHaveTextContent(/No saved grade.*Rank 2.*0.5.*Rank 1.*0.7/);
    expect(within(paired).getByRole("row", { name: /Only earlier/ })).toHaveTextContent(/Direct answer.*Rank 1.*0.8.*Outside returned rows/);
    // At narrow widths each row is drawn as a card, and each value carries its column's name (scratch.css).
    expect(within(paired).getByRole("row", { name: /Example passage/ }).classList).toContain("scratch-rank-card");
    expect([...within(paired).getByRole("row", { name: /Example passage/ }).querySelectorAll("td")].map(cell => cell.dataset.label))
      .toEqual(["Saved grade", "Update 0", "Update 12"]);
    const handoff = screen.getByRole("region", { name: "Use the saved encoder in document search" });
    expect(within(handoff).getByText(/^Knowledge searches documents/)).toHaveTextContent(
      "Knowledge searches documents you prepare there from a dataset. This field-station corpus is not a dataset, so Knowledge cannot search it, and the encoder’s ranks there can differ from these.");
    expect(within(handoff).getByRole("link", { name: "Open Knowledge with this encoder chosen" }))
      .toHaveAttribute("href", `/knowledge?encoder=${runId}&encoder_step=12`);
    await user.click(screen.getByText("Per-update rows, source links and measurements"));
    await user.click(screen.getByText("Measured retrieval at update 12"));
    expect(within(screen.getByRole("region", { name: "Ranks at update 12" }))
      .getByText("Checkpoint measurements unavailable at this update.")).toBeVisible();
    expect(screen.queryByText(/Success@3 0/)).not.toBeInTheDocument();
    expect(screen.queryByText(/What to notice/)).not.toBeInTheDocument();
    expectEveryControlExplained();
  });

  it("defines cosine and says how far apart the returned scores are at each update", async () => {
    const user = userEvent.setup();
    const row = (id: string, rank: number, cosine: number) => ({ passage_id: id, rank, cosine, grade: null, seen_in_update: true, heading_path: [id] });
    const arm = (step: number, rows: ReturnType<typeof row>[]) => ({ step, revision: `revision-${step}`, observation: null,
      first_known_answer_rank: 1, invalid_query_reason: null, unranked_count: 0, rows });
    show(`/embeddings/evaluate?run=${runId}`, {
      [`POST ${base}/evaluate`]: { body: { run_id: runId, bundle_id: bundleId, query: { ...question, coverage: "complete" },
        inventory_count: 2, judged_count: 2, known_answer_count: 1, held_back: false,
        earlier: arm(0, [row("a", 1, 0.9), row("b", 2, 0.88)]), later: arm(12, [row("a", 1, 0.85), row("b", 2, 0.5)]) } },
    });
    await user.click(await screen.findByRole("checkbox", { name: "Use this private model" }));
    await screen.findByRole("option", { name: question.text });
    await user.selectOptions(screen.getByLabelText("Saved evaluation question"), question.id);
    await user.click(screen.getByRole("button", { name: "Compare saved ranks" }));
    expect(await screen.findByText(/What to notice/)).toBeVisible();
    expect(screen.getByText(/What to notice/).parentElement).toHaveTextContent(
      "What to notice: among the rows each update returned, the cosines run at update 0 from 0.88 to 0.9 (a spread of 0.02) and at update 12 from 0.5 to 0.85 (a spread of 0.35).");
    expect(await screen.findByRole("link", { name: "cosine" })).toHaveAttribute("href", expect.stringContaining("glossary"));
  });
});
