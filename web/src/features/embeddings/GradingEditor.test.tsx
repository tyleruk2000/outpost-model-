import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { fakeFetch, type Routes } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import type { Detail, GradingCheck, GradingDraft, GradingWorkspace, Split } from "./api";
import { GradingEditor } from "./GradingEditor";

const id = "pair_test";
const path = `/api/embeddings/bundles/${id}/grading`;
const counts = { families: 3, sources: 3, passages: 3, queries: 0, judgements: 0, eligible_training_queries: 0 };
const bundle = { bundle_id: id, corpus_id: "cor_test", label: "My notes", private: false, source_kind: "local", counts } as unknown as Detail;
function passage(pid: string, family: string, text: string, split: Split = "train") {
  return { id: pid, source_id: pid, source_path: `${split}/${family}/${pid}.md`, family_id: family, split,
    heading_path: [pid], preview: text, exact_keys: [], text };
}
const passages = [
  passage("prime", "pumps", "Open the bleed valve and fill the housing."),
  passage("lamp", "lamps", "The red lantern is lit at dusk."),
  passage("valve", "valves", "Free a stuck valve with oil.", "validation"),
];
const emptySplit = { "0": 0, "1": 0, "2": 0, "3": 0, ungraded: 0, questions: 0 };
const check = (over: Partial<GradingCheck> = {}): GradingCheck => ({
  readiness: { questions: [{ id: "draft-a", status: "needs_answer", positive_ids: [], negative_ids: [], zero_not_usable_ids: [] }],
    trainer: { training_questions: 1, ready_questions: 0, positives: 0, negatives: 0, pairs: 0 } },
  summary: { splits: { train: { ...emptySplit, ungraded: 2, questions: 1 }, validation: emptySplit, final: emptySplit }, without_positive: ["draft-a"] },
  changes: { added: [{ id: "draft-a", text: "How do I prime the pump?", added: [], changed: [], removed: [] }], changed: [], unchanged: 0 },
  id_map: { "draft-a": "q-1" }, problem: null, saved_at: null, revision: 0, ...over,
});
const draft: GradingDraft = { version: 1, questions: [{ id: "draft-a", text: "How do I prime the pump?", family_id: "pumps", grades: {} }] };
const workspace = (over: Partial<GradingWorkspace> = {}): GradingWorkspace => ({
  ...bundle, families: [{ id: "lamps", split: "train" }, { id: "pumps", split: "train" }, { id: "valves", split: "validation" }],
  passages, saved_questions: [], saved_grade_sources: {}, draft, has_draft: true, ...check(), ...over,
});

function renderEditor(routes: Routes, detail = bundle) {
  const fetch = fakeFetch(routes);
  renderWithApp(<GradingEditor bundle={detail} />);
  return fetch;
}

describe("grading in the browser", () => {
  it("shows loading while the passages are read", async () => {
    renderEditor({ [path]: () => new Promise(() => undefined) });
    expect(screen.getByRole("status")).toHaveTextContent("Opening the passages and grades…");
  });

  it("shows the server's error", async () => {
    renderEditor({ [path]: { status: 409, body: { error: { code: "grading_draft_unreadable", message: "The saved grading draft for this version could not be read.", hint: "Move it aside." } } } });
    expect(await screen.findByText("The saved grading draft for this version could not be read.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Try again" })).toBeInTheDocument();
  });

  it("says when there is nothing to grade", async () => {
    renderEditor({ [path]: { body: workspace({ passages: [] }) } });
    expect(await screen.findByText("This corpus has no passages to grade")).toBeInTheDocument();
  });

  it("asks before showing a private corpus and fetches nothing until then", async () => {
    // The server refuses a private corpus's text without the confirmation (lab-ynf), so
    // the read after the tick names it.
    const fetch = renderEditor({ [`${path}?confirm_private=true`]: { body: workspace() } }, { ...bundle, private: true });
    const box = screen.getByRole("checkbox", { name: "Show my private passages in full on this screen." });
    expect(fetch.mock.calls.filter(([url]) => String(url).includes("/grading"))).toHaveLength(0);
    await userEvent.click(box);
    expect(await screen.findByRole("heading", { name: "How do I prime the pump?" })).toBeInTheDocument();
  });

  it("grades by keyboard, saves the draft, shows the server's readiness and undoes", async () => {
    const sent: GradingDraft[] = [];
    renderEditor({
      [path]: { body: workspace() },
      [`PUT ${path}/draft`]: init => {
        const body = JSON.parse(String(init?.body)) as { draft: GradingDraft };
        sent.push(body.draft);
        const grades = body.draft.questions[0]!.grades;
        const ready = grades.prime === 3 && grades.lamp === 0;
        return { body: check({ saved_at: "2026-12-06T10:00:00+00:00", readiness: {
          questions: [{ id: "q-1", status: ready ? "ready" : "needs_unrelated", positive_ids: grades.prime === 3 ? ["prime"] : [],
            negative_ids: ready ? ["lamp"] : [], zero_not_usable_ids: [] }],
          trainer: { training_questions: 1, ready_questions: ready ? 1 : 0, positives: ready ? 1 : 0, negatives: ready ? 1 : 0, pairs: ready ? 2 : 0 } } }) };
      },
    });
    const list = await screen.findByRole("list", { name: "Passages to grade" });
    const cards = within(list).getAllByRole("listitem");
    // Own family first: the pumps passage, then the other Train family; the Validation passage is not offered.
    expect(cards).toHaveLength(2);
    expect(cards[0]).toHaveTextContent("Open the bleed valve and fill the housing.");
    cards[0]!.focus();
    await userEvent.keyboard("3");
    expect(cards[1]).toHaveFocus();
    await userEvent.keyboard("0");
    await waitFor(() => expect(screen.getByText(/^1 of 1 training question is usable/)).toBeInTheDocument(), { timeout: 3000 });
    expect(sent.at(-1)!.questions[0]!.grades).toEqual({ prime: 3, lamp: 0 });
    expect(within(cards[0]!).getByText(/^In training: a known answer/)).toBeInTheDocument();
    expect(within(cards[1]!).getByText(/^In training: an unrelated passage/)).toBeInTheDocument();
    expect(within(cards[0]!).getByRole("button", { name: "3 · Direct answer" })).toHaveAttribute("aria-pressed", "true");
    expectEveryControlExplained();

    await userEvent.keyboard("u");
    await waitFor(() => expect(sent.at(-1)!.questions[0]!.grades).toEqual({ prime: 3 }), { timeout: 3000 });
    expect(within(cards[1]!).getByRole("button", { name: "Ungraded" })).toHaveAttribute("aria-pressed", "true");
  });

  it("changes question with ] and brings its first ungraded passage into focus", async () => {
    const two: GradingDraft = { version: 1, questions: [...draft.questions,
      { id: "draft-b", text: "When is the lantern lit?", family_id: "lamps", grades: { lamp: 3 } }] };
    renderEditor({ [path]: { body: workspace({ draft: two }) } });
    const list = await screen.findByRole("list", { name: "Passages to grade" });
    within(list).getAllByRole("listitem")[0]!.focus();
    await userEvent.keyboard("]");
    expect(await screen.findByRole("heading", { name: "When is the lantern lit?" })).toBeInTheDocument();
    const cards = within(screen.getByRole("list", { name: "Passages to grade" })).getAllByRole("listitem");
    expect(cards[0]).toHaveTextContent("The red lantern is lit at dusk.");
    expect(cards[1]).toHaveFocus();
  });

  it("refuses to write over newer work from another tab and reloads instead", async () => {
    const reads: number[] = [];
    const sentRevisions: number[] = [];
    renderEditor({
      [path]: () => { reads.push(1); return { body: workspace({ revision: 4 }) }; },
      [`PUT ${path}/draft`]: init => {
        sentRevisions.push((JSON.parse(String(init?.body)) as { revision: number }).revision);
        return { status: 409, body: { error: { code: "grading_draft_changed",
          message: "This draft was changed in another tab or window after this one opened it.",
          hint: "Reload the grading view to carry on from the latest draft. The change made here was not saved." } } };
      },
    });
    const list = await screen.findByRole("list", { name: "Passages to grade" });
    within(list).getAllByRole("listitem")[0]!.focus();
    await userEvent.keyboard("3");
    expect(await screen.findByText("This draft was changed in another tab or window after this one opened it.", {}, { timeout: 3000 })).toBeInTheDocument();
    expect(sentRevisions).toEqual([4]);
    expect(screen.getByText("Your last change is not saved yet.")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    await waitFor(() => expect(reads).toHaveLength(2));
    expect(sentRevisions).toEqual([4]);
  });

  it("adds a held-back question that sees only its own split", async () => {
    renderEditor({ [path]: { body: workspace() }, [`PUT ${path}/draft`]: { body: check() } });
    await screen.findByRole("list", { name: "Passages to grade" });
    await userEvent.click(screen.getByText("Add a question"));
    await userEvent.type(screen.getByRole("textbox", { name: "New question" }), "How is a stuck valve freed?");
    await userEvent.selectOptions(screen.getByRole("combobox", { name: "Family" }), "valves");
    expect(screen.getByText("Held back: graded against Validation passages only.")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Add question" }));
    expect(await screen.findByRole("heading", { name: "How is a stuck valve freed?" })).toBeInTheDocument();
    const cards = within(screen.getByRole("list", { name: "Passages to grade" })).getAllByRole("listitem");
    expect(cards).toHaveLength(1);
    expect(cards[0]).toHaveTextContent("Free a stuck valve with oil.");
    expect(within(cards[0]!).getByText(/^Not used in training: this question is held back/)).toBeInTheDocument();
  });

  it("saves a new version and says the earlier one is unchanged", async () => {
    const savedSummary = { ...bundle, bundle_id: "pair_new0000000000000000", private: true, counts: { ...counts, queries: 1, judgements: 2, eligible_training_queries: 1 } };
    renderEditor({
      [path]: { body: workspace({ has_draft: true }) },
      [`POST ${path}/save`]: { body: { ...check(), saved: savedSummary, previous_bundle_id: id } },
    });
    await userEvent.click(await screen.findByRole("button", { name: "Save as a new version" }));
    expect(await screen.findByText("Saved as a new version.")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Open the new version" })).toHaveAttribute("href", "/embeddings/pair_new0000000000000000?view=grade");
    expect(screen.getByRole("link", { name: "Train an embedding model on it" })).toBeInTheDocument();
  });

  it("shows the validator's refusal and keeps saving disabled", async () => {
    renderEditor({ [path]: { body: workspace({ problem: { code: "embedding_training_ineligible", message: "A training question needs a same-family answer and an eligible grade-zero passage.", hint: "Check the split." } }) } });
    expect(await screen.findByText("A training question needs a same-family answer and an eligible grade-zero passage.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Save as a new version" })).toBeDisabled();
  });
});
