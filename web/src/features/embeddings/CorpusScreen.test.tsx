import { act, screen, within } from "@testing-library/react";
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { describe, expect, it, vi } from "vitest";
import { fakeFetch, type Routes as FakeRoutes } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { CorpusScreen } from "./CorpusScreen";

const api = "/api/embeddings/bundles";
const id = "bundle-test";
const corpus = `${api}/${id}`;
const counts = { families: 2, sources: 3, passages: 3, queries: 1, judgements: 2, eligible_training_queries: 0 };
const summary = { bundle_id: id, corpus_id: "corpus-test", label: "Field-station example",
  private: false, source_kind: "authored", counts };
const detail = {
  ...summary, origin: { namespace: "field-station", revision: "authored-1", licence_notice: null },
  extraction: { version: 1, max_chunk_bytes: 768, overlap_bytes: 0 },
  selection_policy: { version: "test", review_version: null, weak_signal: null, exclusions: [] },
  splits: { train: counts, validation: { ...counts, passages: 0 }, final: { ...counts, passages: 0 } },
  families: [], sources: [], coverage: { complete: 0, partial: 1, unknown: 0 },
  answer_statuses: { known_answer: 1, declared_no_answer: 0, undetermined: 0 },
  judgement_provenance: { authored_teaching: 2 }, near_matches: [], overlap_check: "Example overlap checks.",
};
const preview = { ...detail, source_kind: "local", comparison: null, samples: [] };
function passage(id: string, title: string, text: string) {
  return { id, source_id: id, source_path: `${id}.md`, family_id: "brine", split: "train",
    heading_path: [title], preview: text, exact_keys: [text] };
}
const first = passage("primer", "Prime the brine pump", "BRINE-410 · Fill the cup.");
const second = passage("check", "Before switching on", "Pour brine into BRINE-410.");
const third = passage("rinse", "Rinse the sample tray", "BRINE-401 · Leave the drain open.");
const question = { id: "prime", text: "How do I prime the pump?", version: 1, corpus_id: summary.corpus_id,
  family_id: "brine", inventory: "all", inventory_sha256: "digest", coverage: "partial",
  answer_status: "known_answer", split: "train", use: "evaluation", inventory_count: 3, judged_count: 2 };
const answer = { ...question, judgements: [first, second].map(row => ({ type: "judgement", query_id: question.id,
  query_version: 1, passage_id: row.id, grade: 3, source: { kind: "authored_teaching", label: "Lesson", note: null } })),
  inventory_passage_ids: [first.id, second.id, third.id], inventory_passages: [first, second, third],
  eligible_positive_ids: [], eligible_negative_ids: [], answer_source: null };
function renderCorpus(routes: FakeRoutes, path = `/embeddings/${id}`) {
  const fetch = fakeFetch({
    [api]: { body: { items: [summary], unavailable: [], next_after: null } },
    [corpus]: { body: detail },
    [`${corpus}/queries?limit=12`]: { body: { items: [question], next_after: null } },
    ...routes,
  });
  renderWithApp(<Routes><Route path="/embeddings/:bundleId?" element={<CorpusScreen />} /></Routes>, { path });
  return fetch;
}

describe("embedding corpus preparation", () => {
  it("puts the Prepare actions first, focused, and the idea after them with a real example pair, linked terms and the next steps", async () => {
    renderCorpus({}, "/embeddings");
    const idea = await screen.findByRole("region", { name: "What embedding search does" });
    expect(within(idea).getByText("How do I fill and prime the brine pump before powering it?")).toBeVisible();
    expect(within(idea).getAllByText("a list of 32 numbers")).toHaveLength(2);
    expect(await within(idea).findByRole("link", { name: "cosine similarity" })).toHaveAttribute("href", expect.stringContaining("glossary"));
    const next = within(idea).getByRole("list", { name: "Where to go next" });
    expect(within(next).getByRole("link", { name: "Train" })).toHaveAttribute("href", "/train?kind=embedding");
    expect(within(next).getByRole("link", { name: "Evaluate" })).toHaveAttribute("href", "/embeddings/evaluate");
    expect(screen.getByRole("heading", { name: "Prepare a corpus" })).toHaveFocus();
    expect(within(next).getAllByRole("listitem").map(item => item.textContent)).toEqual([
      "Prepare a corpus: passages search can return, and questions with graded passages. Open the field-station example above.",
      "Train the scratch encoder on it: it practises on the Train questions and their grades. A GPT, by contrast, practises next-token prediction on plain text.",
      "Inspect the numbers it makes for one question.",
      "Evaluate whether the graded answer moved up after training, on questions kept out of training.",
    ]);
    expect(await within(next).findByRole("link", { name: "next-token prediction" })).toHaveAttribute("href", expect.stringContaining("glossary"));
    expect(screen.queryByRole("figure", { name: "What you’ll prepare" })).not.toBeInTheDocument();
    const start = screen.getByRole("region", { name: "Prepare a corpus" });
    expect(within(start).getByText(/^Training from scratch/)).toHaveTextContent(
      "Training from scratch starts with fresh weights. Adapting MiniLM, a small pretrained sentence encoder that runs on this computer, starts from its trained weights and needs separate local setup.");
    expect(await within(start).findByRole("link", { name: "MiniLM" })).toHaveAttribute("href", expect.stringContaining("glossary"));
    // The example and both training routes must stay in the first view, so nothing teaching comes before them.
    expect(screen.getByRole("region", { name: "Prepare a corpus" }).compareDocumentPosition(idea) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(screen.getByText("Prepare or import your own corpus").compareDocumentPosition(idea) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("defines family, split, Validation and Final where the corpus first uses them, with the glossary one action away", async () => {
    renderCorpus({});
    const why = await screen.findByText(/^Why split the sources\?/);
    expect(why.parentElement).toHaveTextContent(
      "Why split the sources? A family groups related documents and questions, such as a manual and its checklist. Each family goes whole into one split, a share of the corpus with one job: Train examples change the weights, Validation checks choices during development, and Final is kept for a separate later check. Keeping families whole means held-back examples are not near copies of practice ones.");
    for (const name of ["family", "split", "Validation", "Final"]) {
      expect(await within(why.parentElement!).findByRole("link", { name })).toHaveAttribute("href", expect.stringContaining("glossary"));
    }
  });

  it("explains a malformed corpus address in plain words instead of the validation message", async () => {
    renderCorpus({ [corpus]: { status: 422, body: { error: { code: "invalid_request", message: "bundle_id: String should match pattern" } } } });
    expect(await screen.findByRole("heading", { name: "Could not open this corpus" })).toHaveFocus();
    expect(screen.getByRole("alert")).toHaveTextContent("This address does not name a saved corpus");
    expect(screen.queryByText(/should match pattern/)).not.toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Return to saved corpora" })).toHaveAttribute("href", "/embeddings");
  });

  it("shows both training routes and opens the own-data choices by keyboard without sending a write", async () => {
    const user = userEvent.setup();
    const fetch = renderCorpus({}, "/embeddings");
    const start = await screen.findByRole("region", { name: "Prepare a corpus" });
    expect(within(start).getByRole("link", { name: "Train an embedding model from scratch" }))
      .toHaveAttribute("href", "/train?kind=embedding");
    expect(within(start).getByRole("link", { name: "Adapt a pretrained embedding model" }))
      .toHaveAttribute("href", "/train?kind=minilm");
    const own = within(start).getByRole("button", { name: "Use my own documents" });
    expect(own).toHaveAttribute("aria-expanded", "false");
    own.focus();
    await user.keyboard("{Enter}");
    expect(own).toHaveAttribute("aria-expanded", "true");
    const local = screen.getByRole("button", { name: "Prepare a local folder" });
    expect(local).toHaveFocus();
    expect(local).toHaveAttribute("aria-pressed", "false");
    await user.keyboard("{Enter}");
    await user.type(screen.getByLabelText("Folder on the lab machine"), "/fixtures/my-documents");
    await user.click(screen.getByText("Prepare or import your own corpus", { exact: true }));
    expect(own).toHaveAttribute("aria-expanded", "false");
    own.focus();
    await user.keyboard(" ");
    expect(local).toHaveFocus();
    expect(local).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByLabelText("Folder on the lab machine")).toHaveValue("/fixtures/my-documents");
    expect(fetch.mock.calls.filter(([, init]) => init?.method === "POST")).toHaveLength(0);
  });

  it("explains the missing Train family and opens a version-linked import without uploading", async () => {
    const user = userEvent.setup();
    const localCounts = { ...counts, families: 1, queries: 0, judgements: 0 };
    const fetch = renderCorpus({
      [corpus]: { body: { ...detail, source_kind: "local", label: "My notes", private: true, counts: localCounts,
        splits: { ...detail.splits, train: localCounts } } },
      [`${corpus}/passages?limit=12`]: { body: { items: [], next_after: null } },
    });
    const readiness = await screen.findByRole("region", { name: "What these saved passages can do" });
    expect(readiness).toHaveTextContent("1 Train family");
    expect(within(readiness).getByRole("link", { name: "Set up separate Train families" }))
      .toHaveAttribute("href", "/guides/embedding-lab#keep-related-examples-together-before-splitting");
    const importLink = within(readiness).getByRole("link", { name: "Import questions and grades" });
    importLink.focus();
    await user.keyboard("{Enter}");
    expect(await screen.findByLabelText("JSONL file")).toHaveFocus();
    expect(screen.getByRole("link", { name: "Back to this saved corpus" })).toHaveAttribute("href", `/embeddings/${id}`);
    await user.click(screen.getByText("Header for this saved version", { exact: true }));
    expect(screen.getByText(JSON.stringify({ type: "labels", version: 1, base_bundle_id: id, corpus_id: summary.corpus_id }))).toBeVisible();
    expect(fetch.mock.calls.filter(([, init]) => init?.method === "POST")).toHaveLength(0);
  });

  it("carries the exact eligible corpus version to training", async () => {
    renderCorpus({ [corpus]: { body: { ...detail, counts: { ...counts, eligible_training_queries: 1 } } } });
    expect(await screen.findByRole("link", { name: "Train an embedding model from scratch" }))
      .toHaveAttribute("href", `/train?kind=embedding&bundle=${id}`);
  });

  it("offers the authored corpus before the explanation and saves it only on request", async () => {
    const user = userEvent.setup();
    const fetch = renderCorpus({ [`POST ${api}/authored`]: { body: summary } }, "/embeddings");
    const action = await screen.findByRole("button", { name: "Open the field-station example" });
    const idea = screen.getByRole("region", { name: "What embedding search does" });
    expect(action.compareDocumentPosition(idea) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(fetch.mock.calls.filter(([path]) => path === api + "/authored")).toHaveLength(0);
    await user.click(action);
    expect(await screen.findByRole("heading", { name: "Field-station example" })).toHaveFocus();
    expect(fetch.mock.calls.filter(([path]) => path === api + "/authored")).toHaveLength(1);
  });
  it("links exact lookup and JSONL to their exercises without looking up or exporting", async () => {
    const user = userEvent.setup();
    const fetch = renderCorpus({});
    expect(await screen.findByRole("link", { name: "Try the exact-code exercise" })).toHaveAttribute("href", "/guides/embedding-lab#first-find-an-exact-code");
    const help = screen.getByRole("button", { name: "Help with the corpus export" });
    await user.click(help);
    const panel = screen.getByRole("region", { name: "About the corpus export" });
    expect(within(panel).getByRole("link", { name: "Repeat the export and import in the terminal" })).toHaveAttribute("href", "/guides/embedding-lab#repeat-preparation-outside-the-browser");
    expect(within(panel).getByText(/Selected trace JSON records calculations/)).toBeVisible();
    expect(fetch.mock.calls.some(([path]) => /exact-lookup|export/.test(String(path)))).toBe(false);
  });

  it("runs the exact lookup only on keyboard submit and shows both exact BRINE-410 results", async () => {
    const user = userEvent.setup();
    const fetch = renderCorpus({
      [`POST ${corpus}/exact-lookup`]: { body: { bundle_id: id, mode: "exact_id", matches: [first, second] } },
    });
    await user.click(await screen.findByRole("button", { name: "BRINE-410" }));
    expect(fetch.mock.calls.some(([path]) => String(path).endsWith("exact-lookup"))).toBe(false);
    await user.keyboard("{Enter}");
    const results = await screen.findByRole("list", { name: "Exact lookup matches" });
    expect(within(results).getAllByRole("listitem")).toHaveLength(2);
    expect(results).toHaveTextContent(first.preview);
    expect(results).toHaveTextContent(second.preview);
    expect(results).not.toHaveTextContent("BRINE-401");
    expectEveryControlExplained();
    await expectGlossaryAtFirstUseSoon();
  });

  it("keeps a sparse row ungraded and preserves both direct answers", async () => {
    const user = userEvent.setup();
    renderCorpus({ [`${corpus}/queries/prime`]: { body: answer } });
    await user.click(await screen.findByRole("button", { name: "Questions and grades" }));
    await user.selectOptions(await screen.findByLabelText("Saved question"), "prime");
    const rows = await screen.findByRole("list", { name: "Passage grades" });
    expect(within(rows).getAllByText("3 · Direct answer")).toHaveLength(2);
    const ungraded = within(rows).getByText("Rinse the sample tray").closest("li");
    expect(ungraded).toHaveTextContent("Ungraded");
    expect(ungraded).not.toHaveTextContent("0 · Irrelevant");
    expect(screen.getByText("2 of 3 passages judged")).toBeVisible();
    expectEveryControlExplained();
  });

  it("leaves an obsolete question response behind when selection changes", async () => {
    const user = userEvent.setup();
    const next = { ...question, id: "warning", text: "What lights up during a jam?" };
    let release!: () => void;
    let signal: AbortSignal | null | undefined;
    renderCorpus({
      [`${corpus}/queries?limit=12`]: { body: { items: [question, next], next_after: null } },
      [`${corpus}/queries/prime`]: init => new Promise(resolve => {
        signal = init?.signal;
        release = () => resolve({ body: answer });
      }),
      [`${corpus}/queries/warning`]: { body: { ...answer, ...next, judgements: [],
        inventory_count: 0, judged_count: 0, inventory_passage_ids: [], inventory_passages: [],
        answer_status: "declared_no_answer", answer_source: { kind: "independent_human", label: "Fixture reviewer", note: null } } },
    });
    await user.click(await screen.findByRole("button", { name: "Questions and grades" }));
    const questionField = await screen.findByLabelText("Saved question");
    await user.selectOptions(questionField, "prime");
    await user.selectOptions(questionField, "warning");
    expect(signal?.aborted).toBe(true);
    expect(await screen.findByText("Declared no answer")).toBeVisible();
    expect(screen.getByText(/Declaration source.*Fixture reviewer/)).toBeVisible();
    await act(async () => release());
    expect(screen.queryByRole("heading", { name: question.text })).not.toBeInTheDocument();
    expect(screen.getByRole("heading", { name: next.text })).toBeVisible();
  });

  it("uses original byte offsets across an omitted gap with non-ASCII text", async () => {
    const user = userEvent.setup();
    const excerpt = "Café 🧭\n\n> omitted\n\nretained tag <img src=https://example.invalid/a.png>";
    const bytes = new TextEncoder();
    const base = 58;
    const startLater = base + bytes.encode("Café 🧭\n\n> omitted\n\n").length;
    const end = base + bytes.encode(excerpt).length;
    renderCorpus({
      [`POST ${corpus}/exact-lookup`]: { body: { bundle_id: id, mode: "exact_id", matches: [first] } },
      [`${corpus}/passages/${first.id}`]: { body: { ...first, text: "Café 🧭\n\nretained tag <img src=https://example.invalid/a.png>",
        ranges: [[base, base + bytes.encode("Café 🧭").length], [startLater, end]],
        excerpt: { byte_start: base, byte_end: end, text: excerpt },
        source_revision: null, source_licence: "MIT", extraction_version: 1 } },
    });
    await user.click(await screen.findByRole("button", { name: "BRINE-410" }));
    await user.keyboard("{Enter}");
    const rows = await screen.findByRole("list", { name: "Exact lookup matches" });
    await user.click(within(rows).getByRole("button", { name: "Prime the brine pump" }));
    const inspector = await screen.findByRole("region", { name: "Passage inspector" });
    const original = within(inspector).getByLabelText("Original excerpt with retained byte ranges");
    expect([...original.querySelectorAll("mark")].map(mark => mark.textContent))
      .toEqual(["Café 🧭", "retained tag <img src=https://example.invalid/a.png>"]);
    expect(original).toHaveTextContent("> omitted");
    expect(inspector.querySelector("img")).toBeNull();
    expect(within(inspector).getByRole("heading")).toHaveFocus();
  });

  it("asks before opening a private passage and sends the confirmation the server requires", async () => {
    const user = userEvent.setup();
    const refused = { status: 403, body: { error: { code: "embedding_private_confirmation",
      message: "This corpus is private: its full passage text is shown only after you confirm.", hint: "Tick the box." } } };
    const fetch = renderCorpus({
      [corpus]: { body: { ...detail, private: true } },
      [`POST ${corpus}/exact-lookup`]: { body: { bundle_id: id, mode: "exact_id", matches: [first] } },
      [`${corpus}/passages/${first.id}`]: refused,
      [`${corpus}/passages/${first.id}?confirm_private=true`]: { body: { ...first, text: "BRINE-410 · Fill the cup.",
        ranges: [[0, 26]], excerpt: { byte_start: 0, byte_end: 26, text: "BRINE-410 · Fill the cup." },
        source_revision: null, source_licence: "MIT", extraction_version: 1 } },
    });
    await user.click(await screen.findByRole("button", { name: "BRINE-410" }));
    await user.keyboard("{Enter}");
    const rows = await screen.findByRole("list", { name: "Exact lookup matches" });
    await user.click(within(rows).getByRole("button", { name: "Prime the brine pump" }));
    const box = await screen.findByRole("checkbox", { name: "Show this private corpus's passages in full on this screen." });
    expect(box).toHaveFocus();
    expect(screen.queryByRole("region", { name: "Passage inspector" })).toBeNull();
    await user.click(box);
    const inspector = await screen.findByRole("region", { name: "Passage inspector" });
    expect(within(inspector).getByRole("heading")).toHaveFocus();
    expect(fetch.mock.calls.some(([url]) => String(url).endsWith(`/passages/${first.id}?confirm_private=true`))).toBe(true);
    // The corpus's record already says it is private, so the passage is never asked for unconfirmed.
    expect(fetch.mock.calls.some(([url]) => String(url).endsWith(`/passages/${first.id}`))).toBe(false);
    expectEveryControlExplained();
  });

  it("still asks when the server refuses a passage the page did not know was private", async () => {
    const user = userEvent.setup();
    renderCorpus({
      [`POST ${corpus}/exact-lookup`]: { body: { bundle_id: id, mode: "exact_id", matches: [first] } },
      [`${corpus}/passages/${first.id}`]: { status: 403, body: { error: { code: "embedding_private_confirmation",
        message: "This corpus is private: its full passage text is shown only after you confirm.", hint: "Tick the box." } } },
    });
    await user.click(await screen.findByRole("button", { name: "BRINE-410" }));
    await user.keyboard("{Enter}");
    const rows = await screen.findByRole("list", { name: "Exact lookup matches" });
    await user.click(within(rows).getByRole("button", { name: "Prime the brine pump" }));
    expect(await screen.findByRole("checkbox", { name: "Show this private corpus's passages in full on this screen." })).toHaveFocus();
  });

  it("drops a deferred preview when the byte limit changes and requires another preview after a stale save", async () => {
    const user = userEvent.setup();
    let release!: () => void;
    let previews = 0;
    renderCorpus({
      [`POST ${api}/preview`]: () => ++previews === 1
        ? new Promise(resolve => { release = () => resolve({ body: preview }); })
        : { body: preview },
      [`POST ${api}/prepare`]: { status: 409,
        body: { error: { code: "corpus_changed", message: "Different bytes", hint: "Preview again." } } },
    }, "/embeddings");
    await user.click(await screen.findByText("Prepare or import your own corpus"));
    await user.click(screen.getByRole("button", { name: "Prepare a local folder" }));
    await user.type(screen.getByLabelText("Folder on the lab machine"), "/fixtures/example");
    await user.click(screen.getByRole("button", { name: "Preview chunks" }));
    await user.selectOptions(screen.getByLabelText("Maximum passage size"), "512");
    await act(async () => release());
    expect(screen.queryByRole("button", { name: "Save corpus" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Preview chunks" }));
    await user.click(await screen.findByRole("button", { name: "Save corpus" }));
    expect(await screen.findByText("Source changed. Preview it again")).toBeVisible();
    expect(screen.getByRole("button", { name: "Save corpus" })).toBeDisabled();
    expectEveryControlExplained();
  });

  it("waits for a private acknowledgement and uses the attachment filename", async () => {
    const user = userEvent.setup();
    const anchor = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (this: HTMLAnchorElement) {
      expect(this.download).toBe("actual-attachment.jsonl");
    });
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL: vi.fn(() => "blob:test"), revokeObjectURL: vi.fn() }));
    const fetch = renderCorpus({
      [corpus]: { body: { ...detail, private: true } },
      [`POST ${corpus}/export`]: init => {
        expect(init?.body).toBe(JSON.stringify({ confirm_private: true }));
        return new Response("{}", { headers: { "Content-Disposition": 'attachment; filename="actual-attachment.jsonl"' } });
      },
    });
    await user.click(await screen.findByRole("button", { name: "Export JSONL" }));
    expect(fetch.mock.calls.some(([path]) => String(path).endsWith("/export"))).toBe(false);
    const confirm = screen.getByRole("button", { name: "Download private JSONL" });
    expect(confirm).toBeDisabled();
    await user.click(screen.getByRole("checkbox", { name: /includes source text, questions and judgements/i }));
    expectEveryControlExplained();
    confirm.focus();
    await user.keyboard("{Enter}");
    expect(await screen.findByText("JSONL download started")).toBeVisible();
    expect(screen.getByRole("button", { name: "Export JSONL" })).toHaveFocus();
    expect(anchor).toHaveBeenCalledTimes(1);
    anchor.mockRestore();
  });

  it("refreshes after cancelling an upload and ignores its possible late success", async () => {
    const user = userEvent.setup();
    let signal: AbortSignal | null | undefined;
    let release!: () => void;
    const fetch = renderCorpus({
      [`POST ${api}/import-jsonl`]: init => new Promise(resolve => {
        signal = init?.signal;
        release = () => resolve({ body: summary });
      }),
    }, "/embeddings");
    await user.click(await screen.findByText("Prepare or import your own corpus"));
    await user.click(screen.getByRole("button", { name: "Import JSONL" }));
    await user.upload(screen.getByLabelText("JSONL file"), new File(["{}\n"], "example.jsonl"));
    await user.click(screen.getByRole("button", { name: "Import selected file" }));
    const cancel = await screen.findByRole("button", { name: "Cancel upload" });
    expectEveryControlExplained();
    expect(screen.getByLabelText("JSONL file")).toBeDisabled();
    cancel.focus();
    await user.keyboard("{Enter}");
    expect(screen.getByLabelText("JSONL file")).toHaveFocus();
    expect(signal?.aborted).toBe(true);
    await act(async () => release());
    expect(screen.getByRole("heading", { name: "Prepare a corpus" })).toBeVisible();
    await user.click(screen.getByRole("button", { name: "Refresh catalogue" }));
    expect(fetch.mock.calls.filter(([path]) => path === api)).toHaveLength(2);
  });

  it("keeps a catalogue page with damaged IDs visible and can load healthy entries afterwards", async () => {
    const user = userEvent.setup();
    renderCorpus({
      [api]: { body: { items: [], unavailable: [{ bundle_id: "damaged", error: { code: "damaged",
        message: "This saved corpus could not be opened safely.", hint: "Import a verified JSONL backup." } }],
        next_after: "damaged" } },
      [`${api}?after=damaged`]: { body: { items: [summary], unavailable: [], next_after: null } },
    }, "/embeddings");
    expect(await screen.findByText("Import a verified JSONL backup.")).toBeVisible();
    expect(screen.queryByText("No saved corpora yet")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Load more corpora" }));
    expect(await screen.findByRole("link", { name: "Field-station example" })).toBeVisible();
    expect(screen.getByRole("link", { name: "damaged" })).toBeVisible();
  });
});
