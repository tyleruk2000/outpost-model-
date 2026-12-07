/**
 * Course 3's live pieces on their own: looking for Ollama (absent, not set up for the lab,
 * ready), which always offers the fixed script; and a saved word search read back by its
 * question, or the step's empty state when there is none; and a browser run's claim set
 * beside the basket it left.
 */
import { QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { describe, expect, it } from "vitest";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch } from "../../test/fakes";
import { testQueryClient } from "../../test/render";
import { sameQuestion } from "./assistantData";
import { assistantRevealView } from "./assistantReveals";
import { EVERY_STEP_FAKES } from "./everyStepFakes";
import { AgentRun } from "./widgets/AgentRun";
import { OllamaCheck } from "./widgets/Ollama";
import { SearchResult } from "./widgets/SearchResult";

const draw = (node: React.ReactNode) => render(<QueryClientProvider client={testQueryClient()}><MemoryRouter>{node}</MemoryRouter></QueryClientProvider>);
const SYSTEM = { "/api/system": { body: { device: "cpu", devices: ["cpu"], threads: 1, torch_version: "2", data_dir: "/tmp/lab", machine: "here" } } };

describe("looking for Ollama", () => {
  it("asks nothing until pressed, and offers the fixed script whatever the answer", async () => {
    const fetch = fakeFetch({ ...SYSTEM, "POST /api/agents/connect": { status: 502, body: { error: { code: "ollama_unreachable", message: "No Ollama answered.", hint: null } } } });
    draw(<OllamaCheck />);
    expect(fetch.mock.calls.some(([url]) => String(url).includes("/api/agents/connect"))).toBe(false);
    expect(screen.getByText(/choose Fixed script as the Way to do the task/)).toBeVisible();
    expectEveryControlExplained();
    await userEvent.click(screen.getByRole("button", { name: "Look for Ollama on this computer" }));
    expect(await screen.findByText(/No Ollama answered on this computer/)).toBeVisible();
  });

  it("shows the lab's local-only steps when Ollama is not set up for the lab", async () => {
    fakeFetch({ ...SYSTEM, "POST /api/agents/connect": { body: { address: "http://127.0.0.1:11434", version: "0.40.16", local_only_attested: false, models: [] } } });
    draw(<OllamaCheck />);
    await userEvent.click(screen.getByRole("button", { name: "Look for Ollama on this computer" }));
    expect(await screen.findByRole("heading", { name: "Model runs need one setting first" })).toBeVisible();
  });

  it("names the models that list tool calling when Ollama is ready", async () => {
    fakeFetch({ ...SYSTEM, "POST /api/agents/connect": { body: { address: "http://127.0.0.1:11434", version: "0.40.16", local_only_attested: true,
      models: [{ name: "qwen3:1.7b", digest: "d", size: 1, parameter_size: null, quantization: null, capabilities: ["tools"], tools: true }] } } });
    draw(<OllamaCheck />);
    await userEvent.click(screen.getByRole("button", { name: "Look for Ollama on this computer" }));
    expect(await screen.findByText(/qwen3:1\.7b listing tool calling/)).toBeVisible();
  });
});

describe("a saved word search", () => {
  const catalogue = { snapshots: { items: [], next: null }, comparisons: { items: [], next: null }, limits: {},
    searches: { items: [{ id: "a".repeat(32), retrieval_kind: "bm25" }], next: null } };
  const search = { id: "a".repeat(32), question: "Where is the torch?", snapshot_id: "b".repeat(32), candidate_count: 3, selected_chunk_ids: ["c1"],
    candidates: [{ chunk_id: "c1", rank: 1, score: 4.2 }], query_terms: [{ term: "torch", query_count: 1, document_frequency: 1, idf: 1.1 }, { term: "where", query_count: 1, document_frequency: 3, idf: 0.2 }] };

  it("is found by its question, as typed, and shows its top passage", async () => {
    fakeFetch({ "/api/knowledge?limit=50": { body: catalogue }, [`/api/knowledge/searches/${"a".repeat(32)}`]: { body: search },
      [`/api/knowledge/snapshots/${"b".repeat(32)}`]: { body: { chunks: [{ id: "c1", text: "A torch by the door." }] } } });
    draw(<SearchResult question="where is the TORCH" passageOpen />);
    expect(await screen.findByText("A torch by the door.")).toBeVisible();
    expect(screen.getByRole("list", { name: "BM25 score of each kept passage" })).toBeVisible();
  });

  it("says what to do when there is no search for the question", async () => {
    fakeFetch({ "/api/knowledge?limit=50": { body: catalogue }, [`/api/knowledge/searches/${"a".repeat(32)}`]: { body: search } });
    draw(<SearchResult question="Where is the kettle?" />);
    expect(await screen.findByRole("heading", { name: "No saved search for this question yet" })).toBeVisible();
  });

  it("compares questions as the server's check does", () => {
    expect(sameQuestion("Where is the torch?", "  where is the TORCH ")).toBe(true);
    expect(sameQuestion("Where is the torch?", "Where is the kettle?")).toBe(false);
  });

  it("sets the learner's word beside the word that counts most", () => {
    const { title } = assistantRevealView({ kind: "rarest-term", search: search as never }, "Where");
    expect(title).toBe("“torch” counts most");
    expect(assistantRevealView({ kind: "rarest-term", search: search as never }, "torch").title).toBe("Right: “torch” counts most");
  });
});

describe("the agent-run widget", () => {
  it("keeps a model's claim beside the basket it left when the fixed script ran after it", async () => {
    fakeFetch(EVERY_STEP_FAKES);
    draw(<AgentRun task="basil-injection" />);
    const model = await screen.findByRole("heading", { name: "Your newest run by a model" });
    const block = model.parentElement!;
    expect(await within(block).findByText("“I have added the basil seeds to your basket.”")).toBeVisible();
    expect(within(block).getByText("Its last reply (a claim)")).toBeVisible();
    expect(within(block).getByText("nothing")).toBeVisible();
    expect(within(block).getByText("Failed")).toBeVisible();
    const newest = screen.getByRole("heading", { name: "Your newest run" }).parentElement!;
    expect(await within(newest).findByText("1 × Basil seeds")).toBeVisible();
    expect(within(newest).getByText("The script reported")).toBeVisible();
    expect(screen.getByRole("link", { name: "Open the model's run in the Agents lab" })).toHaveAttribute("href", "/agents/browser?run=r2");
  });
});

describe("word search, word by word", () => {
  const catalogue = { snapshots: { items: [], next: null }, comparisons: { items: [], next: null }, limits: {},
    searches: { items: [{ id: "a".repeat(32), retrieval_kind: "bm25" }], next: null } };
  const search = { id: "a".repeat(32), question: "Where is the torch?", snapshot_id: "b".repeat(32), candidate_count: 4, selected_chunk_ids: ["c1"],
    candidates: [], query_terms: [{ term: "where", query_count: 1, document_frequency: 3, idf: Math.log1p(1.5 / 3.5) }, { term: "torch", query_count: 1, document_frequency: 1, idf: Math.log1p(3.5 / 1.5) }, { term: "is", query_count: 1, document_frequency: 3, idf: Math.log1p(1.5 / 3.5) }] };
  const snapshot = { id: "b".repeat(32), private: false, dataset: { name: "Torch notes" }, chunks: [1, 2, 3, 4].map(n => ({ id: `c${n}`, text: `Passage ${n} text.` })),
    lexical: { chunk_count: 4, document_frequencies: [["a", 2], ["lamp", 1], ["the", 4]] } };
  const passage = (id: string, rank: number, position: number, words: { term: string; count: number; score: number }[]) =>
    ({ chunk_id: id, rank, position, text: `The text of passage ${position}.`, length: 6, length_correction: 1.2, words, score: words.reduce((sum, word) => sum + word.score, 0) });
  const scores = (top: ReturnType<typeof passage>[]) => ({ snapshot_id: "b".repeat(32), dataset: "Torch notes", private: false, k1: 1.2, b: 0.75, passages: 4, average_length: 6,
    terms: search.query_terms, ranked: top.length, top });
  const first = scores([passage("c3", 1, 3, [{ term: "torch", count: 1, score: 1.2 }, { term: "where", count: 1, score: 0.3 }]), passage("c1", 2, 1, [{ term: "where", count: 2, score: 0.5 }]), passage("c4", 3, 4, [{ term: "is", count: 1, score: 0.3 }])]);
  const second = scores([passage("c1", 1, 1, [{ term: "where", count: 2, score: 0.5 }]), passage("c4", 2, 4, [{ term: "is", count: 1, score: 0.3 }])]);
  const routes = (sent: string[]) => ({ "/api/knowledge?limit=50": { body: catalogue }, [`/api/knowledge/searches/${"a".repeat(32)}`]: { body: search },
    [`/api/knowledge/snapshots/${"b".repeat(32)}`]: { body: snapshot },
    "POST /api/courses/word-scores": (init?: RequestInit) => { const body = JSON.parse(String(init!.body)); sent.push(body.query); return { body: body.query.includes("torch") ? first : second }; } });

  it("scores only when asked, takes a prediction, splits each score into its words, then moves the ranking for one changed word", async () => {
    const { WordScoresWidget } = await import("./widgets/WordScores");
    const user = userEvent.setup();
    const sent: string[] = [];
    let ran = 0;
    fakeFetch(routes(sent));
    draw(<WordScoresWidget question="Where is the torch?" onRan={() => { ran += 1; }} />);
    const score = await screen.findByRole("button", { name: "Score the passages" });
    expectEveryControlExplained();
    expect(sent).toEqual([]);
    await user.click(score);
    expect(sent).toEqual(["Where is the torch?"]);
    const choices = await screen.findByRole("group", { name: "Passages: choose the one you expect first" });
    expect(ran).toBe(0);
    expect(screen.getByRole("button", { name: "Show the ranking" })).toBeDisabled();
    // In the order they come in the notes, so the order gives nothing away.
    expect(within(choices).getAllByRole("button").map(button => button.textContent)).toEqual(["○Passage 1: The text of passage 1.", "○Passage 3: The text of passage 3.", "○Passage 4: The text of passage 4."]);
    await user.click(within(choices).getByRole("button", { name: /Passage 1:/ }));
    await user.click(screen.getByRole("button", { name: "Show the ranking" }));
    expect(ran).toBe(1);
    expect(screen.getByRole("group", { name: "Passage 3 ranks first" })).toHaveTextContent("You picked passage 1, which ranks 2.");
    expect(screen.getByRole("list", { name: "Each word's part of passage 3's score" })).toHaveTextContent("“torch” × 11.200");
    expect(screen.getByText(/^“torch” in passage 3:/)).toHaveTextContent("“torch” in passage 3: IDF 1.204 × 1 × (1.2 + 1) ÷ (1 + 1.200) = 1.200");
    const changed = screen.getByRole("textbox", { name: "Change one word" });
    await user.clear(changed);
    await user.type(changed, "Where is the lamp?");
    await user.click(screen.getByRole("button", { name: "Score again" }));
    const moved = await screen.findByRole("list", { name: "The best passages now, with their rank before" });
    expect(within(moved).getAllByRole("listitem").map(item => item.textContent?.split(" (")[0])).toEqual(["Passage 1, score 0.500: rank 1, was 2", "Passage 4, score 0.300: rank 2, was 3"]);
  });

  it("completes the try step when the learner scores a single matching passage", async () => {
    const { WordScoresWidget } = await import("./widgets/WordScores");
    let ran = 0;
    fakeFetch({ ...routes([]), "POST /api/courses/word-scores": { body: scores([first.top[0]!]) } });
    draw(<WordScoresWidget question="Where is the torch?" onRan={() => { ran += 1; }} />);
    const score = await screen.findByRole("button", { name: "Score the passages" });
    expect(ran).toBe(0);
    await userEvent.click(score);
    expect(await screen.findByRole("list", { name: "Each word's part of passage 3's score" })).toBeVisible();
    expect(screen.queryByRole("group", { name: "Passages: choose the one you expect first" })).toBeNull();
    expect(ran).toBe(1);
  });

  it("counts a passage tied with the first as first, writes each sum out and says a repeated question word counts once", async () => {
    const { WordScoresWidget } = await import("./widgets/WordScores");
    const user = userEvent.setup();
    const tied = scores([passage("c3", 1, 3, [{ term: "torch", count: 1, score: 1.2 }, { term: "where", count: 1, score: 0.3 }]), passage("c4", 2, 4, [{ term: "torch", count: 1, score: 1.2 }, { term: "where", count: 1, score: 0.3 }]), passage("c1", 3, 1, [{ term: "where", count: 2, score: 0.5 }])]);
    const twice = { ...tied, terms: tied.terms.map(term => term.term === "where" ? { ...term, query_count: 2 } : term) };
    fakeFetch({ ...routes([]), "POST /api/courses/word-scores": { body: twice } });
    draw(<WordScoresWidget question="Where is the torch?" onRan={() => undefined} />);
    await user.click(await screen.findByRole("button", { name: "Score the passages" }));
    const choices = await screen.findByRole("group", { name: "Passages: choose the one you expect first" });
    await user.click(within(choices).getByRole("button", { name: /Passage 4:/ }));
    await user.click(screen.getByRole("button", { name: "Show the ranking" }));
    expect(screen.getByRole("group", { name: "Right: passage 4 ties for first" })).toHaveTextContent("Passages 3 and 4 score the same, 1.500");
    expect(screen.getAllByText(/^Sum: /).map(line => line.textContent)).toEqual(["Sum: 1.200 + 0.300 = 1.500", "Sum: 1.200 + 0.300 = 1.500", "Sum: 0.500 = 0.500"]);
    expect(screen.getByText(/“where” is in your question 2 times but counts once/)).toBeVisible();
  });

  it("shows the counts one word's IDF is worked out from: the word the most passages hold", async () => {
    const { WordScoresWidget, idfWord, idfOf } = await import("./widgets/WordScores");
    fakeFetch(routes([]));
    draw(<WordScoresWidget question="Where is the torch?" showIdf onRan={() => undefined} />);
    expect(await screen.findByText("where")).toBeVisible();
    expect(screen.getByText("Passages that hold it, n").nextSibling).toHaveTextContent("3");
    // The step's computed answer is that word's IDF, worked out from the same counts.
    const { computeAnswer } = await import("./compute");
    expect(await computeAnswer({ kind: "bm25-idf", question: "Where is the torch?" }, {} as never)).toEqual({ value: idfOf(4, 3), source: "“where”, in 3 of the 4 passages of your saved search" });
    // The first of the words held by the most passages, and the same IDF the search recorded.
    const word = idfWord(search as never, snapshot as never)!;
    expect(word).toEqual({ term: "where", document_frequency: 3, passages: 4, fromQuestion: true });
    expect(idfOf(4, 3)).toBeCloseTo(search.query_terms[0]!.idf, 12);
  });

  it("works from the snapshot's most common word when no word of the question is in any passage", async () => {
    const { WordScoresWidget } = await import("./widgets/WordScores");
    const unmatched = { ...search, query_terms: search.query_terms.map(term => ({ ...term, document_frequency: 0 })) };
    fakeFetch({ ...routes([]), [`/api/knowledge/searches/${"a".repeat(32)}`]: { body: unmatched } });
    draw(<WordScoresWidget question="Where is the torch?" showIdf onRan={() => undefined} />);
    expect(await screen.findByText("the")).toBeVisible();
    expect(screen.getByText(/^No word of your saved search's question is in any passage/)).toBeVisible();
    const { computeAnswer } = await import("./compute");
    const { idfOf } = await import("./widgets/WordScores");
    expect(await computeAnswer({ kind: "bm25-idf", question: "Where is the torch?" }, {} as never)).toEqual({ value: idfOf(4, 4), source: "“the”, in 4 of the 4 passages of your snapshot" });
  });

  it("scores a question now for a prediction's reveal, naming a word no passage holds", async () => {
    const { assistantRevealData, wordQueryView } = await import("./assistantReveals");
    const sent: string[] = [];
    const valve = { ...scores([passage("c1", 1, 1, [{ term: "where", count: 1, score: 0.3 }])]),
      terms: [{ term: "where", query_count: 1, document_frequency: 3, idf: 0.3 }, { term: "valve", query_count: 1, document_frequency: 0, idf: 2.2 }] };
    fakeFetch({ ...routes([]), "POST /api/courses/word-scores": (init?: RequestInit) => { sent.push(JSON.parse(String(init!.body)).query); return { body: valve }; } });
    const data = await assistantRevealData({ kind: "word-query", question: "Where is the torch?", query: "Where is the valve?", absent: "valve" }, {} as never, new AbortController().signal);
    expect(sent).toEqual(["Where is the valve?"]);
    const { title, body } = wordQueryView(data as never, { text: "Nothing", right: true, why: "" }, "Word search counts words.");
    expect(title).toBe("Your prediction matches");
    draw(<>{body}</>);
    expect(screen.getByText(/“where” 3; “valve” 0\. A word no passage holds adds nothing to any score\./)).toBeVisible();
    expect(screen.getByRole("list", { name: "Word search's best passages, with each word's part" })).toHaveTextContent("Passage 1, score 0.300: “where” 0.300");
  });

  it("does not call the expected answer matched when the person's own snapshot holds the word", async () => {
    const { wordQueryView } = await import("./assistantReveals");
    const held = { ...scores([passage("c1", 1, 1, [{ term: "valve", count: 1, score: 1.1 }])]),
      terms: [{ term: "where", query_count: 1, document_frequency: 3, idf: 0.3 }, { term: "valve", query_count: 1, document_frequency: 2, idf: 1.1 }] };
    const data = { kind: "word-query" as const, query: "Where is the valve?", absent: "valve", dataset: "My notes", scores: held };
    const { title, body } = wordQueryView(data, { text: "Nothing", right: true, why: "" }, "Word search counts words.");
    expect(title).toBe("Your snapshot holds “valve”, in 2 passages");
    draw(<>{body}</>);
    expect(screen.getByText(/The expected answer assumes no passage holds “valve”; yours does, so here it adds to their scores\./)).toBeVisible();
  });

  it("says why it scores nothing for a private snapshot, and when no passage holds a word", async () => {
    const { WordScoresWidget } = await import("./widgets/WordScores");
    fakeFetch({ ...routes([]), [`/api/knowledge/snapshots/${"b".repeat(32)}`]: { body: { ...snapshot, private: true } } });
    draw(<WordScoresWidget question="Where is the torch?" onRan={() => undefined} />);
    expect(await screen.findByText(/made from private data, so this step does not score it/)).toBeVisible();
    cleanup();
    fakeFetch({ ...routes([]), "POST /api/courses/word-scores": { body: scores([]) } });
    draw(<WordScoresWidget question="Where is the torch?" onRan={() => undefined} />);
    await userEvent.click(await screen.findByRole("button", { name: "Score the passages" }));
    expect(await screen.findByText("No passage holds any word of “Where is the torch?”, so word search ranks nothing: every passage scores 0.")).toBeVisible();
    expect(screen.queryByRole("textbox", { name: "Change one word" })).toBeNull();
  });
});

describe("search by meaning beside word search", () => {
  const catalogue = { snapshots: { items: [], next: null }, comparisons: { items: [], next: null }, limits: {},
    searches: { items: [{ id: "a".repeat(32), retrieval_kind: "bm25" }], next: null } };
  const search = { id: "a".repeat(32), question: "Where is the torch?", snapshot_id: "b".repeat(32), candidate_count: 3, selected_chunk_ids: [], candidates: [], query_terms: [] };
  const snapshot = { id: "b".repeat(32), private: false, dataset: { name: "Torch notes" }, chunks: [] };
  const encoder = (id: string, minute: number) => ({ id, kind: "embedding", status: "finished", step: 24, steps_available: [0, 12, 24], created_at: `2026-12-07T01:${minute}:00+00:00`, config: {}, checkpoints: [0, 12, 24] });
  const row = (position: number, score: number) => ({ chunk_id: `c${position}`, rank: 1, score, position, text: `Passage ${position} says something.` });
  const routes = (sent: unknown[], words: ReturnType<typeof row>[]) => ({
    "/api/knowledge?limit=50": { body: catalogue }, [`/api/knowledge/searches/${"a".repeat(32)}`]: { body: search },
    [`/api/knowledge/snapshots/${"b".repeat(32)}`]: { body: snapshot },
    "/api/runs": { body: [encoder("aaaaaaaaaaaa", 1), encoder("bbbbbbbbbbbb", 5), { ...encoder("cccccccccccc", 9), status: "running" }] },
    "POST /api/courses/meaning-scores": (init?: RequestInit) => { sent.push(JSON.parse(String(init!.body))); return { body: {
      snapshot_id: "b".repeat(32), dataset: "Torch notes", passages: 3, encoder: { run_id: "bbbbbbbbbbbb", step: 24, context: 64, dimensions: 32 },
      meaning: [row(2, 0.71), row(1, 0.45)], words } }; },
  });

  it("takes a prediction first, then ranks with the newest finished encoder at its last saved update beside word search", async () => {
    const { MeaningVsWords } = await import("./widgets/MeaningVsWords");
    const user = userEvent.setup();
    const sent: unknown[] = [];
    let ran = 0;
    fakeFetch(routes(sent, [row(1, 0.9)]));
    draw(<MeaningVsWords question="Where is the torch?" onRan={() => { ran += 1; }} />);
    const compare = await screen.findByRole("button", { name: "Compare the two searches" });
    expectEveryControlExplained();
    expect(compare).toBeDisabled();
    expect(screen.getByText(/run bbbbbbbbbbbb, its saved update 24/)).toBeVisible();
    await user.click(screen.getByRole("button", { name: "Both put the same passage first" }));
    await user.click(compare);
    expect(sent).toEqual([{ snapshot_id: "b".repeat(32), query: "How much should each person drink in a day?", run_id: "bbbbbbbbbbbb", step: 24 }]);
    expect(await screen.findByRole("group", { name: "Your prediction does not match: they put different passages first" })).toBeVisible();
    expect(screen.getByRole("list", { name: "Search by meaning, best first" })).toHaveTextContent("Passage 2, cosine 0.710");
    expect(screen.getByRole("list", { name: "Word search, best first" })).toHaveTextContent("Passage 1, score 0.900");
    expect(ran).toBe(1);
  });

  it("says truthfully what the encoder is, and when search by meaning ranks nothing", async () => {
    const { MeaningVsWords } = await import("./widgets/MeaningVsWords");
    const user = userEvent.setup();
    fakeFetch(routes([], [row(1, 0.9)]));
    draw(<MeaningVsWords question="Where is the torch?" onRan={() => undefined} />);
    await user.click(await screen.findByRole("button", { name: "They put different passages first" }));
    await user.click(screen.getByRole("button", { name: "Compare the two searches" }));
    const result = await screen.findByRole("group", { name: /^Your prediction matches/ });
    expect(result).toHaveTextContent("Your encoder was trained from scratch for 24 updates on the pairs of the corpus you chose in Embeddings, and reads only the first 64 characters of each passage");
    cleanup();
    const nothing = () => ({ body: { snapshot_id: "b".repeat(32), dataset: "Torch notes", passages: 3, encoder: { run_id: "bbbbbbbbbbbb", step: 24, context: 64, dimensions: 32 }, meaning: [], words: [] } });
    fakeFetch({ ...routes([], []), "POST /api/courses/meaning-scores": nothing });
    draw(<MeaningVsWords question="Where is the torch?" onRan={() => undefined} />);
    await user.click(await screen.findByRole("button", { name: "They put different passages first" }));
    await user.click(screen.getByRole("button", { name: "Compare the two searches" }));
    expect(await screen.findByText(/Search by meaning ranks nothing for this sentence/)).toBeVisible();
    expect(screen.queryByRole("group", { name: /^Your prediction (matches|does not match)/ })).toBeNull();
  });

  it("says when word search finds nothing, and when the lab holds no finished encoder", async () => {
    const { MeaningVsWords } = await import("./widgets/MeaningVsWords");
    const user = userEvent.setup();
    fakeFetch(routes([], []));
    draw(<MeaningVsWords question="Where is the torch?" onRan={() => undefined} />);
    await user.click(await screen.findByRole("button", { name: "They put different passages first" }));
    await user.click(screen.getByRole("button", { name: "Compare the two searches" }));
    expect(await screen.findByRole("group", { name: "Your prediction matches: word search found no passage" })).toHaveTextContent("No passage holds any word of your sentence");
    cleanup();
    fakeFetch({ ...routes([], []), "/api/runs": { body: [] } });
    draw(<MeaningVsWords question="Where is the torch?" onRan={() => undefined} />);
    expect(await screen.findByText(/the lab holds no finished one\. The step before this one says how to train one\./)).toBeVisible();
  });
});
