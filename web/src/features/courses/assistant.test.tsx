/**
 * Course 3's live pieces on their own: looking for Ollama (absent, not set up for the lab,
 * ready), which always offers the fixed script; and a saved word search read back by its
 * question, or the step's empty state when there is none; and a browser run's claim set
 * beside the basket it left.
 */
import { QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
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
