import { screen, within } from "@testing-library/react";
import { expect, it } from "vitest";
import { renderWithApp } from "../../test/render";
import userEvent from "@testing-library/user-event";
import { PromptEvidence } from "./PromptEvidence";
import { preview } from "./testEvidence";
import type { PromptArm, PromptPreview } from "./types";

it("separates the assembled source from the real suffix, including unknown characters", () => {
  const text = "old|part🪶|full";
  let byte = 0;
  const pieces = Array.from(text, (character, index) => {
    const start = byte;
    byte += new TextEncoder().encode(character).length;
    return { id: index, text: character === "🪶" ? "�" : character, byte_start: start, byte_end: byte,
      kind: character === "🪶" ? "unknown" : "piece" };
  });
  const arm: PromptArm = { ...preview.arms[0] as PromptArm, text, ids: pieces.map(p => p.id), pieces,
    decoded_input: "old|part�|full", first_window_decoded_input: "rt�|full",
    segments: [{ kind: "passage", start: 0, end: 4, chunk_id: "old" },
      { kind: "passage", start: 4, end: 10, chunk_id: "partial" },
      { kind: "passage", start: 10, end: 14, chunk_id: "full" }],
    included_chunk_ids: ["old", "partial", "full"],
    context: { ...preview.arms[0]!.context as PromptArm["context"], capacity: 8, input_tokens: 14,
      effective_first_tokens: 8, omitted_input_tokens: 6, unknown_tokens: 1, strict_through_output: false, window_policy: "take_suffix" },
    passage_windows: [{ chunk_id: "old", token_start: 0, token_end: 4, first_window: "omitted" },
      { chunk_id: "partial", token_start: 4, token_end: 10, first_window: "partial" },
      { chunk_id: "full", token_start: 10, token_end: 14, first_window: "full" }],
  };
  renderWithApp(<PromptEvidence preview={{ ...preview, arms: [arm] } as PromptPreview} level="Beginner" />);
  expect(screen.getByLabelText("Decoded first input window")).toHaveTextContent("rt�|full");
  expect(screen.getByLabelText("Assembled source text for Model with RAG")).toHaveTextContent(text);
  expect(screen.getByLabelText("Assembled source text for Model with RAG").querySelector('[data-window="omitted"]')).toHaveTextContent("old|");
  expect(screen.getByText(/6 tokens from the beginning are outside/)).toBeVisible();
  expect(within(screen.getByRole("table", { name: "Passage visibility in the first input window" })).getByText("Partly visible")).toBeVisible();
});

it("does not invent a decoded suffix for older saved evidence", () => {
  const arm = { ...preview.arms[0], context: { ...preview.arms[0]!.context, omitted_input_tokens: 1 } };
  renderWithApp(<PromptEvidence preview={{ ...preview, arms: [arm] } as PromptPreview} level="Beginner" />);
  expect(screen.getByText(/This older receipt did not save the decoded first window/)).toBeVisible();
  expect(screen.queryByLabelText("Decoded first input window")).not.toBeInTheDocument();
});

it("explains segment origins and overlapping token counts without double-counting the input", async () => {
  const arm: PromptArm = { ...preview.arms[0] as PromptArm, text: "éAB", ids: [7, 8],
    pieces: [{ id: 7, text: "éA", byte_start: 0, byte_end: 3, kind: "piece" },
      { id: 8, text: "B", byte_start: 3, byte_end: 4, kind: "piece" }],
    segments: [{ kind: "instructions", start: 0, end: 1, chunk_id: null },
      { kind: "question", start: 1, end: 3, chunk_id: null }],
    context: { ...preview.arms[0]!.context as PromptArm["context"], input_tokens: 2, omitted_input_tokens: 1 },
  };
  renderWithApp(<PromptEvidence preview={{ ...preview, arms: [arm] } as PromptPreview} level="Beginner" />);
  const table = screen.getByRole("table", { name: "Where this model input comes from" });
  const rows = within(table).getAllByRole("row");
  expect(rows[1]).toHaveTextContent("Model lab’s prompt builder");
  expect(within(rows[1]!).getAllByRole("cell").map(cell => cell.textContent).slice(-3)).toEqual(["1", "1", "0"]);
  expect(within(rows[2]!).getAllByRole("cell").map(cell => cell.textContent).slice(-3)).toEqual(["2", "2", "1"]);
  expect(screen.getByText(/A token crossing a segment boundary/)).toBeVisible();
  await userEvent.click(within(screen.getByRole("group", { name: "Input segments" })).getByRole("button", { name: "Question" }));
  expect(screen.getByRole("region", { name: "Selected input segment" })).toHaveTextContent("Your question from the saved search");
  expect(screen.getByRole("region", { name: "Selected input segment" })).toHaveTextContent("AB");
  expect(within(screen.getByLabelText("Selected segment counts")).getAllByRole("definition").map(cell => cell.textContent)).toEqual(["2", "2", "1"]);
});

it("labels unavailable segment token counts instead of estimating Ollama internals", async () => {
  const arm: PromptArm = { ...preview.arms[0] as PromptArm, pieces: undefined,
    context: { ...preview.arms[0]!.context as PromptArm["context"], input_tokens: null, tokenisation: "provider_internal_unknown" } };
  renderWithApp(<PromptEvidence preview={{ ...preview, arms: [arm] } as PromptPreview} level="Beginner" />);
  const table = screen.getByRole("table", { name: "Where this model input comes from" });
  expect(within(table).getAllByText("Unavailable")).toHaveLength(2);
  await userEvent.click(screen.getByText("What is absent, what changes, and what does this cost?"));
  expect(screen.getByText(/No earlier conversation or callable tools/)).toBeVisible();
  expect(screen.getByText(/Electricity use and a monetary cost are not measured/)).toBeVisible();
  expect(screen.getByRole("link", { name: "Follow one question through saved inputs" })).toHaveAttribute("href",
    "/guides/concepts-context#follow-one-question-through-saved-inputs");
});
