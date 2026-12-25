/**
 * Typing a message draws only the box written in: the conversation above it, however
 * long, is not drawn again for each character (lab-d5e).
 */

import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { afterEach, expect, it, vi } from "vitest";
import type { ChatRequest, DatasetInfo, GenStep, KindInfo, RunInfo } from "../../api/types";
import { fakeFetch, streamResponse } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { clearChatHandoff } from "./chatHandoff";

const drawn = vi.hoisted(() => ({ transcript: 0, candidates: 0, view: 0 }));

vi.mock("./ChatView", async (original) => {
  const actual = await original<typeof import("./ChatView")>();
  return { ...actual, ChatView: (props: Parameters<typeof actual.ChatView>[0]) => { drawn.view += 1; return actual.ChatView(props); } };
});

vi.mock("./Transcript", async (original) => {
  const actual = await original<typeof import("./Transcript")>();
  return {
    ...actual,
    Transcript: (props: Parameters<typeof actual.Transcript>[0]) => {
      drawn.transcript += 1;
      return actual.Transcript(props);
    },
  };
});

vi.mock("./CandidatesPanel", async (original) => {
  const actual = await original<typeof import("./CandidatesPanel")>();
  return {
    ...actual,
    CandidatesPanel: (props: Parameters<typeof actual.CandidatesPanel>[0]) => {
      drawn.candidates += 1;
      return actual.CandidatesPanel(props);
    },
  };
});

const { ChatScreen } = await import("./ChatScreen");

const RUN = "aaaaaaaaaaaa";
const DATASET = "dddddddddddd";
const gpt: KindInfo = {
  id: "gpt", name: "Text generator (GPT)", capabilities: ["generate"],
  explore_panels: [], abilities: [], settings: { presets: {}, fields: [] },
};
const run: RunInfo = {
  id: RUN, kind: "gpt",
  config: { dataset_id: DATASET, tokeniser_id: "cccccccccccc", n_layer: 1, n_head: 1, n_embd: 4, block_size: 8 },
  status: "finished", step: 200, total_steps: 200, error: null, created_at: "2026-11-28T12:00:00+00:00",
  checkpoints: [100, 200], last_train_loss: null, last_val_loss: null,
};
const dataset: DatasetInfo = {
  id: DATASET, name: "Outpost docs", source_dir: null, files: [], skipped: [], train_chars: 10, val_chars: 1, created_at: "", preview: "",
};

function step(index: number, text: string): GenStep {
  return {
    index, token: { id: index + 1, text },
    candidates: [{ id: index + 1, text, logit: 1, prob: 0.9 }, { id: 90, text: "a", logit: 0, prob: 0.1 }],
    ms: 1, cache_used: true, computed_positions: 1, reused_positions: 0,
  };
}

const data = (event: unknown) => `data: ${JSON.stringify(event)}\n\n`;

/** A reply of twenty tokens ending at a new line. */
function reply(init: RequestInit | undefined) {
  const body = JSON.parse(String(init?.body)) as ChatRequest;
  const prompt = body.messages.map(message => `${message.role === "you" ? "You" : "Model"}: ${message.text}\n`).join("") + "Model:";
  const steps = Array.from({ length: 20 }, (_, index) => step(index, index === 19 ? "\n" : " w"));
  return streamResponse([data({ prompt, ids: [...prompt].map(char => char.charCodeAt(0)) }), ...steps.map(data),
    data({ done: true, text: " w".repeat(19), ids: steps.map(item => item.token.id), total_ms: 2 })]);
}

afterEach(() => clearChatHandoff());

it("does not draw the conversation again for each character typed", async () => {
  fakeFetch({
    "/api/runs": { body: [run] }, "/api/kinds": { body: [gpt] }, [`/api/datasets/${DATASET}`]: { body: dataset },
    "POST /api/chat": reply,
  });
  renderWithApp(<Routes><Route path="/chat/*" element={<ChatScreen />} /></Routes>, { path: `/chat?run=${RUN}` });
  const input = await screen.findByRole("textbox", { name: "Your message" });
  // A conversation of twelve messages, the replies shown token by token with their candidates.
  const sent = ["One", "Two", "Three", "Four", "Five", "Six"];
  for (const [index, text] of sent.entries()) {
    await userEvent.click(input);
    await userEvent.paste(text);
    await userEvent.click(screen.getByRole("button", { name: "Send" }));
    await waitFor(() => expect(screen.getAllByText(/Ended at the new line/)).toHaveLength(index + 1));
  }
  expect(screen.getByRole("checkbox", { name: "Inspect reply tokens" })).toBeChecked();
  await waitFor(() => expect(input).toBeEnabled());
  const before = { ...drawn };
  await userEvent.type(input, "A longer message");
  expect(input).toHaveValue("A longer message");
  // The counters work: the conversation was drawn as it arrived.
  expect(before.transcript).toBeGreaterThan(0);
  expect(before.candidates).toBeGreaterThan(0);
  // Only the composer holds the draft, so nothing above it is drawn again.
  expect(drawn).toEqual(before);
});
