import { expect, it, vi } from "vitest";
import type { MicroscopeSelectionPair } from "../selection";
import { observePrompt, type PromptObservation, type PromptRequest } from "./promptApi";
import { readRecordedPrompt } from "./recordedPrompt";

vi.mock("./promptApi", () => ({ observePrompt: vi.fn() }));

const digest = "b".repeat(64);
const pair: MicroscopeSelectionPair = {
  primary: { runId: "abcdef123456", step: 0, revision: "a".repeat(64), confirmPrivate: true },
};
const body: PromptRequest = {
  position: null, window_policy: "require_fit", view: { kind: "prediction" },
  input: { kind: "ids", ids: [129, 10, 77], tokeniser_sha256: digest, supplied_window: { first: 5, total: 8 } },
};
const source = { tokeniser: { sha256: digest } };
const response = {
  input: { kind: "ids", ids: [129, 10, 77], first: 5, total: 8, position: 2, absolute_position: 7, inspector_crop: 0 },
  primary: { source }, comparison: null,
};

it("publishes a checked response only when it echoes the complete recorded input", async () => {
  const signal = new AbortController().signal;
  vi.mocked(observePrompt).mockResolvedValueOnce(response as PromptObservation);
  await expect(readRecordedPrompt(pair, body, signal)).resolves.toBe(response);
  const differences = [
    { ...response, input: { ...response.input, ids: [77, 10, 129] } },
    { ...response, input: { ...response.input, position: 1 } },
    { ...response, input: { ...response.input, inspector_crop: 1 } },
    { ...response, input: { ...response.input, total: 7 } },
    { ...response, primary: { source: { tokeniser: { sha256: "f".repeat(64) } } } },
  ];
  for (const different of differences) {
    vi.mocked(observePrompt).mockResolvedValueOnce(different as PromptObservation);
    await expect(readRecordedPrompt(pair, body, signal)).rejects.toMatchObject({ code: "prompt_identity_mismatch" });
  }
});
