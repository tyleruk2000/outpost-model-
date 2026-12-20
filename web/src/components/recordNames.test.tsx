import { renderHook, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { QueryClientProvider } from "@tanstack/react-query";
import { afterEach, expect, it, vi } from "vitest";
import type { RunInfo, TokeniserInfo } from "../api/types";
import { fakeFetch } from "../test/fakes";
import { testQueryClient } from "../test/render";
import { noNames, runName, runOptionLabel, tokeniserName, tokeniserOptionLabel, useRecordNames } from "./recordNames";

afterEach(() => vi.unstubAllGlobals());

const tokeniser = (id: string, type: string, vocab_size: number, dataset_id = "d1"): TokeniserInfo =>
  ({ id, type, vocab_size, dataset_id, status: "ready", created_at: "", error: null });
const run = (id: string, config: Record<string, unknown>): RunInfo =>
  ({ id, kind: "gpt", status: "finished", config, checkpoints: [0], snapshots: [] }) as unknown as RunInfo;
const names = {
  dataset: (id: unknown) => (id === "d1" ? "Review hen story" : null),
  tokeniser: (id: unknown) => (id === "t1" ? tokeniser("t1", "bpe", 300) : undefined),
};

it("names a tokeniser by its method and the dataset it was fitted on", () => {
  expect(tokeniserName(tokeniser("c2bce932076b", "bpe", 300), names)).toBe("Byte-pair · Review hen story");
  expect(tokeniserName(tokeniser("c2bce932076b", "bpe", 300), names, { size: true })).toBe("Byte-pair · Review hen story · 300 entries");
  // A dataset the lab no longer lists keeps its short id, so two tokenisers stay distinguishable.
  expect(tokeniserName(tokeniser("c2bce932076b", "char", 30, "abcdef123456"), names)).toBe("Character · dataset abcdef");
});

it("names a tokeniser choice among one dataset's tokenisers by its method, size and short id", () => {
  expect(tokeniserOptionLabel(tokeniser("abcdef123456", "bpe", 1300))).toBe("Byte-pair · 1,300 tokens · abcdef");
  expect(tokeniserOptionLabel(tokeniser("abcdef123456", "char", 1))).toBe("Character · 1 token · abcdef");
});

it("names a run by its dataset and tokeniser method, falling back to its short id", () => {
  const named = run("3e7327cbc2c4", { dataset_id: "d1", tokeniser_id: "t1", trained_on: { dataset_name: "Recorded name" } });
  expect(runName(named, names)).toBe("Recorded name · byte-pair tokeniser");
  expect(runName(run("3e7327cbc2c4", { dataset_id: "d1" }), names)).toBe("Review hen story");
  expect(runName(run("3e7327cbc2c4", {}), names)).toBeNull();
  expect(runOptionLabel(named, names, ["Finished"])).toBe("Recorded name · byte-pair tokeniser · Finished · 3e7327");
  expect(runOptionLabel(run("123456789abc", {}), noNames, ["Finished"])).toBe("Run 123456 · Finished");
});

it("reads both lists once and answers names from them", async () => {
  fakeFetch({
    "/api/datasets": { body: [{ id: "d1", name: "Review hen story" }] },
    "/api/tokenisers": { body: [tokeniser("t1", "char", 30)] },
  });
  const client = testQueryClient();
  const { result } = renderHook(() => useRecordNames(), {
    wrapper: ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>,
  });
  await waitFor(() => expect(result.current.dataset("d1")).toBe("Review hen story"));
  await waitFor(() => expect(result.current.tokeniser("t1")?.type).toBe("char"));
  expect(result.current.dataset("missing")).toBeNull();
});
