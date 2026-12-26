import { renderHook, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { QueryClientProvider } from "@tanstack/react-query";
import { afterEach, expect, it, vi } from "vitest";
import type { RunInfo, TokeniserInfo } from "../api/types";
import { fakeFetch } from "../test/fakes";
import { testQueryClient } from "../test/render";
import { ID_LENGTHS, noNames, runLabel, runName, runOptionLabel, shortId, tokeniserName, tokeniserOptionLabel, useRecordNames } from "./recordNames";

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

it("shortens an id to one length for each kind of record, always from its start", () => {
  const id = "3e7327cbc2c4d1e0f9a8b7c6d5e4f3a2";
  expect(shortId(id, "run")).toBe("3e7327");
  expect(shortId(id, "dataset")).toBe("3e7327");
  expect(shortId(id, "tokeniser")).toBe("3e7327");
  expect(shortId(id, "countModel")).toBe("3e7327");
  expect(shortId(id, "knowledge")).toBe("3e7327cb");
  expect(shortId(id, "agentRun")).toBe("3e7327cb");
  expect(shortId(id, "thinkingRun")).toBe("3e7327cb");
  expect(shortId(id, "digest")).toBe("3e7327cbc2c4");
  expect(shortId(id, "revision")).toBe("3e7327cbc2c4");
  expect(shortId(id, "machine")).toBe("3e7327cbc2c4");
  for (const kind of Object.keys(ID_LENGTHS) as (keyof typeof ID_LENGTHS)[]) expect(id.startsWith(shortId(id, kind))).toBe(true);
});

it("names a run on its own as its picker does", () => {
  const named = run("3e7327cbc2c4", { dataset_id: "d1", tokeniser_id: "t1" });
  expect(runLabel(named, names)).toBe("Review hen story · byte-pair tokeniser · 3e7327");
  expect(runLabel(run("123456789abc", {}), noNames)).toBe("Run 123456");
});

// Golden labels for every case Compare runs and the storage space picture name a run in
// (lab-9kg): both call this one function, so the same run reads the same on both.
it.each([
  ["named by its record", run("3e7327cbc2c4", { trained_on: { dataset_name: "Recorded name" } }), "Recorded name · 3e7327"],
  ["named from the lists", run("3e7327cbc2c4", { dataset_id: "d1", tokeniser_id: "t1" }), "Review hen story · byte-pair tokeniser · 3e7327"],
  ["unnamed", run("123456789abc", {}), "Run 123456"],
  ["naming a dataset the lab no longer lists", run("123456789abc", { dataset_id: "gone", tokeniser_id: "gone" }), "Run 123456"],
  ["archived", { ...run("3e7327cbc2c4", { dataset_id: "d1" }), archived: true, archive_bytes: 2_000_000 }, "Review hen story · 3e7327"],
  ["missing from the runs list (storage knows only its id)", { id: "abcdef012345", config: {} }, "Run abcdef"],
  ["on a named location", run("3e7327cbc2c4", { dataset_id: "d1", checkpoint_location_name: "Office NAS", token_location_name: "Second token folder" }), "Review hen story · 3e7327"],
  ["in an experiment, named", { ...run("3e7327cbc2c4", { dataset_id: "d1", tokeniser_id: "t1" }), experiment: { id: "e", name: "No MLP", role: "variant" } }, "Review hen story · byte-pair tokeniser · variant · 3e7327"],
  ["in an experiment, unnamed", { ...run("123456789abc", {}), experiment: { id: "e", name: "No MLP", role: "baseline" } }, "Run 123456 · baseline"],
] as const)("labels a run %s", (_, record, label) => {
  expect(runLabel(record as Parameters<typeof runLabel>[0], names)).toBe(label);
});

it("starts an unnamed run with the word it is given, so a screen can keep the run's kind", () => {
  expect(runLabel(run("123456789abc", {}), noNames, { unnamed: "Embedding run" })).toBe("Embedding run 123456");
  expect(runLabel({ ...run("123456789abc", {}), experiment: { id: "e", name: "No MLP", role: "variant" } }, noNames, { unnamed: "GPT run" }))
    .toBe("GPT run 123456 · variant");
  // A named run reads as everywhere else.
  expect(runLabel(run("3e7327cbc2c4", { dataset_id: "d1" }), names, { unnamed: "GPT run" })).toBe("Review hen story · 3e7327");
});

it("names a run by its id alone when asked, for a screen that gives the name elsewhere", () => {
  const named = { ...run("3e7327cbc2c4", { dataset_id: "d1", trained_on: { dataset_name: "Recorded name" } }), experiment: { id: "e", name: "No MLP", role: "variant" as const } };
  expect(runLabel(named, names, { idOnly: true })).toBe("Run 3e7327 · variant");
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
