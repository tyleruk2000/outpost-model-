import { QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import type { RunEvalRow, RunMetrics, RunStepRow } from "../../api/types";
import { eventSources, fakeEventSource, fakeFetch } from "../../test/fakes";
import { testQueryClient } from "../../test/render";
import { appendRows, FLUSH_MS, mergeRows, useRunMetrics } from "./metrics";

beforeEach(() => fakeEventSource());

function step(n: number, loss = 4 - n / 100): RunStepRow {
  return { type: "run.step", run_id: "r", step: n, loss, lr: 0.001, grad_norm: 1, tokens_per_s: 1000 };
}

function evalRow(n: number): RunEvalRow {
  return { type: "run.eval", run_id: "r", step: n, train_loss: 3, val_loss: 3.1, sample: "abc", layers: [] };
}

describe("mergeRows", () => {
  it("appends rows after the last step", () => {
    expect(mergeRows([step(1), step(2)], [step(3), step(4)]).map((row) => row.step)).toEqual([1, 2, 3, 4]);
  });

  it("does not duplicate a row it already has", () => {
    const merged = mergeRows([step(1), step(2)], [step(2), step(3)]);
    expect(merged.map((row) => row.step)).toEqual([1, 2, 3]);
  });

  it("drops later rows when a step comes again, as after carrying on from a checkpoint", () => {
    const merged = mergeRows([step(1), step(2), step(3), step(4)], [step(3, 9)]);
    expect(merged.map((row) => row.step)).toEqual([1, 2, 3]);
    expect(merged[2]?.loss).toBe(9);
  });

  it("returns the same array when there is nothing to add", () => {
    const rows = [step(1)];
    expect(mergeRows(rows, [])).toBe(rows);
  });
});

describe("appendRows", () => {
  it("preserves the exact-checkpoint publication hints when an update arrives", () => {
    const metrics: RunMetrics = { steps: [step(1)], evals: [],
      embedding_evals: [{ type: "run.embedding_eval", run_id: "r", step: 0, revision: "opaque", splits: {} }] };
    expect(appendRows(metrics, [step(2)], [])).toHaveProperty("embedding_evals", metrics.embedding_evals);
  });
  it("adds steps and evaluations, keeping each list's identity when it has nothing new", () => {
    const metrics: RunMetrics = { steps: [step(1)], evals: [evalRow(1)] };
    const next = appendRows(metrics, [step(2)], []);
    expect(next.steps.map((row) => row.step)).toEqual([1, 2]);
    expect(next.evals).toBe(metrics.evals);
  });

  it("returns the same object when nothing arrived", () => {
    const metrics: RunMetrics = { steps: [step(1)], evals: [] };
    expect(appendRows(metrics, [], [])).toBe(metrics);
  });
});

describe("runMetricsQuery", () => {
  it("merges rows heard while its fetch is on the way, losing and doubling none", async () => {
    let answer: (body: RunMetrics) => void = () => undefined;
    fakeFetch({ "/api/runs/r/metrics": () => new Promise((resolve) => (answer = (body) => resolve({ body }))) });
    const client = testQueryClient();
    const { result } = renderHook(() => useRunMetrics("r"), {
      wrapper: ({ children }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>,
    });
    // Rows 3 and 4 arrive while the fetch is out; the answer was read after row 3 was written.
    await waitFor(() => expect(eventSources).toHaveLength(1));
    act(() => {
      eventSources[0]?.emit(step(3));
      eventSources[0]?.emit(evalRow(3));
      eventSources[0]?.emit(step(4));
    });
    // The live buffer is flushed before the answer comes, while there is nothing in the
    // cache to append to, so it keeps nothing: only the fetch's own merge can keep row 4.
    await act(() => new Promise((resolve) => setTimeout(resolve, FLUSH_MS + 50)));
    expect(result.current.data).toBeUndefined();
    act(() => answer({ steps: [step(1), step(2), step(3)], evals: [evalRow(3)] }));
    await waitFor(() => expect(result.current.data?.steps.map((row) => row.step)).toEqual([1, 2, 3, 4]));
    expect(result.current.data?.evals.map((row) => row.step)).toEqual([3]);
    // A row after the answer is appended by the live buffer, once.
    act(() => eventSources[0]?.emit(step(5)));
    await waitFor(() => expect(result.current.data?.steps.map((row) => row.step)).toEqual([1, 2, 3, 4, 5]));
  });
});
