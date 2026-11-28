import { renderHook } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { eventSources, fakeEventSource } from "../test/fakes";
import { queryKeyToRefresh, useLiveEvents } from "./events";

describe("useLiveEvents", () => {
  beforeEach(() => fakeEventSource());

  it("shares one EventSource between listeners and closes it when the last one leaves", () => {
    const first = vi.fn();
    const second = vi.fn();
    const a = renderHook(() => useLiveEvents(first));
    const b = renderHook(() => useLiveEvents(second));
    expect(eventSources).toHaveLength(1);

    eventSources[0]?.emit({ type: "tokeniser.ready", tokeniser_id: "t1" });
    expect(first).toHaveBeenCalledWith({ type: "tokeniser.ready", tokeniser_id: "t1" });
    expect(second).toHaveBeenCalledWith({ type: "tokeniser.ready", tokeniser_id: "t1" });

    a.unmount();
    expect(eventSources[0]?.closed).toBe(false);
    b.unmount();
    expect(eventSources[0]?.closed).toBe(true);
  });

  it("calls the latest handler without reopening the stream", () => {
    const first = vi.fn();
    const second = vi.fn();
    const hook = renderHook(({ handler }) => useLiveEvents(handler), { initialProps: { handler: first } });
    hook.rerender({ handler: second });
    eventSources[0]?.emit({ type: "tokeniser.ready", tokeniser_id: "t1" });
    expect(first).not.toHaveBeenCalled();
    expect(second).toHaveBeenCalledOnce();
    expect(eventSources).toHaveLength(1);
    hook.unmount();
  });

  it("skips a message that is not JSON", () => {
    const handler = vi.fn();
    const hook = renderHook(() => useLiveEvents(handler));
    eventSources[0]?.onmessage?.(new MessageEvent("message", { data: "not json" }));
    expect(handler).not.toHaveBeenCalled();
    hook.unmount();
  });
});

describe("queryKeyToRefresh", () => {
  it("refreshes runs when a run's status changes or it saves a checkpoint", () => {
    expect(queryKeyToRefresh({ type: "run.status", run_id: "r", status: "finished", error: null })).toEqual(["runs"]);
    expect(queryKeyToRefresh({ type: "run.checkpoint", run_id: "r", step: 50 })).toEqual(["runs"]);
  });

  it("refreshes tokenisers when one is ready or has failed", () => {
    expect(queryKeyToRefresh({ type: "tokeniser.ready", tokeniser_id: "t" })).toEqual(["tokenisers"]);
    expect(queryKeyToRefresh({ type: "tokeniser.failed", tokeniser_id: "t" })).toEqual(["tokenisers"]);
  });

  it("does not refetch for progress rows, which change nothing stored", () => {
    expect(queryKeyToRefresh({ type: "run.step", run_id: "r", step: 1, loss: 1, lr: 1, grad_norm: 1, tokens_per_s: 1 })).toBeNull();
    expect(queryKeyToRefresh({ type: "tokeniser.progress", tokeniser_id: "t", done: 16, total: 768 })).toBeNull();
  });
});
