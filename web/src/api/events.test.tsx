import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { eventSources, fakeEventSource } from "../test/fakes";
import { reloadAfterReset } from "./resetNavigation";
vi.mock("./resetNavigation", () => ({ reloadAfterReset: vi.fn() }));
import { FIRST_RETRY_MS, MAX_RETRY_MS, queriesToRefresh, useLiveConnection, useLiveEvents } from "./events";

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

describe("queriesToRefresh", () => {
  it("refreshes only that encoder's metrics after an evaluation is published", () => {
    expect(queriesToRefresh({ type: "run.embedding_eval", run_id: "e", step: 0, revision: "opaque", splits: {} }))
      .toEqual([{ queryKey: ["runs", "e", "metrics"], exact: true }]);
  });
  it("refreshes everything about runs when a run's status changes", () => {
    expect(queriesToRefresh({ type: "run.status", run_id: "r", status: "finished", error: null })).toEqual([{ queryKey: ["runs"] }]);
    // A confirmed removal changes the run's saved-step lists everywhere they are shown.
    expect(queriesToRefresh({ type: "run.checkpoint_removed", run_id: "r", removed: [{ format: "snapshot", step: 2 }] }))
      .toEqual([{ queryKey: ["runs"] }]);
  });

  it("refreshes run catalogues and that run when it saves a checkpoint, not metrics or pinned lesson steps", () => {
    expect(queriesToRefresh({ type: "run.checkpoint", run_id: "r", step: 50 })).toEqual([
      { queryKey: ["runs"], exact: true },
      { queryKey: ["runs", "read-only-catalogue"], exact: true },
      { queryKey: ["runs", "r"], exact: true },
      { queryKey: ["runs", "r", "chat-tuning"], exact: true },
    ]);
  });

  it("refreshes tokenisers when one is ready or has failed", () => {
    expect(queriesToRefresh({ type: "tokeniser.ready", tokeniser_id: "t" })).toEqual([{ queryKey: ["tokenisers"] }]);
    expect(queriesToRefresh({ type: "tokeniser.failed", tokeniser_id: "t" })).toEqual([{ queryKey: ["tokenisers"] }]);
  });

  it("does not refetch for progress rows, which change nothing stored", () => {
    expect(queriesToRefresh({ type: "run.step", run_id: "r", step: 1, loss: 1, lr: 1, grad_norm: 1, tokens_per_s: 1 })).toEqual([]);
    expect(queriesToRefresh({ type: "tokeniser.progress", tokeniser_id: "t", done: 16, total: 768 })).toEqual([]);
  });
});

describe("useLiveEvents after the stream drops", () => {
  beforeEach(() => {
    fakeEventSource();
    vi.useFakeTimers();
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  it("opens a new stream after a pause when the browser gives up, growing the pause up to a cap", () => {
    const hook = renderHook(() => useLiveEvents(vi.fn()));
    eventSources[0]?.fail(); // the server answered with an error: closed for good
    expect(eventSources[0]?.closed).toBe(true);
    expect(eventSources).toHaveLength(1);
    vi.advanceTimersByTime(FIRST_RETRY_MS);
    expect(eventSources).toHaveLength(2);

    // Each failure waits longer, never more than the cap.
    const waits: number[] = [];
    for (let attempt = 0; attempt < 6; attempt++) {
      const before = eventSources.length;
      eventSources.at(-1)?.fail();
      let waited = 0;
      while (eventSources.length === before) {
        vi.advanceTimersByTime(100);
        waited += 100;
      }
      waits.push(waited);
    }
    expect(waits).toEqual([2000, 4000, 8000, MAX_RETRY_MS, MAX_RETRY_MS, MAX_RETRY_MS]);

    // Once open, the next drop starts from the first pause again.
    eventSources.at(-1)?.open();
    eventSources.at(-1)?.fail();
    const before = eventSources.length;
    vi.advanceTimersByTime(FIRST_RETRY_MS);
    expect(eventSources).toHaveLength(before + 1);
    hook.unmount();
  });

  it("does not reopen once nobody is listening", () => {
    const hook = renderHook(() => useLiveEvents(vi.fn()));
    eventSources[0]?.fail();
    hook.unmount();
    vi.advanceTimersByTime(MAX_RETRY_MS * 2);
    expect(eventSources).toHaveLength(1);
  });

  it("asks listeners to resync when the stream opens again, but not when it first opens", () => {
    const onResync = vi.fn();
    const hook = renderHook(() => useLiveEvents(vi.fn(), { onResync }));
    eventSources[0]?.open();
    expect(onResync).not.toHaveBeenCalled();

    // A dropped stream the browser retries by itself.
    eventSources[0]?.fail({ retrying: true });
    eventSources[0]?.open();
    expect(onResync).toHaveBeenCalledTimes(1);

    // A stream the browser gave up on, reopened by the app.
    eventSources[0]?.fail();
    vi.advanceTimersByTime(FIRST_RETRY_MS);
    eventSources[1]?.open();
    expect(onResync).toHaveBeenCalledTimes(2);
    hook.unmount();
  });

  it("reports the connection's state", () => {
    const listener = renderHook(() => useLiveEvents(vi.fn()));
    const state = renderHook(() => useLiveConnection());
    expect(state.result.current).toBe("connecting");
    act(() => eventSources[0]?.open());
    expect(state.result.current).toBe("open");
    act(() => eventSources[0]?.fail());
    expect(state.result.current).toBe("reconnecting");
    act(() => {
      vi.advanceTimersByTime(FIRST_RETRY_MS);
      eventSources[1]?.open();
    });
    expect(state.result.current).toBe("open");
    listener.unmount();
    state.unmount();
  });

  it("keeps calling the other handlers when one throws", () => {
    const error = vi.spyOn(console, "error").mockImplementation(() => undefined);
    const after = vi.fn();
    const a = renderHook(() =>
      useLiveEvents(() => {
        throw new Error("broken handler");
      }),
    );
    const b = renderHook(() => useLiveEvents(after));
    eventSources[0]?.emit({ type: "tokeniser.ready", tokeniser_id: "t1" });
    expect(after).toHaveBeenCalledOnce();
    expect(error).toHaveBeenCalledOnce();
    a.unmount();
    b.unmount();
  });
});


it("reloads a tab after a lab reset without dispatching stale-data events", () => {
  fakeEventSource();
  const handler = vi.fn();
  const hook = renderHook(() => useLiveEvents(handler));
  eventSources[0]?.emit({ type: "lab.reset" });
  expect(reloadAfterReset).toHaveBeenCalledOnce();
  expect(handler).not.toHaveBeenCalled();
  hook.unmount();
});
