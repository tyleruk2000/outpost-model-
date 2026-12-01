import { act, renderHook } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { eventSources, fakeEventSource } from "../../../test/fakes";
import { UPDATE_FRESH_MS } from "./evidence";
import { useRecentUpdates } from "./recentUpdates";

it("keeps only advancing live rows and drops them on pause, resync and staleness", () => {
  vi.useFakeTimers();
  fakeEventSource();
  try {
    const { result } = renderHook(() => useRecentUpdates("run", true));
    const source = eventSources[0]!;
    const status = (value: string) => source.emit({ type: "run.status", run_id: "run", status: value });
    const step = (number: number) => source.emit({ type: "run.step", run_id: "run", step: number });
    const publish = () => vi.advanceTimersByTime(200);
    act(() => { source.open(); step(5); step(6); step(6); publish(); });
    expect(result.current.map(row => row.step)).toEqual([5, 6]);
    act(() => { status("paused"); step(7); publish(); });
    expect(result.current).toEqual([]);
    act(() => { status("running"); step(7); step(8); publish(); });
    expect(result.current.map(row => row.step)).toEqual([7, 8]);
    act(() => { source.fail({ retrying: true }); source.open(); });
    expect(result.current).toEqual([]);
    act(() => { step(9); step(10); publish(); });
    expect(result.current.map(row => row.step)).toEqual([9, 10]);
    act(() => { step(3); publish(); });
    expect(result.current.map(row => row.step)).toEqual([3]);
    act(() => vi.advanceTimersByTime(UPDATE_FRESH_MS));
    expect(result.current).toEqual([]);
  } finally {
    vi.useRealTimers();
  }
});
