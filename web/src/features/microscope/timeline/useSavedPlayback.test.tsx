import { act, renderHook } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { FRAME_MS } from "../../runs/index.saves";
import { useSavedPlayback, type PlaybackOptions, type PlaybackPosition } from "./useSavedPlayback";

const frames = [0, 2, 7].map(step => ({ step, format: step === 2 ? "snapshot" as const : "checkpoint" as const,
  stamp: String(step).repeat(64) }));

afterEach(() => vi.useRealTimers());

function setup() {
  vi.useFakeTimers();
  const open = vi.fn<PlaybackOptions["open"]>();
  const inventory = vi.fn(async () => frames);
  let props: PlaybackOptions = { scope: "run:view:private", navigation: "first", readiness: "ready", open };
  const hook = renderHook((options: PlaybackOptions) => useSavedPlayback(options), { initialProps: props });
  function update(changes: Partial<PlaybackOptions>) {
    props = { ...props, ...changes };
    hook.rerender(props);
  }
  function position(): PlaybackPosition {
    return open.mock.calls.at(-1)![1];
  }
  return { ...hook, update, open, inventory, position };
}

it("walks the frozen exact cohort only after the selected view finishes obtaining evidence", async () => {
  const { result, update, open, inventory, position } = setup();
  await act(async () => { void result.current.start(inventory); });
  expect(open.mock.calls[0]?.[0]).toBe(frames[0]);
  update({ position: position(), navigation: "selected-zero", readiness: "ready" });
  await act(async () => { await vi.advanceTimersByTimeAsync(FRAME_MS); });
  expect(open.mock.calls[1]?.[0]).toBe(frames[1]);
  update({ position: position(), navigation: "selected-two", readiness: "pending" });
  await act(async () => { await vi.advanceTimersByTimeAsync(FRAME_MS * 4); });
  expect(open).toHaveBeenCalledTimes(2);
  update({ readiness: "ready" });
  await act(async () => { await vi.advanceTimersByTimeAsync(FRAME_MS); });
  expect(open.mock.calls[2]?.[0]).toBe(frames[2]);
  update({ position: position(), navigation: "selected-seven", readiness: "ready" });
  await act(async () => { await vi.advanceTimersByTimeAsync(FRAME_MS); });
  expect(result.current.playing).toBe(false);
  expect(open).toHaveBeenCalledTimes(3);
});

it.each(["pause", "error", "navigation", "consent"] as const)("stops on %s even when evidence is pending", async reason => {
  const { result, update, open, inventory, position } = setup();
  await act(async () => { void result.current.start(inventory); });
  update({ position: position(), navigation: "selected-zero", readiness: "pending" });
  if (reason === "pause") act(result.current.pause);
  if (reason === "error") update({ readiness: "failed" });
  if (reason === "navigation") update({ position: undefined, navigation: "changed" });
  if (reason === "consent") update({ scope: "run:view:public" });
  await act(async () => { await vi.advanceTimersByTimeAsync(FRAME_MS * 4); });
  expect(result.current.playing).toBe(false);
  expect(open).toHaveBeenCalledTimes(1);
});
