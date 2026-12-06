import { act, render, screen, waitFor } from "@testing-library/react";
import { queryWrapper } from "../../../test/render";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { expect, it, vi } from "vitest";
import { PromptPanel, type PromptPlaybackDraft } from "../prompt/PromptPanel";
import type { PromptObservation } from "../prompt/promptApi";
import { MicroscopeSelectionContext } from "../selection";

vi.mock("../prompt/PromptReadout", () => ({ PromptReadout: () => null }));

it("keeps retained IDs and controls across saves and calculates only after a new explicit request", async () => {
  const sha = "a".repeat(64);
  const draft = { current: undefined as PromptPlaybackDraft | undefined };
  const value = { input: { ids: [5, 6], first: 3, total: 5 }, primary: {
    source: { tokeniser: { sha256: sha } }, evidence: { kind: "attention" },
  } } as PromptObservation;
  const read = vi.fn(async () => value);
  const view = (step: number, playback?: PromptPlaybackDraft) => <MemoryRouter>
    <MicroscopeSelectionContext.Provider value={{ primary: {
      runId: "0123456789ab", step, revision: String(step).repeat(64), confirmPrivate: false,
    } }}>
      <PromptPanel initialView="attention" read={read} playbackDraft={draft} playback={playback} />
    </MicroscopeSelectionContext.Provider>
  </MemoryRouter>;
  const user = userEvent.setup();
  // The panel reads the server's limits (`GET /api/limits`), which the test client holds.
  const { rerender } = render(view(0), { wrapper: queryWrapper() });
  await user.type(screen.getByRole("textbox", { name: "Text for the model" }), "the two retained pieces");
  await user.type(screen.getByRole("spinbutton", { name: "Token position" }), "1");
  await user.click(screen.getByRole("button", { name: "Follow the input" }));
  await waitFor(() => expect(read).toHaveBeenCalledTimes(1));
  await waitFor(() => expect(screen.getByRole("button", { name: "Follow the input" })).toBeEnabled());

  rerender(view(2));
  expect(screen.getByRole("textbox", { name: "Text for the model" })).toHaveValue("the two retained pieces");
  expect(screen.getByRole("spinbutton", { name: "Token position" })).toHaveValue(1);
  expect(read).toHaveBeenCalledTimes(1);
  await user.click(screen.getByRole("button", { name: "Follow the input" }));
  expect(read).toHaveBeenLastCalledWith(expect.objectContaining({ primary: expect.objectContaining({ step: 2 }) }),
    expect.objectContaining({ input: { kind: "ids", ids: [5, 6], tokeniser_sha256: sha, supplied_window: { first: 3, total: 5 } },
      position: 1, window_policy: "require_fit" }), expect.any(AbortSignal));

  const probe = draft.current!;
  rerender(view(3, probe));
  await waitFor(() => expect(read).toHaveBeenCalledTimes(3));
  expect(read).toHaveBeenLastCalledWith(expect.objectContaining({ primary: expect.objectContaining({ step: 3 }) }),
    expect.objectContaining({ input: { kind: "ids", ids: [5, 6], tokeniser_sha256: sha, supplied_window: { first: 3, total: 5 } },
      position: 1, window_policy: "require_fit" }), expect.any(AbortSignal));
  await waitFor(() => expect(draft.current?.expires).toBe(probe.expires));
});

it("stops a pending playback observation at the existing prompt deadline", async () => {
  vi.useFakeTimers();
  try {
    const probe: PromptPlaybackDraft = {
      text: "study", kind: "attention", position: "0", layer: 0, head: 0, feature: 0, suffix: false,
      activationFeatures: true, expires: Date.now() + 1000,
      retained: { kind: "ids", ids: [5], tokeniser_sha256: "a".repeat(64) },
    };
    let observing: AbortSignal | undefined;
    const read = vi.fn((_pair, _request, signal: AbortSignal) => {
      observing = signal;
      return new Promise<PromptObservation>((_, reject) =>
        signal.addEventListener("abort", () => reject(signal.reason), { once: true }));
    });
    render(<MemoryRouter>
      <MicroscopeSelectionContext.Provider value={{ primary: {
        runId: "0123456789ab", step: 2, revision: "2".repeat(64), confirmPrivate: true,
      } }}>
        <PromptPanel initialView="attention" read={read} playback={probe} />
      </MicroscopeSelectionContext.Provider>
    </MemoryRouter>, { wrapper: queryWrapper() });
    await act(async () => { await vi.advanceTimersByTimeAsync(0); });
    expect(observing?.aborted).toBe(false);
    await act(async () => { await vi.advanceTimersByTimeAsync(1000); });
    expect(observing?.aborted).toBe(true);
    expect(screen.getByRole("alert")).toHaveTextContent("The retained prompt has expired.");
    expect(screen.getByRole("textbox", { name: "Text for the model" })).toHaveValue("");
    expect(read).toHaveBeenCalledTimes(1);
  } finally {
    vi.useRealTimers();
  }
});

it("never renders a private draft when a delayed frame mounts after its deadline", async () => {
  vi.useFakeTimers();
  try {
    const probe: PromptPlaybackDraft = {
      text: "expired private draft", kind: "attention", position: "", layer: 0, head: 0, feature: 0, suffix: false,
      activationFeatures: true, expires: Date.now() - 10_000,
      retained: { kind: "ids", ids: [5], tokeniser_sha256: "a".repeat(64) },
    };
    const read = vi.fn();
    render(<MemoryRouter>
      <MicroscopeSelectionContext.Provider value={{ primary: {
        runId: "0123456789ab", step: 2, revision: "2".repeat(64), confirmPrivate: true,
      } }}>
        <PromptPanel read={read} playback={probe} />
      </MicroscopeSelectionContext.Provider>
    </MemoryRouter>, { wrapper: queryWrapper() });
    expect(screen.getByRole("textbox", { name: "Text for the model" })).toHaveValue("");
    await act(async () => { await Promise.resolve(); });
    expect(read).not.toHaveBeenCalled();
    expect(screen.getByRole("alert")).toHaveTextContent("The retained prompt has expired.");
  } finally {
    vi.useRealTimers();
  }
});

it("stops the shared player when the learner stops reading an automatic prompt frame", async () => {
  const user = userEvent.setup();
  const stopPlayback = vi.fn();
  const probe: PromptPlaybackDraft = {
    text: "study", kind: "attention", position: "", layer: 0, head: 0, feature: 0, suffix: false,
    activationFeatures: true, expires: Date.now() + 10_000,
    retained: { kind: "ids", ids: [5], tokeniser_sha256: "a".repeat(64) },
  };
  let observing: AbortSignal | undefined;
  const read = vi.fn((_pair, _request, signal: AbortSignal) => {
    observing = signal;
    return new Promise<PromptObservation>((_, reject) =>
      signal.addEventListener("abort", () => reject(signal.reason), { once: true }));
  });
  render(<MemoryRouter>
    <MicroscopeSelectionContext.Provider value={{ primary: {
      runId: "0123456789ab", step: 2, revision: "2".repeat(64), confirmPrivate: true,
    } }}>
      <PromptPanel read={read} playback={probe} onStopPlayback={stopPlayback} />
    </MicroscopeSelectionContext.Provider>
  </MemoryRouter>, { wrapper: queryWrapper() });
  await user.click(await screen.findByRole("button", { name: "Stop reading" }));
  expect(observing?.aborted).toBe(true);
  expect(stopPlayback).toHaveBeenCalledOnce();
  expect(read).toHaveBeenCalledOnce();
});

it("erases an expired prompt before accepting a late observation", async () => {
  vi.useFakeTimers();
  try {
    const sha = "a".repeat(64);
    const probe: PromptPlaybackDraft = {
      text: "private study", kind: "attention", position: "", layer: 0, head: 0, feature: 0, suffix: false,
      activationFeatures: true, expires: Date.now() + 1000,
      retained: { kind: "ids", ids: [5], tokeniser_sha256: sha },
    };
    const draft = { current: probe as PromptPlaybackDraft | undefined };
    const expire = vi.fn();
    let complete!: (value: PromptObservation) => void;
    const held = new Promise<PromptObservation>(resolve => { complete = resolve; });
    let observing: AbortSignal | undefined;
    const read = vi.fn((_pair, _request, signal: AbortSignal) => {
      observing = signal;
      return held;
    });
    render(<MemoryRouter>
      <MicroscopeSelectionContext.Provider value={{ primary: {
        runId: "0123456789ab", step: 2, revision: "2".repeat(64), confirmPrivate: true,
      } }}>
        <PromptPanel read={read} playback={probe} playbackDraft={draft}
          onPlaybackDraftChange={() => {}} onPlaybackDraftExpiry={expire} />
      </MicroscopeSelectionContext.Provider>
    </MemoryRouter>, { wrapper: queryWrapper() });
    await act(async () => { await Promise.resolve(); });
    expect(read).toHaveBeenCalledOnce();
    vi.setSystemTime(probe.expires + 100);
    await act(async () => {
      complete({ input: { ids: [5], first: 0, total: 1 }, primary: {
        source: { tokeniser: { sha256: sha } }, evidence: { kind: "attention" },
      } } as PromptObservation);
    });
    expect(screen.getByRole("textbox", { name: "Text for the model" })).toHaveValue("");
    expect(observing?.aborted).toBe(true);
    expect(expire).toHaveBeenCalledWith(probe.expires);
    expect(read).toHaveBeenCalledOnce();
  } finally {
    vi.useRealTimers();
  }
});
