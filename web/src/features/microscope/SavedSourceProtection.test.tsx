import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { fakeFetch, jsonResponse } from "../../test/fakes";
import { SavedSourceProtection } from "./SavedSourceProtection";
import { expectEveryControlExplained } from "../../test/explained";

const source = { runId: "123456789abc", step: 2, format: "snapshot" as const, revision: "a".repeat(64), confirmPrivate: true };
const lease = "l".repeat(32);
const verify = `POST /api/runs/${source.runId}/model-state/protection-receipt`;
const base = "POST /api/saved-source-protection";
const label = "1 saved step protected while this tab is active.";
const inactiveWords = "Nothing is protected: this tab is not active. Select it and try again.";
const stoppedWords = "Nothing is protected: this tab stopped being active before the check finished. Try again.";

beforeEach(() => { vi.spyOn(document, "hasFocus").mockReturnValue(true); });

afterEach(() => { vi.useRealTimers(); vi.restoreAllMocks(); });

it("does not show the selection as protected after a short final server lifetime", async () => {
  fakeFetch({
    [verify]: { body: { receipt: "r".repeat(32), expires_in_ms: 30000 } },
    [`${base}/acquire`]: { body: { lease, expires_in_ms: 1000 } },
    [`${base}/release`]: { body: { released: true } },
  });
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "setInterval", "clearInterval", "performance"] });
  render(<SavedSourceProtection sources={[source]} />);
  expectEveryControlExplained();
  await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Protect these saved steps" })); });
  expect(screen.getByText(label)).toBeVisible();
  await act(() => vi.advanceTimersByTimeAsync(1001));
  expect(screen.queryByText(label)).toBeNull();
  expect(screen.getByText(/Protection expired/)).toBeVisible();
});

it("pauses a hidden tab and rechecks the descriptor before showing protection on return", async () => {
  const visibility = vi.spyOn(document, "visibilityState", "get").mockReturnValue("visible");
  const fetch = fakeFetch({
    [verify]: { body: { receipt: "r".repeat(32), expires_in_ms: 30000 } },
    [`${base}/acquire`]: { body: { lease, expires_in_ms: 90000 } },
    [`${base}/renew`]: { body: { lease, expires_in_ms: 90000 } },
    [`${base}/release`]: { body: { released: true } },
  });
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "setInterval", "clearInterval", "performance"] });
  render(<SavedSourceProtection sources={[source]} />);
  await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Protect these saved steps" })); });
  expect(screen.getByText(label)).toBeVisible();
  visibility.mockReturnValue("hidden");
  act(() => document.dispatchEvent(new Event("visibilitychange")));
  expect(screen.queryByText(label)).toBeNull();
  await act(() => vi.advanceTimersByTimeAsync(30_000));
  expect(fetch.mock.calls.some(([path]) => String(path).endsWith("/renew"))).toBe(false);
  visibility.mockReturnValue("visible");
  await act(async () => { document.dispatchEvent(new Event("visibilitychange")); });
  expect(fetch.mock.calls.filter(([path]) => String(path).endsWith("/renew"))).toHaveLength(1);
  expect(fetch.mock.calls.filter(([path]) => String(path).endsWith("/protection-receipt"))).toHaveLength(1);
  expect(screen.getByText(label)).toBeVisible();
});

it("fences another acquire until the cancelled grant can be released", async () => {
  let finish!: (reply: Response) => void;
  const deferred = new Promise<Response>(resolve => { finish = resolve; });
  const fetch = fakeFetch({
    [verify]: { body: { receipt: "r".repeat(32), expires_in_ms: 30000 } },
    [`${base}/acquire`]: () => deferred,
    [`${base}/release`]: { body: { released: true } },
  });
  render(<SavedSourceProtection sources={[source]} />);
  fireEvent.click(screen.getByRole("button", { name: "Protect these saved steps" }));
  await waitFor(() => expect(fetch.mock.calls.some(([path]) => String(path).endsWith("/acquire"))).toBe(true));
  fireEvent.click(screen.getByRole("button", { name: "Cancel protection" }));
  await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Protect these saved steps" })); });
  expect(fetch.mock.calls.filter(([path]) => String(path).endsWith("/acquire"))).toHaveLength(1);
  expect(screen.getByText(/previous protection check is still finishing/i)).toBeVisible();
  await act(async () => finish(jsonResponse(200, { lease, expires_in_ms: 90000 })));
  await waitFor(() => expect(fetch.mock.calls.some(([path]) => String(path).endsWith("/release"))).toBe(true));
  expect(screen.queryByText(label)).toBeNull();
});

it("asks nothing of the lab without real document focus, and says nothing was protected", async () => {
  vi.mocked(document.hasFocus).mockReturnValue(false);
  const fetch = fakeFetch({});
  render(<SavedSourceProtection sources={[source]} />);
  await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Protect these saved steps" })); });
  expect(fetch).not.toHaveBeenCalled();
  expect(screen.queryByText(label)).toBeNull();
  expect(screen.getByRole("status")).toHaveTextContent(inactiveWords);
});

it("says the check stopped when the tab loses focus before it finishes", async () => {
  let finish!: (reply: Response) => void;
  const deferred = new Promise<Response>(resolve => { finish = resolve; });
  const fetch = fakeFetch({ [verify]: () => deferred, [`${base}/release`]: { body: { released: true } } });
  render(<SavedSourceProtection sources={[source]} />);
  fireEvent.click(screen.getByRole("button", { name: "Protect these saved steps" }));
  await waitFor(() => expect(fetch).toHaveBeenCalled());
  act(() => {
    vi.mocked(document.hasFocus).mockReturnValue(false);
    window.dispatchEvent(new Event("blur"));
  });
  expect(screen.getByRole("status")).toHaveTextContent(stoppedWords);
  act(() => {
    vi.mocked(document.hasFocus).mockReturnValue(true);
    window.dispatchEvent(new Event("focus"));
  });
  await act(async () => finish(jsonResponse(200, { receipt: "r".repeat(32), expires_in_ms: 30000 })));
  expect(screen.getByRole("status")).toHaveTextContent(stoppedWords);
  expect(screen.getByRole("button", { name: "Protect these saved steps" })).toBeVisible();
  expect(fetch.mock.calls.some(([path]) => String(path).endsWith("/acquire"))).toBe(false);
});

it("does not keep saying it is checking after the tab stops being active without a blur event", async () => {
  let finish!: (reply: Response) => void;
  const deferred = new Promise<Response>(resolve => { finish = resolve; });
  const fetch = fakeFetch({ [verify]: () => deferred, [`${base}/release`]: { body: { released: true } } });
  render(<SavedSourceProtection sources={[source]} />);
  fireEvent.click(screen.getByRole("button", { name: "Protect these saved steps" }));
  await waitFor(() => expect(fetch).toHaveBeenCalled());
  vi.mocked(document.hasFocus).mockReturnValue(false);
  await act(async () => finish(jsonResponse(200, { receipt: "r".repeat(32), expires_in_ms: 30000 })));
  expect(screen.queryByText(/Checking saved step protection/)).toBeNull();
  expect(screen.getByRole("status")).toHaveTextContent(stoppedWords);
  expect(screen.getByRole("button", { name: "Protect these saved steps" })).toBeVisible();
});

it("says the selection is unavailable when it may no longer be read before the check starts", async () => {
  const fetch = fakeFetch({});
  render(<SavedSourceProtection sources={[source]} authorise={() => false} />);
  await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Protect these saved steps" })); });
  expect(fetch).not.toHaveBeenCalled();
  expect(screen.getByRole("status")).toHaveTextContent(/Protection is unavailable/);
});

it("paces rechecks after quick repeated focus changes and stays paused until the server rechecks", async () => {
  const fetch = fakeFetch({
    [verify]: { body: { receipt: "r".repeat(32), expires_in_ms: 30000 } },
    [`${base}/acquire`]: { body: { lease, expires_in_ms: 90000 } },
    [`${base}/renew`]: { body: { lease, expires_in_ms: 90000 } },
    [`${base}/release`]: { body: { released: true } },
  });
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "setInterval", "clearInterval", "performance"] });
  render(<SavedSourceProtection sources={[source]} />);
  await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Protect these saved steps" })); });
  expect(screen.getByText(label)).toBeVisible();
  const checks = () => fetch.mock.calls.filter(([path]) => String(path).endsWith("/renew")).length;
  await act(() => vi.advanceTimersByTimeAsync(5000));
  for (let count = 0; count < 4; count++) {
    await act(async () => {
      vi.mocked(document.hasFocus).mockReturnValue(false);
      window.dispatchEvent(new Event("blur"));
      vi.mocked(document.hasFocus).mockReturnValue(true);
      window.dispatchEvent(new Event("focus"));
    });
  }
  expect(checks()).toBe(0);
  expect(screen.getByText(/renewal paused/i)).toBeVisible();
  expect(screen.queryByText(label)).toBeNull();
  await act(() => vi.advanceTimersByTimeAsync(25000));
  expect(checks()).toBe(1);
  expect(screen.getByText(label)).toBeVisible();
});

it("does not show a pre-blur validation as a fresh check after refocus", async () => {
  let finish!: (reply: Response) => void;
  const deferred = new Promise<Response>(resolve => { finish = resolve; });
  let renewals = 0;
  fakeFetch({
    [verify]: { body: { receipt: "r".repeat(32), expires_in_ms: 30000 } },
    [`${base}/acquire`]: { body: { lease, expires_in_ms: 90000 } },
    [`${base}/renew`]: () => ++renewals === 1 ? deferred : { body: { lease, expires_in_ms: 90000 } },
    [`${base}/release`]: { body: { released: true } },
  });
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "performance"] });
  render(<SavedSourceProtection sources={[source]} />);
  await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Protect these saved steps" })); });
  await act(() => vi.advanceTimersByTimeAsync(30000));
  expect(renewals).toBe(1);
  act(() => {
    vi.mocked(document.hasFocus).mockReturnValue(false);
    window.dispatchEvent(new Event("blur"));
    vi.mocked(document.hasFocus).mockReturnValue(true);
    window.dispatchEvent(new Event("focus"));
  });
  await act(async () => finish(jsonResponse(200, { lease, expires_in_ms: 90000 })));
  expect(screen.queryByText(label)).toBeNull();
  expect(screen.getByText(/renewal paused/i)).toBeVisible();
  await act(() => vi.advanceTimersByTimeAsync(30000));
  expect(renewals).toBe(2);
  expect(screen.getByText(label)).toBeVisible();
});

it("waits and asks again when the lab is still reading another save, as the other saved reads do", async () => {
  // The server reads one saved model at a time and refuses a receipt at once while the page's
  // own reads are still running (the saved-file limits spec on GitHub, 21 December).
  let asked = 0;
  const fetch = fakeFetch({
    [verify]: () => (++asked === 1
      ? { status: 409, body: { error: { code: "model_state_busy", message: "A saved model inspection is already in progress." } } }
      : { body: { receipt: "r".repeat(32), expires_in_ms: 30000 } }),
    [`${base}/acquire`]: { body: { lease, expires_in_ms: 90000 } },
    [`${base}/renew`]: { body: { lease, expires_in_ms: 90000 } },
    [`${base}/release`]: { body: { released: true } },
  });
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "setInterval", "clearInterval", "performance"] });
  render(<SavedSourceProtection sources={[source]} />);
  await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Protect these saved steps" })); });
  expect(screen.queryByText(/Protection is unavailable/)).toBeNull();
  await act(() => vi.advanceTimersByTimeAsync(250));
  expect(fetch.mock.calls.filter(([path]) => String(path).endsWith("/protection-receipt"))).toHaveLength(2);
  expect(screen.getByText(label)).toBeVisible();
});

it("says the selection is unavailable once the lab stays busy past the last retry", async () => {
  const fetch = fakeFetch({
    [verify]: { status: 409, body: { error: { code: "model_state_busy", message: "busy" } } },
    [`${base}/release`]: { body: { released: true } },
  });
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "setInterval", "clearInterval", "performance"] });
  render(<SavedSourceProtection sources={[source]} />);
  await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Protect these saved steps" })); });
  await act(() => vi.advanceTimersByTimeAsync(8_000));
  expect(fetch.mock.calls.filter(([path]) => String(path).endsWith("/protection-receipt"))).toHaveLength(6);
  expect(screen.getByText(/Another saved step is still being read/)).toBeVisible();
});
