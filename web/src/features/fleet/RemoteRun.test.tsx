import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route as Path, Routes } from "react-router";
import { afterEach, describe, expect, it, vi } from "vitest";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch, type Route } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import type { ProgressAnswer, RemoteRunView } from "./api";
import { HEARD, LOCAL_RUN, MACHINE, REMOTE_RUN, remoteView, SCRIPT, stepRow, SYSTEM } from "./fleetFixtures";
import { RemoteRun } from "./RemoteRun";

const BASE = `/api/fleet/runs/${MACHINE}/${REMOTE_RUN}`;
const COPY = `${BASE}/copy?after=0&hardware_after=0`;
const PROGRESS = `${BASE}/progress`;
const STOP = `POST ${BASE}/stop`;
const DELETION = `/api/deletions/fleet-remote-run/${MACHINE}-${REMOTE_RUN}`;

type Handler = Route | ((init: RequestInit | undefined) => Route | Promise<Route>);

function copyPage(view: RemoteRunView, rows: unknown[] = [stepRow(1), stepRow(2)]) {
  return { run: view, rows: rows.map(row => ({ fetched_at: HEARD, row })), hardware: [], next: { metrics: rows.length, hardware: 0 },
    more: { metrics: false, hardware: false }, damaged: false };
}

function answer(view: RemoteRunView, over: Partial<ProgressAnswer> = {}): ProgressAnswer {
  return { run: view, rows: [], hardware: [], more: { metrics: false, hardware: false }, error: null, diverged: false, ...over };
}

function lab(view: RemoteRunView, routes: Record<string, Handler> = {}) {
  return fakeFetch({
    "/api/system": { body: SYSTEM },
    [BASE]: { body: view },
    [COPY]: { body: copyPage(view) },
    [PROGRESS]: { body: answer(view) },
    ...routes,
  });
}

function count(network: ReturnType<typeof fakeFetch>, path: string, method = "GET"): number {
  return network.mock.calls.filter(([input, init]) => String(input) === path && (init?.method ?? "GET").toUpperCase() === method).length;
}

function show() {
  return renderWithApp(<Routes>
    <Path path="/machines/:machine/runs/:run" element={<RemoteRun />} />
    <Path path="/runs" element={<p>Runs screen</p>} />
  </Routes>, { path: `/machines/${MACHINE}/runs/${REMOTE_RUN}` });
}

function setVisibility(state: "visible" | "hidden") {
  Object.defineProperty(document, "visibilityState", { configurable: true, get: () => state });
  document.dispatchEvent(new Event("visibilitychange"));
}

const tick = async (ms: number) => { await act(async () => { await vi.advanceTimersByTimeAsync(ms); }); };

/** Lets the page load and make its first asks. A fake timer of 0 ms waits 1 ms, as Node's does. */
async function opened() {
  for (let round = 0; round < 10; round += 1) await tick(1);
}

afterEach(() => {
  vi.useRealTimers();
  // @ts-expect-error removing the test's own getter brings back jsdom's
  delete document.visibilityState;
});

describe("The copy of a remote run: what it is", () => {
  it("says it is loading", async () => {
    lab(remoteView(), { [BASE]: () => new Promise<Route>(() => undefined) });
    show();
    expect(await screen.findByRole("status")).toHaveTextContent("Loading the copy");
  });

  it("a copy this lab does not hold says so and points to Runs", async () => {
    lab(remoteView(), { [BASE]: { status: 404, body: { error: { code: "fleet_remote_run_unknown", message: "m", hint: "h" } } } });
    show();
    expect(await screen.findByRole("alert")).toHaveTextContent("no record of that run");
    expect(screen.getByRole("link", { name: "Back to Runs" })).toHaveAttribute("href", "/runs");
  });

  it.each([
    ["a machine id that is not one", `/machines/${encodeURIComponent("../../api/system")}/runs/${REMOTE_RUN}`],
    ["a run id that is not one", `/machines/${MACHINE}/runs/${encodeURIComponent("x/../../stop")}`],
    ["upper-case hex", `/machines/${MACHINE.toUpperCase()}/runs/${REMOTE_RUN}`],
  ])("%s asks nothing and says there is no copy there", async (_, path) => {
    const network = lab(remoteView());
    renderWithApp(<Routes><Path path="/machines/:machine/runs/:run" element={<RemoteRun />} /></Routes>, { path });
    expect(await screen.findByText("No copy at this address")).toBeVisible();
    expect(network.mock.calls.filter(([input]) => String(input).startsWith("/api/fleet"))).toEqual([]);
  });

  it("is clearly a copy of a run on another machine, with the machine's claims captioned and nothing a local run offers", async () => {
    lab(remoteView({ settled: true, status: "finished", step: 40 }));
    show();
    expect(await screen.findByRole("heading", { level: 1, name: `Copy of run ${REMOTE_RUN} from Desk` })).toBeVisible();
    expect(screen.getByText(/kept in this lab, of a run that trains on Desk/)).toBeVisible();
    expect(screen.getByText("step 40 of 40")).toBeVisible();
    expect(screen.getAllByText(/Reported by Desk at/).length).toBeGreaterThan(0);
    expect(screen.getByText(/weights and saves are on Desk/)).toBeVisible();
    expect(screen.getByRole("link", { name: `run ${LOCAL_RUN}` })).toHaveAttribute("href", `/runs/${LOCAL_RUN}`);
    for (const name of [/^Continue/, /^Pause/, /^Archive/, /^Delete/, /^Export/]) expect(screen.queryByRole("button", { name })).toBeNull();
    for (const name of [/Explore/, /^Chat/, /Open the timeline/]) expect(screen.queryByRole("link", { name })).toBeNull();
    expect(await screen.findByRole("heading", { name: "Loss" })).toBeVisible();
    expectEveryControlExplained();
  });

  it("shows hostile claims as text and never lets them shape the page", async () => {
    const hostile = remoteView({ machine_name: SCRIPT, step: -5, total_steps: 1e15, status: "<b>x</b>", lab_version: "‮evil", device: { a: 1 },
      environment: { lab_version: 7, operating_system: SCRIPT }, summary: { peak_rss_bytes: "huge", mean_tokens_per_s: Infinity }, losses: { val_loss: "low" } });
    const rows = [stepRow(1, { layer_grad_norms: { "block 1": "1e309", __proto__: 2 } }), stepRow(2, { loss: "NaN" }), stepRow(3, { step: 1e300 }),
      { type: "run.eval", step: 2, train_loss: 3, val_loss: { x: 1 }, sample: SCRIPT }, "not a row", null];
    lab(hostile, { [COPY]: { body: copyPage(hostile, rows) } });
    show();
    expect(await screen.findByRole("heading", { level: 1, name: `Copy of run ${REMOTE_RUN} from ${SCRIPT}` })).toBeVisible();
    expect(document.querySelector("img")).toBeNull();
    expect(screen.getByText(/a step this lab cannot show/)).toBeVisible();
    expect(screen.queryByRole("progressbar")).toBeNull();
    expect(screen.getByText("evil")).toBeVisible();
    expect(await screen.findByRole("heading", { name: "Loss" })).toBeVisible();
  });

  it("times past what a date can hold are said not known, never breaking the page", async () => {
    const far = Number.MAX_SAFE_INTEGER;
    lab(remoteView({ heard_at: far, sent_at: far, stop_asked_at: null, copy: { metrics_rows: 2, hardware_rows: 0, bytes: 10, full: false, diverged_at: null, refetches: 0 } }));
    show();
    expect(await screen.findByText(/not heard from since it was sent/)).toBeVisible();
  });

  it("a total of 10^15 steps is shown as reported, without a bar it could break", async () => {
    lab(remoteView({ step: 3, total_steps: 1e15 }));
    show();
    expect(await screen.findByText("step 3 of 1,000,000,000,000,000")).toBeVisible();
  });
});

describe("The copy of a remote run: following, driven by the open page", () => {
  it("asks every 2 s while visible and the run is unsettled, appends its rows, and stops asking while the page is hidden", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: false });
    vi.setSystemTime(HEARD * 1000 + 5_000);
    let step = 2;
    const network = lab(remoteView(), { [PROGRESS]: () => { step += 1; return { body: answer(remoteView({ step }), { rows: [stepRow(step)] }) }; } });
    const { unmount } = show();
    await opened();
    expect(count(network, PROGRESS)).toBe(1);
    expect(screen.getByText(/last heard 5 s ago/)).toBeVisible();
    await tick(2_000);
    expect(count(network, PROGRESS)).toBe(2);
    expect(screen.getByText("step 4 of 40")).toBeVisible();
    act(() => setVisibility("hidden"));
    await tick(60_000);
    expect(count(network, PROGRESS)).toBe(2);
    // In view again after more than 2 s: one ask at once, then every 2 s.
    act(() => setVisibility("visible"));
    await tick(1);
    expect(count(network, PROGRESS)).toBe(3);
    await tick(2_000);
    expect(count(network, PROGRESS)).toBe(4);
    unmount();
    await tick(60_000);
    expect(count(network, PROGRESS)).toBe(4);
  });

  it("does not ask a machine about a settled run on opening", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: false });
    const network = lab(remoteView({ settled: true, status: "finished" }));
    show();
    await opened();
    await tick(30_000);
    expect(count(network, PROGRESS)).toBe(0);
  });

  it("a run that finished while rows remain on the machine is followed until the copy has them, then not again", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: false });
    const finished = remoteView({ settled: true, status: "finished", step: 40 });
    let calls = 0;
    const network = lab(remoteView(), { [PROGRESS]: () => {
      calls += 1;
      if (calls === 1) return { body: answer(finished, { rows: [stepRow(3)], more: { metrics: true, hardware: false } }) };
      if (calls === 2) return { body: answer(finished, { diverged: true }) };
      if (calls === 3) return { body: answer(finished, { rows: [stepRow(4)], more: { metrics: false, hardware: true } }) };
      return { body: answer(finished, { rows: [stepRow(5)] }) };
    } });
    show();
    await opened();
    await tick(2_000);
    expect(count(network, PROGRESS)).toBe(4);
    await tick(30_000);
    expect(count(network, PROGRESS)).toBe(4);
  });

  it("slows to every 10 s after three failures and says when it last heard", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: false });
    vi.setSystemTime(HEARD * 1000 + 60_000);
    const unreachable = { code: "fleet_unreachable", message: "m", hint: "h", reason: "timeout" };
    const network = lab(remoteView(), { [PROGRESS]: { body: answer(remoteView({ last_state: "fleet_unreachable", last_error: unreachable }), { error: unreachable }) } });
    show();
    await opened();
    await tick(2_000);
    await tick(2_000);
    expect(count(network, PROGRESS)).toBe(3);
    expect(screen.getAllByText(/No answer came in time/).length).toBeGreaterThan(0);
    await tick(2_000);
    expect(count(network, PROGRESS)).toBe(3);
    await tick(8_000);
    expect(count(network, PROGRESS)).toBe(4);
    expect(screen.getByText(/last heard 1 min ago|last heard 7\d s ago/)).toBeVisible();
  });

  it("asks again at once while the machine has more rows, and fetches the copy again when it diverged", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: false });
    let calls = 0;
    const network = lab(remoteView(), { [PROGRESS]: () => {
      calls += 1;
      if (calls === 1) return { body: answer(remoteView(), { rows: [stepRow(3)], more: { metrics: true, hardware: false } }) };
      if (calls === 2) return { body: answer(remoteView({ copy: { metrics_rows: 0, diverged_at: HEARD, refetches: 1 } }), { diverged: true }) };
      // The server keeps when the copy diverged in its status.
      return { body: answer(remoteView({ copy: { metrics_rows: 1, diverged_at: HEARD, refetches: 1 } })) };
    } });
    show();
    await opened();
    // A full page, then a copy to fetch again from the start (asked at once), then rows as usual.
    expect(count(network, PROGRESS)).toBe(3);
    await opened();
    expect(count(network, COPY)).toBe(2);
    expect(screen.getByText(/fetched again from the start/)).toBeVisible();
  });
});

describe("The copy of a remote run: comparing it with the run it was sent from", () => {
  const LOCAL = `/api/runs/${LOCAL_RUN}`;
  const NAME = "Compare with the run it was sent from";

  it("links the comparison of the two when the run here still exists, reachable by keyboard", async () => {
    lab(remoteView({ settled: true, status: "finished" }), { [LOCAL]: { body: { id: LOCAL_RUN, kind: "gpt", status: "finished" } } });
    show();
    const link = await screen.findByRole("link", { name: NAME });
    expect(link).toHaveAttribute("href", `/runs/compare?ids=${LOCAL_RUN},m%3A${MACHINE}%3A${REMOTE_RUN}`);
    const user = userEvent.setup();
    for (let press = 0; press < 40 && document.activeElement !== link; press += 1) await user.tab();
    expect(link).toHaveFocus();
  });

  it("offers no comparison once the run here has been deleted", async () => {
    const network = lab(remoteView({ settled: true, status: "finished" }), {
      [LOCAL]: { status: 404, body: { error: { code: "run_not_found", message: "There is no run with that id.", hint: "h" } } },
    });
    show();
    expect(await screen.findByRole("heading", { level: 1, name: `Copy of run ${REMOTE_RUN} from Desk` })).toBeVisible();
    await waitFor(() => expect(count(network, LOCAL)).toBe(1));
    expect(screen.queryByRole("link", { name: NAME })).toBeNull();
    // Nor a link to the deleted run's page: it says the run is gone from here.
    await waitFor(() => expect(screen.getByText(`run ${LOCAL_RUN}, since deleted from this lab`)).toBeVisible());
    expect(screen.queryByRole("link", { name: `run ${LOCAL_RUN}` })).toBeNull();
  });

  it("asks nothing about a run here when the copy names none", async () => {
    const network = lab(remoteView({ settled: true, status: "finished", from_run: null }));
    show();
    expect(await screen.findByRole("heading", { level: 1, name: `Copy of run ${REMOTE_RUN} from Desk` })).toBeVisible();
    expect(network.mock.calls.filter(([input]) => String(input).startsWith("/api/runs/"))).toEqual([]);
    expect(screen.queryByRole("link", { name: NAME })).toBeNull();
  });
});

describe("The copy of a remote run: states, each with true words and a next step", () => {
  it.each([
    [{ machine_removed: true }, "was removed from this lab"],
    [{ last_state: "fleet_run_deleted", deleted_on_machine_at: HEARD }, "deleted this run"],
    [{ last_state: "fleet_not_yours", not_yours_at: HEARD }, "not one this lab sent"],
    [{ last_state: "fleet_key_rejected", last_error: { code: "fleet_key_rejected" } }, "refused the key"],
    [{ last_state: "fleet_identity_changed", last_error: { code: "fleet_identity_changed" } }, "different machine now answers"],
    [{ last_state: "fleet_clock", last_error: { code: "fleet_clock", difference_s: 400 } }, "400 seconds ahead"],
    [{ last_state: "fleet_unreachable", last_error: { code: "fleet_unreachable", reason: "refused" } }, "accepted the connection"],
  ] as [Partial<RemoteRunView>, string][])("%o", async (over, words) => {
    const network = lab(remoteView({ settled: true, ...over }));
    show();
    expect(await screen.findByText(new RegExp(words))).toBeVisible();
    expect(count(network, PROGRESS)).toBe(0);
  });

  it("a removed machine is never asked, and Fetch is not offered", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: false });
    const network = lab(remoteView({ machine_removed: true }));
    show();
    await opened();
    await tick(30_000);
    expect(count(network, PROGRESS)).toBe(0);
    expect(screen.queryByRole("button", { name: "Fetch the latest now" })).toBeNull();
  });

  it("a full copy says the full record stays on the machine", async () => {
    lab(remoteView({ settled: true, copy: { metrics_rows: 200_000, hardware_rows: 0, bytes: 1, full: true, diverged_at: null, refetches: 0 } }));
    show();
    expect(await screen.findByText(/The copy is full; the run's full record stays on Desk/)).toBeVisible();
  });
});

describe("The copy of a remote run: Stop and Forget", () => {
  it("Stop asks first, and relays the machine's answer", async () => {
    const user = userEvent.setup();
    const network = lab(remoteView({ settled: true, status: "running" }), {
      [STOP]: { body: { run: remoteView({ settled: true, status: "stopped", stop_asked_at: HEARD }), error: null, outcome: null } },
    });
    show();
    const stop = await screen.findByRole("button", { name: "Stop" });
    await user.click(stop);
    const ask = screen.getByRole("region", { name: "Stop this run on Desk?" });
    expect(ask).toHaveTextContent("checkpoint");
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("region", { name: "Stop this run on Desk?" })).toBeNull();
    expect(stop).toHaveFocus();
    await user.click(stop);
    await user.click(screen.getByRole("button", { name: "Stop the run there" }));
    await waitFor(() => expect(count(network, STOP.replace("POST ", ""), "POST")).toBe(1));
    expect(await screen.findByText(/Asked Desk to stop at .*It answered: Stopped/)).toBeVisible();
    expectEveryControlExplained();
  });

  it("Stop tells the truth when the machine cannot be reached", async () => {
    const user = userEvent.setup();
    lab(remoteView({ settled: true, status: "running" }), {
      [STOP]: { body: { run: remoteView({ settled: true, status: "running" }), error: { code: "fleet_unreachable", message: "m", hint: "h", reason: "refused" },
        outcome: "Could not reach Desk; the run continues there." } },
    });
    show();
    await user.click(await screen.findByRole("button", { name: "Stop" }));
    fireEvent.click(screen.getByRole("button", { name: "Stop the run there" }));
    expect(await screen.findByText("Could not reach Desk; the run continues there.")).toBeVisible();
  });

  it("a stop that did not reach the machine is never said to have been asked", async () => {
    lab(remoteView({ settled: true, status: "running", stop_asked_at: HEARD,
      stop_error: { code: "fleet_unreachable", message: "m", hint: "h", reason: "refused" } }));
    show();
    const line = await screen.findByText(/to stop at/);
    expect(line).toHaveTextContent(/^This lab tried to ask Desk to stop at .*, but the request did not get an answer/);
    expect(screen.queryByText(/^Asked Desk to stop/)).toBeNull();
  });

  it("once the machine reports the run settled, a stop that got no answer is not said to leave it running", async () => {
    lab(remoteView({ settled: true, status: "stopped", stop_asked_at: HEARD,
      stop_error: { code: "fleet_unreachable", message: "m", hint: "h", reason: "refused" } }));
    show();
    await screen.findByRole("heading", { level: 1 });
    expect(screen.queryByText(/to stop at/)).toBeNull();
  });

  it("Forget this copy goes through the shared deletion preview and says the run on the machine is not stopped", async () => {
    const user = userEvent.setup();
    lab(remoteView({ settled: true, status: "running" }), {
      [DELETION]: { body: { items: [{ id: `${MACHINE}-${REMOTE_RUN}`, name: "Copy of run", bytes: 400, files: 3 }], bytes: 400, files: 3, token: "t" } },
    });
    show();
    await user.click(await screen.findByRole("button", { name: "Forget this copy" }));
    const preview = await screen.findByRole("region", { name: "Forget this copy?" });
    expect(within(preview).getAllByText(/is not stopped/).length).toBeGreaterThan(0);
  });
});
