/**
 * The Machines screen's own checks, each bound the design sets ("opening Machines checks
 * each machine once and then every 10 s while the screen is visible"), with fake timers.
 */
import { act, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fakeFetch, type Route } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { checked, machineView, MACHINE, OTHER, SYSTEM } from "./fleetFixtures";
import { Machines } from "./Machines";

const LIST = "/api/fleet/machines";
const check = (machine: string) => `/api/fleet/machines/${machine}/check`;
const THIRD = "c3".repeat(16);

let visibility: DocumentVisibilityState = "visible";
function setVisibility(value: DocumentVisibilityState) {
  visibility = value;
  document.dispatchEvent(new Event("visibilitychange"));
}

beforeEach(() => {
  visibility = "visible";
  Object.defineProperty(document, "visibilityState", { configurable: true, get: () => visibility });
  vi.useFakeTimers({ shouldAdvanceTime: false });
});
afterEach(() => {
  vi.useRealTimers();
  // @ts-expect-error the jsdom getter returns once the test's own is removed
  delete document.visibilityState;
});

function checksOf(network: ReturnType<typeof fakeFetch>, machine = MACHINE): number {
  return network.mock.calls.filter(([input]) => String(input) === check(machine)).length;
}

async function wait(ms: number) {
  await act(async () => { await vi.advanceTimersByTimeAsync(ms); });
}

/** `get` once it stops throwing, moving the fake clock a millisecond at a time. */
async function find<T>(get: () => T): Promise<T> {
  for (let tries = 0; tries < 50; tries += 1) {
    try { return get(); } catch { await wait(1); }
  }
  return get();
}

function lab(machines = [machineView()], answers: Record<string, () => Route | Promise<Route>> = {}) {
  return fakeFetch({
    "/api/system": { body: SYSTEM },
    [LIST]: { body: machines },
    ...Object.fromEntries(machines.map(item => [check(item.machine),
      answers[item.machine] ?? (() => ({ body: checked("reachable", null, { machine: item.machine, name: item.name }) }))])),
  });
}

describe("Machines: the screen's own checks", () => {
  it("says on the screen that it checks on opening and every 10 seconds while in view", async () => {
    lab();
    renderWithApp(<Machines />);
    await wait(0);
    expect(await find(() => screen.getByText(/checks each machine when you open this screen, then every 10 seconds while the screen is open and in view/))).toBeVisible();
    expect(screen.getByText(/hidden or you leave this screen/)).toBeVisible();
    // Opening the screen checks every machine once, a refused key's too (the test below).
    expect(screen.getByText(/one whose key was refused is asked again only when you press Check or open this screen again/)).toBeVisible();
  });

  it("checks a machine whose key was refused once when the screen opens, then not until Check", async () => {
    const refused = { code: "fleet_key_rejected", message: "m", hint: "h" };
    const network = lab([machineView({ last_state: "fleet_key_rejected" })], { [MACHINE]: () => ({ body: checked("fleet_key_rejected", refused) }) });
    renderWithApp(<Machines />);
    await find(() => screen.getByRole("article", { name: "Desk" }));
    await wait(10);
    await wait(10 * 60_000);
    expect(checksOf(network)).toBe(1);
  });

  it("checks each machine once on opening, then every 10 seconds, timed from the end of the last check", async () => {
    const network = lab();
    renderWithApp(<Machines />);
    await wait(0);
    await find(() => screen.getByRole("article", { name: "Desk" }));
    await wait(10);
    expect(checksOf(network)).toBe(1);
    await wait(9_000);
    expect(checksOf(network)).toBe(1);
    await wait(1_100);
    expect(checksOf(network)).toBe(2);
    await wait(10_100);
    expect(checksOf(network)).toBe(3);
  });

  it("never sends a second check while one is waiting for its answer", async () => {
    let answer: () => void = () => undefined;
    const network = lab([machineView()], { [MACHINE]: () => new Promise<Route>(resolve => {
      answer = () => resolve({ body: checked("reachable", null) });
    }) });
    renderWithApp(<Machines />);
    await find(() => screen.getByRole("article", { name: "Desk" }));
    await wait(60_000);
    expect(checksOf(network)).toBe(1);
    // A press of Check while the timed one waits is ignored too.
    within(screen.getByRole("article", { name: "Desk" })).getByRole("button", { name: "Check Desk" }).click();
    await wait(0);
    expect(checksOf(network)).toBe(1);
    answer();
    await wait(9_900);
    expect(checksOf(network)).toBe(1);
    await wait(200);
    expect(checksOf(network)).toBe(2);
  });

  it("asks nothing while the page is hidden, and checks at once when it is in view again", async () => {
    const network = lab();
    renderWithApp(<Machines />);
    await find(() => screen.getByRole("article", { name: "Desk" }));
    await wait(10);
    expect(checksOf(network)).toBe(1);
    act(() => setVisibility("hidden"));
    await wait(5 * 60_000);
    expect(checksOf(network)).toBe(1);
    act(() => setVisibility("visible"));
    await wait(10);
    expect(checksOf(network)).toBe(2);
  });

  it("asks nothing while the removal preview is open, so its own check cannot make the preview stale", async () => {
    // A check rewrites the machine's record, and the removal preview binds that file: a timed
    // check landing while the person reads the preview made Remove refuse ("has changed since
    // the preview"), every time the person took longer than 10 seconds.
    const route = `/api/deletions/fleet-machine/${MACHINE}`;
    const preview = { token: "t1", bytes: 900, files: 2, items: [
      { id: MACHINE, kind: "machine", name: "Machine “Desk”", bytes: 600, files: 1 },
      { id: MACHINE, kind: "machine key", name: "Fleet key of “Desk”", bytes: 300, files: 1 },
    ] };
    const network = fakeFetch({
      "/api/system": { body: SYSTEM },
      [LIST]: { body: [machineView()] },
      [check(MACHINE)]: () => ({ body: checked("reachable", null) }),
      [route]: { body: preview },
    });
    renderWithApp(<Machines />);
    const card = await find(() => screen.getByRole("article", { name: "Desk" }));
    await wait(10);
    expect(checksOf(network)).toBe(1);
    act(() => within(card).getByRole("button", { name: "Remove Desk" }).click());
    await find(() => screen.getByRole("region", { name: "Remove this machine?" }));
    await wait(5 * 60_000);
    expect(checksOf(network)).toBe(1);
    act(() => screen.getByRole("button", { name: "Keep it" }).click());
    await wait(10_100);
    expect(checksOf(network)).toBe(2);
  });

  it("offers Remove only once a check on its way has answered, so its answer cannot make the preview stale", async () => {
    let answer: () => void = () => undefined;
    const route = `/api/deletions/fleet-machine/${MACHINE}`;
    const network = fakeFetch({
      "/api/system": { body: SYSTEM },
      [LIST]: { body: [machineView()] },
      [check(MACHINE)]: () => new Promise<Route>(resolve => { answer = () => resolve({ body: checked("reachable", null) }); }),
      [route]: { body: { token: "t1", bytes: 1, files: 1, items: [{ id: MACHINE, kind: "machine", name: "Machine “Desk”", bytes: 1, files: 1 }] } },
    });
    renderWithApp(<Machines />);
    const card = await find(() => screen.getByRole("article", { name: "Desk" }));
    await wait(10);
    expect(checksOf(network)).toBe(1);
    const remove = within(card).getByRole("button", { name: "Remove Desk" });
    expect(remove).toHaveAttribute("aria-disabled", "true");
    act(() => remove.click());
    await wait(10);
    expect(screen.queryByRole("region", { name: "Remove this machine?" })).toBeNull();
    expect(network.mock.calls.filter(([input]) => String(input) === route)).toHaveLength(0);
    await act(async () => { answer(); });
    await wait(10);
    expect(remove).toHaveAttribute("aria-disabled", "false");
    act(() => remove.click());
    expect(await find(() => screen.getByRole("region", { name: "Remove this machine?" }))).toBeVisible();
  });

  it("asks nothing on opening while the page is hidden", async () => {
    visibility = "hidden";
    const network = lab();
    renderWithApp(<Machines />);
    await find(() => screen.getByRole("article", { name: "Desk" }));
    await wait(60_000);
    expect(checksOf(network)).toBe(0);
  });

  it("stops at once when the screen is left", async () => {
    const network = lab();
    const { unmount } = renderWithApp(<Machines />);
    await find(() => screen.getByRole("article", { name: "Desk" }));
    await wait(10);
    expect(checksOf(network)).toBe(1);
    unmount();
    await wait(5 * 60_000);
    expect(checksOf(network)).toBe(1);
  });

  it("after three failed checks in a row asks once a minute, and every 10 seconds again once it answers", async () => {
    let reachable = false;
    const network = lab([machineView()], { [MACHINE]: () => ({ body: reachable ? checked("reachable", null)
      : checked("fleet_unreachable", { code: "fleet_unreachable", message: "m", hint: "h", reason: "refused" }) }) });
    renderWithApp(<Machines />);
    await find(() => screen.getByRole("article", { name: "Desk" }));
    await wait(10);
    await wait(10_100);
    await wait(10_100);
    expect(checksOf(network)).toBe(3);
    await wait(30_000);
    expect(checksOf(network)).toBe(3);
    reachable = true;
    await wait(30_100);
    expect(checksOf(network)).toBe(4);
    await wait(10_100);
    expect(checksOf(network)).toBe(5);
  });

  it.each([
    ["fleet_key_rejected", { code: "fleet_key_rejected", message: "m", hint: "h" }],
    ["fleet_identity_changed", { code: "fleet_identity_changed", message: "m", hint: "h", pinned: MACHINE, answered: OTHER }],
  ])("stops after a check ends in %s, until the person presses Check", async (state, detail) => {
    const network = lab([machineView()], { [MACHINE]: () => ({ body: checked(state, detail) }) });
    renderWithApp(<Machines />);
    const card = await find(() => screen.getByRole("article", { name: "Desk" }));
    await wait(10);
    await wait(10 * 60_000);
    expect(checksOf(network)).toBe(1);
    within(card).getByRole("button", { name: "Check Desk" }).click();
    await wait(10);
    expect(checksOf(network)).toBe(2);
    await wait(10 * 60_000);
    expect(checksOf(network)).toBe(2);
  });

  it("stops after the lab itself refuses the check, until the person presses Check", async () => {
    const network = lab([machineView()], { [MACHINE]: () => ({ status: 403,
      body: { error: { code: "page_required", message: "Only the lab's own page can ask for this.", hint: "Open the lab." } } }) });
    renderWithApp(<Machines />);
    await find(() => screen.getByRole("article", { name: "Desk" }));
    await wait(10 * 60_000);
    expect(checksOf(network)).toBe(1);
  });

  it("never asks a machine whose identity changed, or whose record is unreadable", async () => {
    const changed = machineView({ last_state: "fleet_identity_changed", identity_changed: { answered: OTHER, at: 1 } });
    const damaged = machineView({ machine: THIRD, name: "Unreadable machine record", damaged: true });
    const network = lab([changed, damaged]);
    renderWithApp(<Machines />);
    await find(() => screen.getByRole("article", { name: "Desk" }));
    await wait(10 * 60_000);
    expect(checksOf(network)).toBe(0);
    expect(checksOf(network, THIRD)).toBe(0);
  });

  it("waits on at most two machines at once", async () => {
    const answers: (() => void)[] = [];
    const slow = (machine: string, name: string) => () => new Promise<Route>(resolve => {
      answers.push(() => resolve({ body: checked("reachable", null, { machine, name }) }));
    });
    const network = lab([machineView(), machineView({ machine: OTHER, name: "Laptop" }), machineView({ machine: THIRD, name: "Pi" })],
      { [MACHINE]: slow(MACHINE, "Desk"), [OTHER]: slow(OTHER, "Laptop"), [THIRD]: slow(THIRD, "Pi") });
    renderWithApp(<Machines />);
    await find(() => screen.getByRole("article", { name: "Pi" }));
    await wait(10);
    const asked = () => checksOf(network, MACHINE) + checksOf(network, OTHER) + checksOf(network, THIRD);
    expect(asked()).toBe(2);
    await wait(60_000);
    expect(asked()).toBe(2);
    answers.shift()?.();
    await wait(10);
    expect(asked()).toBe(3);
  });

  it("does not announce a timed check whose state is the same as before", async () => {
    lab();
    renderWithApp(<Machines />);
    const card = await find(() => screen.getByRole("article", { name: "Desk" }));
    await wait(10);
    await wait(10_100);
    expect(within(card).queryByText(/^Checked Desk/)).toBeNull();
  });
});
