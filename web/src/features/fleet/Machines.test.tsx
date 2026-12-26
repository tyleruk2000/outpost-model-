import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { PAGE_HEADER } from "../../api/client";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch, type Route } from "../../test/fakes";
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import { renderWithApp } from "../../test/render";
import { BIDI, checked, HEARD, MACHINE, machineView, OTHER, SCRIPT, SYSTEM } from "./fleetFixtures";
import { shown } from "./MachineCard";
import { Machines } from "./Machines";

const LIST = "/api/fleet/machines";
const CHECK = `/api/fleet/machines/${MACHINE}/check`;
const START = 'MODELLAB_NETWORK=1 MODELLAB_ROOTS="$HOME/lab-texts" MODELLAB_FLEET_PEER=1 scripts/start.sh';

function paths(network: ReturnType<typeof fakeFetch>): string[] {
  return network.mock.calls.map(([input, init]) => `${(init?.method ?? "GET").toUpperCase()} ${String(input)}`);
}

function lab(routes: Record<string, Route | ((init: RequestInit | undefined) => Route | Promise<Route>)>) {
  return fakeFetch({ "/api/system": { body: SYSTEM }, ...routes });
}

/** With the page hidden the screen makes no timed check, so a test sees only the presses. */
function hidePage() {
  Object.defineProperty(document, "visibilityState", { configurable: true, get: () => "hidden" });
}

afterEach(() => {
  vi.useRealTimers();
  // @ts-expect-error removing the test's own getter brings back jsdom's
  delete document.visibilityState;
});

describe("Machines: loading, error and empty", () => {
  it("says it is loading the list", async () => {
    lab({ [LIST]: () => new Promise<Route>(() => undefined) });
    renderWithApp(<Machines />);
    expect(await screen.findByRole("status")).toHaveTextContent("Loading machines");
  });

  it("shows a failed list with what to do, and tries again", async () => {
    const user = userEvent.setup();
    let fail = true;
    lab({ [LIST]: () => fail ? { status: 500, body: { error: { code: "internal_error", message: "The lab hit an error.", hint: "See the terminal." } } } : { body: [] } });
    renderWithApp(<Machines />);
    expect(await screen.findByRole("alert")).toHaveTextContent("The lab hit an error.");
    fail = false;
    await user.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByRole("heading", { name: "No machines yet" })).toBeVisible();
  });

  it("a record of machines the lab cannot open safely says to run chmod go-w on the data folder and its fleet folder", async () => {
    lab({ [LIST]: { status: 409, body: { error: { code: "unsafe_fleet_store", message: "server words", hint: "server hint" } } } });
    renderWithApp(<Machines />);
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("could not safely open its record of machines");
    // The data folder alone is not enough: the fleet folder and those in it are checked too.
    expect(within(alert).getByText("chmod go-w '/Users/me/lab data' && chmod -R go-w '/Users/me/lab data/fleet'")).toBeVisible();
  });

  it("with no machine, teaches what a fleet is for, shows the diagram and the exact command, and offers Add a machine", async () => {
    const network = lab({ [LIST]: { body: [] } });
    renderWithApp(<Machines />);
    expect(await screen.findByRole("heading", { name: "What a fleet is for" })).toBeVisible();
    expect(screen.getByText(/send a GPT run.s settings from its page/)).toBeVisible();
    expect(screen.queryByText(/cannot send runs/)).toBeNull();
    const diagram = screen.getByRole("figure", { name: "What a check sends and what comes back" });
    expect(within(diagram).getByText(/hello: this lab's identity and name$/)).toBeVisible();
    expect(within(diagram).getByText((_, element) => element?.tagName === "P" && element.textContent === "→ status")).toBeVisible();
    expect(within(diagram).getAllByText(/signed with the fleet key/).length).toBeGreaterThan(0);
    expect(screen.getByText(START)).toBeVisible();
    expect(screen.getByText(/The key itself is never printed/)).toBeVisible();
    expect(screen.getByText("cat /home/me/modellab/data/fleet-key")).toBeVisible();
    expect(screen.getByRole("heading", { name: "No machines yet" })).toBeVisible();
    expect(screen.getByRole("button", { name: "Add a machine" })).toBeVisible();
    await expectGlossaryAtFirstUseSoon();
    // Only the list and the lab's own facts were read: no machine was asked anything.
    expect(paths(network).every(path => !path.includes("/check"))).toBe(true);
  });
});

describe("Machines: the guide", () => {
  const GUIDE = "/guides/concepts-a-fleet-of-machines";

  it("the purpose text links the fleet guide when there is no machine", async () => {
    lab({ [LIST]: { body: [] } });
    renderWithApp(<Machines />);
    const intro = (await screen.findByRole("heading", { name: "What a fleet is for" })).closest("section")!;
    expect(within(intro).getByRole("link", { name: "A fleet of machines" })).toHaveAttribute("href", GUIDE);
  });

  it("how a check is protected says a request names the machine it is for (fleet protocol 2)", async () => {
    lab({ [LIST]: { body: [] } });
    renderWithApp(<Machines />);
    await screen.findByRole("heading", { name: "What a fleet is for" });
    const details = screen.getByText("How a check is protected").closest("details")!;
    expect(details).toHaveTextContent(
      "Every request after the add also names that identity, so another machine that holds the same key refuses it.");
  });

  it("the purpose text links the fleet guide beside the list of machines", async () => {
    hidePage();
    lab({ [LIST]: { body: [machineView()] } });
    renderWithApp(<Machines />);
    expect(await screen.findByRole("link", { name: "A fleet of machines" })).toHaveAttribute("href", GUIDE);
  });
});

describe("Machines: the list", () => {
  it("shows what each machine reported, labelled with when it was heard, and asks no machine while the page is hidden", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    hidePage();
    const network = lab({ [LIST]: { body: [machineView()] } });
    renderWithApp(<Machines />);
    const card = await screen.findByRole("article", { name: "Desk" });
    expect(within(card).getByText("Reachable")).toBeVisible();
    expect(within(card).getByText("http://192.168.1.20:8321")).toBeVisible();
    expect(within(card).getByText("1a2b3c4d5e6f")).toBeVisible();
    expect(within(card).getByText(/^Reported by the machine when last heard, at /)).toBeVisible();
    expect(within(card).getByText("Linux 6.8")).toBeVisible();
    expect(within(card).getByText("cpu, cuda")).toBeVisible();
    expect(within(card).getByText(/Training a gpt run: step 120 of 400 on cuda/)).toBeVisible();
    expect(within(card).getByText("2")).toBeVisible();
    expectEveryControlExplained();
    await act(async () => { vi.advanceTimersByTime(120_000); });
    document.dispatchEvent(new Event("visibilitychange"));
    await act(async () => { vi.advanceTimersByTime(60_000); });
    expect(paths(network).filter(path => path.includes("/check"))).toEqual([]);
  });

  it("says when the lab versions differ", async () => {
    lab({ [LIST]: { body: [machineView({ lab_version: "0.2.0+abc1234" })] } });
    renderWithApp(<Machines />);
    const card = await screen.findByRole("article", { name: "Desk" });
    expect(within(card).getByText(/Lab versions differ: this lab runs 0\.1\.0, the machine reported 0\.2\.0\+abc1234/)).toBeVisible();
  });

  it("renders what a machine says as text only, cut to its length", async () => {
    const long = "x".repeat(5000);
    lab({ [LIST]: { body: [machineView({
      reported: { name: SCRIPT, operating_system: BIDI, devices: [SCRIPT, 7], torch_version: long },
      last_status: { heard_at: HEARD, queued: SCRIPT, active: { kind: SCRIPT, step: "1", total_steps: null, device: BIDI } },
    })] } });
    const { container } = renderWithApp(<Machines />);
    const card = await screen.findByRole("article", { name: "Desk" });
    expect(within(card).getAllByText(SCRIPT, { exact: false }).length).toBeGreaterThan(1);
    expect(container.querySelector("img")).toBeNull();
    expect(card.innerHTML).not.toContain("<img");
    expect(card.textContent).not.toContain("x".repeat(201));
    // A direction override from a record changed on disk would reorder what follows it.
    expect(card.textContent).not.toMatch(/[‮​]/);
    expect(within(card).getAllByText("Deskpotname", { exact: false }).length).toBeGreaterThan(0);
    // A field of the wrong type is not shown as if it were a value.
    expect(within(card).getAllByText("Not reported").length).toBeGreaterThan(0);
    for (const element of card.querySelectorAll("*")) {
      expect(element.getAttribute("class") ?? "").not.toContain("onerror");
      expect(element.getAttribute("style") ?? "").toBe("");
      expect(element.getAttribute("href") ?? "").not.toContain("onerror");
    }
  });

  it("explains a changed identity and offers only removing it", async () => {
    lab({ [LIST]: { body: [machineView({ last_state: "fleet_identity_changed", identity_changed: { answered: OTHER, at: HEARD } })] } });
    renderWithApp(<Machines />);
    const card = await screen.findByRole("article", { name: "Desk" });
    expect(within(card).getByText("Identity changed")).toBeVisible();
    const words = within(card).getByText(/A different machine now answers at this address/);
    expect(words).toHaveTextContent(OTHER);
    expect(words).toHaveTextContent(MACHINE);
    expect(within(card).getByText(/remove this machine and add it again/)).toBeVisible();
    const buttons = within(card).getAllByRole("button").filter(button => !button.closest("[data-help-for]"));
    expect(buttons.map(button => button.textContent)).toEqual(["Check", "Remove"]);
    expect(within(card).getByRole("button", { name: "Remove Desk" })).toBeVisible();
  });
});

describe("Machines: checking", () => {
  it("checks one machine when Check is pressed, announces the result and keeps focus on the button", async () => {
    hidePage();
    const user = userEvent.setup();
    let answer: (value: Route) => void = () => undefined;
    const network = lab({ [LIST]: { body: [machineView()] }, [CHECK]: () => new Promise<Route>(resolve => { answer = resolve; }) });
    renderWithApp(<Machines />);
    const card = await screen.findByRole("article", { name: "Desk" });
    const button = within(card).getByRole("button", { name: "Check Desk" });
    await user.click(button);
    expect(button).toHaveFocus();
    expect(button).toHaveAttribute("aria-disabled", "true");
    expect(button).not.toBeDisabled();
    await user.click(button);
    expect(paths(network).filter(path => path.includes("/check"))).toEqual([`GET ${CHECK}`]);
    const init = network.mock.calls.find(([input]) => String(input) === CHECK)?.[1];
    expect(new Headers(init?.headers).get(PAGE_HEADER)).toBe("1");
    answer({ body: checked("reachable", null) });
    expect(await within(card).findByText("Checked Desk: reachable.")).toBeInTheDocument();
    expect(button).toHaveFocus();
    expect(button).toHaveAttribute("aria-disabled", "false");
  });

  const cases: [string, Record<string, unknown>, RegExp, RegExp][] = [
    ["fleet_unreachable", { reason: "refused" }, /Nothing at that address accepted the connection/, /that the other lab is running with fleet access on/],
    ["fleet_unreachable", { reason: "timeout" }, /No answer came in time/, /Check that the machine is on/],
    ["fleet_unreachable", { reason: "no_route" }, /no route to that address/, /firewall/],
    ["fleet_unreachable", { reason: "name_not_found" }, /The name was not found/, /use the machine's IP address/],
    ["fleet_unreachable", { reason: "dropped" }, /closed before the answer was complete/, /Check again/],
    ["fleet_access_off", {}, /answered as a Model lab with fleet access off.*not signed/, /MODELLAB_FLEET_PEER=1/],
    ["fleet_not_a_lab", { status: 200 }, /Something answered at that address \(HTTP status 200\), but not as a Model lab does/, /address and port/],
    ["fleet_key_rejected", {}, /answered that it refused the key.*not signed/, /remove this machine and add it again with the new key/],
    ["fleet_identity_changed", { pinned: MACHINE, answered: OTHER }, /A different machine now answers at this address/, /remove this machine and add it again/],
    ["fleet_clock", { difference_s: 412, machine_time: HEARD }, /clock is 412 seconds ahead of this one/, /Set the machine's clock/],
    ["fleet_clock", { difference_s: -330 }, /clock is 330 seconds behind this one/, /Set the machine's clock/],
    ["fleet_protocol_mismatch", { machine_protocol: 1, lab_protocol: 2, verified: false }, /answered that it speaks fleet protocol 1; this lab speaks 2.*not signed, so this is the machine's own claim/, /^Update the lab on that machine \(git pull, then restart it\), then check again\./],
    ["fleet_protocol_mismatch", { machine_protocol: 3, lab_protocol: 2, verified: true }, /That machine speaks fleet protocol 3; this lab speaks 2\./, /^Update this lab \(git pull, then restart it\), then check again\./],
    ["fleet_protocol_mismatch", {}, /answered that it speaks an unknown fleet protocol; this lab speaks 2\./, /^Update the older lab \(git pull, then restart it\), then check again\./],
    ["fleet_busy_here", {}, /already waiting on 8 answers from machines/, /Try again in a moment/],
    ["fleet_busy_here", { waiting_on: "names", limit: 32 }, /already waiting on 32 machine names to be found, the most it looks up at once, so the machine was not asked/, /Try again in a moment/],
    ["fleet_answer_unsigned", { check: "signature" }, /did not verify with this machine's key/, /Check again/],
    ["fleet_answer_invalid", { field: "status" }, /not in the form this lab expects \(status\)/, /same version/],
    ["fleet_answer_too_large", { limit: 65536 }, /larger than this lab reads \(65,536 bytes\)/, /same version/],
    ["fleet_host_refused", { host: "desk.local" }, /answered that it does not accept the name it was asked by \(desk\.local\).*not signed/, /MODELLAB_HOSTS/],
    ["fleet_address_refused", { rule: "link_local" }, /link-local address/, /address of the other machine's lab/],
  ];

  it.each(cases)("words the %s state from its code and checked fields (%j)", async (state, detail, what, next) => {
    const user = userEvent.setup();
    lab({ [LIST]: { body: [machineView()] }, [CHECK]: { body: checked(state, { code: state, message: "SERVER MESSAGE", hint: "SERVER HINT", ...detail }) } });
    renderWithApp(<Machines />);
    const card = await screen.findByRole("article", { name: "Desk" });
    await user.click(within(card).getByRole("button", { name: "Check Desk" }));
    const words = await within(card).findByText(what);
    expect(words).toBeVisible();
    expect(within(card).getByText(next)).toBeVisible();
    expect(card).not.toHaveTextContent("SERVER MESSAGE");
    expect(within(card).getByText(/^Last known, from /)).toBeVisible();
  });

  it("relays a machine's own refusal as a quoted, labelled line, as text", async () => {
    const user = userEvent.setup();
    lab({ [LIST]: { body: [machineView()] }, [CHECK]: { body: checked("fleet_refused", {
      code: "fleet_refused", message: "m", hint: "h", machine_code: "queue_full", machine_status: 409, machine_message: SCRIPT, machine_hint: "Wait.",
    }) } });
    renderWithApp(<Machines />);
    const card = await screen.findByRole("article", { name: "Desk" });
    await user.click(within(card).getByRole("button", { name: "Check Desk" }));
    expect(await within(card).findByText(/The machine refused the request \(its code: queue_full\)/)).toBeVisible();
    const quote = within(card).getByRole("blockquote" as never);
    // The machine's hint is inside quotation marks too: nothing it sends reads as the lab's words.
    expect(quote).toHaveTextContent(`Desk said: “${SCRIPT}” and suggested: “Wait.”`);
    expect(within(card).getByText(/Read what Desk said above; the person at that machine may need to act/)).toBeVisible();
    expect(card.querySelector("img")).toBeNull();
  });

  it("a machine removed meanwhile says so", async () => {
    const user = userEvent.setup();
    lab({ [LIST]: { body: [machineView()] }, [CHECK]: { status: 404, body: { error: { code: "fleet_machine_unknown", message: "m", hint: "h" } } } });
    renderWithApp(<Machines />);
    const card = await screen.findByRole("article", { name: "Desk" });
    await user.click(within(card).getByRole("button", { name: "Check Desk" }));
    expect(await within(card).findByText(/has no machine with that identity/)).toBeVisible();
  });
});

describe("Machines: removing", () => {
  it("removes through the shared deletion preview by keyboard, then announces it and takes focus", async () => {
    const user = userEvent.setup();
    let list = [machineView()];
    const route = `/api/deletions/fleet-machine/${MACHINE}`;
    const preview = { token: "t1", bytes: 900, files: 2, items: [
      { id: MACHINE, kind: "machine", name: "Machine “Desk”", bytes: 600, files: 1 },
      { id: MACHINE, kind: "machine key", name: "Fleet key of “Desk”", bytes: 300, files: 1 },
    ] };
    const confirm = vi.fn((_init?: RequestInit) => { list = []; return { body: { bytes: 900, files: 2 } }; });
    // The list after the removal comes a moment after the removal's answer, as in a browser.
    lab({ [LIST]: () => list.length ? { body: list } : new Promise<Route>(resolve => setTimeout(() => resolve({ body: list }), 100)),
      [route]: { body: preview }, [`POST ${route}`]: confirm });
    renderWithApp(<Machines />);
    const card = await screen.findByRole("article", { name: "Desk" });
    expect((await screen.findAllByRole("link", { name: "fleet access" }))[0]).toBeVisible();
    await expectGlossaryAtFirstUseSoon();
    within(card).getByRole("button", { name: "Remove Desk" }).focus();
    await user.keyboard("{Enter}");
    const question = await screen.findByRole("region", { name: "Remove this machine?" });
    expect(question).toHaveTextContent("Nothing on the machine changes");
    expect(question).toHaveTextContent("copies of runs sent to Desk stay here");
    await user.keyboard("{Escape}");
    expect(within(card).getByRole("button", { name: "Remove Desk" })).toHaveFocus();
    await user.keyboard("{Enter}");
    await screen.findByRole("region", { name: "Remove this machine?" });
    await user.click(screen.getByRole("button", { name: "Remove the machine" }));
    expect(JSON.parse(String(confirm.mock.calls[0]?.[0]?.body))).toEqual({ token: "t1" });
    expect(await screen.findByRole("heading", { name: "No machines yet" })).toBeVisible();
    await waitFor(() => expect(screen.getByText("Removed Desk. Nothing on the machine changed.")).toHaveFocus());
  });
});

describe("Machines: adding", () => {
  it("adds with Enter, clears the key, shows only its short id, announces it and moves focus to the new card", async () => {
    const user = userEvent.setup();
    const added = machineView({ name: "Desk", machine: OTHER, short_key_id: "9f8e7d6c5b4a" });
    let list = [machineView({ name: "Laptop" })];
    const add = vi.fn((_init?: RequestInit) => { list = [...list, added]; return { body: added }; });
    lab({ [LIST]: () => ({ body: list }), [`POST ${LIST}`]: add });
    const { client } = renderWithApp(<Machines />);
    await screen.findByRole("article", { name: "Laptop" });
    const opener = screen.getByRole("button", { name: "Add a machine" });
    await user.click(opener);
    expect(opener).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByRole("textbox", { name: "Name" })).toHaveFocus();
    await user.type(screen.getByRole("textbox", { name: "Name" }), "Desk");
    await user.type(screen.getByRole("textbox", { name: "Address" }), "http://192.168.1.20:8321");
    const key = "ab".repeat(32);
    const keyField = screen.getByLabelText("Fleet key", { selector: "input" }) as HTMLInputElement;
    await user.type(keyField, `${key}{Enter}`);
    expect(add).toHaveBeenCalledTimes(1);
    expect(JSON.parse(String(add.mock.calls[0]?.[0]?.body))).toEqual({ name: "Desk", address: "http://192.168.1.20:8321", key });
    const heading = await screen.findByRole("heading", { name: "Desk", level: 3 });
    await waitFor(() => expect(heading).toHaveFocus());
    expect(screen.getByText(/Added Desk\. Its key's short id is 9f8e7d6c5b4a/).closest("[role=status]")).not.toBeNull();
    // The key is nowhere: not in the page, the caches, storage or the address.
    expect(document.body.innerHTML).not.toContain(key);
    for (const input of document.querySelectorAll("input")) expect(input.value).not.toContain(key);
    expect(JSON.stringify(client.getQueryCache().getAll().map(query => query.state.data))).not.toContain(key);
    expect(JSON.stringify(client.getMutationCache().getAll().map(mutation => mutation.state))).not.toContain(key);
    expect(JSON.stringify({ ...localStorage })).not.toContain(key);
    expect(JSON.stringify({ ...sessionStorage })).not.toContain(key);
    expect(window.location.href).not.toContain(key);
    expectEveryControlExplained();
  });
});

describe("Machine text on the page", () => {
  it("removes what the server's clean_text removes: controls, format characters, separators, lone surrogates, mark towers", () => {
    expect(shown("a\u2028b\u2029c\u2060d\u2066e\u2069f\u00adg\ufffeh", 80)).toBe("abcdefgh");
    expect(shown("x\ud800y", 80)).toBe("xy");
    expect(shown(`e${"\u0301".repeat(20)}!`, 80)).toBe(`e${"\u0301".repeat(8)}!`);
    expect(shown("\u202e\u200b\n", 80)).toBeNull();
    expect(shown("ab", 1)).toBe("a…");
    expect(shown("😀😀😀", 2)).toBe("😀😀…");
    expect(shown(7, 80)).toBeNull();
  });
});
