import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch, type Route } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { AddMachine } from "./AddMachine";
import { machineView, SYSTEM } from "./fleetFixtures";

const LIST = "/api/fleet/machines";
const KEY = "0123456789abcdef".repeat(4);

function keyField(): HTMLInputElement {
  return screen.getByLabelText("Fleet key", { selector: "input" }) as HTMLInputElement;
}

async function fill(user: ReturnType<typeof userEvent.setup>, { name = "Desk", address = "http://192.168.1.20:8321", key = KEY } = {}) {
  if (name) await user.type(screen.getByRole("textbox", { name: "Name" }), name);
  if (address) await user.type(screen.getByRole("textbox", { name: "Address" }), address);
  if (key) await user.type(keyField(), key);
}

function refusal(code: string, fields: Record<string, unknown> = {}, status = 400): Route {
  return { status, body: { error: { code, message: "SERVER MESSAGE", hint: "SERVER HINT", ...fields } } };
}

describe("Add a machine", () => {
  it("keeps the key out of password managers and history, and shows it only when asked", async () => {
    const user = userEvent.setup();
    fakeFetch({ "/api/system": { body: SYSTEM } });
    renderWithApp(<AddMachine onAdded={vi.fn()} onClose={vi.fn()} />);
    const field = keyField();
    expect(field).toHaveAttribute("type", "password");
    expect(field).toHaveAttribute("autocomplete", "off");
    expect(field).toHaveAttribute("spellcheck", "false");
    expect(field).toHaveAttribute("autocapitalize", "none");
    expect(field).toHaveAttribute("data-1p-ignore");
    expect(field).toHaveAttribute("data-lpignore", "true");
    expect(field).toHaveAttribute("data-bwignore");
    expect(field).not.toHaveAttribute("name");
    expect(field.closest("form")).toHaveAttribute("autocomplete", "off");
    const show = screen.getByRole("button", { name: "Show the key" });
    expect(show).toHaveAttribute("aria-pressed", "false");
    await user.click(show);
    expect(field).toHaveAttribute("type", "text");
    expect(show).toHaveAttribute("aria-pressed", "true");
    await user.click(show);
    expect(field).toHaveAttribute("type", "password");
    expectEveryControlExplained();
  });

  it("says where the key is, what it grants, and that the traffic is signed but not encrypted", () => {
    fakeFetch({ "/api/system": { body: SYSTEM } });
    renderWithApp(<AddMachine onAdded={vi.fn()} onClose={vi.fn()} />);
    expect(screen.getByText(/start-up lines name the file that holds the key and the command that reads it/)).toBeVisible();
    expect(screen.getByText(/Anyone with this key can make that machine train/)).toBeVisible();
    expect(screen.getByText(/Signed, not encrypted/)).toBeVisible();
    expect(screen.getByText(/anyone who can see the network traffic between the two computers can read/)).toBeVisible();
    expect(screen.getByText(/a run's settings and its data/)).toBeVisible();
    expect(screen.queryByText(/once runs can be/)).toBeNull();
    expect(screen.getByText(/document names/)).toBeVisible();
    expect(screen.getByText(/SSH tunnel/, { selector: "a" })).toBeVisible();
    expect(screen.getByText(/Type the key on this lab's own computer, or over a tunnel/)).toBeVisible();
  });

  it("sends one request however often it is pressed, without disabling the button under the keyboard", async () => {
    const user = userEvent.setup();
    let answer: (route: Route) => void = () => undefined;
    const add = vi.fn(() => new Promise<Route>(resolve => { answer = resolve; }));
    fakeFetch({ "/api/system": { body: SYSTEM }, [`POST ${LIST}`]: add });
    const onAdded = vi.fn();
    renderWithApp(<AddMachine onAdded={onAdded} onClose={vi.fn()} />);
    await fill(user);
    const button = screen.getByRole("button", { name: "Add the machine" });
    button.focus();
    await user.keyboard("{Enter}");
    await user.keyboard("{Enter}");
    expect(add).toHaveBeenCalledTimes(1);
    expect(button).toHaveFocus();
    expect(button).toHaveAttribute("aria-disabled", "true");
    expect(button).not.toBeDisabled();
    expect(screen.getByText(/Asking the machine who it is/)).toBeVisible();
    answer({ body: machineView() });
    await vi.waitFor(() => expect(onAdded).toHaveBeenCalledWith(machineView()));
  });

  const cases: [string, Record<string, unknown>, RegExp, RegExp, string | null][] = [
    ["fleet_key_format", {}, /That is not a fleet key/, /64 characters, 0 to 9 and a to f/, "Fleet key"],
    ["fleet_name_needed", {}, /Give the machine a name/, /tell your machines apart/, "Name"],
    ["fleet_address", { problem: "port" }, /The address has no port, or not a whole number from 1 to 65535/, /http:\/\/192\.168\.1\.20:8321/, "Address"],
    ["fleet_address", { problem: "https" }, /https:\/\/ are not in this version/, /SSH tunnel or a private network/, "Address"],
    ["fleet_address", { problem: "path" }, /a path after the port/, /http:\/\/name:port/, "Address"],
    ["fleet_address", { problem: "user" }, /a user name or password/, /the fleet key is typed in its own field/, "Address"],
    ["fleet_address", { problem: "ipv4_spelling" }, /four numbers from 0 to 255/, /192\.168\.1\.20/, "Address"],
    ["fleet_address_refused", { rule: "own_port" }, /this lab itself/, /address of the other machine's lab/, "Address"],
    ["fleet_address_refused", { rule: "cloud_metadata" }, /a cloud provider's metadata address/, /address of the other machine's lab/, "Address"],
    ["fleet_address_taken", {}, /A machine is already added at this address/, /remove the old one first/, "Address"],
    ["fleet_too_many_machines", {}, /already holds 16 machines/, /Remove a machine you no longer use/, null],
    ["fleet_machine_known", {}, /This machine is already added/, /If its address changed, remove it and add it again/, null],
    ["fleet_own_lab", {}, /That address leads back to this lab/, /another lab, started with fleet access on/, "Address"],
    ["fleet_unreachable", { reason: "refused" }, /Nothing at that address accepted the connection/, /fleet access on/, null],
    ["fleet_key_rejected", {}, /answered that it refused the key.*not signed/, /whole key from that machine's fleet-key file/, "Fleet key"],
    ["fleet_access_off", {}, /fleet access off/, /MODELLAB_FLEET_PEER=1/, null],
    ["fleet_clock", { difference_s: 400 }, /400 seconds ahead/, /Set the machine's clock/, null],
    ["unsafe_fleet_store", {}, /could not safely open its record of machines/, /chmod go-w/, null],
  ];

  it.each(cases)("a refused add (%s %j) is worded from its code, clears the key and puts focus where to fix it", async (code, fields, what, next, focus) => {
    const user = userEvent.setup();
    fakeFetch({ "/api/system": { body: SYSTEM }, [`POST ${LIST}`]: refusal(code, fields) });
    renderWithApp(<AddMachine onAdded={vi.fn()} onClose={vi.fn()} />);
    await fill(user);
    await user.click(screen.getByRole("button", { name: "Show the key" }));
    await user.click(screen.getByRole("button", { name: "Add the machine" }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(what);
    expect(alert).toHaveTextContent(next);
    expect(alert).not.toHaveTextContent("SERVER MESSAGE");
    expect(keyField().value).toBe("");
    expect(keyField()).toHaveAttribute("type", "password");
    expect(document.body.innerHTML).not.toContain(KEY);
    if (focus) expect(screen.getByLabelText(focus, { selector: "input" })).toHaveFocus();
    else expect(alert).toHaveFocus();
  });

  it("a key pasted as cat prints it, with spaces and a newline, is sent without them", async () => {
    const user = userEvent.setup();
    const add = vi.fn((_init?: RequestInit) => ({ body: machineView() }));
    fakeFetch({ "/api/system": { body: SYSTEM }, [`POST ${LIST}`]: add });
    renderWithApp(<AddMachine onAdded={vi.fn()} onClose={vi.fn()} />);
    await fill(user, { key: "" });
    keyField().focus();
    await user.paste(`  ${KEY}\n`);
    await user.click(screen.getByRole("button", { name: "Add the machine" }));
    await vi.waitFor(() => expect(add).toHaveBeenCalledTimes(1));
    expect(JSON.parse(String(add.mock.calls[0]?.[0]?.body)).key).toBe(KEY);
  });

  it.each([
    [KEY.slice(0, 63), /It has 63 characters; a fleet key has 64\./],
    [KEY + KEY, /It has 128 characters; a fleet key has 64\./],
    [KEY.slice(0, 60) + "XYZ!", /It holds characters other than 0 to 9 and a to f/],
  ])("a key not of the fleet key's form is refused before anything is sent, without repeating it (%#)", async (typed, words) => {
    const user = userEvent.setup();
    const network = fakeFetch({ "/api/system": { body: SYSTEM } });
    renderWithApp(<AddMachine onAdded={vi.fn()} onClose={vi.fn()} />);
    await fill(user, { key: typed });
    await user.click(screen.getByRole("button", { name: "Add the machine" }));
    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent("Not added. That is not a fleet key.");
    expect(alert).toHaveTextContent(words);
    expect(alert).toHaveTextContent(/Copy the whole key from the machine's fleet-key file/);
    expect(document.body.innerHTML).not.toContain(typed.slice(0, 12));
    expect(keyField().value).toBe("");
    expect(keyField()).toHaveFocus();
    expect(network.mock.calls.some(([, init]) => init?.method === "POST")).toBe(false);
  });

  it("a code it does not know keeps the lab's own words", async () => {
    const user = userEvent.setup();
    fakeFetch({ "/api/system": { body: SYSTEM }, [`POST ${LIST}`]: { status: 415, body: { error: { code: "json_required", message: "Send this request as JSON.", hint: "Add the machine from the lab's Machines page." } } } });
    renderWithApp(<AddMachine onAdded={vi.fn()} onClose={vi.fn()} />);
    await fill(user);
    await user.click(screen.getByRole("button", { name: "Add the machine" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Send this request as JSON.");
  });

  it("asks for each field before sending, and Cancel closes without sending", async () => {
    const user = userEvent.setup();
    const network = fakeFetch({ "/api/system": { body: SYSTEM } });
    const onClose = vi.fn();
    renderWithApp(<AddMachine onAdded={vi.fn()} onClose={onClose} />);
    await fill(user, { key: "" });
    await user.click(screen.getByRole("button", { name: "Add the machine" }));
    expect(screen.getByRole("alert")).toHaveTextContent("Give the machine's fleet key.");
    expect(keyField()).toHaveFocus();
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    expect(onClose).toHaveBeenCalled();
    expect(network.mock.calls.some(([, init]) => init?.method === "POST")).toBe(false);
  });
});
