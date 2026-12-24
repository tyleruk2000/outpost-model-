import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch, type Route } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import type { SendView } from "./api";
import { CONFIRMATION, LOCAL_RUN, MACHINE, machineView, OTHER, REMOTE_RUN, REQUEST, sendView, SYSTEM } from "./fleetFixtures";
import { SendRun } from "./SendRun";

const PREVIEW = `POST /api/fleet/machines/${MACHINE}/send-preview`;
const CONFIRM = "POST /api/fleet/sends";
const ADVANCE = `POST /api/fleet/sends/${REQUEST}/advance`;
const ABANDON = `POST /api/fleet/sends/${REQUEST}/abandon`;

type Handler = Route | ((init: RequestInit | undefined) => Route | Promise<Route>);

function lab(routes: Record<string, Handler> = {}) {
  return fakeFetch({
    "/api/system": { body: SYSTEM },
    "/api/fleet/machines": { body: [machineView(), machineView({ machine: OTHER, name: "Pi", address: "http://pi.local:8321" })] },
    "/api/fleet/sends": { body: [] },
    ...routes,
  });
}

function calls(network: ReturnType<typeof fakeFetch>, method: string, path: string): RequestInit[] {
  return network.mock.calls.filter(([input, init]) => String(input) === path && (init?.method ?? "GET").toUpperCase() === method)
    .map(([, init]) => init ?? {});
}
const posted = (network: ReturnType<typeof fakeFetch>, route: string) => calls(network, "POST", route.replace(/^POST /, ""));

function setVisibility(state: "visible" | "hidden") {
  Object.defineProperty(document, "visibilityState", { configurable: true, get: () => state });
  document.dispatchEvent(new Event("visibilitychange"));
}

afterEach(() => {
  vi.useRealTimers();
  // @ts-expect-error removing the test's own getter brings back jsdom's
  delete document.visibilityState;
});

async function openPreview(user: ReturnType<typeof userEvent.setup>) {
  await user.click(await screen.findByRole("button", { name: "Run these settings on another machine" }));
  await user.click(await screen.findByRole("radio", { name: "Send to Desk" }));
  await user.click(screen.getByRole("button", { name: "See what would be sent" }));
  return screen.findByRole("heading", { name: /What would leave this computer/ });
}

describe("Send from a run: choosing a machine, contacting none", () => {
  it("opening the run and the panel contacts no machine; the machines are read from this lab", async () => {
    const user = userEvent.setup();
    const network = lab({ [PREVIEW]: { body: sendView() } });
    renderWithApp(<SendRun runId={LOCAL_RUN} />);
    await user.click(await screen.findByRole("button", { name: "Run these settings on another machine" }));
    expect(await screen.findByRole("radio", { name: "Send to Desk" })).toBeVisible();
    expect(screen.getByRole("radio", { name: "Send to Pi" })).toBeVisible();
    expect(posted(network, PREVIEW)).toHaveLength(0);
    expect(screen.getByText(/asks the machine which of this run's data it already holds/)).toBeVisible();
    expectEveryControlExplained();
  });

  it("with no machine added, says so and links to Machines", async () => {
    const user = userEvent.setup();
    lab({ "/api/fleet/machines": { body: [] } });
    renderWithApp(<SendRun runId={LOCAL_RUN} />);
    await user.click(await screen.findByRole("button", { name: "Run these settings on another machine" }));
    const empty = (await screen.findByText("No machine added yet")).closest("div")!;
    expect(within(empty).getByRole("link", { name: "Machines" })).toHaveAttribute("href", "/machines");
  });

  it("a machine list that fails says so with a retry", async () => {
    const user = userEvent.setup();
    lab({ "/api/fleet/machines": { status: 500, body: { error: { code: "internal_error", message: "The lab hit an error.", hint: "See the terminal." } } } });
    renderWithApp(<SendRun runId={LOCAL_RUN} />);
    await user.click(await screen.findByRole("button", { name: "Run these settings on another machine" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("The lab hit an error.");
    expect(screen.getByRole("button", { name: "Try again" })).toBeVisible();
  });
});

describe("Send from a run: the consent screen", () => {
  it("lists everything that would leave, where it goes and who can read it, before anything leaves", async () => {
    const user = userEvent.setup();
    const names = Array.from({ length: 50 }, (_, index) => `doc-${index}.txt`);
    const network = lab({ [PREVIEW]: { body: sendView({ leaving: [
      { what: "dataset", name: "Diary", bytes: 123_456, passages: 240, sources: ["my notes"], sources_total: 1, documents: 72, document_names: names, private: false },
      { what: "tokeniser", name: "char tokeniser", kind: "char", vocab_size: 65, bytes: 2_048, private: false },
      { what: "settings", name: `Run ${LOCAL_RUN}`, bytes: 512, private: false },
    ] }) } });
    renderWithApp(<SendRun runId={LOCAL_RUN} />);
    const heading = await openPreview(user);
    expect(posted(network, PREVIEW)).toHaveLength(1);
    expect(JSON.parse(String(posted(network, PREVIEW)[0]!.body))).toEqual({ run: LOCAL_RUN });
    const preview = heading.closest("section")!;
    const text = preview.textContent ?? "";
    for (const part of ["Diary", "123,456 bytes", "240", "my notes", "doc-0.txt", "doc-49.txt", "and 22 more documents not listed here",
      "char", "65", "2,048 bytes", `Run ${LOCAL_RUN}`, "Once upon a time", "sample_prompt", "Model lab", "Desk", "http://192.168.1.20:8321",
      "A private network", "same network", "signed, not encrypted", "the sample prompt", "generated sample text", "never the fleet key"]) {
      expect(text.toLowerCase()).toContain(part.toLowerCase());
    }
    expect(within(preview).getByRole("link", { name: "SSH tunnel" })).toBeVisible();
    // A size under a kilobyte is said once; a larger one is rounded, then given exactly.
    expect(within(preview).getByRole("heading", { name: `The run “Run ${LOCAL_RUN}” and every setting (512 bytes)` })).toBeVisible();
    expect(text).not.toContain("bytes (512 bytes)");
    expect(text).toContain("2.0 kB (2,048 bytes)");
    // Focus goes to what is listed, never to the button that sends.
    expect(heading).toHaveFocus();
    expect(screen.getByRole("button", { name: /^Send/ })).not.toHaveFocus();
    expect(posted(network, CONFIRM)).toHaveLength(0);
    expectEveryControlExplained();
  });

  it("the device listed among the settings is the one chosen, since that is what is sent", async () => {
    const user = userEvent.setup();
    lab({ [PREVIEW]: { body: sendView({ settings: { steps: 40, device: "cpu" } }) } });
    renderWithApp(<SendRun runId={LOCAL_RUN} />);
    await openPreview(user);
    const device = () => within(screen.getByRole("heading", { name: /and every setting/ }).closest("section")!).getByText("device").closest("div")!;
    expect(device()).toHaveTextContent('"auto"');
    await user.selectOptions(screen.getByRole("combobox", { name: "Device" }), "mps");
    expect(device()).toHaveTextContent('"mps"');
    expect(device()).not.toHaveTextContent("cpu");
  });

  it("only the settings leave when the machine holds the data, and it says why", async () => {
    const user = userEvent.setup();
    lab({ [PREVIEW]: { body: sendView({ needs: { dataset: false, tokeniser: false }, leaving: [{ what: "settings", name: `Run ${LOCAL_RUN}`, bytes: 512, private: false }] }) } });
    renderWithApp(<SendRun runId={LOCAL_RUN} />);
    await openPreview(user);
    expect(screen.getByText(/already holds this run's dataset and tokeniser/)).toBeVisible();
    expect(screen.queryByRole("checkbox", { name: /Send the data listed above/ })).toBeNull();
    expect(screen.getByRole("button", { name: "Send the run" })).toHaveAttribute("aria-disabled", "false");
  });

  it("Send waits for the data choice; a press before it sends nothing and says what is missing", async () => {
    const user = userEvent.setup();
    const network = lab({ [PREVIEW]: { body: sendView() }, [CONFIRM]: { body: sendView({ state: "confirmed", step: "announce" }) },
      [ADVANCE]: () => new Promise<Route>(() => undefined) });
    renderWithApp(<SendRun runId={LOCAL_RUN} />);
    await openPreview(user);
    const send = screen.getByRole("button", { name: "Send a copy of the data and the run" });
    expect(send).toHaveAttribute("aria-disabled", "true");
    await user.click(send);
    expect(posted(network, CONFIRM)).toHaveLength(0);
    expect(screen.getByRole("alert")).toHaveTextContent("Nothing was sent");
    const box = screen.getByRole("checkbox", { name: "Send the data listed above to Desk" });
    expect(box).not.toBeChecked();
    await user.click(box);
    // Enter in a field does not send.
    screen.getByRole("combobox", { name: "Device" }).focus();
    await user.keyboard("{Enter}");
    expect(posted(network, CONFIRM)).toHaveLength(0);
    expect(send).toHaveAttribute("aria-disabled", "false");
    await user.selectOptions(screen.getByRole("combobox", { name: "Device" }), "mps");
    await user.click(send);
    await waitFor(() => expect(posted(network, CONFIRM)).toHaveLength(1));
    expect(JSON.parse(String(posted(network, CONFIRM)[0]!.body))).toEqual({
      request_id: REQUEST, confirmation: CONFIRMATION, device: "mps", send_data: true, confirm_private: false });
  });

  it("private data needs its own step with its own words, unticked every time", async () => {
    const user = userEvent.setup();
    const network = lab({ [PREVIEW]: { body: sendView({ private_needed: true, leaving: [
      { what: "dataset", name: "Diary", bytes: 1000, passages: 4, sources: [], sources_total: 0, documents: 1, document_names: ["me.txt"], private: true },
      { what: "tokeniser", name: "char tokeniser", kind: "char", vocab_size: 65, bytes: 2_048, private: true },
      { what: "settings", name: `Run ${LOCAL_RUN}`, bytes: 512, private: false },
    ] }) }, [CONFIRM]: { body: sendView({ state: "confirmed", step: "announce", confirm_private: true }) },
      [ADVANCE]: () => new Promise<Route>(() => undefined) });
    renderWithApp(<SendRun runId={LOCAL_RUN} />);
    await openPreview(user);
    const group = screen.getByRole("group", { name: "Private data" });
    expect(group).toHaveTextContent("marked private");
    expect(group).toHaveTextContent("without encryption");
    const privateBox = within(group).getByRole("checkbox", { name: "Send this private data to Desk without encryption" });
    expect(privateBox).not.toBeChecked();
    await user.click(screen.getByRole("checkbox", { name: "Send the data listed above to Desk" }));
    const send = screen.getByRole("button", { name: "Send a copy of the data and the run" });
    expect(send).toHaveAttribute("aria-disabled", "true");
    await user.click(send);
    expect(posted(network, CONFIRM)).toHaveLength(0);
    expect(screen.getByRole("alert")).toHaveTextContent("private");
    await user.click(privateBox);
    await user.click(send);
    await waitFor(() => expect(posted(network, CONFIRM)).toHaveLength(1));
    expect(JSON.parse(String(posted(network, CONFIRM)[0]!.body)).confirm_private).toBe(true);
  });

  it("a confirmation refused because something changed says nothing was sent and offers to look again", async () => {
    const user = userEvent.setup();
    let previews = 0;
    const network = lab({
      [PREVIEW]: () => { previews += 1; return { body: sendView() }; },
      [CONFIRM]: { status: 409, body: { error: { code: "fleet_send_changed", message: "server words", hint: "server hint" } } },
    });
    renderWithApp(<SendRun runId={LOCAL_RUN} />);
    await openPreview(user);
    await user.click(screen.getByRole("checkbox", { name: "Send the data listed above to Desk" }));
    await user.click(screen.getByRole("button", { name: "Send a copy of the data and the run" }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Nothing was sent");
    await user.click(screen.getByRole("button", { name: "Look again" }));
    await waitFor(() => expect(previews).toBe(2));
    expect(posted(network, CONFIRM)).toHaveLength(1);
    // The new list is a new question: nothing ticked for the old one carries over.
    await screen.findByRole("heading", { name: /What would leave this computer/ });
    expect(screen.getByRole("checkbox", { name: "Send the data listed above to Desk" })).not.toBeChecked();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("a preview refused before anything left names both sizes", async () => {
    const user = userEvent.setup();
    lab({ [PREVIEW]: { body: sendView({ state: "refused", step: "refused", confirmation: null,
      refusal: { code: "fleet_data_too_large", message: "m", hint: "h", bytes: 60_000_000, limit: 50_000_000 } }) } });
    renderWithApp(<SendRun runId={LOCAL_RUN} />);
    await user.click(await screen.findByRole("button", { name: "Run these settings on another machine" }));
    await user.click(await screen.findByRole("radio", { name: "Send to Desk" }));
    await user.click(screen.getByRole("button", { name: "See what would be sent" }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("60,000,000 bytes");
    expect(alert).toHaveTextContent("Nothing was sent");
    expect(screen.queryByRole("button", { name: /^Send/ })).toBeNull();
  });

  it("a preview refused as too large for the machine says why in the lab's words and that nothing was sent", async () => {
    const user = userEvent.setup();
    const message = "The run takes 30,000 steps; a machine takes runs from a control lab of at most 20,000.";
    lab({ [PREVIEW]: { body: sendView({ state: "refused", step: "refused", confirmation: null,
      refusal: { code: "fleet_run_too_large", message, hint: "Send a run with fewer steps." } }) } });
    renderWithApp(<SendRun runId={LOCAL_RUN} />);
    await user.click(await screen.findByRole("button", { name: "Run these settings on another machine" }));
    await user.click(await screen.findByRole("radio", { name: "Send to Desk" }));
    await user.click(screen.getByRole("button", { name: "See what would be sent" }));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Too large for that machine.");
    expect(alert).toHaveTextContent(`Nothing was sent. ${message}`);
    expect(alert).toHaveTextContent("Send a run with fewer steps.");
    expect(screen.queryByRole("button", { name: /^Send/ })).toBeNull();
  });

  it("a preview that could not reach the machine says so and can be tried again", async () => {
    const user = userEvent.setup();
    lab({ [PREVIEW]: { status: 502, body: { error: { code: "fleet_unreachable", message: "m", hint: "h", reason: "refused" } } } });
    renderWithApp(<SendRun runId={LOCAL_RUN} />);
    await user.click(await screen.findByRole("button", { name: "Run these settings on another machine" }));
    await user.click(await screen.findByRole("radio", { name: "Send to Desk" }));
    await user.click(screen.getByRole("button", { name: "See what would be sent" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Nothing at that address accepted the connection");
    expect(screen.getByRole("button", { name: "See what would be sent" })).toBeVisible();
  });

  it("Cancel drops the preview and its export, and gives focus back to the opener", async () => {
    const user = userEvent.setup();
    const network = lab({ [PREVIEW]: { body: sendView() }, [ABANDON]: { body: sendView({ state: "abandoned" }) } });
    renderWithApp(<SendRun runId={LOCAL_RUN} />);
    await openPreview(user);
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(posted(network, ABANDON)).toHaveLength(1));
    await waitFor(() => expect(screen.getByRole("button", { name: "Run these settings on another machine" })).toHaveFocus());
  });
});

/** Confirm a preview, with fake timers from then on. */
async function confirmed(routes: Record<string, Handler>) {
  const user = userEvent.setup();
  const network = lab({ [PREVIEW]: { body: sendView() }, [CONFIRM]: { body: sendView({ state: "confirmed", step: "announce" }) }, ...routes });
  const rendered = renderWithApp(<SendRun runId={LOCAL_RUN} />);
  await openPreview(user);
  await user.click(screen.getByRole("checkbox", { name: "Send the data listed above to Desk" }));
  vi.useFakeTimers({ shouldAdvanceTime: false, toFake: ["setTimeout", "clearTimeout", "setInterval", "clearInterval", "Date"] });
  fireEvent.click(screen.getByRole("button", { name: "Send a copy of the data and the run" }));
  for (let round = 0; round < 5; round += 1) await act(async () => { await vi.advanceTimersByTimeAsync(0); });
  return { network, rendered };
}

const tick = async (ms: number) => { await act(async () => { await vi.advanceTimersByTimeAsync(ms); }); };

describe("Send from a run: the steps, driven by the open page", () => {
  it("advances every 2 s while visible, shows each step as it happens and announces it once", async () => {
    const answers: SendView[] = [
      sendView({ state: "confirmed", step: "upload" }),
      sendView({ state: "confirmed", step: "preparing", waiting: true, left_on_machine: ["dataset"] }),
      sendView({ state: "confirmed", step: "preparing", waiting: true, left_on_machine: ["dataset"] }),
      sendView({ state: "confirmed", step: "tokeniser", left_on_machine: ["dataset"] }),
      sendView({ state: "confirmed", step: "run", left_on_machine: ["dataset", "tokeniser"] }),
      sendView({ state: "done", step: "done", left_on_machine: ["dataset", "tokeniser"], remote_run: { machine: MACHINE, run_id: REMOTE_RUN } }),
    ];
    const { network } = await confirmed({ [ADVANCE]: () => ({ body: answers.shift() }) });
    expect(posted(network, ADVANCE)).toHaveLength(1);
    expect(screen.getByText("Sending the dataset")).toBeVisible();
    await tick(1_999);
    expect(posted(network, ADVANCE)).toHaveLength(1);
    await tick(1);
    expect(posted(network, ADVANCE)).toHaveLength(2);
    expect(screen.getByText("Desk is building it into a dataset")).toBeVisible();
    const status = () => screen.getAllByRole("status").map(element => element.textContent).join(" ");
    expect(status()).toContain("Now: Desk is building it into a dataset.");
    await tick(2_000);
    // The same step again changes nothing announced.
    expect(status().match(/building it into a dataset/g)).toHaveLength(1);
    await tick(2_000);
    expect(screen.getByText("Sending the tokeniser")).toBeVisible();
    await tick(2_000);
    await tick(2_000);
    expect(posted(network, ADVANCE)).toHaveLength(6);
    expect(screen.getByRole("link", { name: "Follow the run on Desk" })).toHaveAttribute("href", `/machines/${MACHINE}/runs/${REMOTE_RUN}`);
    expect(status()).toContain("Queued on Desk.");
    await tick(20_000);
    expect(posted(network, ADVANCE)).toHaveLength(6);
  });

  it("stops asking while the page is hidden and after the page is left", async () => {
    const { network, rendered } = await confirmed({ [ADVANCE]: { body: sendView({ state: "confirmed", step: "preparing", waiting: true }) } });
    expect(posted(network, ADVANCE)).toHaveLength(1);
    act(() => setVisibility("hidden"));
    await tick(20_000);
    expect(posted(network, ADVANCE)).toHaveLength(1);
    act(() => setVisibility("visible"));
    await tick(2_000);
    expect(posted(network, ADVANCE)).toHaveLength(2);
    rendered.unmount();
    await tick(20_000);
    expect(posted(network, ADVANCE)).toHaveLength(2);
  });

  it("never asks twice at once, and slows to every 10 s after three failures", async () => {
    let release: (() => void) | null = null;
    let failing = false;
    const { network } = await confirmed({ [ADVANCE]: () => failing
      ? { status: 200, body: sendView({ state: "confirmed", step: "upload", error: { code: "fleet_unreachable", message: "m", hint: "h", reason: "timeout" } }) }
      : new Promise<Route>(resolve => { release = () => resolve({ body: sendView({ state: "confirmed", step: "upload" }) }); }) });
    await tick(10_000);
    expect(posted(network, ADVANCE)).toHaveLength(1);
    failing = true;
    await act(async () => { release!(); });
    await tick(2_000);
    await tick(2_000);
    await tick(2_000);
    expect(posted(network, ADVANCE)).toHaveLength(4);
    expect(screen.getByText(/No answer came in time/)).toBeVisible();
    await tick(2_000);
    expect(posted(network, ADVANCE)).toHaveLength(4);
    await tick(8_000);
    expect(posted(network, ADVANCE)).toHaveLength(5);
  });

  it("a send that ended part-way says where, what stayed on the machine, and offers to look again", async () => {
    const { network } = await confirmed({ [ADVANCE]: { body: sendView({ state: "refused", step: "refused", left_on_machine: ["dataset"], resends: 1,
      error: { code: "fleet_refused", message: "m", hint: "h", machine_code: "queue_full", machine_message: "The queue is full.", machine_hint: "Wait." } }) } });
    expect(posted(network, ADVANCE)).toHaveLength(1);
    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent("Desk said: “The queue is full.”");
    expect(alert).toHaveTextContent("Left on Desk: the dataset");
    expect(screen.getByText(/sent again 1 time/)).toBeVisible();
    expect(screen.getByRole("button", { name: "Look again" })).toBeVisible();
    await tick(20_000);
    expect(posted(network, ADVANCE)).toHaveLength(1);
  });

  it("a send that stopped because something changed after data left says nothing more was sent", async () => {
    await confirmed({ [ADVANCE]: { body: sendView({ state: "refused", step: "refused", left_on_machine: ["dataset"],
      error: { code: "fleet_send_changed", message: "m", hint: "h" } }) } });
    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent("Nothing more was sent");
    expect(alert).not.toHaveTextContent("Nothing was sent");
    expect(alert).toHaveTextContent("Left on Desk: the dataset");
  });

  it("private data the machine lost is not sent again: the words say so and ask again", async () => {
    await confirmed({ [ADVANCE]: { body: sendView({ state: "refused", step: "refused", error: {
      code: "fleet_private_resend", message: "m", hint: "h" } }) } });
    expect(screen.getByRole("alert")).toHaveTextContent("Nothing was sent again");
    expect(screen.getByRole("button", { name: "Look again" })).toBeVisible();
  });

  it("an address that changed kind pauses the send with Continue and Abandon", async () => {
    const { network } = await confirmed({
      [ADVANCE]: { body: sendView({ state: "confirmed", step: "upload", error: { code: "fleet_address_changed", message: "m", hint: "h", kind: "other", confirmed: "private" } }) },
      [ABANDON]: { body: sendView({ state: "abandoned", abandoned_at_step: "upload", left_on_machine: [] }) },
    });
    expect(screen.getByText(/Nothing more was sent/)).toBeVisible();
    await tick(20_000);
    expect(posted(network, ADVANCE)).toHaveLength(1);
    expect(screen.getByRole("button", { name: "Continue" })).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Abandon this send" }));
    await tick(0);
    expect(posted(network, ABANDON)).toHaveLength(1);
    expect(screen.getByText(/Abandoned/)).toBeVisible();
  });

  it("two presses of Send are one confirmation", async () => {
    const user = userEvent.setup();
    const network = lab({ [PREVIEW]: { body: sendView() }, [CONFIRM]: () => new Promise<Route>(() => undefined) });
    renderWithApp(<SendRun runId={LOCAL_RUN} />);
    await openPreview(user);
    await user.click(screen.getByRole("checkbox", { name: "Send the data listed above to Desk" }));
    await user.dblClick(screen.getByRole("button", { name: "Send a copy of the data and the run" }));
    expect(posted(network, CONFIRM)).toHaveLength(1);
    expect(screen.getByRole("button", { name: "Send a copy of the data and the run" })).toHaveAttribute("aria-disabled", "true");
  });
});

describe("Send from a run: a send left part-way", () => {
  it("is listed on opening, without contacting the machine, with Continue and Abandon", async () => {
    const network = lab({ "/api/fleet/sends": { body: [sendView({ state: "confirmed", step: "preparing", waiting: true, left_on_machine: ["dataset"] }),
      sendView({ request_id: "e5".repeat(16), run: "999999999999", state: "confirmed", step: "upload" })] },
      [ADVANCE]: { body: sendView({ state: "confirmed", step: "tokeniser", left_on_machine: ["dataset"] }) } });
    const user = userEvent.setup();
    renderWithApp(<SendRun runId={LOCAL_RUN} />);
    const line = await screen.findByText(/A send of this run to Desk has not finished/);
    expect(line).toHaveTextContent("Desk is building it into a dataset");
    expect(screen.getAllByText(/has not finished/)).toHaveLength(1);
    expect(posted(network, ADVANCE)).toHaveLength(0);
    await user.click(screen.getByRole("button", { name: "Continue" }));
    await waitFor(() => expect(posted(network, ADVANCE)).toHaveLength(1));
    expect(await screen.findByText("Sending the tokeniser")).toBeVisible();
    expectEveryControlExplained();
  });

  it("Look again on a continued send asks that send's machine, not the one last chosen in the picker", async () => {
    const toPi = sendView({ machine: OTHER, machine_name: "Pi", state: "confirmed", step: "upload" });
    const network = lab({
      "/api/fleet/sends": { body: [toPi] },
      [PREVIEW]: { body: sendView() },
      [ABANDON]: { body: sendView({ state: "abandoned" }) },
      [ADVANCE]: { body: { ...toPi, state: "refused", step: "refused", error: { code: "fleet_send_changed", message: "m", hint: "h" } } },
      [`POST /api/fleet/machines/${OTHER}/send-preview`]: { body: sendView({ machine: OTHER, machine_name: "Pi", request_id: "e6".repeat(16) }) },
    });
    const user = userEvent.setup();
    renderWithApp(<SendRun runId={LOCAL_RUN} />);
    // Desk is chosen and looked at, then the preview is cancelled.
    await openPreview(user);
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    // The unfinished send to Pi is continued and ends; Look again must look at Pi.
    await user.click(await screen.findByRole("button", { name: "Continue" }));
    await user.click(await screen.findByRole("button", { name: "Look again" }));
    await waitFor(() => expect(posted(network, `POST /api/fleet/machines/${OTHER}/send-preview`)).toHaveLength(1));
    expect(posted(network, PREVIEW)).toHaveLength(1);
  });

  it("a finished send links to its copy", async () => {
    lab({ "/api/fleet/sends": { body: [sendView({ state: "done", step: "done", remote_run: { machine: MACHINE, run_id: REMOTE_RUN } })] } });
    renderWithApp(<SendRun runId={LOCAL_RUN} />);
    expect(await screen.findByRole("link", { name: "Run sent to Desk" })).toHaveAttribute("href", `/machines/${MACHINE}/runs/${REMOTE_RUN}`);
  });
});
