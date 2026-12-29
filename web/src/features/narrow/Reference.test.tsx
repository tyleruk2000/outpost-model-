import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { afterEach, expect, it, vi } from "vitest";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch, type Routes as Replies } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { NarrowScreen } from "./NarrowScreen";
import fixture from "./narrowFixture.json";
import reference from "./narrowReference.json";

// The live replies are the server's own (server/tests/test_narrow_fixture.py), made against the
// scripted stand-in for Ollama, not a model. The recorded figures are narrowReference.json, the one
// real measurement of 29 December 2026 on the development slips, reduced from its committed record.
expect(fixture.real_model).toBe(false);

const B = "/api/narrow/reference";
const PATH = "/narrow?section=reference";

function mount(routes: Replies = {}) {
  const net = fakeFetch({ [B]: { body: fixture.reference_empty }, ...routes });
  renderWithApp(<Routes><Route path="/narrow" element={<NarrowScreen />} /></Routes>, { path: PATH });
  return net;
}
const sent = (net: ReturnType<typeof fakeFetch>) => net.mock.calls.map(([input, init]) =>
  `${(init?.method ?? "GET").toUpperCase()} ${String(input).replace(/^https?:\/\/[^/]+/, "")}`);

afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); });

it("shows the recorded measurement on the development slips first, labelled as not comparable with the one read, and sends nothing", async () => {
  const net = mount();
  const table = await screen.findByRole("table", { name: "A prompted local model on the development slips, beside the rule (recorded)" });
  const small = reference.models["qwen3:0.6b"].summary;
  const large = reference.models["qwen3:1.7b"].summary;
  expect(within(table).getByRole("rowheader", { name: "qwen3:0.6b" }).closest("tr")).toHaveTextContent(`${small.rate.k} of ${small.n}`);
  expect(within(table).getByRole("rowheader", { name: "qwen3:1.7b" }).closest("tr")).toHaveTextContent(`${large.rule.k} of ${large.n}`);
  const text = document.body.textContent ?? "";
  expect(text).toContain("Measured on the development slips only, never on the authored test. These figures are not comparable with the one read in “What was measured”, and they are not part of the pass rule.");
  expect(text).toContain("On these slips, the rule was right more often than qwen3:0.6b.");
  // The verdict comes with its counts, and the wait is said to be Outpost's wait before it asks, not a reply's budget.
  expect(text).toContain(`Of ${small.n} slips, qwen3:0.6b alone was right on ${small.against_rule.only_a} and the rule alone on ${small.against_rule.only_b}.`);
  expect(text).toContain("Outpost’s box waits 140 ms after typing stops before it asks");
  // A measurement whose load rose above the cores says its times are a busy computer's; one that stayed below does not.
  const busy = /The load average was above the number of cores, so these times, and how many came within the wait, are a busy computer’s/;
  const items = [...document.querySelectorAll(".nm-item")].filter(item => /^qwen3:/.test(item.textContent ?? ""));
  expect(items.map(item => busy.test(item.textContent ?? ""))).toEqual(
    Object.values(reference.models).map(entry => Math.max(entry.conditions.load_start.load_1m, entry.conditions.load_end.load_1m) > entry.conditions.load_end.cores));
  expect(items.some(item => busy.test(item.textContent ?? ""))).toBe(true);
  expect(text).toContain(`${small.unchanged} of its ${small.n} replies gave the slip back unchanged`);
  expect(text).not.toMatch(/significant/i);
  // Opening the section reads the lab's own view only.
  await waitFor(() => expect(sent(net)).toContain(`GET ${B}`));
  expect(sent(net).filter(call => call.startsWith("POST"))).toEqual([]);
  expectEveryControlExplained();
});

it("lists the local models on a press, then asks the chosen one, with the status focused", async () => {
  const user = userEvent.setup();
  const net = mount({ [`POST ${B}/connect`]: { body: fixture.reference_listed }, [`POST ${B}/runs`]: { status: 202, body: fixture.reference_running } });
  const start = await screen.findByRole("button", { name: /^Ask it to correct the 12 development slips$/ });
  expect(start).toBeDisabled();
  await user.click(screen.getByRole("button", { name: "List local models" }));
  const chosen = await screen.findByRole("radio", { name: /qwen3:0\.6b/ });
  expect(chosen).toBeChecked();
  await waitFor(() => expect(document.querySelector("[aria-label=\"The local models\"]")).toHaveFocus());
  await user.click(start);
  const status = await screen.findByRole("status");
  expect(status).toHaveTextContent(/^Asking qwen3:0\.6b: \d+ of 12 slips answered\./);
  await waitFor(() => expect(status).toHaveFocus());
  const body = net.mock.calls.find(([input, init]) => String(input).endsWith(`${B}/runs`) && init?.method === "POST")?.[1]?.body;
  expect(JSON.parse(String(body))).toEqual({ model: "qwen3:0.6b" });
  expectEveryControlExplained();
});

it("shows a measurement made here, said to be kept until the lab stops", async () => {
  mount({ [B]: { body: fixture.reference_done } });
  expect(await screen.findByRole("table", { name: "qwen3:0.6b on the development slips, measured here" })).toBeInTheDocument();
  expect(screen.getByText("Kept until the lab stops; not saved.")).toBeInTheDocument();
});

it("says in the server's words when Ollama is not answering, and focuses it", async () => {
  const user = userEvent.setup();
  mount({ [`POST ${B}/connect`]: { status: 502, body: fixture.refused_reference_down } });
  await user.click(await screen.findByRole("button", { name: "List local models" }));
  const alert = await screen.findByText(fixture.refused_reference_down.error.message);
  await waitFor(() => expect(alert.closest("[role=alert]")).toHaveFocus());
});

it("warns when the lab was not started as local-only, and says so when neither model is held", async () => {
  const user = userEvent.setup();
  const listed = { ...fixture.reference_listed, local_only_attested: false, listed: { ...fixture.reference_listed.listed!, installed: ["llama3:8b"], usable: [] } };
  mount({ [B]: { body: { ...fixture.reference_empty, local_only_attested: false } }, [`POST ${B}/connect`]: { body: listed } });
  expect(await screen.findByText(/was not started with/)).toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "List local models" }));
  expect(await screen.findByText(/Neither qwen3:0\.6b nor qwen3:1\.7b is among them; the lab does not download models\./)).toBeInTheDocument();
});

it("shows the server's words when the view cannot be read", async () => {
  mount({ [B]: { status: 500, body: { error: { code: "boom", message: "The lab could not read it.", hint: null } } } });
  expect(await screen.findByText("The lab could not read it.")).toBeInTheDocument();
});
