import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { expect, it } from "vitest";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch, type Routes as Replies } from "../../test/fakes";
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import { renderWithApp } from "../../test/render";
import { type ByHand, type ExportReport, longDate, type RemoteRunAdapters, type RemoteRunExports } from "./api";
import exportByHand from "./fixtures/export-by-hand.json";
import exportReport from "./fixtures/export-report.json";
import exportsEmpty from "./fixtures/exports-empty.json";
import fresh from "./fixtures/fresh.json";
import mistralFresh from "./fixtures/mistral-fresh.json";
import { RunElsewhere } from "./RunElsewhere";

// Each fixture is tied to the server: fresh.json and exports-empty.json are the routes'
// whole replies on a fresh lab, export-report.json what an export of the tests' fixture
// adapter writes (server/tests/test_remote_run_routes.py, test_remote_run_export_routes.py), and
// export-by-hand.json the commands the exports list shows for it (test_remote_run_by_hand.py).
const adapters = fresh as unknown as RemoteRunAdapters;
const noExports = exportsEmpty as unknown as RemoteRunExports;
const report = exportReport as unknown as ExportReport;
const byHand = exportByHand as unknown as ByHand;
const ADAPTERS = "/api/remote-run/adapters";
const EXPORTS = "/api/remote-run/exports";

function mount(routes: Replies = {}) {
  const net = fakeFetch({ [ADAPTERS]: { body: adapters }, [EXPORTS]: { body: noExports }, "/api/remote-run/mistral": { body: mistralFresh }, ...routes });
  renderWithApp(<Routes><Route path="/train/run-elsewhere" element={<RunElsewhere />} /></Routes>, { path: "/train/run-elsewhere" });
  return net;
}

async function section() {
  const heading = await screen.findByRole("heading", { name: "Export (local)" });
  return heading.closest("section")!;
}

/** The fresh reply, with one saved adapter whose recipe meets every rule (the smallest path's). */
function withEligible(): RemoteRunAdapters {
  return {
    ...adapters,
    saved: adapters.saved.map(source => source.id === "own_qwen"
      ? { ...source, adapters: [{ id: "11111111-1111-4111-8111-111111111111", steps: [0, 12], rank: null, link: "/train/fine-tune?origin=qwen",
          assessment: adapters.smallest_path.assessment }], total: 1, left_out: 0 }
      : source),
  };
}

it("offers no export while nothing the lab trains can be exported, and says why", async () => {
  mount();
  const part = await section();
  expect(part).toHaveTextContent("No saved adapter can be exported yet, so no Export button is offered: an export is offered only for a saved adapter that meets every stated rule, and of the kinds the lab trains only a Mistral adapter would.");
  // What an export holds, said before anyone could make one.
  expect(part).toHaveTextContent("An export holds the adapter's numbers, which were learnt from the text it was trained on (for an own chat examples adapter, your own examples): whoever has the files has what the adapter learnt from that text.");
  expect(screen.queryByRole("button", { name: "Export for Workers AI" })).not.toBeInTheDocument();
  expect(await within(part).findByText("No exports yet")).toBeVisible();
  expect(part).toHaveTextContent("Exactly two files, named as Cloudflare's page requires: adapter_config.json and adapter_model.safetensors");
  expect(part).toHaveTextContent(`Not verified against Cloudflare: ${noExports.format.unverified}`);
  expect(within(part).getByText(noExports.format.naming)).toBeVisible();
  for (const name of ["round trip", "float16", "safetensors", "tensor", "PEFT"]) {
    expect(await within(part).findByRole("link", { name })).toHaveAttribute("href", expect.stringContaining("glossary"));
  }
  await expectGlossaryAtFirstUseSoon();
});

it("shows a loading state while the saved exports are read", async () => {
  mount({ [EXPORTS]: () => new Promise(() => undefined) });
  expect(await screen.findByText("Reading the saved exports…")).toBeInTheDocument();
});

it("shows the server's error for the saved exports with a retry", async () => {
  const user = userEvent.setup();
  const net = mount({ [EXPORTS]: { status: 500, body: { error: { code: "x", message: "The exports could not be read.", hint: null } } } });
  const part = await section();
  expect(await within(part).findByText("The exports could not be read.")).toBeInTheDocument();
  const calls = net.mock.calls.length;
  await user.click(within(part).getByRole("button", { name: "Try again" }));
  await waitFor(() => expect(net.mock.calls.length).toBeGreaterThan(calls));
});

it("reads each saved export's files back and says whether they are still intact", async () => {
  const one = `${EXPORTS}/${report.id}`;
  const saved = { body: { ...noExports, exports: [report], usage: { ...noExports.usage, count: 1, bytes: 9_000 } } };
  mount({ [EXPORTS]: saved, [one]: { body: { ...report, intact: true, changed: [], extra: [] } } });
  const card = (await screen.findByRole("heading", { name: "Fixture Mistral adapter ffffffffffff, step 12" })).closest("li")!;
  expect(await within(card).findByText("Read back now: both files still have the size and SHA-256 recorded when they were written.")).toBeVisible();
});

it("says when a saved export's files no longer match their report", async () => {
  const one = `${EXPORTS}/${report.id}`;
  const saved = { body: { ...noExports, exports: [report], usage: { ...noExports.usage, count: 1, bytes: 9_000 } } };
  mount({ [EXPORTS]: saved, [one]: { body: { ...report, intact: false, changed: ["adapter_model.safetensors"], extra: ["notes.txt", "copy.json"] } } });
  const card = (await screen.findByRole("heading", { name: "Fixture Mistral adapter ffffffffffff, step 12" })).closest("li")!;
  // Names in a list with commas, and no space before a full stop (state review, 28 December 2026).
  await waitFor(() => expect(card).toHaveTextContent(
    "Read back now: adapter_model.safetensors no longer has the recorded size and SHA-256. The folder also holds notes.txt, copy.json. This export can no longer be planned or deployed; make a new one."));
  // The rules' date in words, as everywhere else on the screen.
  expect(card).toHaveTextContent(`against the rules recorded on ${longDate(report.rules.read)}.`);
});

it("shows a saved export's two files with their sizes and SHA-256, its round trip and every check", async () => {
  const user = userEvent.setup();
  mount({ [EXPORTS]: { body: { ...noExports, exports: [report], usage: { ...noExports.usage, count: 1, bytes: 9_000 } } } });
  const card = (await screen.findByRole("heading", { name: "Fixture Mistral adapter ffffffffffff, step 12" })).closest("li")!;
  const files = within(card).getByRole("table", { name: "Files of Fixture Mistral adapter ffffffffffff, step 12" });
  for (const file of report.files) {
    expect(within(files).getByRole("rowheader", { name: file.name }).closest("tr")).toHaveTextContent(file.sha256);
  }
  expect(card).toHaveTextContent(`In the lab's data folder at ${report.folder}`);
  // Said of when it was written: the list does not reread the folder.
  expect(card).toHaveTextContent("When it was written, the folder held these two files and nothing else.");
  expect(card).toHaveTextContent("for @cf/mistral/mistral-7b-instruct-v0.2-lora");
  expect(card).toHaveTextContent("Nothing was sent anywhere.");
  expect(within(card).getByRole("heading", { name: "Round trip: holds" })).toBeVisible();
  expect(card).toHaveTextContent(`Largest difference measured: ${report.round_trip.largest_difference!.toPrecision(3)}`);
  expect(card).toHaveTextContent("Whole model: not run.");
  expect(card).toHaveTextContent("Not verified against Cloudflare:");
  await user.click(within(card).getByText("Every check (15)"));
  const after = within(card).getByRole("table", { name: "Checks after writing Fixture Mistral adapter ffffffffffff, step 12" });
  expect(within(after).getByRole("rowheader", { name: "Round trip" }).closest("tr")).toHaveTextContent("Meets the rule");
  const before = within(card).getByRole("table", { name: "Checks before writing Fixture Mistral adapter ffffffffffff, step 12" });
  expect(within(before).getByRole("rowheader", { name: "Tensor names" }).closest("tr")).toHaveTextContent("Not stated by Cloudflare");
  await user.click(within(card).getByText("in full"));
  expect(within(card).getByText(/"model_type": "mistral"/)).toBeVisible();
  await user.click(within(card).getByText(`The ${report.tensors.length} tensors`));
  expect(within(card).getByText(report.tensors[0]!.name)).toBeVisible();
  expect(card.closest("section")).toHaveTextContent(/1 of at most 20, 9(\.0)? kB of 1(\.0)? GB\. Delete one in Storage/);
});

it("offers Export beside an adapter that meets every rule, and lists the export it made", async () => {
  const user = userEvent.setup();
  let saved: ExportReport[] = [];
  const net = mount({
    [ADAPTERS]: { body: withEligible() },
    [EXPORTS]: () => ({ body: { ...noExports, exports: saved } }),
    [`POST ${EXPORTS}`]: () => { saved = [report]; return { body: report }; },
  });
  const button = await screen.findByRole("button", { name: "Export for Workers AI" });
  expectEveryControlExplained();
  await user.click(button);
  expect(await screen.findByText("Exported. Its checks and files are listed under Saved exports.")).toBeVisible();
  const post = net.mock.calls.find(([url, init]) => String(url).endsWith(EXPORTS) && (init as RequestInit | undefined)?.method === "POST")!;
  expect(JSON.parse(String((post[1] as RequestInit).body))).toEqual({ source: "own_qwen", id: "11111111-1111-4111-8111-111111111111", step: 12 });
  expect(await screen.findByRole("heading", { name: "Fixture Mistral adapter ffffffffffff, step 12" })).toBeVisible();
});

it("shows a refused export's message and every check it made", async () => {
  const user = userEvent.setup();
  const checks = report.checks_before.map(check => check.id === "rank" ? { ...check, outcome: "fail", value: "64" } : check);
  mount({
    [ADAPTERS]: { body: withEligible() },
    [`POST ${EXPORTS}`]: { status: 409, body: { error: { code: "remote_run_export_refused", message: "This adapter was not exported: it fails rank.",
      hint: "Nothing was written. Each check below says which rule it failed.", checks } } },
  });
  await user.click(await screen.findByRole("button", { name: "Export for Workers AI" }));
  expect(await screen.findByText("This adapter was not exported: it fails rank.")).toBeVisible();
  const table = screen.getByRole("table", { name: "Checks of 11111111-1111-4111-8111-111111111111" });
  expect(within(table).getByRole("rowheader", { name: "Rank" }).closest("tr")).toHaveTextContent("Does not meet the rule64");
});

it("shows Cloudflare's own commands for an upload by hand, filled in for this export, and runs none", async () => {
  const user = userEvent.setup();
  const listed = { ...report, by_hand: byHand };
  const net = mount({ [EXPORTS]: { body: { ...noExports, exports: [listed], usage: { ...noExports.usage, count: 1, bytes: 9_000 } } } });
  const card = (await screen.findByRole("heading", { name: "Fixture Mistral adapter ffffffffffff, step 12" })).closest("li")!;
  await user.click(within(card).getByText("Upload by hand instead"));
  expect(card).toHaveTextContent(`fine-tune name ${byHand.finetune_name} put in`);
  for (const note of byHand.notes) expect(card).toHaveTextContent(note);
  const name = "Fixture Mistral adapter ffffffffffff, step 12";
  const wrangler = within(card).getByRole("list", { name: `Wrangler: commands for ${name}` });
  expect(within(wrangler).getByText(`npx wrangler ai finetune create @cf/mistral/mistral-7b-instruct-v0.2-lora ${byHand.finetune_name} .`)).toBeVisible();
  for (const group of byHand.groups) {
    const list = within(card).getByRole("list", { name: `${group.title}: commands for ${name}` });
    expect(within(list).getAllByRole("listitem")).toHaveLength(group.commands.length);
    // Each command scrolls sideways in its own box, reachable by keyboard.
    for (const command of group.commands) expect(within(list).getByLabelText(`${group.title}: ${command.does}`)).toHaveAttribute("tabindex", "0");
  }
  // Cloudflare's advice on which tool to use, quoted, and where every command came from.
  expect(card).toHaveTextContent("Use `cf` for new projects.");
  // What it costs and needs, in Cloudflare's words, before the commands.
  expect(card).toHaveTextContent("What it costs and needs, as Cloudflare's pages said:");
  expect(card).toHaveTextContent("This feature is in open beta and free during this period.");
  expect(card).toHaveTextContent("You can test up to 100 LoRA adapters per account");
  expect(card).toHaveTextContent("For **Get Account ID**, copy the value for **Account ID**.");
  expect(card).toHaveTextContent("From Using LoRA adapters, https://developers.cloudflare.com/workers-ai/features/fine-tunes/loras/");
  expect(card).toHaveTextContent("read 26 December 2026.");
  // Nothing is sent to show them: the only requests are to the lab's own routes.
  expect(net.mock.calls.every(([url]) => String(url).startsWith("/api/"))).toBe(true);
});

it("shows no upload by hand for a report that carries no commands", async () => {
  mount({ [EXPORTS]: { body: { ...noExports, exports: [report], usage: { ...noExports.usage, count: 1, bytes: 9_000 } } } });
  const card = (await screen.findByRole("heading", { name: "Fixture Mistral adapter ffffffffffff, step 12" })).closest("li")!;
  expect(within(card).queryByText("Upload by hand instead")).not.toBeInTheDocument();
});
