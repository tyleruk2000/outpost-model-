import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { expect, it } from "vitest";
import { fakeFetch, type Routes as Replies } from "../../test/fakes";
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import { renderWithApp } from "../../test/render";
import type { RemoteRunAdapters, RemoteRunExports, RemoteRunJourney, RemoteRunMistral } from "./api";
import exportsEmpty from "./fixtures/exports-empty.json";
import fresh from "./fixtures/fresh.json";
import journeyFresh from "./fixtures/journey-fresh.json";
import mistralFresh from "./fixtures/mistral-fresh.json";
import { RunElsewhere } from "./RunElsewhere";

// The real route's reply on a fresh lab, 26 December 2026 (server/tests/test_remote_run_routes.py checks the route).
const reply = fresh as unknown as RemoteRunAdapters;
const PATH = "/api/remote-run/adapters";
// The exports route on a fresh lab (server/tests/test_remote_run_export_routes.py checks it);
// the export section's own states are in ExportSection.test.tsx.
const noExports = exportsEmpty as unknown as RemoteRunExports;
const EXPORTS = "/api/remote-run/exports";
// The Mistral route on a fresh lab, its machine-dependent values fixed (server/tests/test_remote_run_mistral.py checks it).
const mistral = mistralFresh as unknown as RemoteRunMistral;
const MISTRAL = "/api/remote-run/mistral";
// The path's steps on a fresh lab (server/tests/test_remote_run_journey.py checks it); its own states are in WhereThisSits.test.tsx.
const journey = journeyFresh as unknown as RemoteRunJourney;
const JOURNEY = "/api/remote-run/journey";

function mount(routes: Replies = {}) {
  const net = fakeFetch({ [PATH]: { body: reply }, [EXPORTS]: { body: noExports }, [MISTRAL]: { body: mistral }, [JOURNEY]: { body: journey }, ...routes });
  renderWithApp(<Routes><Route path="/train/run-elsewhere" element={<RunElsewhere />} /></Routes>, { path: "/train/run-elsewhere" });
  return net;
}

function withSaved(): RemoteRunAdapters {
  const chat = reply.lab_kinds.find(kind => kind.id === "chat_lesson")!;
  return {
    ...reply,
    saved: reply.saved.map(source => source.id === "chat_lesson"
      ? { ...source, adapters: [{ id: "3f2a9c41d0b7", steps: [0, 1, 4, 8, 12], rank: null, link: "/runs/3f2a9c41d0b7", assessment: chat.assessment }] }
      : source.id === "model_tree" ? { ...source, error: "The saved model trees could not be read." } : source),
  };
}

it("shows the loading state while the adapters are checked", async () => {
  mount({ [PATH]: () => new Promise(() => undefined) });
  expect(await screen.findByText("Checking the lab's adapters…")).toBeInTheDocument();
});

it("shows the server's error with a retry", async () => {
  const user = userEvent.setup();
  const net = mount({ [PATH]: { status: 500, body: { error: { code: "remote_run_rules_invalid", message: "The recorded Workers AI rules could not be read.", hint: "Restore the file." } } } });
  expect(await screen.findByText("The recorded Workers AI rules could not be read.")).toBeInTheDocument();
  const calls = net.mock.calls.length;
  await user.click(screen.getByRole("button", { name: "Try again" }));
  await waitFor(() => expect(net.mock.calls.length).toBeGreaterThan(calls));
});

it("says first that of what the lab trains only a Mistral adapter could run there, then the smallest real path", async () => {
  mount();
  const answer = await screen.findByText("Some adapters this lab trains could be exported for Workers AI.");
  await screen.findByText("No exports yet");
  await screen.findByText("No Mistral runs yet");
  const headings = screen.getAllByRole("heading", { level: 2 }).map(heading => heading.textContent);
  // The empty states name themselves with their own headings (StateViews `Empty`).
  expect(headings).toEqual(["Where this sits", "Can it run there?", "What the lab can train", "Your saved adapters", "No saved adapters yet",
    "Mistral 7B on this computer", "No Mistral runs yet",
    "Export (local)", "No exports yet", "Deploy and compare (connects out)", "No export to deploy", "Cloudflare's rules, as recorded"]);
  const section = answer.closest("section")!;
  expect(section).toHaveTextContent("4 models, as recorded from Cloudflare's pages on 26 December 2026");
  expect(section).toHaveTextContent("Of the bases the lab trains adapters for (Qwen3-0.6B, GPT-2, the lab's own GPT or Mistral 7B Instruct v0.2), only Mistral 7B Instruct v0.2 is on the list.");
  const path = within(section).getByRole("heading", { name: "The smallest real path" }).parentElement!;
  expect(path).toHaveTextContent("Mistral 7B Instruct v0.2, which Workers AI serves as @cf/mistral/mistral-7b-instruct-v0.2-lora");
  // Nothing suggests a Mistral adapter has been made (state review, 28 December 2026).
  expect(path).toHaveTextContent("To make one, download the base and run the training command in a terminal, both under Mistral 7B on this computer, below. When this part was written that training had never finished: on the Mac the lesson was built on, it stopped while the model was loading.");
  expect(path).toHaveTextContent("Meets every stated rule (worked out, not measured)");
  const checks = within(path).getByRole("table", { name: "Checks for A Mistral adapter" });
  expect(within(checks).getByRole("rowheader", { name: "File size" }).closest("tr")).toHaveTextContent("6,815,744 bytes of numbers (worked out)");
  expect(within(checks).getByRole("rowheader", { name: "Number type" }).closest("tr")).toHaveTextContent("Not stated by Cloudflare");
  await expectGlossaryAtFirstUseSoon();
});

it("lists every kind of adapter the lab trains, all but Mistral's refused for its base, with every check one disclosure away", async () => {
  const user = userEvent.setup();
  mount();
  const table = await screen.findByRole("table", { name: "The lab's adapters against Workers AI's rules" });
  const rows = within(table).getAllByRole("row").slice(1);
  expect(rows.map(row => within(row).getByRole("rowheader").textContent)).toEqual(
    ["Chat lesson adapter", "Own chat examples adapter", "GPT-2 adapter", "Model tree adapter", "Mistral adapter"]);
  for (const row of rows.slice(0, 4)) expect(row).toHaveTextContent("Cannot run there: wrong base");
  expect(rows[4]).toHaveTextContent("Meets every stated rule");
  expect(within(table).getByRole("link", { name: "Chat lesson adapter" })).toHaveAttribute("href", "/train/chat-tuning");
  const summary = screen.getByText("Every check for the chat lesson adapter");
  summary.focus();
  await user.keyboard("{Enter}");
  const checks = screen.getByRole("table", { name: "Checks for Chat lesson adapter" });
  expect(within(checks).getByRole("rowheader", { name: "Accepted base" }).closest("tr")).toHaveTextContent("Does not meet the ruleQwen3-0.6BOne of the 4 Workers AI models whose page shows LoRA: Yes");
  expect(within(checks).getByRole("rowheader", { name: "Rank" }).closest("tr")).toHaveTextContent("Meets the rule8Up to 32");
  expect(within(checks).getByRole("rowheader", { name: "File size" }).closest("tr")).toHaveTextContent("4,587,520 bytes of numbers (worked out)");
  expect(summary.closest("details")).toHaveTextContent("Workers AI does not offer Qwen3-0.6B, so it cannot apply an adapter trained on it.");
});

it("shows each rule's source word for word, with its page and the date it was read", async () => {
  const user = userEvent.setup();
  mount();
  await user.click(await screen.findByText("Every check for the chat lesson adapter"));
  const details = screen.getByText("Every check for the chat lesson adapter").closest("details")!;
  await user.click(within(details).getByText("Where each rule comes from"));
  expect(within(details).getAllByText("Adapter must be trained with rank `r <=8` as well as larger ranks if up to 32. You can check the rank of a pre-trained LoRA adapter through the adapter's `config.json` file")[0]).toBeVisible();
  expect(details).toHaveTextContent("Using LoRA adapters, https://developers.cloudflare.com/workers-ai/features/fine-tunes/loras/, read 26 December 2026 (page dated 8 December 2026)");
});

it("has an empty state for saved adapters that says where to train one", async () => {
  mount();
  expect(await screen.findByText("No saved adapters yet")).toBeInTheDocument();
  expect(screen.getByText(/checked by the recipe of the kind of run that made it, as the table above; the lab does not open its files here/)).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "the chat lesson" })).toHaveAttribute("href", "/train/chat-tuning");
  expect(screen.getByRole("link", { name: "Own chat examples for Qwen" })).toHaveAttribute("href", "/train/fine-tune?origin=qwen");
});

it("lists saved adapters with their verdicts, and says which store could not be read", async () => {
  mount({ [PATH]: { body: withSaved() } });
  const heading = await screen.findByRole("heading", { name: "Chat lesson adapters" });
  const list = heading.parentElement!;
  expect(within(list).getByRole("link", { name: "3f2a9c41d0b7" })).toHaveAttribute("href", "/runs/3f2a9c41d0b7");
  expect(list).toHaveTextContent("saved steps 0, 1, 4, 8, 12 · Cannot run there: wrong base");
  const trees = screen.getByRole("heading", { name: "Model tree adapters" }).parentElement!;
  expect(within(trees).getByRole("alert")).toHaveTextContent("The saved model trees could not be read.");
  expect(screen.queryByText("No saved adapters yet")).not.toBeInTheDocument();
});

it("says how many saved adapters a long list leaves out, and where to find them", async () => {
  const chat = reply.lab_kinds.find(kind => kind.id === "chat_lesson")!;
  const adapters = Array.from({ length: 50 }, (_, index) => ({
    id: index.toString(16).padStart(12, "0"), steps: [12], rank: null, link: `/runs/${index}`, assessment: chat.assessment }));
  mount({ [PATH]: { body: { ...reply, saved: reply.saved.map(source => source.id === "chat_lesson"
    ? { ...source, adapters, total: 1234, left_out: 1184 } : source) } } });
  const heading = await screen.findByRole("heading", { name: "Chat lesson adapters" });
  const list = heading.parentElement!;
  expect(within(list).getAllByRole("listitem")).toHaveLength(50);
  expect(list).toHaveTextContent("Showing 50 of 1,234; 1,184 more are not listed here. Open them where they were made.");
  expect(within(list).getByRole("link", { name: "Open them where they were made" })).toHaveAttribute("href", "/train/chat-tuning");
});

it("says nothing is left out of a short list", async () => {
  mount({ [PATH]: { body: withSaved() } });
  await screen.findByRole("heading", { name: "Chat lesson adapters" });
  expect(screen.queryByText(/not listed here/)).not.toBeInTheDocument();
});

it("says when the rules record is due for a fresh check, and lists what was not checked", async () => {
  const user = userEvent.setup();
  mount({ [PATH]: { body: { ...reply, rules: { ...reply.rules, overdue: true } } } });
  expect(await screen.findByRole("note")).toHaveTextContent("This record was due for a fresh check on 26 March 2027.");
  await user.click(screen.getByText(`Not checked (${reply.rules.not_checked.length})`));
  expect(screen.getByText("The tensor names and the number type Cloudflare expects inside adapter_model.safetensors.")).toBeVisible();
});

it("names the saved copy of each page the quotations were checked against, without the page itself", async () => {
  const user = userEvent.setup();
  mount();
  await user.click(await screen.findByText(`The saved pages (${Object.keys(reply.rules.pages).length})`));
  const loras = reply.rules.pages.loras!;
  const item = screen.getByText(loras.saved_copy.sha256).closest("li")!;
  expect(item).toHaveTextContent(`Using LoRA adapters, ${loras.address}: saved as ${loras.saved_copy.file}, 11,211 bytes, SHA-256 ${loras.saved_copy.sha256}`);
  expect(screen.getByText(/The saved pages are not in the repository/)).toBeVisible();
});

it("shows no band while the record is not yet due", async () => {
  mount();
  await screen.findByText("Some adapters this lab trains could be exported for Workers AI.");
  await screen.findByText("No Mistral runs yet");
  expect(screen.queryByRole("note")).not.toBeInTheDocument();
  expect(screen.getByText(/due for a fresh check by 26 March 2027/)).toBeInTheDocument();
});
