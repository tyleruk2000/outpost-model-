import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { beforeEach, expect, it } from "vitest";
import type { Download } from "../../api/types";
import { eventSources, fakeEventSource, fakeFetch, type Routes as Replies } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import { renderWithApp } from "../../test/render";
import { HubLesson } from "./HubLesson";
import { weightsNote } from "./measured";
import { lessonStatus } from "./statusFixture";
import realCheck from "./fixtures/check.json";
import type { HubCheck, HubLessonStatus } from "../../api/types/hubLesson";

beforeEach(() => {
  fakeEventSource();
});

function mount(status: Partial<HubLessonStatus> = {}, routes: Replies = {}) {
  const net = fakeFetch({ "/api/hub-lesson": { body: lessonStatus(status) }, ...routes });
  renderWithApp(<Routes><Route path="/hub-model/*" element={<HubLesson />} /></Routes>, { path: "/hub-model/card" });
  return net;
}

const section = async (name: string) => screen.findByRole("region", { name });

function download(id: string, key: string, received: number, total: number, state: Download["state"] = "running", error: Download["error"] = null): Download {
  return {
    id, title: key, url: `https://huggingface.co/x/${key}`, host: "huggingface.co", state, received_bytes: received, total_bytes: total,
    bytes_per_second: null, eta_seconds: null, message: null, error, attempts: 1, attempts_allowed: 3, next_attempt_at: null,
    purpose: { kind: "hub-lesson", key } as unknown as Download["purpose"], content_type: null, file_path: key, placed_at: null, placed: null,
    created_at: "2026-12-21T10:00:00Z", started_at: null, finished_at: null, updated_at: null, damaged: false,
  };
}

it("puts CLIPSeg's and SAM 3's recorded facts side by side, with where each is on the page and why it matters", async () => {
  mount();
  const table = await screen.findByRole("table", { name: "What the two cards say. Recorded from the Hub on 20 December 2026." });
  const headers = within(table).getAllByRole("columnheader").map((cell) => cell.textContent);
  expect(headers).toEqual(["Fact", "CLIPSeg", "SAM 3", "Where it is on the Hub page", "Why it matters"]);
  const row = (fact: string) => within(table).getByRole("rowheader", { name: fact }).closest("tr")!;
  expect(row("Gated")).toHaveTextContent("No");
  expect(row("Gated")).toHaveTextContent("Yes: its owners approve each person’s request by hand");
  expect(row("Gated")).toHaveTextContent("A gated model needs an account and approval before any file downloads.");
  expect(row("Size")).toHaveTextContent("604.6 MB in the 8 files the lab downloads; the weights, model.safetensors, are 603.0 MB");
  expect(row("Size")).toHaveTextContent("3.44 GB: its weights, model.safetensors");
  expect(row("Size")).toHaveTextContent(weightsNote());
  expect(row("Library version")).toHaveTextContent("4.25.1 or later");
  expect(row("Library version")).toHaveTextContent("5.0.0 or later");
  expect(row("Task")).toHaveTextContent("image-segmentation");
  expect(row("Task")).toHaveTextContent("mask-generation");
  expect(row("Revision")).toHaveTextContent("999e0328");
  expect(row("Revision")).toHaveTextContent("3c879f39");
  expect(within(row("Licence")).getByRole("link", { name: "SAM License" })).toHaveAttribute("href", "https://github.com/facebookresearch/sam3/blob/main/LICENSE");
  expect(row("In this lab")).toHaveTextContent("Not run in the lab. Meta approves each person's access by hand, and it needs transformers 5.0.0 or later");
  await expectGlossaryAtFirstUseSoon();
});

it("offers the download, with its size and licence, while the files are absent", async () => {
  mount();
  const files = await section("CLIPSeg’s files");
  expect(within(files).getByText("Not downloaded")).toBeInTheDocument();
  expect(within(files).getByRole("button", { name: "Download CLIPSeg (604.6 MB)" })).toBeEnabled();
  expect(within(files).getByRole("link", { name: "Apache-2.0" })).toHaveAttribute("href", "https://www.apache.org/licenses/LICENSE-2.0");
  expect(files).toHaveTextContent("8 files, 604.6 MB, from huggingface.co at revision 999e0328");
  // What is not sent, before the person presses Download (the fetcher sends no credentials).
  expect(files).toHaveTextContent("CLIPSeg needs no sign-in, so the lab sends no account details with the requests.");
  expectEveryControlExplained();
});

it("starts the download only when pressed, acknowledged, and reads the status again", async () => {
  const user = userEvent.setup();
  let asked = 0;
  const net = mount({}, {
    "/api/hub-lesson": () => ({ body: lessonStatus({ model_files: asked++ === 0 ? "absent" : "downloading" }) }),
    "POST /api/hub-lesson/download": { body: { downloads: ["a", "b"] } },
    "/api/downloads": { body: { in_progress: [download("a", "model.safetensors", 301_524_748, 603_049_496)], needs_attention: [], history: [], history_total: 0, set_aside: [] } },
  });
  const files = await section("CLIPSeg’s files");
  expect(net.mock.calls.some(([, init]) => init?.method === "POST")).toBe(false);
  await user.click(within(files).getByRole("button", { name: "Download CLIPSeg (604.6 MB)" }));
  const post = net.mock.calls.find(([, init]) => init?.method === "POST")!;
  expect(String(post[0])).toBe("/api/hub-lesson/download");
  expect(JSON.parse(String(post[1]!.body))).toEqual({ acknowledge: true });
  expect(await within(files).findByText("Downloading")).toBeInTheDocument();
  expect(await within(files).findByRole("progressbar", { name: "CLIPSeg’s files received" })).toHaveAttribute("value", "301524748");
  expect(within(files).getByText("302 MB of 603 MB")).toBeInTheDocument();
  expect(within(files).getByRole("link", { name: "Downloads and tasks" })).toHaveAttribute("href", "/downloads");
});

it("follows the download's progress from Downloads' events", async () => {
  mount({ model_files: "downloading" }, {
    "/api/downloads": { body: { in_progress: [download("a", "model.safetensors", 0, 603_049_496)], needs_attention: [], history: [], history_total: 0, set_aside: [] } },
  });
  const files = await section("CLIPSeg’s files");
  const bar = await within(files).findByRole("progressbar", { name: "CLIPSeg’s files received" });
  expect(bar).toHaveAttribute("value", "0");
  await waitFor(() => expect(eventSources.length).toBeGreaterThan(0));
  eventSources.at(-1)!.emit({ type: "download.updated", download_id: "a", download: download("a", "model.safetensors", 100_000_000, 603_049_496) });
  await waitFor(() => expect(bar).toHaveAttribute("value", "100000000"));
});

it("says the files are being checked", async () => {
  mount({ model_files: "verifying" });
  const files = await section("CLIPSeg’s files");
  expect(within(files).getByText("Checking")).toBeInTheDocument();
  expect(within(files).getByRole("status")).toHaveTextContent("checking each one’s SHA-256");
});

it("shows the card's own text, as plain text, once the files are checked", async () => {
  const text = "---\nlicense: apache-2.0\n---\n\n# CLIPSeg model\n\nRefer to the [documentation](https://huggingface.co/docs/transformers/main/en/model_doc/clipseg).\n";
  const net = mount({ model_files: "ready" }, { "/api/hub-lesson/card": { body: { text } } });
  const files = await section("CLIPSeg’s files");
  expect(within(files).getByText("Downloaded and checked")).toBeInTheDocument();
  const card = await within(files).findByText(/# CLIPSeg model/);
  expect(card.tagName).toBe("PRE");
  expect(within(files).queryByRole("link", { name: "documentation" })).not.toBeInTheDocument();
  expect(files).toHaveTextContent("This card is short. It points to the library’s documentation, where the example code is.");
  expect(net.mock.calls.every(([input]) => String(input).startsWith("/api/"))).toBe(true);
});

it("shows the card's error state when its text cannot be read", async () => {
  mount({ model_files: "ready" }, { "/api/hub-lesson/card": { status: 409, body: { error: { code: "hub_model_files_changed", message: "The model's files changed.", hint: null } } } });
  const files = await section("CLIPSeg’s files");
  expect(await within(files).findByText("The model's files changed.")).toBeInTheDocument();
});

it("says a failed file's checksum did not match, with Downloads' own error, and offers Try again", async () => {
  const user = userEvent.setup();
  const error = { code: "checksum_mismatch", message: "The downloaded file did not match its published checksum, twice.", hint: "Try again later." };
  const net = mount({ model_files: "failed" }, {
    "/api/downloads": { body: { in_progress: [], needs_attention: [download("a", "vocab.json", 0, 1_059_962, "needs_attention", error)], history: [], history_total: 0, set_aside: [] } },
    "POST /api/hub-lesson/download": { body: { downloads: ["c"] } },
  });
  const files = await section("CLIPSeg’s files");
  expect(within(files).getByText("The download did not finish")).toBeInTheDocument();
  expect(await within(files).findByText(/Its SHA-256 did not match the recorded one/)).toBeInTheDocument();
  expect(within(files).getByText(error.message)).toBeInTheDocument();
  await user.click(within(files).getByRole("button", { name: "Try again" }));
  expect(net.mock.calls.some(([input, init]) => init?.method === "POST" && String(input) === "/api/hub-lesson/download")).toBe(true);
  expectEveryControlExplained();
});

it("shows a failed download that could not reach the Hub with Downloads' error", async () => {
  const error = { code: "unreachable", message: "huggingface.co could not be reached.", hint: "Check the connection." };
  mount({ model_files: "failed" }, {
    "/api/downloads": { body: { in_progress: [], needs_attention: [download("a", "config.json", 0, 4732, "needs_attention", error)], history: [], history_total: 0, set_aside: [] } },
  });
  const files = await section("CLIPSeg’s files");
  expect(await within(files).findByText(error.message)).toBeInTheDocument();
  expect(within(files).queryByText(/Its SHA-256 did not match/)).not.toBeInTheDocument();
});

it("asks for the files to be removed and downloaded again when one changed after it was checked", async () => {
  mount({ model_files: "changed" });
  const files = await section("CLIPSeg’s files");
  expect(within(files).getByText("A file changed after it was checked")).toBeInTheDocument();
  expect(files).toHaveTextContent("Remove and download again");
  expect(within(files).getByRole("link", { name: "Storage" })).toHaveAttribute("href", "/storage");
  expect(within(files).queryByRole("button", { name: "Download CLIPSeg (604.6 MB)" })).not.toBeInTheDocument();
});

it("names the free space and the size when the disk has no room", async () => {
  const user = userEvent.setup();
  mount({}, { "POST /api/hub-lesson/download": { status: 507, body: { error: {
    code: "disk_low", message: "There is not room for this: it needs 605 MB more, and the disk has 105 MB free, of which the lab always leaves 1.0 GB.",
    hint: "Free some space on the selected download drive, or choose a smaller source." } } } });
  const files = await section("CLIPSeg’s files");
  await user.click(within(files).getByRole("button", { name: "Download CLIPSeg (604.6 MB)" }));
  expect(await within(files).findByText("Not enough free disk")).toBeInTheDocument();
  expect(within(files).getByRole("alert")).toHaveTextContent("it needs 605 MB more, and the disk has 105 MB free");
});

it("keeps the download on a computer without sandbox-exec, saying step 3 cannot run here", async () => {
  mount({ sandbox: false });
  const files = await section("CLIPSeg’s files");
  expect(within(files).getByRole("button", { name: "Download CLIPSeg (604.6 MB)" })).toBeEnabled();
  expect(within(files).getByRole("note")).toHaveTextContent("This computer has no sandbox-exec, so step 3 cannot run CLIPSeg here.");
  expect(within(files).getByRole("note")).toHaveTextContent("step 4");
  const picture = await section("The example picture");
  expect(within(picture).getByRole("button", { name: "Fetch the example picture" })).toBeEnabled();
});

it("turns the downloads off in the lab's Docker container, and says why", async () => {
  mount({ sandbox: false, downloads_off: true });
  const files = await section("CLIPSeg’s files");
  expect(within(files).getByText("Not downloaded")).toBeInTheDocument();
  expect(within(files).queryByRole("button", { name: "Download CLIPSeg (604.6 MB)" })).not.toBeInTheDocument();
  expect(within(files).getByRole("note")).toHaveTextContent("Download turned off in the lab’s Docker container.");
  const picture = await section("The example picture");
  expect(within(picture).queryByRole("button", { name: "Fetch the example picture" })).not.toBeInTheDocument();
  expect(within(picture).getByRole("note")).toHaveTextContent("Download turned off in the lab’s Docker container.");
});

it("shows why the lesson's own work failed when Downloads has nothing needing attention", async () => {
  const message = "There is not room to keep the files: they need 0.6 GB and the disk has 0.1 GB free.";
  mount({ model_files: "failed", file_downloads: { model: { downloads: ["a"], error: message }, picture: { downloads: [], error: null } } }, {
    "/api/downloads": { body: { in_progress: [], needs_attention: [], history: [], history_total: 0, set_aside: [] } },
  });
  const files = await section("CLIPSeg’s files");
  expect(await within(files).findByText(message)).toBeInTheDocument();
  expect(within(files).queryByText(/Downloads gave up on a file/)).not.toBeInTheDocument();
});

it("says the example picture's address is plain http and checked by SHA-256, with its attribution", async () => {
  const user = userEvent.setup();
  const net = mount({}, { "POST /api/hub-lesson/picture": { body: { downloads: ["p"] } } });
  const picture = await section("The example picture");
  expect(within(picture).getByRole("link", { name: "Cats and remote controllers" })).toHaveAttribute("href", "https://www.flickr.com/photo.gne?id=210383891");
  expect(picture).toHaveTextContent("by DocChewbacca, licensed CC BY-SA 2.0");
  expect(within(picture).getByRole("link", { name: "CC BY-SA 2.0" })).toHaveAttribute("href", "https://creativecommons.org/licenses/by-sa/2.0/");
  const button = within(picture).getByRole("button", { name: "Fetch the example picture" });
  expect(button).toHaveAccessibleDescription(/The address is plain http, not encrypted, so the lab keeps the file only if its SHA-256 matches the recorded one\./);
  expect(picture).toHaveTextContent("http://images.cocodataset.org/val2017/000000039769.jpg");
  await user.click(button);
  const post = net.mock.calls.find(([, init]) => init?.method === "POST")!;
  expect(String(post[0])).toBe("/api/hub-lesson/picture");
  expect(JSON.parse(String(post[1]!.body))).toEqual({ acknowledge: true });
});

it.each([
  ["downloading", "Fetching"], ["verifying", "Checking"], ["ready", "Fetched and checked. Step 3 can use it."],
  ["failed", "The picture did not arrive"], ["changed", "The picture changed after it was checked"],
] as const)("shows the example picture's %s state", async (state, words) => {
  mount({ picture: state }, { "/api/downloads": { body: { in_progress: [], needs_attention: [], history: [], history_total: 0, set_aside: [] } } });
  const picture = await section("The example picture");
  expect(within(picture).getByText(words)).toBeInTheDocument();
  expect(picture).toHaveTextContent("CC BY-SA 2.0");
});

it("says the one picture is queued, and CLIPSeg's files, before Downloads reports their bytes", async () => {
  mount({ picture: "downloading", model_files: "downloading" },
    { "/api/downloads": { body: { in_progress: [], needs_attention: [], history: [], history_total: 0, set_aside: [] } } });
  const picture = await section("The example picture");
  expect(await within(picture).findByRole("status")).toHaveTextContent("Downloads has the picture queued; its progress appears here as it arrives.");
  const files = await section("CLIPSeg’s files");
  expect(within(files).getByRole("status")).toHaveTextContent("Downloads has the files queued; progress appears here as they arrive.");
});

/** The route's real reply to the Hub as recorded on 21 December 2026 (every fact unchanged). */
const recordedCheck = realCheck as HubCheck;

/** The real reply with SAM 3 no longer gated and both models' main branch moved on. */
const check: HubCheck = {
  ...recordedCheck,
  models: Object.fromEntries(Object.entries(recordedCheck.models).map(([repository, model]) => [repository, {
    ...model,
    main_revision: repository === "facebook/sam3" ? "1111111111111111111111111111111111111111" : model.main_revision,
    facts: model.facts.map((fact) => repository === "facebook/sam3" && fact.name === "Gated" ? { ...fact, now: false, same: false } : fact),
  }])),
};

it("says what Check the Hub now sends before it is pressed, and fact by fact what it found after", async () => {
  const user = userEvent.setup();
  const net = mount({}, { "POST /api/hub-lesson/check": { body: check } });
  const panel = await section("Is this still what the Hub says?");
  const button = within(panel).getByRole("button", { name: "Check the Hub now" });
  expect(button).toHaveAccessibleDescription("Asks huggingface.co for these two models' public details. Sends no picture and no account.");
  expect(net.mock.calls.some(([, init]) => init?.method === "POST")).toBe(false);
  await user.click(button);
  const clipseg = await within(panel).findByRole("table", { name: "CLIPSeg: what the lab recorded and what the Hub says now" });
  expect(within(clipseg).getByRole("rowheader", { name: "Gated" }).closest("tr")).toHaveTextContent("Unchanged");
  expect(within(clipseg).getByRole("rowheader", { name: "model.safetensors SHA-256" }).closest("tr")).toHaveTextContent("Unchanged");
  const sam3 = within(panel).getByRole("table", { name: "SAM 3: what the lab recorded and what the Hub says now" });
  expect(within(sam3).getByRole("rowheader", { name: "Gated" }).closest("tr")).toHaveTextContent("manualfalseChanged");
  expect(panel).toHaveTextContent("The Hub’s main branch is now at 11111111. The lab stays on the revision it checked, 3c879f39.");
  expect(panel).toHaveTextContent("Running SAM 3 in the lab is still not built.");
  expect(panel).not.toHaveTextContent("The Hub’s main branch is now at 999e0328");
  expectEveryControlExplained();
});

it("says nothing changed when the Hub answers as recorded", async () => {
  const user = userEvent.setup();
  mount({}, { "POST /api/hub-lesson/check": { body: recordedCheck } });
  const panel = await section("Is this still what the Hub says?");
  await user.click(within(panel).getByRole("button", { name: "Check the Hub now" }));
  await within(panel).findByRole("table", { name: "SAM 3: what the lab recorded and what the Hub says now" });
  expect(within(panel).queryByText("Changed")).not.toBeInTheDocument();
  expect(panel).not.toHaveTextContent("Running SAM 3 in the lab is still not built.");
});

it("keeps the recorded facts when the Hub cannot be reached", async () => {
  const user = userEvent.setup();
  mount({}, { "POST /api/hub-lesson/check": { status: 503, body: { error: { code: "hub_unreachable", message: "The lab could not reach huggingface.co.", hint: "Check the connection, then try again." } } } });
  const panel = await section("Is this still what the Hub says?");
  await user.click(within(panel).getByRole("button", { name: "Check the Hub now" }));
  expect(await within(panel).findByText("The lab could not reach huggingface.co.")).toBeInTheDocument();
  expect(panel).toHaveTextContent("The facts recorded on 20 December 2026 still stand.");
  expect(screen.getByRole("table", { name: /What the two cards say/ })).toBeInTheDocument();
});

it("says when the Hub did not answer for one model", async () => {
  const user = userEvent.setup();
  const sam3 = recordedCheck.models["facebook/sam3"]!;
  const unanswered = { reachable: false, main_revision: null, facts: sam3.facts.map((fact) => ({ ...fact, now: null, same: false })) };
  mount({}, { "POST /api/hub-lesson/check": { body: { ...recordedCheck, models: { ...recordedCheck.models, "facebook/sam3": unanswered } } } });
  const panel = await section("Is this still what the Hub says?");
  await user.click(within(panel).getByRole("button", { name: "Check the Hub now" }));
  expect(await within(panel).findByText("The Hub did not answer for this model. Its recorded facts still stand.")).toBeInTheDocument();
});
