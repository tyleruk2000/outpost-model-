import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { onlineManager } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { beforeEach, expect, it, vi } from "vitest";
import { fakeEventSource, fakeFetch, type Routes } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { RecorderScreen } from "./RecorderScreen";

vi.mock("../guides/GuideDiagram", () => ({ GuideDiagram: () => <figure>Offline boundary diagram</figure> }));
const root = "/api/recorder";
const setup = { source_revision: "fixture-revision", capture_root: "/fixture/captures", prepared: {}, missing_prepared_assets: ["outpost", "helper"] };
const stopped = { state: "stopped", session_id: null, isolation: null, error: null };
const history = { id: "one", state: "idle", active_turn_id: null, metadata: { model: "fixture:local", source_revision: "fixture-revision" },
  turn_count: 0, exchange_count: 0, created_at: "2026-11-30T07:00:00Z" };
const session = { session_id: "one", turns: {}, confirmed_turn_ids: [], documents: [] };
const detail = { capture: { ...history, turns: [], exchanges: [] }, session };
const status = { setup, runtime: stopped, history: [], operation: null };
const live = { ...status, runtime: { ...stopped, session_id: "one", state: "running" }, history: [history] };
const op = { id: "job", state: "running", kind: "turn", session_id: "one", turn_id: "turn", cancel_requested: false };
function open(routes: Routes, path = "/recorder") {
  const requests = fakeFetch(routes);
  renderWithApp(<RecorderScreen />, { path });
  return requests;
}
beforeEach(fakeEventSource);
beforeEach(() => sessionStorage.clear());
it("can read and operate the loopback lab while the browser reports no internet connection", async () => {
  onlineManager.setOnline(false);
  try {
    const reads = open({ [root]: { body: status }, [`POST ${root}/prepare`]: { body: { operation: { ...op, kind: "prepare" } } } });
    await userEvent.click(await screen.findByRole("button", { name: "Prepare" }));
    await waitFor(() => expect(reads.mock.calls.some(([url]) => url === root + "/prepare")).toBe(true));
  } finally { onlineManager.setOnline(true); }
});
it("only reads on entry, explains missing images, and submits Prepare only when chosen", async () => {
  const requests = open({ [root]: { body: status }, [`POST ${root}/prepare`]: { body: { operation: { ...op, kind: "prepare" } } } });
  expect(screen.getByText("Loading the recorder…")).toBeVisible();
  expect(await screen.findByText(/Missing prepared images.*Outpost.*helper/i)).toBeVisible();
  expectEveryControlExplained();
  expect(requests.mock.calls.map(([_, init]) => init?.method)).toEqual(["GET"]);
  await userEvent.click(screen.getByRole("button", { name: "Prepare" }));
  expect(requests.mock.calls.some(([url, init]) => url === root + "/prepare" && init?.method === "POST")).toBe(true);
});
it("moves keyboard focus to the operation's status when the pressed button becomes disabled", async () => {
  // Seen in a browser on 20 December 2026: after Prepare, focus fell to the page body.
  const running = { ...op, kind: "prepare", session_id: null, turn_id: null };
  let prepared = false;
  open({ [root]: () => ({ body: prepared ? { ...status, operation: running } : status }),
    [`POST ${root}/prepare`]: () => { prepared = true; return { body: { operation: running } }; } });
  const prepare = await screen.findByRole("button", { name: "Prepare" });
  prepare.focus();
  await userEvent.keyboard("{Enter}");
  await waitFor(() => expect(document.activeElement).toHaveTextContent(/^Preparing images · running/));
  expect(prepare).toBeDisabled();
});
it("says while Prepare runs what it builds, where it can connect, and that it cannot be stopped here", async () => {
  // Seen in a browser on 20 December 2026: a running Prepare showed only "Preparing images · running".
  open({ [root]: { body: { ...status, operation: { ...op, kind: "prepare", session_id: null, turn_id: null } } } });
  const line = await screen.findByText(/^Prepare builds the Outpost image/);
  expect(line).toHaveTextContent("Docker Hub, the npm registry, GitHub and Hugging Face");
  // A repeat Prepare reuses an Outpost image that matches the pinned commit (runtime.py prepare).
  expect(line).toHaveTextContent("unless Docker already has one built from the pinned commit");
  expect(line).toHaveTextContent("no progress bar");
  expect(line).toHaveTextContent("cannot be stopped from the lab");
  expect(line).toHaveTextContent("20 minutes");
  expect(screen.getByRole("button", { name: "Stop setup" })).toBeDisabled();
});
it("names every place building the Outpost image can connect to in Prepare's help", async () => {
  open({ [root]: { body: status } });
  await userEvent.click(await screen.findByRole("button", { name: "Help with Prepare" }));
  const help = screen.getByRole("region", { name: "About Prepare" });
  for (const place of ["Docker Hub", "docker/dockerfile:1", "node:26-bookworm-slim", "npm registry", "codeload.github.com",
    "huggingface.co and the file storage it sends downloads to", "all-MiniLM-L6-v2", "ghcr.io/astral-sh/uv:python3.13-bookworm-slim"]) {
    expect(help).toHaveTextContent(place);
  }
});
it("puts setup before the visible architecture diagram and keeps the separate-library scope in view", async () => {
  const requests = open({ [root]: { body: status } });
  const prepare = await screen.findByRole("button", { name: "Prepare" });
  const diagram = screen.getByText("Offline boundary diagram");
  expect(prepare.compareDocumentPosition(diagram) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(diagram).toBeVisible();
  expect(screen.getByText(/separate Outpost library.*Outpost and Ollama run offline/)).toBeVisible();
  expect(requests.mock.calls.map(([, init]) => init?.method)).toEqual(["GET"]);
});
it("explains a failed status read and retries without performing an action", async () => {
  let available = false;
  open({ [root]: () => available ? { body: status } : { status: 503, body: { error: { code: "offline", message: "Fixture unavailable", hint: "Check the local service." } } } });
  expect(await screen.findByText("Check the local service.")).toBeVisible();
  available = true;
  await userEvent.click(screen.getByRole("button", { name: "Try again" }));
  expect(await screen.findByRole("button", { name: "Prepare" })).toBeVisible();
});
it("sends an explicitly requested empty-library experiment while an ordinary grounded question is unavailable", async () => {
  const path = root + "/sessions/one";
  const requests = open({ [root]: { body: live }, [path]: { body: detail }, [`POST ${path}/turns`]: { body: { operation: op } } }, "/recorder?view=ask");
  fireEvent.change(await screen.findByLabelText("Question"), { target: { value: "Fixture question" } });
  expect(screen.getByRole("link", { name: "Run a question from a terminal" })).toHaveAttribute("href", "/guides/outpost-recorder#run-a-question-from-a-terminal");
  expect(requests.mock.calls.every(([, init]) => init?.method === "GET")).toBe(true);
  expect(screen.getByRole("button", { name: "Ask Outpost" })).toBeDisabled();
  await userEvent.click(screen.getByRole("button", { name: "Test an empty library" }));
  const submitted = requests.mock.calls.find(([url, init]) => url === path + "/turns" && init?.method === "POST");
  expect(JSON.parse(String(submitted?.[1]?.body))).toEqual({ text: "Fixture question", use_library: true });
});
it("keeps a confirmed answer independent of interrupted capture evidence after reload", async () => {
  const path = root + "/sessions/one";
  const turn = { id: "turn", state: "interrupted", question: "Fixture question", outpost_result: null };
  const observed = { session_id: "one", turn_id: "turn", assistant_id: "reply", conversation_id: "conv", source: "read",
    state: "complete", observed_at: history.created_at, message: { text: "Confirmed fixture answer", blocks: [], state: "complete", used: [], sources: [] } };
  open({ [root]: { body: { ...status, history: [history] } }, [path]: { body: { capture: { ...detail.capture, turns: [turn] }, session: { ...session, confirmed_turn_ids: ["turn"] } } },
    [path + "/turns/turn/result"]: { body: observed } }, "/recorder?session=one&turn=turn&stage=answer");
  expect(await screen.findByText("Confirmed fixture answer")).toBeVisible();
  expect(screen.getByText(/Capture outcome.*Interrupted/i)).toBeVisible();
});
it("returns keyboard focus to the history selector after deleting the selected stopped capture", async () => {
  let removed = false;
  const path = root + "/sessions/one";
  const sent: unknown[] = [];
  // The shared deletion's preview of the capture folder (server: kind `recorder-session`).
  const preview = { items: [{ kind: "saved capture", id: "one", name: "Saved capture one with fixture:local, 2026-11-30 12:00", path: "captures/one", files: 4, bytes: 2048, used_by: [] }],
    files: 4, bytes: 2048, elsewhere: [], used_by: [], working: null, token: "1.one" };
  open({ [root]: () => ({ body: { ...status, history: removed ? [] : [history] } }), [path]: { body: detail },
    "/api/deletions/recorder-session/one": { body: preview },
    "POST /api/deletions/recorder-session/one": init => { sent.push(JSON.parse(String(init?.body))); removed = true;
      return { body: { deleted: preview.items, files: 4, bytes: 2048, cleanup_pending: false, finished: [] } }; } }, "/recorder?session=one");
  const opener = await screen.findByRole("button", { name: "Delete capture" });
  await userEvent.click(opener);
  const question = await screen.findByRole("region", { name: "Delete this saved capture?" });
  expect(question).toHaveFocus();
  expect(question).toHaveTextContent("captures/one");
  expectEveryControlExplained();
  await userEvent.keyboard("{Escape}");
  expect(opener).toHaveFocus();
  expect(sent).toEqual([]);
  await userEvent.click(opener);
  await userEvent.click(within(await screen.findByRole("region", { name: "Delete this saved capture?" })).getByRole("button", { name: "Confirm deletion" }));
  await waitFor(() => expect(screen.getByRole("heading", { name: "Saved captures" })).toHaveFocus());
  expect(sent).toEqual([{ token: "1.one" }]);
  expect(screen.getByText("Capture deleted.")).toBeVisible();
});

it("keeps a missing installed model actionable and retries Start with the corrected exact tag", async () => {
  let selected = "";
  const prepared = { ...setup, prepared: { outpost: "fixture-image", helper: "fixture-helper" }, missing_prepared_assets: [] };
  open({ [root]: { body: { ...status, setup: prepared, operation: { ...op, kind: "start", state: "failed", error: "The selected local model is missing from Ollama's installed tags." } } },
    [`POST ${root}/start`]: init => { selected = JSON.parse(String(init?.body)).model; return { body: { operation: { ...op, kind: "start" } } }; } });
  expect(await screen.findByRole("alert")).toHaveTextContent("missing from Ollama");
  await userEvent.type(screen.getByLabelText("Installed Ollama model tag"), "fixture:installed");
  await userEvent.click(screen.getByRole("button", { name: "Start" }));
  expect(selected).toBe("fixture:installed");
});
it("shows only measured offline checks, including unavailable and a measured zero", async () => {
  const evidence = { outpost: { interfaces: ["lo"], http_blocked: true, raw_ollama_blocked: true },
    ollama: { interfaces: ["lo"], dns_blocked: true, ipv4_routes: 0 }, checked_at: history.created_at };
  open({ [root]: { body: { ...live, runtime: { ...live.runtime, isolation: evidence } } } });
  expect(await screen.findByText(history.created_at)).toBeVisible();
  expect(screen.getAllByText("Blocked")).toHaveLength(3);
  const readings = screen.getByRole("heading", { name: "Current isolation check" }).closest("section")!;
  expect(within(readings).getAllByText("Unavailable")).toHaveLength(2);
});
it("stops the exact active turn and waits for the settled Outpost result", async () => {
  let cancelled = false;
  const requests = open({ [root]: () => ({ body: { ...live, operation: { ...op, cancel_requested: cancelled } } }),
    [`POST ${root}/sessions/one/turns/turn/cancel`]: () => { cancelled = true; return { body: { operation: { ...op, cancel_requested: true } } }; } });
  await screen.findByRole("button", { name: "Stop reply" });
  expectEveryControlExplained();
  await userEvent.click(screen.getByRole("button", { name: "Stop reply" }));
  expect(await screen.findByText(/Stop requested/)).toBeVisible();
  expect(screen.getByRole("button", { name: "Stop reply" })).toBeDisabled();
  expect(requests.mock.calls.filter(([, init]) => init?.method === "POST")).toHaveLength(1);
});
it("requires positive extracted text, reports an import refusal and submits only the owned conversation", async () => {
  let request: Record<string, unknown> = {};
  const path = root + "/sessions/one";
  const doc = { id: "doc", name: "fixture.md", state: "ready", bytes: 12, document_id: "outpost", extraction: "done", text_chars: 12 };
  const turn = { id: "earlier", question: "Fixture start", state: "complete" };
  open({ [root]: { body: live }, [path]: { body: { capture: { ...detail.capture, turns: [turn] }, session: { ...session,
    documents: [doc, { ...doc, id: "failed", state: "failed", error: "Fixture extraction failed" }], turns: { earlier: { conversation_id: "owned" } } } } },
    [`POST ${path}/turns`]: init => { request = JSON.parse(String(init?.body)); return { body: { operation: op } }; } }, "/recorder?view=ask");
  expect(await screen.findByText("Fixture extraction failed")).toBeVisible();
  expect(screen.queryByRole("button", { name: "Test an empty library" })).toBeNull();
  await userEvent.selectOptions(screen.getByLabelText("Conversation"), "owned");
  fireEvent.change(screen.getByLabelText("Question"), { target: { value: "Fixture follow-up" } });
  expectEveryControlExplained();
  await userEvent.click(screen.getByRole("button", { name: "Ask Outpost" }));
  expect(request).toEqual({ text: "Fixture follow-up", use_library: true, conversation_id: "owned" });
});
it.each(["partial", "cancelled", "failed"])("preserves %s capture state and legacy zero-call evidence", async state => {
  const path = root + "/sessions/one";
  const turn = { id: "turn", state, question: "Fixture unknown", outpost_result: { conversation_id: "conv", assistant_id: "row",
    message: { state: "nothing-found", text: "", blocks: [], notice: "Fixture search miss", sources: [] } } };
  const requests = open({ [root]: { body: { ...status, history: [history] } }, [path]: { body: { capture: { ...detail.capture, turns: [turn] }, session } } },
    "/recorder?session=one&turn=turn&stage=answer");
  expect(await screen.findByText(/It made zero model calls/)).toBeVisible();
  expect(screen.getByText(/A saved Outpost outcome can still be available/)).toBeVisible();
  expect(screen.getByText(/Capture outcome/)).toHaveTextContent(new RegExp(state, "i"));
  expect(screen.getByText("Fixture search miss")).toBeVisible();
  expect(requests.mock.calls.some(([url]) => String(url).endsWith("/result"))).toBe(false);
});
it("keeps prior session responses out of the selected session even when exchange and turn IDs match", async () => {
  const oldPath = root + "/sessions/one";
  const newPath = root + "/sessions/two";
  const turn = { id: "same", question: "Fixture question", state: "complete" };
  const x = { id: "same", phase: "turn", turn_id: "same", method: "POST", path: "/api/chat", state: "complete",
    protocol: "native", usage: {}, backend_timings_ns: {}, request_bytes: 0, response_bytes: 0, created_at: history.created_at };
  const make = (id: string) => ({ capture: { ...history, id, turns: [turn], exchanges: [x] }, session: { ...session, session_id: id } });
  const preview = (s: string) => ({ total_bytes: s.length, shown_bytes: s.length, truncated: false, base64: btoa(s) });
  let release!: () => void;
  const waiting = new Promise<void>(r => { release = r; });
  open({ [root]: { body: { ...status, history: [history, { ...history, id: "two" }] } },
    [oldPath]: { body: make("one") }, [newPath]: { body: make("two") },
    [oldPath + "/exchanges/same/request?limit=65536"]: { body: preview("{}") },
    [oldPath + "/exchanges/same/response?limit=65536"]: async () => { await waiting; return { body: preview('{"message":{"content":"Old fixture reply"}}') }; },
    [newPath + "/exchanges/same/request?limit=65536"]: { body: preview("{}") },
    [newPath + "/exchanges/same/response?limit=65536"]: { body: preview('{"message":{"content":"New fixture reply"}}') },
  }, "/recorder?session=one&turn=same&stage=rounds");
  expect(await screen.findByText("Loading response bytes…")).toBeVisible();
  await userEvent.selectOptions(screen.getByLabelText("Capture", { exact: true }), "two");
  await userEvent.click(await screen.findByRole("button", { name: /4. Ollama exchanges/ }));
  expect(await screen.findByText("New fixture reply")).toBeVisible();
  release();
  await waitFor(() => expect(screen.queryByText("Old fixture reply")).toBeNull());
  const exported = screen.getByRole("link", { name: "Export exact capture" });
  expect(exported).toHaveAttribute("href", newPath + "/export");
  expect(exported).toHaveAttribute("target", "_blank");
  expect(exported).toHaveAccessibleDescription(/Downloads the saved capture through your browser as one ZIP file/);
});

it("keeps the admitted turn's identity if another browser replaces the latest operation", async () => {
  let sent = false;
  const path = root + "/sessions/one";
  open({ [root]: () => ({ body: { ...live, operation: sent ? { ...op, id: "other-operation", turn_id: "other-turn" } : null } }),
    [path]: { body: detail }, [`POST ${path}/turns`]: () => { sent = true; return { body: { operation: op } }; } }, "/recorder?view=ask");
  fireEvent.change(await screen.findByLabelText("Question"), { target: { value: "Fixture question" } });
  await userEvent.click(screen.getByRole("button", { name: "Test an empty library" }));
  expect(await screen.findByRole("link", { name: "Inspect the turn you submitted" })).toHaveAttribute("href", "/recorder?session=one&turn=turn");
});

it("refuses a selected session that is not a valid recorder ID without issuing a detail request", async () => {
  const reads = open({ [root]: { body: status } }, "/recorder?session=..");
  expect(await screen.findByText("Invalid capture identifier.")).toBeVisible();
  expect(reads.mock.calls).toHaveLength(1);
});

it("shows the running model identity after a fresh page load", async () => {
  open({ [root]: { body: { ...live, history: [{ ...history, metadata: { ...history.metadata, model_digest: "synthetic-verified-digest" } }] } } });
  expect(await screen.findByText("synthetic-verified-digest")).toBeVisible();
  expect(screen.getByText("fixture:local")).toBeVisible();
});

it("labels the manifest separately when the independent receipt holds only IDs and state", async () => {
  const path = root + "/sessions/one";
  const turn = { id: "turn", state: "partial", question: "Fixture question", outpost_result: { assistant_id: "row", conversation_id: "conv", message: { text: "Fixture manifest answer", blocks: [] } } };
  open({ [root]: { body: { ...status, history: [history] } }, [path]: { body: { capture: { ...detail.capture, turns: [turn] }, session: { ...session, confirmed_turn_ids: ["turn"] } } },
    [path + "/turns/turn/result"]: { body: { session_id: "one", turn_id: "turn", assistant_id: "row", conversation_id: "conv", state: "complete",
      source: "send", observed_at: history.created_at, message: null, result_error: "Synthetic oversized observation" } } }, "/recorder?session=one&turn=turn&stage=answer");
  expect(await screen.findByText("Synthetic oversized observation")).toBeVisible();
  expect(screen.getByText("The answer text below comes from the capture manifest.")).toBeVisible();
  expect(screen.getByText("Fixture manifest answer")).toBeVisible();
});

it("distinguishes admitting a question from delivery when cancellation wins before Send", async () => {
  const path = root + "/sessions/one";
  const turn = { id: "cancelled", state: "cancelled", question: "Synthetic unsent question", outpost_result: null };
  open({ [root]: { body: { ...status, history: [history] } }, [path]: { body: { capture: { ...detail.capture, turns: [turn] },
    session: { ...session, turns: { cancelled: { conversation_id: "already-created", assistant_id: null, use_library: false } } } } } },
    "/recorder?session=one&turn=cancelled");
  expect(await screen.findByRole("heading", { name: "Question submitted to the recorder" })).toBeVisible();
  expect(screen.getByText(/delivery to Outpost is unconfirmed/i)).toBeVisible();
});

const nativeCheck = { id: "version", turn_id: null, phase: "setup", method: "GET", path: "/api/version", protocol: "native",
  state: "failed", status: 503, created_at: history.created_at, request_bytes: 0, response_bytes: 0, usage: {}, backend_timings_ns: {} };
const compat = { ...nativeCheck, id: "compat", turn_id: "later", phase: "turn", method: "POST", path: "/v1/chat/completions", protocol: "compatibility", state: "partial", status: 200 };
const native = { ...compat, id: "native", turn_id: "earlier", protocol: "native", path: "/api/chat" };
function rounds(exchanges: object[], tid: string, body = "") {
  const path = root + "/sessions/one";
  const turns = ["earlier", "later"].map(id => ({ id, state: "partial", question: "Synthetic question " + id, outpost_result: null }));
  const preview = (text: string) => ({ total_bytes: text.length, shown_bytes: text.length, truncated: false, base64: btoa(text) });
  const routes: Routes = { [root]: { body: { ...status, history: [history] } },
    [path]: { body: { capture: { ...detail.capture, turns, exchanges }, session } } };
  for (const id of ["version", "native", "compat"]) {
    routes[path + "/exchanges/" + id + "/request?limit=65536"] = { body: preview("{}") };
    routes[path + "/exchanges/" + id + "/response?limit=65536"] = { body: preview(body) };
  }
  open(routes, "/recorder?session=one&turn=" + tid + "&stage=rounds");
}

it("keeps truncated request evidence distinct from a fully read request with no recognised passage pack", async () => {
  const path = root + "/sessions/one";
  const turn = { id: "earlier", state: "complete", question: "Fixture question" };
  open({ [root]: { body: { ...status, history: [history] } },
    [path]: { body: { capture: { ...detail.capture, turns: [turn], exchanges: [{ ...native, state: "complete" }] }, session } },
    [path + "/exchanges/native/request?limit=65536"]: { body: { total_bytes: 100, shown_bytes: 1, truncated: true, base64: btoa("{") } },
    [path + "/exchanges/native/response?limit=65536"]: { body: { total_bytes: 0, shown_bytes: 0, truncated: false, base64: "" } },
  }, "/recorder?session=one&turn=earlier&stage=passages");
  expect(await screen.findByText(/Passage text is unavailable in this truncated request preview/)).toBeVisible();
  expect(screen.queryByText(/No unique passage pack/)).toBeNull();
});

it("offers recovery when the address names a missing exchange in a recorded turn", async () => {
  const path = root + "/sessions/one";
  const turn = { id: "earlier", state: "complete", question: "Fixture question" };
  const requests = open({ [root]: { body: { ...status, history: [history] } },
    [path]: { body: { capture: { ...detail.capture, turns: [turn], exchanges: [native] }, session } },
  }, "/recorder?session=one&turn=earlier&stage=rounds&exchange=missing");
  expect(await screen.findByText(/The selected exchange is unavailable/)).toBeVisible();
  expect(screen.getByRole("button", { name: /Exchange 1/ })).toBeVisible();
  expect(requests.mock.calls.some(([url]) => String(url).includes("/exchanges/"))).toBe(false);
});

it("links a complete native exchange to the matching-body exercise", async () => {
  rounds([{ ...native, state: "complete", terminal_observed: true }], "earlier", '{"message":{"content":"Fixture reply"},"done":true}');
  const guide = await screen.findByRole("link", { name: "Check one native exchange from its saved bodies" });
  expect(guide).toHaveAttribute("href", "/guides/outpost-recorder#check-one-native-exchange-from-its-saved-bodies");
  expect(screen.getByText(/download the full request and response from this same exchange/i)).toBeVisible();
});

it("explains actual exchange bytes and separates the two clocks without inventing missing durations", async () => {
  rounds([{ ...native, state: "complete", request_bytes: 190, response_bytes: 320, first_byte_ms: null, elapsed_ms: 28,
    backend_timings_ns: { total_duration: 19_000_000, eval_duration: 11_000_000 } }], "earlier");
  const bodies = within(await screen.findByRole("figure", { name: "Recorded HTTP body sizes" }));
  expect(bodies.getByText(/Response has the largest recorded value in this figure, 320 bytes/)).toBeVisible();
  const recorder = within(screen.getByRole("figure", { name: "Recorder clock" }));
  expect(recorder.getByText("Unavailable")).toBeVisible();
  expect(recorder.getByText(/Elapsed through body close has the largest recorded value in this figure, 28 ms/)).toBeVisible();
  const ollama = within(screen.getByRole("figure", { name: "Durations reported by Ollama" }));
  expect(ollama.getAllByText("Unavailable")).toHaveLength(2);
  expect(ollama.getByText(/nanoseconds.*separate from the recorder/i)).toBeVisible();
});

it("offers the authored practice pair when the selected exchange is compatibility-only", async () => {
  rounds([compat], "later");
  expect(await screen.findByText(/uses the compatibility format/i)).toBeVisible();
  expect(screen.getByRole("link", { name: "Practise with the authored native body pair" })).toHaveAttribute("href",
    "/guides/outpost-recorder#check-one-native-exchange-from-its-saved-bodies");
});
it("describes normal mixed setup traffic separately from turn generation", async () => {
  rounds([{ ...nativeCheck, state: "complete", status: 200 }, { ...compat, turn_id: null, phase: "setup" }], "setup");
  expect(await screen.findByRole("heading", { name: "Setup timeline" })).toBeVisible();
  expect(screen.queryByText(/followed by a compatibility request in this turn/i)).toBeNull();
  expect(screen.queryByText(/generation protocol changed/i)).toBeNull();
});
it("explains a native version probe before a compatibility-only generation from the session timeline", async () => {
  rounds([nativeCheck, compat], "later");
  expect(await screen.findByText(/native discovery.*GET \/api\/version.*HTTP 503.*compatibility generation/i)).toBeVisible();
  expect(screen.queryByText(/generation protocol changed/i)).toBeNull();
});
it("identifies a generation protocol change across two turns, without counting setup generation", async () => {
  rounds([native, { ...compat, id: "test", turn_id: null, phase: "setup" }, compat], "later");
  expect(await screen.findByText(/generation protocol changed from native in turn 1 to compatibility in turn 2/i)).toBeVisible();
});
it.each([
  [native, '{"message":{"content":"Synthetic prefix."}}\n{"message":{"content":"unseen'],
  [compat, 'data: {"choices":[{"index":0,"delta":{"content":"Synthetic prefix."}}]}\n\ndata: {"choices":['],
])("shows the retained model prefix, partial warning and exact response link", async (exchange, bytes) => {
  const x = exchange as typeof native;
  rounds([x], x.turn_id, String(bytes));
  expect(await screen.findByText("Synthetic prefix.")).toBeVisible();
  expect(screen.getByText(/incomplete or unreadable event/i)).toBeVisible();
  await userEvent.click(screen.getByText(/Raw response body/));
  const exact = screen.getByRole("link", { name: "Download exact response bytes" });
  expect(exact).toHaveAttribute("href", root + "/sessions/one/exchanges/" + x.id + "/response?download=true");
  expect(exact).toHaveAccessibleDescription(/the HTTP response body Ollama returned in this exchange/);
});

const assets = { model: "qwen3:0.6b", image: "ollama/ollama:latest", model_root: "/example/.ollama/models", verified: null, local_manifest: "missing" };
it("downloads the curated model only on request and cancels the exact running job", async () => {
  let running = false;
  const job = { ...op, kind: "model_assets", id: "first", session_id: null, turn_id: null,
    progress: { label: "Downloading model file", digest: "sha256:" + "c".repeat(64), completed: 2, total: 7 } };
  const reads = open({ [root]: () => ({body:{...status,setup:{...setup, model_assets: assets}, operation:running ? job : null}}),
    [`POST ${root}/model-assets`]: () => { running=true; return { body:{operation:job} }; },
    [`POST ${root}/model-assets/first/cancel`]: () => { running=false; return {body:{operation:{...job,state:"cancelled"}}}; } });
  const button = await screen.findByRole("button", { name: "Download Qwen3 0.6B and Ollama" });
  expect(reads.mock.calls.map(([, init]) => init?.method)).toEqual(["GET"]);
  await userEvent.click(button);
  expect(await screen.findByText(/2 of 7 bytes/)).toBeVisible();
  expect(screen.getByRole("progressbar", { name: "Current model file" })).toHaveAttribute("value", "2");
  expectEveryControlExplained();
  await userEvent.click(screen.getByRole("button", { name: "Cancel model download" }));
  expect(reads.mock.calls.some(([url, init]) => url === root + "/model-assets/first/cancel" && init?.method === "POST")).toBe(true);
});
it("uses a previously verified curated tag and keeps manual selection available", async () => {
  open({ [root]: {body:{...status, setup:{...setup,model_assets:{...assets, local_manifest:"matching", verified:{
    checked_at:"2026-11-30T12:00:00Z", image_id:"fixture-image", model_digest:"fixture-digest" }}}}} });
  const field = await screen.findByLabelText("Installed Ollama model tag");
  expect(field).toHaveValue("qwen3:0.6b");
  await userEvent.clear(field);
  await userEvent.type(field,"different:local");
  expect(field).toHaveValue("different:local");
  expect(screen.getByRole("button",{name:"Check or restore Qwen3 and Ollama"})).toBeVisible();
});

it("shows an indeterminate runtime transfer while Docker reports no byte total", async () => {
  open({ [root]: {body:{...status, setup:{...setup,model_assets:assets}, operation:{...op,kind:"model_assets",
    progress:{label:"Downloading the official Ollama runtime image",digest:null,completed:null,total:null}}}} });
  expect(await screen.findByRole("progressbar",{name:"Model preparation in progress"})).not.toHaveAttribute("value");
});

it("offers an explicit download for an incomplete local installation", async () => {
  const reads = open({ [root]: {body:{...status, setup:{...setup, model_assets:{...assets, local_manifest:"incomplete"}}}} });
  expect(await screen.findByText(/local Qwen3 installation is incomplete/)).toBeVisible();
  expect(screen.getByRole("button", {name:"Download Qwen3 0.6B and Ollama"})).toBeEnabled();
  expect(screen.getByLabelText("Installed Ollama model tag")).toHaveValue("");
  expect(reads.mock.calls.map(([, init]) => init?.method)).toEqual(["GET"]);
});

it("tests an empty library in a new searching conversation whatever the choices above say, and says so", async () => {
  const bodies: unknown[] = [];
  const path = root + "/sessions/one";
  open({ [root]: { body: live }, [path]: { body: detail },
    [`POST ${path}/turns`]: (init?: RequestInit) => { bodies.push(JSON.parse(String(init?.body))); return { body: { operation: op } }; } }, "/recorder?view=ask");
  fireEvent.change(await screen.findByLabelText("Question"), { target: { value: "Fixture question" } });
  await userEvent.click(screen.getByRole("checkbox", { name: "Search the isolated library for this question" }));
  expect(screen.getByText(/whatever the Conversation and library search choices above say/)).toBeVisible();
  await userEvent.click(screen.getByRole("button", { name: "Test an empty library" }));
  await waitFor(() => expect(bodies).toEqual([{ text: "Fixture question", use_library: true }]));
});
it("says what Outpost is in the first view and defines Docker where setup first needs it", async () => {
  open({ [root]: { body: status } });
  expect(await screen.findByText(/^Outpost is a separate app that answers questions about your documents by asking a local model\./)).toBeVisible();
  await screen.findByRole("button", { name: "Prepare" });
  expect(screen.getByRole("link", { name: "Docker" })).toHaveAttribute("href", "/guides/glossary#docker");
  expect(screen.getByText(/a tool that runs programs in sealed containers/)).toBeVisible();
});
it("keeps the setup help lines short and leaves the network detail in their panels", async () => {
  open({ [root]: { body: { ...status, setup: { ...setup, model_assets: { model: "qwen3:0.6b", model_root: "/models", verified: null, local_manifest: "missing" } } } } });
  const words = (text: string) => text.trim().split(/\s+/).length;
  for (const name of ["Download Qwen3 0.6B and Ollama", "Prepare", "Start", "Check"]) {
    const button = await screen.findByRole("button", { name });
    const line = document.getElementById(button.getAttribute("aria-describedby")!.split(" ")[0]!)!.textContent!;
    expect(words(line), name + ": " + line).toBeLessThanOrEqual(32);
    expect(line).not.toMatch(/1\.1\.1\.1|registry\.ollama\.ai|node:26/);
  }
  const user = userEvent.setup();
  await user.click(screen.getByRole("button", { name: "Help with Check" }));
  expect(screen.getByRole("region", { name: "About Check" })).toHaveTextContent(/1\.1\.1\.1/);
  expect(screen.getByText(/Prepare builds the programs; Start runs them/)).toBeVisible();
});
