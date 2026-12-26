// @vitest-environment-options {"url":"http://localhost:9074/settings"}
import { onlineManager } from "@tanstack/react-query";
import { act, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import { fakeFetch, type Route, type Routes } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { SettingsScreen } from "./SettingsScreen";

const model = "lab-9cb853";
const secondModel = "lab-6280df";

function openSettings(routes: Routes = {}) {
  const network = fakeFetch({
    "/api/settings": { body: { openai_api: true } },
    "/api/system": { body: { network: false, access_token_required: false } },
    // The MCP server card (McpServerCard.test.tsx tests it); here it only has to load.
    "/api/mcp-server": { body: { enabled: false, network: false, token_required: false, container: false, path: "/mcp", kept: 100, kept_in_memory: true, since: "2026-12-26T10:00:00+00:00", calls: [] } },
    "/v1/models": { body: { object: "list", data: [model, secondModel].map((id) => ({ id, object: "model", created: 10, owned_by: "model-lab" })) } },
    "/api/source/generate_loop": { body: { name: "generate_loop", file: "model/sampling.py", start_line: 1, code: "yield step" } },
    ...routes,
  });
  renderWithApp(<SettingsScreen />);
  return network;
}

it("reads the saved switch, shows the loopback address with this page's port and explains how to turn it on", async () => {
  const net = openSettings({ "/api/settings": { body: { openai_api: false } } });
  expect(await screen.findByRole("switch", { name: "Chat API" })).not.toBeChecked();
  expect(screen.getByRole("switch", { name: "Chat API" })).toHaveAccessibleDescription(/on this computer.*without a key/i);
  expect(screen.getByText("http://127.0.0.1:9074/v1")).toBeInTheDocument();
  expect(screen.getByText(/turn on the chat api/i)).toBeInTheDocument();
  expect(screen.getByText("Write answers")).not.toBeVisible();
  await userEvent.click(screen.getByText("How to connect Outpost to the lab"));
  expect(screen.getByText(/answers from your library/i)).toBeInTheDocument();
  expect(screen.getByText(/more options/i)).toBeInTheDocument();
  expect(screen.getByText("Server address")).toBeInTheDocument();
  expect(screen.getByText("Write answers")).toBeVisible();
  expect(screen.getByText(/continuations/i)).toBeInTheDocument();
  expect(net.mock.calls.some(([path]) => String(path).startsWith("/v1"))).toBe(false);
});

it("saves both switch positions, lists the server's names and removes the test form when switched off", async () => {
  const put = vi.fn((init?: RequestInit) => ({ body: JSON.parse(String(init?.body)) }));
  const user = userEvent.setup();
  openSettings({ "/api/settings": { body: { openai_api: false } }, "PUT /api/settings": put });
  const toggle = await screen.findByRole("switch", { name: "Chat API" });
  await user.click(toggle);
  expect(await screen.findByRole("option", { name: secondModel })).toBeInTheDocument();
  expect(toggle).toBeChecked();
  expect(JSON.parse(String(put.mock.calls[0]?.[0]?.body))).toEqual({ openai_api: true });
  await user.click(toggle);
  await waitFor(() => expect(toggle).not.toBeChecked());
  expect(JSON.parse(String(put.mock.calls[1]?.[0]?.body))).toEqual({ openai_api: false });
  expect(screen.queryByRole("button", { name: "Send test message" })).toBeNull();
});

it("posts exactly one chosen model and message with Send test message and shows its reply", async () => {
  const user = userEvent.setup();
  const completion = vi.fn((_init?: RequestInit) => ({ body: { model: secondModel, choices: [{ message: { role: "assistant", content: "the wet leaves" } }] } }));
  openSettings({ "POST /v1/chat/completions": completion });
  await user.selectOptions(await screen.findByRole("combobox", { name: "Model" }), secondModel);
  const message = screen.getByRole("textbox", { name: "Message" });
  expectEveryControlExplained();
  await user.clear(message);
  expect(screen.getByRole("button", { name: "Send test message" })).toBeDisabled();
  await user.type(message, "Rain on");
  expect(completion).not.toHaveBeenCalled();
  const send = screen.getByRole("button", { name: "Send test message" });
  expect(send).toHaveAccessibleDescription(/Send one message to .*the lab’s chat API.*connection test.*up to 32 new tokens.*stop sooner.*weights stay fixed/i);
  expect(screen.getByRole("link", { name: "Open Chat" })).toHaveAttribute("href", "/chat");
  await user.click(send);
  expect(await screen.findByText("the wet leaves")).toBeInTheDocument();
  expect(completion).toHaveBeenCalledTimes(1);
  const request = completion.mock.calls[0]?.[0];
  expect(JSON.parse(String(request?.body))).not.toHaveProperty("confirm_private");
  expect(JSON.parse(String(request?.body))).toMatchObject({
    model: secondModel, stream: false, max_tokens: 32, messages: [{ role: "user", content: "Rain on" }],
  });
  await user.selectOptions(screen.getByRole("combobox", { name: "Model" }), model);
  expect(screen.getByRole("heading", { name: `Reply from ${secondModel}` })).toBeVisible();
  expect(screen.getByText("the wet leaves")).toBeVisible();
  expect(screen.getByText(/The reply uses the model name sent with that request.*exact saved step/i)).toBeVisible();
  expect(completion).toHaveBeenCalledTimes(1);
});

it("shows settings loading and read failures, and the empty model list after a retry", async () => {
  let ready = false;
  const user = userEvent.setup();
  openSettings({
    "/api/settings": () => ready ? { body: { openai_api: true } } : { status: 503, body: { error: { code: "offline", message: "Cannot read settings." } } },
    "/v1/models": () => ({ body: { object: "list", data: [] } }),
  });
  expect(screen.getByText(/loading settings/i)).toBeInTheDocument();
  // In the chat API card and in the MCP server card, which also shows a switch.
  await waitFor(() => expect(screen.getAllByText("Cannot read settings.")).toHaveLength(2));
  ready = true;
  await user.click(screen.getAllByRole("button", { name: "Try again" })[0]!);
  expect(await screen.findByText(/no models yet/i)).toBeInTheDocument();
  expect(screen.getByRole("link", { name: /train/i })).toHaveAttribute("href", "/train");
});

it("shows failures from saving the switch and leaves its saved position visible", async () => {
  openSettings({ "PUT /api/settings": { status: 500, body: { error: { message: "Settings could not be saved.", code: "internal_error" } } } });
  const toggle = await screen.findByRole("switch", { name: "Chat API" });
  await userEvent.click(toggle);
  expect(await screen.findByText("Settings could not be saved.")).toBeInTheDocument();
  expect(toggle).toBeChecked();
});

it("shows the model list error and retries it on request", async () => {
  let attempts = 0;
  openSettings({ "/v1/models": () => ++attempts === 1
    ? { status: 503, body: { error: { type: "server_error", code: "unavailable", message: "Model list unavailable." } } }
    : { body: { object: "list", data: [{ id: model }] } } });
  expect(await screen.findByText("Model list unavailable.")).toBeInTheDocument();
  await userEvent.click(screen.getByRole("button", { name: "Refresh model names" }));
  expect(await screen.findByRole("option", { name: model })).toBeInTheDocument();
});

it("shows the server's completion error and explains a successful reply with empty content", async () => {
  let attempts = 0;
  openSettings({ "POST /v1/chat/completions": () => ++attempts === 1
    ? { status: 404, body: { error: { message: "The checkpoint has gone.", type: "invalid_request_error", code: "model_not_found" } } }
    : { body: { model, choices: [{ message: { role: "assistant", content: "" } }] } } });
  const button = await screen.findByRole("button", { name: "Send test message" });
  await userEvent.click(button);
  expect(await screen.findByText("The checkpoint has gone.")).toBeInTheDocument();
  await userEvent.click(button);
  expect(await screen.findByText(/returned an empty line/i)).toBeInTheDocument();
  expect(screen.queryByText("The checkpoint has gone.")).toBeNull();
});

it("shows progress while loading model names and prevents a second send while a reply is pending", async () => {
  let listReady!: (response: { body: unknown }) => void;
  let replyReady!: (response: { body: unknown }) => void;
  const completion = vi.fn(() => new Promise<{ body: unknown }>((resolve) => { replyReady = resolve; }));
  openSettings({
    "/v1/models": () => new Promise((resolve) => { listReady = resolve; }),
    "POST /v1/chat/completions": completion,
  });
  expect(await screen.findByText(/loading model names/i)).toBeInTheDocument();
  listReady({ body: { object: "list", data: [{ id: model }] } });
  const button = await screen.findByRole("button", { name: "Send test message" });
  await userEvent.click(button);
  expect(await screen.findByText(/waiting for the reply/i)).toBeInTheDocument();
  expect(button).toBeEnabled();
  expect(button).toHaveAttribute("aria-disabled", "true");
  expect(button).toHaveFocus();
  await userEvent.click(button);
  expect(completion).toHaveBeenCalledTimes(1);
  replyReady({ body: { model, choices: [{ message: { role: "assistant", content: "another word" } }] } });
  expect(await screen.findByText("another word")).toBeInTheDocument();
});

it("keeps the saving switch keyboard-focusable and ignores repeat activation", async () => {
  let save!: (response: { body: { openai_api: boolean } }) => void;
  const put = vi.fn(() => new Promise<{ body: { openai_api: boolean } }>((resolve) => { save = resolve; }));
  openSettings({ "/api/settings": { body: { openai_api: false } }, "PUT /api/settings": put });
  const user = userEvent.setup();
  const toggle = await screen.findByRole("switch", { name: "Chat API" });
  toggle.focus();
  await user.keyboard("[Space]");
  expect(await screen.findByText(/saving the setting/i)).toBeInTheDocument();
  expect(toggle).toBeEnabled();
  expect(toggle).toHaveAttribute("aria-disabled", "true");
  await user.keyboard("[Space]");
  expect(put).toHaveBeenCalledTimes(1);
  save({ body: { openai_api: true } });
  await waitFor(() => expect(toggle).toBeChecked());
  expect(toggle).toHaveFocus();
});

it("keeps a draft, one pending request and the producing model when the selection changes", async () => {
  const user = userEvent.setup();
  let finish!: (response: { body: unknown }) => void;
  const post = vi.fn(() => new Promise<{ body: unknown }>((resolve) => { finish = resolve; }));
  openSettings({ "POST /v1/chat/completions": post });
  const models = await screen.findByRole("combobox", { name: "Model" });
  const message = screen.getByRole("textbox", { name: "Message" });
  await user.clear(message);
  await user.type(message, "A different beginning");
  await user.selectOptions(models, secondModel);
  expect(screen.getByRole("textbox", { name: "Message" })).toHaveValue("A different beginning");
  await user.click(screen.getByRole("button", { name: "Send test message" }));
  await user.selectOptions(models, model);
  expect(screen.getByRole("status")).toHaveTextContent(secondModel);
  await user.type(screen.getByRole("textbox", { name: "Message" }), " again");
  await user.click(screen.getByRole("button", { name: "Send test message" }));
  expect(post).toHaveBeenCalledTimes(1);
  finish({ body: { model: secondModel, choices: [{ message: { content: "a familiar end" } }] } });
  expect(await screen.findByRole("heading", { name: `Reply from ${secondModel}` })).toBeVisible();
  expect(screen.getByText("a familiar end")).toBeVisible();
  expect(screen.getByText("In reply to “A different beginning”")).toBeVisible();
  expect(screen.getByRole("textbox", { name: "Message" })).toHaveValue("A different beginning again");
});

it("keeps focus on refresh through a slow request and a failure without hiding the draft", async () => {
  const user = userEvent.setup();
  let finish!: (response: { status: number; body: unknown }) => void;
  let attempts = 0;
  openSettings({ "/v1/models": () => ++attempts === 1
    ? { body: { data: [{ id: model }] } }
    : new Promise((resolve) => { finish = resolve; }) });
  const refresh = await screen.findByRole("button", { name: "Refresh model names" });
  await screen.findByRole("textbox", { name: "Message" });
  refresh.focus();
  await user.keyboard("{Enter}");
  await waitFor(() => expect(refresh).toHaveAttribute("aria-disabled", "true"));
  expect(refresh).toBeEnabled();
  await user.keyboard("{Enter}");
  expect(attempts).toBe(2);
  finish({ status: 503, body: { error: { message: "List unavailable.", code: "unavailable" } } });
  expect(await screen.findByText("List unavailable.")).toBeVisible();
  expect(refresh).toHaveFocus();
  expect(screen.getByRole("textbox", { name: "Message" })).toHaveValue("The rain fell on");
});

it("binds private consent to the selected model and the recorded dataset", async () => {
  const user = userEvent.setup();
  let datasetId = "diary";
  const requests: Record<string, unknown>[] = [];
  openSettings({
    "/v1/models": () => ({ body: { data: [model, secondModel].map(id => ({ id, privacy_warning: {
      code: "private_training_data", dataset_id: datasetId, dataset_name: "Travel diary",
      message: "The model can repeat the private dataset 'Travel diary' word for word.",
    } })) } }),
    "POST /v1/chat/completions": init => {
      requests.push(JSON.parse(String(init?.body)));
      return { body: { model, choices: [{ message: { content: "Today" } }] } };
    },
  });
  const send = await screen.findByRole("button", { name: "Send test message" });
  const models = screen.getByRole("combobox", { name: "Model" });
  const consent = screen.getByRole("checkbox", { name: /^use this private model$/i });
  expect(screen.getByText(/Travel diary.*word for word/i)).toBeVisible();
  expect(send).toBeDisabled();
  await user.click(consent);
  await user.click(send);
  await screen.findByText("Today");
  expect(requests).toMatchObject([{ model, confirm_private: true }]);
  await user.selectOptions(models, secondModel);
  expect(send).toBeDisabled();
  await user.selectOptions(models, model);
  expect(send).toBeDisabled();
  await user.click(consent);
  datasetId = "different-id";
  await user.click(screen.getByRole("button", { name: "Refresh model names" }));
  await waitFor(() => expect(send).toBeDisabled());
  expect(requests).toHaveLength(1);
});

it("never queues a private test message to send after a reconnect", async () => {
  const user = userEvent.setup();
  const attempts: { online: boolean; body: unknown }[] = [];
  openSettings({
    "/v1/models": { body: { data: [{
      id: model, privacy_warning: { code: "private_training_data", dataset_id: "diary",
        dataset_name: "Travel diary", message: "This model can repeat the Travel diary word for word." },
    }, { id: secondModel }] } },
    "POST /v1/chat/completions": init => {
      attempts.push({ online: onlineManager.isOnline(), body: JSON.parse(String(init?.body)) });
      throw new TypeError("Network unavailable");
    },
  });
  const consent = await screen.findByRole("checkbox", { name: /^use this private model$/i });
  const send = screen.getByRole("button", { name: "Send test message" });
  try {
    await user.click(consent);
    act(() => onlineManager.setOnline(false));
    await user.click(send);
    await user.click(consent);
    await user.selectOptions(screen.getByRole("combobox", { name: "Model" }), secondModel);
    await act(async () => { onlineManager.setOnline(true); });
    expect(await screen.findByRole("alert")).toHaveTextContent("server did not answer");
    expect(attempts).toMatchObject([{ online: false, body: { model, confirm_private: true } }]);
  } finally {
    act(() => onlineManager.setOnline(true));
  }
});

it("uses the browser session for a remote model list and shows the address a client can call", async () => {
  const net = openSettings({
    "/api/system": { body: { network: true, access_token_required: true, machine: "lab-machine" } },
    "/api/settings/chat/models": { body: { data: [{ id: model }] } },
  });
  await screen.findByRole("option", { name: model });
  expect(screen.getByText("http://localhost:9074/v1")).toBeVisible();
  expect(screen.queryByText("http://127.0.0.1:9074/v1")).toBeNull();
  expect(screen.getByRole("switch", { name: "Chat API" })).toHaveAccessibleDescription(/outside loopback needs the access token as a Bearer API key/i);
  expect(net.mock.calls.some(([path]) => path === "/api/settings/chat/models")).toBe(true);
});

it("explains network access without a token and keeps the guarded browser preview", async () => {
  const net = openSettings({
    "/api/system": { body: { network: true, access_token_required: false } },
    "/api/settings/chat/models": { body: { data: [{ id: model }] } },
    "POST /api/settings/chat/completions": { body: { model, choices: [{ message: { content: "on the roof" } }] } },
  });
  await userEvent.click(await screen.findByRole("button", { name: "Send test message" }));
  expect(await screen.findByText("on the roof")).toBeVisible();
  expect(screen.getByRole("switch", { name: "Chat API" })).toHaveAccessibleDescription(/anyone who can reach this address.*without an access token/i);
  expect(screen.getByText("http://localhost:9074/v1")).toBeVisible();
  expect(net.mock.calls.some(([path]) => String(path).startsWith("/v1"))).toBe(false);
});

it("withholds network access advice if the server omits its token requirement", async () => {
  const net = openSettings({ "/api/system": { body: { network: true } } });
  expect(await screen.findByRole("alert")).toHaveTextContent(/did not report whether an access token is required/i);
  expect(screen.queryByRole("switch", { name: "Chat API" })).toBeNull();
  expect(screen.queryByText("Address for another program")).toBeNull();
  expect(net.mock.calls.some(([path]) => String(path).includes("/models"))).toBe(false);
});

it("opens model name help by keyboard without sending the draft or changing the selected model", async () => {
  const net = openSettings();
  const user = userEvent.setup();
  const selector = await screen.findByRole("combobox", { name: "Model" });
  const draft = screen.getByRole("textbox", { name: "Message" });
  await user.selectOptions(selector, secondModel);
  await user.clear(draft);
  await user.type(draft, "A practice sentence");
  const help = screen.getByRole("button", { name: "Help with model names" });
  const calls = net.mock.calls.length;
  help.focus();
  await user.keyboard("{Enter}");
  const explanation = screen.getByRole("region", { name: "About model names" });
  expect(explanation).toHaveTextContent(/latest saved step.*role.*content.*\/api\/chat/i);
  const guide = screen.getByRole("link", { name: /try the compatible API in a terminal/i });
  expect(guide).toHaveAttribute("href", "/guides/chat-and-generation#try-the-compatible-api-in-a-terminal");
  guide.focus();
  await user.keyboard("{Escape}");
  expect(help).toHaveFocus();
  expect(help).toHaveAttribute("aria-expanded", "false");
  expect(draft).toHaveValue("A practice sentence");
  expect(selector).toHaveValue(secondModel);
  expect(net.mock.calls).toHaveLength(calls);
});

it("withholds the address and model request until the server's mode is known", async () => {
  let attempts = 0;
  let finish!: (route: Route) => void;
  const fetch = openSettings({
    "/api/system": () => ++attempts === 1 ? new Promise(resolve => { finish = resolve; })
      : { body: { network: true, access_token_required: true, machine: "lab-machine" } },
    "/api/settings/chat/models": { body: { data: [{ id: model }] } },
  });
  expect(screen.getByText("Reading the server mode…")).toBeVisible();
  expect(screen.queryByText("Address for another program")).toBeNull();
  finish({ status: 503, body: { error: { code: "unavailable", message: "Could not read the server mode." } } });
  expect(await screen.findByRole("alert")).toHaveTextContent("Could not read the server mode.");
  expect(screen.queryByText("Address for another program")).toBeNull();
  await userEvent.click(screen.getByRole("button", { name: "Try again" }));
  await screen.findByRole("option", { name: model });
  expect(fetch.mock.calls.filter(([path]) => String(path).includes("/models")).map(([path]) => path))
    .toEqual(["/api/settings/chat/models"]);
});

it("signs a browser that used the access token out and returns to the sign-in page", async () => {
  const { accessRequired, requireAccess } = await import("../../api/accessSession");
  requireAccess(false);
  const net = openSettings({
    "/api/system": { body: { network: true, access_token_required: true, signed_in_with_cookie: true, machine: "lab-machine" } },
    "/api/settings/chat/models": { body: { data: [] } },
    "POST /api/access/sign-out": { body: { signed_in: false } },
  });
  const button = await screen.findByRole("button", { name: "Sign out of this browser" });
  expectEveryControlExplained();
  button.focus();
  await userEvent.keyboard("{Enter}");
  await waitFor(() => expect(accessRequired()).toBe(true));
  expect(net.mock.calls.filter(([path, init]) => path === "/api/access/sign-out" && init?.method === "POST")).toHaveLength(1);
  requireAccess(false);
});

it("offers no sign-out on the lab's own computer or without a token", async () => {
  openSettings({ "/api/system": { body: { network: true, access_token_required: true, signed_in_with_cookie: false, machine: "lab-machine" } },
    "/api/settings/chat/models": { body: { data: [] } } });
  await screen.findByText("Address for another program");
  expect(screen.queryByRole("button", { name: "Sign out of this browser" })).toBeNull();
});
it("says in plain words what an API is before the chat API switch", async () => {
  openSettings();
  const card = (await screen.findByRole("heading", { name: "Local chat API" })).closest("section")!;
  expect(card).toHaveTextContent("is an agreed way for one program to ask another to do something");
  expect(screen.getByRole("link", { name: "API" })).toHaveAttribute("href", "/guides/glossary#api-application-programming-interface");
});
