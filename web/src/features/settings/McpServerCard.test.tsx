// @vitest-environment-options {"url":"http://localhost:9074/settings"}
import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import type { McpCall, McpServerState } from "../../api/types";
import { fakeFetch, type Routes } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { McpServerCard, curlExample } from "./McpServerCard";

function state(overrides: Partial<McpServerState> = {}): McpServerState {
  return {
    enabled: false, network: false, token_required: false, container: false, path: "/mcp", kept: 100, kept_in_memory: true,
    since: "2026-12-26T10:00:00+00:00", calls: [], ...overrides,
  };
}

const refusal: McpCall = {
  at: "2026-12-26T10:05:09+00:00", from: "this computer", method: null, tool: null, arguments: null,
  outcome: "refused", reason: "Requests from web pages are not accepted here. Only programs may call the lab's MCP server.",
  status: 403, bytes: 140, ms: 1,
};
const answered: McpCall = {
  at: "2026-12-26T10:05:10+00:00", from: "network", method: "tools/call", tool: "<img src=x onerror=alert(1)>",
  arguments: '{"run_id":"<b>bold</b>"}', outcome: "error", reason: "The tool answered with an error.",
  status: 200, bytes: 312, ms: 4,
};

function open(routes: Routes = {}) {
  const network = fakeFetch({
    "/api/settings": { body: { openai_api: false, mcp_server: false } },
    "/api/mcp-server": { body: state() },
    ...routes,
  });
  renderWithApp(<McpServerCard />);
  return network;
}

it("shows loading while it reads the server's state", async () => {
  open({ "/api/mcp-server": () => new Promise(() => {}) });
  expect(await screen.findByText(/Loading the MCP server/)).toBeInTheDocument();
});

it("shows an error with a retry when the state cannot be read, and recovers", async () => {
  let ready = false;
  open({
    "/api/mcp-server": () => ready ? { body: state() } : { status: 503, body: { error: { code: "offline", message: "Cannot read the MCP server's state." } } },
  });
  expect(await screen.findByText("Cannot read the MCP server's state.")).toBeInTheDocument();
  ready = true;
  await userEvent.click(screen.getByRole("button", { name: "Try again" }));
  expect(await screen.findByRole("switch", { name: "MCP server" })).toBeInTheDocument();
});

it("is off by default and says what it gives, what it never gives, the warning and who may call", async () => {
  const net = open();
  const toggle = await screen.findByRole("switch", { name: "MCP server" });
  expect(toggle).not.toBeChecked();
  expect(screen.getByText("MCP server off")).toBeInTheDocument();
  const card = screen.getByRole("region", { name: "MCP server for other programs" });
  expect(card).toHaveTextContent(/names, settings and recorded losses of your runs and the counts of your datasets/);
  expect(card).toHaveTextContent(/never gives dataset text, file paths, source addresses, generated samples or the name of a private dataset/);
  expect(card).toHaveTextContent(/may send the answers to a model in the cloud/);
  expect(toggle).toHaveAccessibleDescription(/programs on this computer/i);
  expect(card).toHaveTextContent(/web pages.*refused/i);
  expectEveryControlExplained();
  // Nothing but the lab's own two routes is asked: the card never contacts a program.
  expect(net.mock.calls.map(([path]) => String(path).replace(/^https?:\/\/[^/]+/, "")).sort())
    .toEqual(["/api/mcp-server", "/api/settings"]);
});

it("turns it on with the lab's settings route and refreshes the log", async () => {
  const put = vi.fn((init?: RequestInit) => ({ body: { openai_api: false, ...JSON.parse(String(init?.body)) } }));
  let enabled = false;
  const reads = vi.fn(() => ({ body: state({ enabled }) }));
  const user = userEvent.setup();
  open({ "PUT /api/settings": (init) => { enabled = true; return put(init); }, "/api/mcp-server": reads });
  const toggle = await screen.findByRole("switch", { name: "MCP server" });
  await user.click(toggle);
  await waitFor(() => expect(toggle).toBeChecked());
  expect(JSON.parse(String(put.mock.calls[0]?.[0]?.body))).toEqual({ mcp_server: true });
  expect(screen.getByText("MCP server on")).toBeInTheDocument();
  await waitFor(() => expect(reads.mock.calls.length).toBeGreaterThan(1));
});

it("gives the address at this page's port, and how to connect a program that the lab never runs", async () => {
  open();
  await screen.findByRole("switch", { name: "MCP server" });
  expect(screen.getByText("http://127.0.0.1:9074/mcp")).toBeInTheDocument();
  const howTo = screen.getByText("How to connect a program");
  expect(screen.getByText(/claude mcp add --transport http model-lab http:\/\/127\.0\.0\.1:9074\/mcp/)).not.toBeVisible();
  await userEvent.click(howTo);
  expect(screen.getByText(/claude mcp add --transport http model-lab http:\/\/127\.0\.0\.1:9074\/mcp/)).toBeVisible();
  expect(screen.getByText(/curl -s http:\/\/127\.0\.0\.1:9074\/mcp/)).toBeVisible();
  expect(screen.getByText(/never runs these commands/)).toBeVisible();
  expect(screen.getByText(/The program then sees four tools/)).toBeVisible();
});

it("in network mode with the token, says other computers must send it as a bearer token", async () => {
  open({ "/api/mcp-server": { body: state({ network: true, token_required: true }) } });
  const toggle = await screen.findByRole("switch", { name: "MCP server" });
  expect(toggle).toHaveAccessibleDescription(/other computers that send the lab’s access token as Authorization: Bearer/i);
  expect(screen.getByText("http://localhost:9074/mcp")).toBeInTheDocument();
  await userEvent.click(screen.getByText("How to connect a program"));
  expect(screen.getByText(/Authorization: Bearer <access token>/)).toBeVisible();
});

it("in network mode without the token, says other computers are refused", async () => {
  open({ "/api/mcp-server": { body: state({ network: true, token_required: false }) } });
  const toggle = await screen.findByRole("switch", { name: "MCP server" });
  expect(toggle).toHaveAccessibleDescription(/only programs on this computer.*without an access token/i);
});

it("in a container, says programs on the computer running it are refused", async () => {
  open({ "/api/mcp-server": { body: state({ container: true }) } });
  const toggle = await screen.findByRole("switch", { name: "MCP server" });
  expect(toggle).toHaveAccessibleDescription(/in a container.*refused.*only programs inside the container/i);
});

it("shows the empty log and says it is kept in memory and cleared on restart", async () => {
  open();
  expect(await screen.findByText("No program has called the MCP server since the lab started")).toBeInTheDocument();
  expect(screen.getByText(/kept in memory only.*restarting the lab clears it/i)).toBeInTheDocument();
});

it("lists calls and refusals with their reasons, showing what a caller sent as text", async () => {
  open({ "/api/mcp-server": { body: state({ enabled: true, calls: [answered, refusal] }) } });
  const table = await screen.findByRole("table", { name: /calls since the lab started/i });
  const rows = within(table).getAllByRole("row");
  expect(rows).toHaveLength(3);
  expect(rows[2]).toHaveTextContent(/refused.*Requests from web pages are not accepted here/);
  expect(rows[2]).toHaveTextContent("403");
  expect(rows[1]).toHaveTextContent("<img src=x onerror=alert(1)>");
  expect(rows[1]).toHaveTextContent('{"run_id":"<b>bold</b>"}');
  expect(table.querySelector("img, b")).toBeNull();
});

it("builds a curl request the endpoint accepts", () => {
  const command = curlExample("http://127.0.0.1:8321/mcp", false);
  expect(command).toContain("-H 'Content-Type: application/json'");
  expect(command).toContain("-H 'MCP-Protocol-Version: 2026-07-28'");
  expect(command).toContain("-H 'Mcp-Method: tools/list'");
  expect(command).not.toContain("Authorization");
  expect(curlExample("http://lab.example:8321/mcp", true)).toContain("-H 'Authorization: Bearer <access token>'");
});
