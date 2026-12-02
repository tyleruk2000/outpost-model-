import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterAll, beforeAll, expect, it, vi } from "vitest";
import { CodingLaboratory } from "./CodingLaboratory";

// jsdom has no layout engine. CodeMirror measures text using the browser Range API.
beforeAll(() => {
  Object.defineProperty(Range.prototype, "getClientRects", { configurable: true, value: () => [] });
  Object.defineProperty(Range.prototype, "getBoundingClientRect", { configurable: true, value: () => new DOMRect() });
});
afterAll(() => {
  Reflect.deleteProperty(Range.prototype, "getClientRects");
  Reflect.deleteProperty(Range.prototype, "getBoundingClientRect");
});

it("opens the main editor with a read-only status check and preserves editing when disabled", async () => {
  const fetch = vi.fn(async (_url: string) => Response.json({ enabled: false, reachable: false, cleanup_pending: false }));
  vi.stubGlobal("fetch", fetch);
  render(<CodingLaboratory />);
  expect(await screen.findByText(/Execution is disabled/)).toBeInTheDocument();
  expect(screen.getByRole("textbox", { name: "Experiment Python source" })).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Run Python" })).toBeNull();
  expect(fetch.mock.calls).toHaveLength(1);
  expect(fetch.mock.calls[0]?.[0]).toBe("/api/coding-runner/status");
});

it("uses the main page, the viewer cookie and a separate key on plain HTTP", async () => {
  const user = userEvent.setup();
  const responses = [
    { enabled: true, reachable: true, cleanup_pending: false }, { ready: true },
    { event: { kind: "finished" }, console: "42" },
  ];
  const fetch = vi.fn().mockImplementation(async () => Response.json(responses.shift()));
  vi.stubGlobal("fetch", fetch);
  render(<CodingLaboratory />);
  await user.type(await screen.findByLabelText("Local session key"), "session-key");
  await user.click(screen.getByRole("button", { name: "Unlock runner" }));
  await user.click(screen.getByRole("button", { name: "Run Python" }));
  expect(await screen.findByText("42")).toBeInTheDocument();
  const [url, request] = fetch.mock.calls[2]!;
  expect(url).toBe("/api/coding-runner/control/run");
  expect(request.credentials).toBe("same-origin");
  expect(request.headers["X-Modellab-Runner-Key"]).toBe("session-key");
  expect(JSON.parse(request.body).session).toMatch(/^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/);
});

it("unlocks, sends the edited source and breakpoint, then shows a stepped tensor", async () => {
  const user = userEvent.setup();
  const responses = [
    { ready: true },
    { console: "", event: { kind: "paused", line: 1, function: "<module>", locals: {} } },
    { console: "", event: { kind: "paused", line: 2, function: "<module>",
      locals: { values: { shape: [2], dtype: "torch.float32", values: [1, 2] } } } },
    { console: "finished lesson", event: { kind: "finished" } },
  ];
  const fetch = vi.fn().mockImplementation(async () => Response.json(responses.shift()));
  vi.stubGlobal("fetch", fetch);
  render(<CodingLaboratory localRunner />);
  await user.type(screen.getByLabelText("Local session key"), "local-fixture");
  await user.click(screen.getByRole("button", { name: "Unlock runner" }));
  await user.upload(screen.getByLabelText("Open Python file"), new File(["x = 1\ny = x + 1\n"], "lesson.py"));
  fireEvent.change(screen.getByLabelText("Breakpoint line"), { target: { value: "2" } });
  await user.click(screen.getByRole("button", { name: "Toggle breakpoint" }));
  await user.click(screen.getByRole("button", { name: "Debug Python" }));
  const run = JSON.parse(fetch.mock.calls[1]![1].body);
  expect(run.source).toBe("x = 1\ny = x + 1\n");
  expect(run.breakpoints).toEqual([2]);
  await user.click(screen.getByRole("button", { name: "Step over" }));
  expect(await screen.findByText("torch.float32")).toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "Continue" }));
  expect(await screen.findByText("finished lesson")).toBeInTheDocument();
});

it("waits for an opened file before enabling execution", async () => {
  const user = userEvent.setup();
  const fetch = vi.fn(async () => Response.json({ ready: true }));
  vi.stubGlobal("fetch", fetch);
  render(<CodingLaboratory localRunner />);
  await user.type(screen.getByLabelText("Local session key"), "local-fixture");
  await user.click(screen.getByRole("button", { name: "Unlock runner" }));
  let finish!: (text: string) => void;
  const contents = new Promise<string>(resolve => { finish = resolve; });
  const file = new File(["updated"], "experiment.py");
  Object.defineProperty(file, "text", { value: () => contents });
  await user.upload(screen.getByLabelText("Open Python file"), file);
  expect(screen.getByRole("button", { name: "Debug Python" })).toBeDisabled();
  expect(screen.getByRole("button", { name: "Run Python" })).toBeDisabled();
  finish("answer = 3");
  await waitFor(() => expect(screen.getByRole("textbox", { name: "Experiment Python source" })).toHaveTextContent("answer = 3"));
  expect(screen.getByRole("button", { name: "Run Python" })).toBeEnabled();
});

it("retries Stop arriving before Run is admitted and preserves the pending Run", async () => {
  const user = userEvent.setup();
  let release!: (value: Response) => void;
  const run = new Promise<Response>(resolve => { release = resolve; });
  let stops = 0;
  const fetch = vi.fn(async (url: string) => {
    if (url.endsWith("/unlock")) return Response.json({ ready: true });
    if (url.endsWith("/run")) return run;
    stops++;
    if (stops === 1) return Response.json({ detail: "Start a new session for this editor." }, { status: 409 });
    release(Response.json({ event: { kind: "stopped" }, console: "" }));
    return Response.json({ event: { kind: "stopped" }, console: "" });
  });
  vi.stubGlobal("fetch", fetch);
  render(<CodingLaboratory localRunner />);
  await user.type(screen.getByLabelText("Local session key"), "session-key");
  await user.click(screen.getByRole("button", { name: "Unlock runner" }));
  await user.click(screen.getByRole("button", { name: "Debug Python" }));
  await user.click(screen.getByRole("button", { name: /^Stop$/ }));
  expect(await screen.findByText("Python stopped.")).toBeInTheDocument();
  expect(stops).toBe(2);
});

it("keeps Stop available when the Run response is lost", async () => {
  const user = userEvent.setup();
  const fetch = vi.fn(async (url: string) => {
    if (url.endsWith("/unlock")) return Response.json({ ready: true });
    if (url.endsWith("/run")) throw Error("Connection lost.");
    return Response.json({ event: { kind: "stopped" }, console: "" });
  });
  vi.stubGlobal("fetch", fetch);
  render(<CodingLaboratory localRunner />);
  await user.type(screen.getByLabelText("Local session key"), "session-key");
  await user.click(screen.getByRole("button", { name: "Unlock runner" }));
  await user.click(screen.getByRole("button", { name: "Debug Python" }));
  const stop = screen.getByRole("button", { name: /^Stop$/ });
  expect(stop).toBeEnabled();
  await user.click(stop);
  expect(await screen.findByText("Python stopped.")).toBeInTheDocument();
});

it("returns to editing after the bridge confirms the lost Run never reached admission", async () => {
  const user = userEvent.setup();
  const fetch = vi.fn(async (url: string) => {
    if (url.endsWith("/status")) return Response.json({ enabled: true, reachable: true });
    if (url.endsWith("/unlock")) return Response.json({ ready: true });
    if (url.endsWith("/run")) throw Error("Connection lost.");
    return Response.json({ detail: "The runner has no admitted session for this editor." },
      { status: 409, headers: { "X-Modellab-Runner-State": "unadmitted" } });
  });
  vi.stubGlobal("fetch", fetch);
  render(<CodingLaboratory />);
  await user.type(await screen.findByLabelText("Local session key"), "session-key");
  await user.click(screen.getByRole("button", { name: "Unlock runner" }));
  await user.click(screen.getByRole("button", { name: "Debug Python" }));
  await user.click(screen.getByRole("button", { name: /^Stop$/ }));
  expect(await screen.findByText(/You can edit or run again/)).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Debug Python" })).toBeEnabled();
});
