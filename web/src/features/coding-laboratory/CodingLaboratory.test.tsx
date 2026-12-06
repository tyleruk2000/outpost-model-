import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import example from "../../../../examples/coding-laboratory/tiny_model.py?raw";
import { expectEveryControlExplained } from "../../test/explained";
import { CodingLaboratory } from "./CodingLaboratory";

// CodeMirror's Range geometry stubs are in src/test/setup.ts.

const weightPreview = { shape: [4, 4], dtype: "torch.float32", values: Array(16).fill(0) };

it("opens the main editor with a read-only status check and preserves editing when disabled", async () => {
  const fetch = vi.fn(async (_url: string, _init?: RequestInit) => Response.json({ enabled: false, reachable: false, cleanup_pending: false }));
  vi.stubGlobal("fetch", fetch);
  render(<CodingLaboratory />);
  expect(await screen.findByText(/Execution is disabled/)).toBeInTheDocument();
  const jump = screen.getByRole("link", { name: "Open the Python editor" });
  const editorHeading = screen.getByRole("heading", { name: "Experiment code" });
  expect(jump).toHaveAttribute("href", "#" + editorHeading.id);
  expect(editorHeading).toHaveAttribute("tabindex", "-1");
  const walkthrough = within(screen.getByRole("region", { name: "Follow one weight update" }));
  expect(walkthrough.getByText(/follows the bundled/)).toBeVisible();
  expect(walkthrough.getByText('"a cat "')).toBeVisible();
  expect(walkthrough.getByText('"act "')).toBeVisible();
  expect(example).toContain('text = "a cat "');
  expect(example).toContain('alphabet = "act "');
  const table = within(walkthrough.getByRole("table", { name: "Training input and expected next characters" }));
  expect(table.getByRole("row", { name: "Input a · space · c · a · t 0 3 1 0 2" })).toBeVisible();
  expect(table.getByRole("row", { name: "Target space · c · a · t · space 3 1 0 2 3" })).toBeVisible();
  expect(walkthrough.getByText(/new weights score the character after the final space/i)).toBeVisible();
  // The plain-words definitions name the example's own code, so they must stay true to it.
  expect(walkthrough.getByText(/minus the natural logarithm of the correct character’s chance/)).toBeVisible();
  expect(example).toContain("loss = F.cross_entropy(logits, targets)");
  expect(walkthrough.getByText(/Subtract rate \(0\.2, the learning rate\)/)).toBeVisible();
  expect(example).toContain("rate = 0.2");
  expect(example).toContain("loss.backward()");
  expect(screen.getByRole("textbox", { name: "Experiment Python source" })).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Run Python" })).toBeNull();
  expect(fetch.mock.calls).toHaveLength(1);
  expect(fetch.mock.calls[0]?.[0]).toBe("/api/coding-runner/status");
  // The status lookup reaches the runner, so the server asks for the lab page's own header.
  expect(new Headers(fetch.mock.calls[0]?.[1]?.headers).get("X-Modellab-Page")).toBe("1");
});

it("reads the original example’s paused weight arrays using the character and weight axes", async () => {
  const user = userEvent.setup();
  const responses = [
    { ready: true },
    { console: "", event: { kind: "paused", line: 47, function: "<module>", locals: {
      embedding: weightPreview, gradient: weightPreview, before: weightPreview, after: weightPreview, change: weightPreview,
    } } },
  ];
  const fetch = vi.fn().mockImplementation(async () => Response.json(responses.shift()));
  vi.stubGlobal("fetch", fetch);
  render(<CodingLaboratory localRunner />);
  expect(fetch).not.toHaveBeenCalled();
  expectEveryControlExplained();
  await user.type(screen.getByLabelText("Local session key"), "local-fixture");
  await user.click(screen.getByRole("button", { name: "Unlock runner" }));
  await user.click(screen.getByRole("button", { name: "Debug Python" }));
  expect(JSON.parse(fetch.mock.calls[1]![1].body).source).toBe(example);
  expect(await screen.findByText(/Rows follow character IDs/)).toBeVisible();
  expect(screen.getByText(/columns are the four learned numbers/)).toBeVisible();
  expect(screen.getByText(/look up input characters and score possible next characters/)).toBeVisible();
  expect(screen.getByText(/loss responds to a small increase/)).toBeVisible();
  expect(screen.getByText("A copy of the weights before the update.")).toBeVisible();
  expect(screen.getByText("A copy of the weights after the update.")).toBeVisible();
  expect(screen.getByText("Updated weight minus starting weight in each cell.")).toBeVisible();
  expectEveryControlExplained();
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
      locals: { embedding: weightPreview } } },
    { console: "finished lesson", event: { kind: "finished" } },
  ];
  const fetch = vi.fn().mockImplementation(async () => Response.json(responses.shift()));
  vi.stubGlobal("fetch", fetch);
  render(<CodingLaboratory localRunner />);
  await user.type(screen.getByLabelText("Local session key"), "local-fixture");
  await user.click(screen.getByRole("button", { name: "Unlock runner" }));
  const editedSource = "embedding = torch.zeros(4, 4)\nprint(embedding)\n";
  await user.upload(screen.getByLabelText("Open Python file"), new File([editedSource], "lesson.py"));
  expect(await screen.findByText(/Static walkthrough of the original bundled example/)).toBeVisible();
  expect(screen.queryByText(/follows the bundled/)).not.toBeInTheDocument();
  expect(fetch).toHaveBeenCalledTimes(1);
  fireEvent.change(screen.getByLabelText("Breakpoint line"), { target: { value: "2" } });
  await user.click(screen.getByRole("button", { name: "Toggle breakpoint" }));
  await user.click(screen.getByRole("button", { name: "Debug Python" }));
  const run = JSON.parse(fetch.mock.calls[1]![1].body);
  expect(run.source).toBe(editedSource);
  expect(run.breakpoints).toEqual([2]);
  await user.click(screen.getByRole("button", { name: "Step over" }));
  expect(await screen.findByText("torch.float32")).toBeInTheDocument();
  expect(screen.getByText(/shape gives the length of each dimension/)).toBeVisible();
  expect(screen.queryByText(/Rows follow character IDs/)).not.toBeInTheDocument();
  expect(screen.queryByText(/look up input characters and score possible next characters/)).not.toBeInTheDocument();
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

it("shows what the bundled program printed when it was last run on this machine, labelled with when and how", async () => {
  const { createHash } = await import("node:crypto");
  const { default: record } = await import("../../../../examples/coding-laboratory/tiny_model.output.json");
  // The record belongs to this exact program: change tiny_model.py and record it again.
  expect(createHash("sha256").update(example).digest("hex")).toBe(record.program_sha256);
  vi.stubGlobal("fetch", vi.fn(async () => Response.json({ enabled: false, reachable: false, cleanup_pending: false })));
  render(<CodingLaboratory />);
  const output = within(await screen.findByRole("region", { name: "What the bundled program printed" }));
  expect(output.getByText(/Loss before the update: 1\.3975082635879517/)).toBeVisible();
  expect(output.getByText(/Recorded on 6 December 2026 on one computer \(Darwin arm64, CPU, Python 3\.15\.2, PyTorch 2\.15\.0\)/)).toBeVisible();
  expect(output.getByText("cd server && uv run python ../scripts/record_coding_example.py")).toBeVisible();
  const bars = output.getByRole("list", { name: "Chances for the character after the final space, after the update" });
  expect(within(bars).getAllByRole("listitem").map(item => item.textContent)).toEqual(["a24.7%", "c24.8%", "t24.9%", "space25.6%"]);
});

it("refuses a breakpoint on the empty line after a final newline, as the server does", async () => {
  const user = userEvent.setup();
  const fetch = vi.fn().mockImplementation(async () => Response.json({ ready: true }));
  vi.stubGlobal("fetch", fetch);
  render(<CodingLaboratory localRunner />);
  await user.upload(screen.getByLabelText("Open Python file"), new File(["a = 1\nprint(a)\n"], "lesson.py"));
  await screen.findByText(/Static walkthrough of the original bundled example/);
  fireEvent.change(screen.getByLabelText("Breakpoint line"), { target: { value: "3" } });
  await user.click(screen.getByRole("button", { name: "Toggle breakpoint" }));
  expect(screen.getByText("Choose a line inside this file.")).toBeVisible();
  fireEvent.change(screen.getByLabelText("Breakpoint line"), { target: { value: "2" } });
  await user.click(screen.getByRole("button", { name: "Toggle breakpoint" }));
  expect(screen.queryByText("Choose a line inside this file.")).not.toBeInTheDocument();
});

it("keeps the editor's text when a Python file replaces it, so it can be brought back", async () => {
  const user = userEvent.setup();
  vi.stubGlobal("fetch", vi.fn(async () => Response.json({ enabled: false, reachable: false, cleanup_pending: false })));
  render(<CodingLaboratory />);
  await screen.findByText(/Execution is disabled/);
  expect(screen.queryByRole("button", { name: "Bring back the previous text" })).toBeNull();
  await user.upload(screen.getByLabelText("Open Python file"), new File(["opened = 1\n"], "lesson.py"));
  const note = await screen.findByText(/Opened lesson\.py\. The text it replaced is kept on this page/);
  expect(note).toBeVisible();
  const editor = screen.getByRole("textbox", { name: "Experiment Python source" });
  await waitFor(() => expect(editor.textContent).toContain("opened = 1"));
  await user.click(screen.getByRole("button", { name: "Bring back the previous text" }));
  await waitFor(() => expect(editor.textContent).toContain('text = "a cat "'));
  // Bringing it back keeps the opened text in turn, so neither version is lost.
  expect(screen.getByText(/The text it replaced is kept on this page/)).toBeVisible();
  await user.click(screen.getByRole("button", { name: "Bring back the previous text" }));
  await waitFor(() => expect(editor.textContent).toContain("opened = 1"));
  expectEveryControlExplained();
});
