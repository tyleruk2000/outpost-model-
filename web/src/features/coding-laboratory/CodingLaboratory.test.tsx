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

it("keeps the shared lab free of execution requests", () => {
  const fetch = vi.fn();
  vi.stubGlobal("fetch", fetch);
  render(<CodingLaboratory />);
  expect(screen.getByRole("heading", { name: "Coding laboratory" })).toBeInTheDocument();
  expect(screen.getByText("scripts/coding-lab.sh")).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Run Python" })).toBeNull();
  expect(fetch).not.toHaveBeenCalled();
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
