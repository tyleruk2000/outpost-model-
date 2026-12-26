import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { beforeEach, expect, it, vi } from "vitest";
import reproduce from "../../../../examples/hub_models/reproduce.json";
import { fakeEventSource, fakeFetch, type Routes as Replies } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import expectedTable from "./fixtures/expected-table.txt?raw";
import { HubLesson } from "./HubLesson";
import { lessonStatus } from "./statusFixture";
import type { HubLessonStatus } from "../../api/types/hubLesson";

beforeEach(() => {
  fakeEventSource();
});

const PATHS = {
  lab_folder: "/Users/someone/Model lab",
  model_folder: "/Users/someone/lab data/hub-models/clipseg-rd64-refined-999e0328",
  example_picture: "/Users/someone/lab data/hub-models/examples/coco-000000039769.jpg",
};
const READY: Partial<HubLessonStatus> = { model_files: "ready", picture: "ready", sandbox: true, paths: PATHS };

function mount(status: Partial<HubLessonStatus> = READY, routes: Replies = {}) {
  const net = fakeFetch({
    "/api/hub-lesson": { body: lessonStatus(status) },
    "/api/system": { body: { operating_system: "Darwin", container: false } },
    ...routes,
  });
  renderWithApp(<Routes><Route path="/hub-model/*" element={<HubLesson />} /></Routes>, { path: "/hub-model/yourself" });
  return net;
}

const requested = (net: ReturnType<typeof fakeFetch>) => net.mock.calls.map(([input, init]) =>
  `${(init?.method ?? "GET").toUpperCase()} ${String(input).replace(/^https?:\/\/[^/]+/, "")}`);

/** The file's commands with only the two placeholders filled. */
const filled = (model: string, image: string) =>
  reproduce.commands.map((command) => command.replace("{model}", model).replace("{image}", image));

const commandBlock = (name: RegExp | string) => screen.findByRole("region", { name });

it("shows the file's three commands with this computer's folders filled in, and copies each exactly", async () => {
  const user = userEvent.setup();
  mount();
  expect(await screen.findByRole("heading", { level: 2, name: "Run it yourself" })).toBeInTheDocument();
  expect(screen.queryByText(/not built/)).toBeNull();
  const want = filled(PATHS.model_folder, PATHS.example_picture);
  const blocks = await screen.findAllByRole("region", { name: /^Command \d/ });
  expect(blocks).toHaveLength(4);
  // The first goes to the lab's folder; the other three are the file's, in its order.
  expect(within(blocks[0]!).getByText(`cd "${PATHS.lab_folder}"`)).toBeInTheDocument();
  for (const [index, command] of want.entries()) {
    const block = blocks[index + 1]!;
    expect(block.querySelector("pre")?.textContent).toBe(command);
    await user.click(within(block).getByRole("button", { name: /^Copy/ }));
    expect(await navigator.clipboard.readText()).toBe(command);
    expect(within(block).getByRole("status")).toHaveTextContent("Copied");
  }
  expectEveryControlExplained();
});

it("copies by keyboard and says so", async () => {
  const user = userEvent.setup();
  mount();
  const block = await commandBlock(/^Command 2/);
  within(block).getByRole("button", { name: /^Copy/ }).focus();
  await user.keyboard("{Enter}");
  expect(await navigator.clipboard.readText()).toBe(reproduce.commands[0]);
  expect(within(block).getByRole("status")).toHaveTextContent("Copied");
});

it("says how to copy by hand when the browser refuses", async () => {
  const user = userEvent.setup();
  mount();
  vi.spyOn(navigator.clipboard, "writeText").mockRejectedValueOnce(new Error("Permission denied"));
  const block = await commandBlock(/^Command 3/);
  await user.click(within(block).getByRole("button", { name: /^Copy/ }));
  expect(await within(block).findByRole("status")).toHaveTextContent("The browser could not copy it. Select the command and copy it by hand.");
});

it("explains each command and argument for a beginner, and that only uv sync connects out", async () => {
  mount();
  const page = (await screen.findByRole("heading", { level: 2, name: "Run it yourself" })).closest("section")!;
  expect(page).toHaveTextContent("Terminal");
  const sync = await commandBlock(/^Command 3/);
  expect(sync).toHaveTextContent("pypi.org");
  expect(sync).toHaveTextContent("--locked");
  expect(sync).toHaveTextContent("--python 3.13");
  const run = await commandBlock(/^Command 4/);
  for (const part of ["--offline", "--model", "--image", "--phrase", "--threshold 0.5", "clipseg_segment.py"]) expect(run).toHaveTextContent(part);
  expect(run).toHaveTextContent("connects to nothing");
});

it("shows what the script prints for the example picture and cites the measurement", async () => {
  mount();
  const output = await screen.findByRole("region", { name: "What it prints" });
  expect(output.querySelector("pre")?.textContent).toBe(expectedTable);
  expect(output).toHaveTextContent("Measured on the owner’s Mac on 21 December 2026");
  expect(output).toHaveTextContent("runtime/hub_models/measurement.json");
  expect(output).toHaveTextContent("the same table as the lab’s run, value for value");
  expect(within(output).getByRole("link", { name: /step 3/i })).toHaveAttribute("href", "/hub-model/run");
});

it("opening the step reads only the lesson's status", async () => {
  const net = mount();
  await screen.findByRole("region", { name: "What it prints" });
  expect(requested(net).filter((call) => call.includes("/api/") && call !== "GET /api/system")).toEqual(["GET /api/hub-lesson"]);
});

it("says when CLIPSeg or the picture is not on this computer yet, and where step 1 puts them", async () => {
  mount({ ...READY, model_files: "absent", picture: "absent" });
  const needs = await screen.findByRole("region", { name: "What the commands need" });
  expect(needs).toHaveTextContent("CLIPSeg is not downloaded yet");
  expect(needs).toHaveTextContent("The example picture is not fetched yet");
  expect(needs).toHaveTextContent(PATHS.model_folder);
  expect(within(needs).getAllByRole("link", { name: /step 1/i })[0]).toHaveAttribute("href", "/hub-model/card");
});

it("on a computer without sandbox-exec says the commands still run there, though step 3 cannot", async () => {
  mount({ ...READY, sandbox: false }, { "/api/system": { body: { operating_system: "Linux", container: false } } });
  const note = await screen.findByRole("note", { name: "On this computer" });
  expect(note).toHaveTextContent("Step 3 cannot run CLIPSeg here");
  expect(note).toHaveTextContent("These commands can");
  expect(note).toHaveTextContent("measured only on the owner’s Mac");
});

it("in the lab's Docker container says the commands cannot run inside it, and leaves the placeholders", async () => {
  mount({ ...READY, sandbox: false, downloads_off: true, model_files: "absent", picture: "absent",
    paths: { lab_folder: "/app", model_folder: "/data/hub-models/clipseg-rd64-refined-999e0328", example_picture: "/data/hub-models/examples/coco-000000039769.jpg" } },
  { "/api/system": { body: { operating_system: "Linux", container: true } } });
  const note = await screen.findByRole("note", { name: "On this computer" });
  expect(note).toHaveTextContent("cannot run inside the lab’s Docker container");
  const run = await commandBlock(/^Command 4/);
  expect(run.querySelector("pre")?.textContent).toBe(reproduce.commands[2]);
  expect(screen.queryByText(/\/data\/hub-models/)).toBeNull();
});

it("does not fill a path the command's double quotes cannot hold", async () => {
  mount({ ...READY, paths: { ...PATHS, model_folder: "/Users/some\"one/$HOME/clipseg" } });
  const run = await commandBlock(/^Command 4/);
  expect(run.querySelector("pre")?.textContent).toBe(reproduce.commands[2]!.replace("{image}", PATHS.example_picture));
  expect(run).toHaveTextContent("has a character the command’s double quotes do not protect");
});
