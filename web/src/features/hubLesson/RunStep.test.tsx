import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { eventSources, fakeEventSource, fakeFetch, type Routes as Replies } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import { renderWithApp } from "../../test/render";
import { readFileSync } from "node:fs";
import recordedMapsUrl from "./fixtures/recorded-example-maps.f32?url";
import standIn from "./fixtures/standInRun.json";
import { deadlineNote, runExpectations } from "./measured";
import { HubLesson } from "./HubLesson";
import { GRID, statisticsAt } from "./maskMaths";
import { lessonStatus } from "./statusFixture";
import type { HubLessonStatus, RunResult, RunSummary } from "../../api/types/hubLesson";

const SYSTEM = { operating_system: "Darwin", container: false };

let bitmaps: { width: number; height: number }[];
let bitmapCalls: unknown[][];

beforeEach(() => {
  fakeEventSource();
  bitmapCalls = [];
  bitmaps = [];
  vi.stubGlobal("createImageBitmap", vi.fn(async (...args: unknown[]) => {
    bitmapCalls.push(args);
    const size = bitmaps.shift() ?? { width: 64, height: 48 };
    return { ...size, close: vi.fn() };
  }));
});

afterEach(() => {
  localStorage.clear();
});

const ready: Partial<HubLessonStatus> = {
  model_files: "ready", picture: "ready", sandbox: true,
  environment: { present: true, absolute: true, python: "/lab/examples/hub_models/.venv/bin/python" },
};

/** Three phrases' scores: "a cat" 0.9 in rows 10 to 19, columns 20 to 39; the others 0.25 or 0.1. */
function scores(phrases = 3): Float32Array {
  const values = new Float32Array(phrases * GRID * GRID);
  for (let at = 0; at < GRID * GRID; at++) {
    const row = Math.floor(at / GRID);
    const col = at % GRID;
    values[at] = row >= 10 && row < 20 && col >= 20 && col < 40 ? 0.9 : 0.25;
    if (phrases > 1) values[GRID * GRID + at] = 0.25;
    if (phrases > 2) values[2 * GRID * GRID + at] = 0.1;
  }
  return values;
}

function base64(values: Float32Array): string {
  const bytes = new Uint8Array(values.buffer);
  let text = "";
  for (let index = 0; index < bytes.length; index += 0x8000) text += String.fromCharCode(...bytes.subarray(index, index + 0x8000));
  return btoa(text);
}

/** The stand-in's real reply (fixtures/standInRun.json), with these scores and changes. */
function result(changes: Partial<RunResult> = {}, values = scores()): RunResult {
  const run = structuredClone(standIn) as unknown as RunResult;
  return { ...run, maps: base64(values), ...changes };
}

const summary = (run: RunResult): RunSummary => ({ id: run.id, state: run.state, stage: run.stage, stages: run.stages, error: run.error });

function mount(status: Partial<HubLessonStatus> = {}, routes: Replies = {}) {
  const net = fakeFetch({ "/api/hub-lesson": { body: lessonStatus({ ...ready, ...status }) }, "/api/system": { body: SYSTEM }, ...routes });
  renderWithApp(<Routes><Route path="/hub-model/*" element={<HubLesson />} /></Routes>, { path: "/hub-model/run" });
  return net;
}

const calls = (net: ReturnType<typeof fakeFetch>) => net.mock.calls.map(([input, init]) =>
  `${(init?.method ?? "GET").toUpperCase()} ${String(input).replace(/^https?:\/\/[^/]+/, "")}`);

const pictureSection = () => screen.findByRole("region", { name: "Picture and phrases" });
const runButton = () => screen.findByRole("button", { name: "Run" });

function pngFile(bytes = 100, name = "garden.png"): File {
  const data = new Uint8Array(Math.max(bytes, 8));
  data.set([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  return new File([data], name, { type: "image/png" });
}

describe("before a run", () => {
  it("offers the example picture with its phrases, and reads nothing but the status", async () => {
    const net = mount();
    const section = await pictureSection();
    expect(within(section).getByRole("radio", { name: "The example picture" })).toBeChecked();
    expect(within(section).getByText(/Cats and remote controllers/)).toBeInTheDocument();
    expect(within(section).getByRole("link", { name: "CC BY-SA 2.0" })).toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: "Phrase 1" })).toHaveValue("a cat");
    expect(screen.getByRole("textbox", { name: "Phrase 2" })).toHaveValue("a remote");
    expect(screen.getByRole("textbox", { name: "Phrase 3" })).toHaveValue("a blanket");
    expect(screen.getByRole("textbox", { name: "Phrase 4" })).toHaveValue("");
    expect(await runButton()).toBeEnabled();
    expect(screen.getByText("No run yet")).toBeInTheDocument();
    expect(calls(net).filter((call) => call.includes("/api/hub-lesson"))).toEqual(["GET /api/hub-lesson"]);
    expectEveryControlExplained();
    await expectGlossaryAtFirstUseSoon();
  });

  it("says truthfully where the person's own picture goes, beside the chooser", async () => {
    mount();
    const section = await pictureSection();
    const note = within(section).getByRole("note", { name: "Where your picture goes" });
    expect(note).toHaveTextContent("Your picture stays on this computer.");
    expect(note).toHaveTextContent("Run sends it to the lab’s own server on this computer, which keeps it in this run’s job folder");
    expect(note).toHaveTextContent("cannot reach the network");
    expect(note).toHaveTextContent("including any location");
    expect(note).toHaveTextContent("Clear this run, the next run or Delete lab data removes it, and so does the lab, when it starts, once it is 24 hours old.");
  });

  it("empties the phrases for the person's own picture, with a hint", async () => {
    const user = userEvent.setup();
    mount();
    await user.click(within(await pictureSection()).getByRole("radio", { name: "Your own picture" }));
    expect(screen.getByRole("textbox", { name: "Phrase 1" })).toHaveValue("");
    expect(screen.getByText(/Write what to look for, one thing a box/)).toBeInTheDocument();
    expect(screen.getByLabelText("Choose a picture")).toHaveAttribute("accept", "image/png,image/jpeg");
    expect(screen.queryByRole("button", { name: "Run" })).toBeNull();
    expect(screen.getByText("Choose a picture to run.")).toBeInTheDocument();
  });

  it("draws a chosen picture from createImageBitmap on a canvas, turned by its EXIF orientation, with no blob address", async () => {
    const user = userEvent.setup();
    const objectUrl = vi.spyOn(URL, "createObjectURL");
    bitmaps = [{ width: 300, height: 500 }];
    mount();
    await user.click(within(await pictureSection()).getByRole("radio", { name: "Your own picture" }));
    const file = pngFile();
    await user.upload(screen.getByLabelText("Choose a picture"), file);
    expect(await screen.findByRole("img", { name: "Your picture, 300 × 500 pixels as the browser turned it, not sent yet" })).toBeInTheDocument();
    expect(bitmapCalls[0]).toEqual([file, { imageOrientation: "from-image" }]);
    expect(objectUrl).not.toHaveBeenCalled();
    expect(document.querySelector("img")).toBeNull();
  });

  it.each([
    ["a file that is not a PNG or JPEG", new File(["GIF89a......"], "a.gif", { type: "image/gif" }), "This file is not a PNG or JPEG picture."],
    ["a file over 10 MiB", pngFile(10 * 1024 * 1024 + 1, "big.png"), "This picture is larger than 10 MiB (10,485,761 bytes)."],
  ])("refuses %s before sending anything", async (_what, file, message) => {
    const user = userEvent.setup({ applyAccept: false });
    const net = mount();
    await user.click(within(await pictureSection()).getByRole("radio", { name: "Your own picture" }));
    await user.upload(screen.getByLabelText("Choose a picture"), file);
    expect(await screen.findByText(message)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Run" })).toBeNull();
    expect(calls(net).some((call) => call.startsWith("POST"))).toBe(false);
  });

  it("refuses a picture over 4,096 pixels a side once the browser has read its size", async () => {
    const user = userEvent.setup();
    bitmaps = [{ width: 4097, height: 10 }];
    mount();
    await user.click(within(await pictureSection()).getByRole("radio", { name: "Your own picture" }));
    await user.upload(screen.getByLabelText("Choose a picture"), pngFile());
    expect(await screen.findByText("This picture is 4,097 × 10 pixels; the lab takes at most 4,096 pixels a side and 16,777,216 pixels in all.")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Run" })).toBeNull();
  });

  it("says what a run took on the owner's Mac, from the measurement record, before Run", async () => {
    mount();
    const expectations = await screen.findByText(runExpectations());
    expect(expectations).toHaveTextContent(/^Measured on the owner’s Mac on 21 December 2026/);
    const run = await runButton();
    expect(expectations.compareDocumentPosition(run) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it("counts a phrase's length in characters, as the server does, not in UTF-16 units", async () => {
    const user = userEvent.setup();
    mount();
    const box = await screen.findByRole("textbox", { name: "Phrase 4" });
    expect(box).not.toHaveAttribute("maxLength");
    await user.click(box);
    // 60 emoji are 60 characters (120 UTF-16 units): all kept; a 61st is not.
    await user.paste("🐈".repeat(61));
    expect([...(box as HTMLInputElement).value]).toHaveLength(60);
    expect((box as HTMLInputElement).value).toBe("🐈".repeat(60));
    expect(screen.getByText(/60 of 60 characters/)).toBeInTheDocument();
  });

  it("asks for at least one phrase before running", async () => {
    const user = userEvent.setup();
    mount();
    await pictureSection();
    for (const name of ["Phrase 1", "Phrase 2", "Phrase 3"]) await user.clear(screen.getByRole("textbox", { name }));
    expect(screen.queryByRole("button", { name: "Run" })).toBeNull();
    expect(screen.getByText("Write at least one phrase to run.")).toBeInTheDocument();
  });
});

describe("what keeps the step from running", () => {
  it("says it is not available where the computer has no sandbox-exec", async () => {
    mount({ sandbox: false }, { "/api/system": { body: { operating_system: "Linux", container: false } } });
    const notice = await screen.findByText(/^This lab is running on Linux\. This step runs only on macOS/);
    expect(notice).toHaveTextContent("Step 4’s commands can run CLIPSeg from Terminal");
    expect(screen.getAllByText("Not available on this computer")).toHaveLength(1);
    expect(screen.queryByRole("button", { name: "Run" })).toBeNull();
    // Nothing installed or downloaded would let it run here, so the page does not ask for either.
    expect(screen.queryByText("The lesson’s environment is not installed")).toBeNull();
    expect(screen.queryByText("CLIPSeg is not downloaded yet")).toBeNull();
  });

  it("in the lab's Docker container does not say step 4's script runs here", async () => {
    mount({ sandbox: false, downloads_off: true }, { "/api/system": { body: { operating_system: "Linux", container: true } } });
    const notice = await screen.findByText(/This step runs only on macOS/);
    expect(notice).toHaveTextContent("Step 4 shows the commands to run on a Mac with Apple silicon or a Linux computer outside the container");
    expect(notice).not.toHaveTextContent("Step 4’s commands can run CLIPSeg from Terminal");
    // The container can neither install the environment nor download the files: no step that cannot be taken.
    expect(screen.queryByText("The lesson’s environment is not installed")).toBeNull();
    expect(screen.queryByText("CLIPSeg is not downloaded yet")).toBeNull();
  });

  it("gives the exact commands when the lesson's environment is not installed", async () => {
    mount({ environment: { present: false, absolute: true, python: "/lab/examples/hub_models/.venv/bin/python" } });
    const notice = (await screen.findByText("The lesson’s environment is not installed")).closest(".state")!;
    expect(notice).toHaveTextContent("cd examples/hub_models");
    expect(notice).toHaveTextContent("uv sync --locked --python 3.13");
    expect(notice).toHaveTextContent("MODELLAB_HUB_MODELS_PYTHON");
    expect(notice).toHaveTextContent("/lab/examples/hub_models/.venv/bin/python");
    expect(notice).toHaveTextContent("Then reload this page: Run appears here once the lab finds it");
    // The lock takes PyTorch from its own index only on Linux (examples/hub_models/pyproject.toml), as step 4 says.
    expect(notice).toHaveTextContent("from PyPI, and on Linux PyTorch from the PyTorch index");
    // A beginner who has never used Terminal is sent to the step that explains it and gives the commands to copy.
    expect(notice).toHaveTextContent("Step 4, Run it yourself, explains Terminal and gives these commands with a Copy button: its commands 1 to 3.");
    expect(within(notice as HTMLElement).getByRole("link", { name: "Step 4, Run it yourself" })).toHaveAttribute("href", "/hub-model/yourself");
    expect(screen.queryByRole("button", { name: "Run" })).toBeNull();
  });

  it("says a relative MODELLAB_HUB_MODELS_PYTHON is not a full path, not that nothing is installed", async () => {
    mount({ environment: { present: false, absolute: false, python: "examples/hub_models/.venv/bin/python" } });
    const notice = (await screen.findByText("MODELLAB_HUB_MODELS_PYTHON is not a full path")).closest(".state")!;
    expect(notice).toHaveTextContent("examples/hub_models/.venv/bin/python");
    expect(notice).toHaveTextContent("restart the lab");
    expect(screen.queryByText("The lesson’s environment is not installed")).toBeNull();
    expect(screen.queryByRole("button", { name: "Run" })).toBeNull();
  });

  it.each([
    ["absent", "CLIPSeg is not downloaded yet"],
    ["downloading", "CLIPSeg is still downloading"],
    ["verifying", "CLIPSeg is still downloading"],
    ["failed", "CLIPSeg’s download did not finish"],
    ["changed", "CLIPSeg’s files changed after they were checked"],
  ] as const)("links to step 1 when the model files are %s", async (state, title) => {
    mount({ model_files: state });
    const notice = (await screen.findByText(title)).closest(".state")!;
    expect(within(notice as HTMLElement).getByRole("link", { name: "Step 1, Read the card" })).toHaveAttribute("href", "/hub-model/card");
    expect(screen.queryByRole("button", { name: "Run" })).toBeNull();
  });

  it("links to step 1 when the example picture is not fetched", async () => {
    mount({ picture: "absent" });
    expect(await screen.findByText(/The example picture is not fetched yet/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Fetch it on step 1" })).toHaveAttribute("href", "/hub-model/card");
    expect(screen.queryByRole("button", { name: "Run" })).toBeNull();
  });
});

describe("running", () => {
  it("sends one POST with the picture as the body and the phrases only in its header", async () => {
    const user = userEvent.setup();
    let sent: RequestInit | undefined;
    const running = result({ state: "running", stage: "check_model_files", stages: [], reply: null, maps: null, finished_at: null });
    const net = mount({}, {
      "POST /api/hub-lesson/runs": (init) => { sent = init; return { body: summary(running) }; },
      "/api/hub-lesson/runs/latest": { body: running },
    });
    await user.click(within(await pictureSection()).getByRole("radio", { name: "Your own picture" }));
    const file = pngFile();
    await user.upload(screen.getByLabelText("Choose a picture"), file);
    await user.type(screen.getByRole("textbox", { name: "Phrase 1" }), "un chat");
    await user.type(screen.getByRole("textbox", { name: "Phrase 2" }), "café");
    await user.click(await runButton());
    await waitFor(() => expect(sent).toBeDefined());
    const posts = net.mock.calls.filter(([, init]) => init?.method === "POST");
    expect(posts).toHaveLength(1);
    expect(String(posts[0]![0])).toBe("/api/hub-lesson/runs");
    expect(sent!.body).toBe(file);
    const headers = new Headers(sent!.headers);
    expect(headers.get("Content-Type")).toBe("image/png");
    const request = headers.get("X-Hub-Lesson-Request")!;
    expect(/^[\x20-\x7e]*$/.test(request)).toBe(true);
    expect(JSON.parse(request)).toMatchObject({ phrases: ["un chat", "café"], picture: "own" });
    expect(JSON.parse(request).operation_id).toMatch(/^[0-9a-f-]{36}$/);
    expect(calls(net).join(" ")).not.toMatch(/chat|caf/);
    expect(JSON.stringify({ ...localStorage })).not.toMatch(/chat|caf/);
    expect(window.location.href).not.toMatch(/chat|caf/);
  });

  it("sends the example with no body", async () => {
    const user = userEvent.setup();
    let sent: RequestInit | undefined;
    const running = result({ state: "running", stages: [], reply: null, maps: null, picture: "example" });
    mount({}, {
      "POST /api/hub-lesson/runs": (init) => { sent = init; return { body: summary(running) }; },
      "/api/hub-lesson/runs/latest": { body: running },
    });
    await user.click(await runButton());
    await waitFor(() => expect(sent).toBeDefined());
    expect(sent!.body).toBeNull();
    expect(JSON.parse(new Headers(sent!.headers).get("X-Hub-Lesson-Request")!)).toMatchObject({ phrases: ["a cat", "a remote", "a blanket"], picture: "example" });
  });

  it("keeps focus on the button as Run becomes Stop, fills the stages from events, and stops", async () => {
    const user = userEvent.setup();
    let state: RunResult = result({ state: "running", stage: "check_model_files", stages: [], reply: null, maps: null, finished_at: null });
    let stopped = 0;
    mount({}, {
      "POST /api/hub-lesson/runs": () => ({ body: summary(state) }),
      "/api/hub-lesson/runs/latest": () => ({ body: state }),
      [`POST /api/hub-lesson/runs/${state.id}/stop`]: () => {
        stopped++;
        state = { ...state, state: "stopped", stage: null };
        return { body: summary(state) };
      },
    });
    const button = await runButton();
    button.focus();
    await user.keyboard("{Enter}");
    const stop = await screen.findByRole("button", { name: "Stop" });
    expect(stop).toBe(button);
    expect(stop).toHaveFocus();
    const stages = await screen.findByRole("list", { name: "Stages of this run" });
    act(() => {
      eventSources[0]!.open();
      eventSources[0]!.emit({ type: "hub_lesson.stage", run_id: state.id, stage: "check_model_files", seconds: 0.42 });
    });
    expect(await within(stages).findByText("0.42 s")).toBeInTheDocument();
    expect(within(stages).getByText("Check the model files").closest("li")).toHaveTextContent("Done");
    await user.keyboard("{Enter}");
    expect(await screen.findByRole("heading", { name: "Stopped" })).toBeInTheDocument();
    expect(stopped).toBe(1);
    expect(await screen.findByRole("button", { name: "Run" })).toHaveFocus();
  });

  it("says once, not on every line, that the model process's stages arrive with its reply", async () => {
    const run = result({ state: "running", stage: "running_model", stages: (standIn.stages as RunResult["stages"]).slice(0, 2), reply: null, maps: null, finished_at: null });
    mount({ latest_run: summary(run) }, { "/api/hub-lesson/runs/latest": { body: run } });
    const stages = await screen.findByRole("list", { name: "Stages of this run" });
    expect(within(stages).getAllByText("In the model process")).toHaveLength(5);
    expect(screen.getAllByText(/its reply/)).toHaveLength(1);
  });

  it("calls the phrases the library example's only while they are", async () => {
    const user = userEvent.setup();
    mount();
    expect(await screen.findByText(/^The library example’s three phrases\./)).toBeInTheDocument();
    await user.type(screen.getByRole("textbox", { name: "Phrase 1" }), "s");
    expect(screen.queryByText(/The library example’s three phrases/)).toBeNull();
  });

  it("announces progress politely", async () => {
    mount({ latest_run: summary(result({ state: "running" })) }, {
      "/api/hub-lesson/runs/latest": { body: result({ state: "running", stage: "start_process", stages: [{ name: "check_model_files", seconds: 0.5 }], reply: null, maps: null }) },
    });
    const live = await screen.findByTestId("run-announcer");
    expect(live).toHaveAttribute("aria-live", "polite");
    await waitFor(() => expect(live).toHaveTextContent("Running: check the model files done in 0.50 s."));
  });
});

describe("refusals, each with what to do", () => {
  const refused = (code: string, message: string, hint: string | null = "Do this.") =>
    ({ status: 409, body: { error: { code, message, hint } } });

  it.each([
    ["training_busy", "A training run is using the model slot.", "The model slot is busy"],
    ["training_busy", "Training runs are waiting for the model slot, and they go first.", "The model slot is busy"],
    ["training_busy", "Another model job is using the model slot.", "The model slot is busy"],
    ["training_busy", "The lab is stopping, so it starts no new model work.", "The model slot is busy"],
    ["model_slot_busy", "The model slot is held by another process.", "The model slot is busy"],
    ["hub_run_running", "A run of this lesson is already running.", "A run is already running"],
    ["hub_memory_low", "This computer has 1.2 GiB of memory available; a run needs at least 2 GiB.", "Too little free memory"],
    ["hub_picture_too_many_bytes", "The picture is larger than 10 MiB.", "The picture was refused"],
    ["hub_picture_too_large", "The picture is 5,000 by 5,000 pixels; the lab takes at most 4,096 pixels a side and 16,777,216 pixels in all.", "The picture was refused"],
    ["hub_picture_unreadable", "The picture is not a PNG or JPEG file the lab can read.", "The picture was refused"],
    ["hub_phrases_invalid", "Each phrase must be 1 to 60 characters of text.", "The phrases were refused"],
    ["hub_environment_missing", "The lesson's optional environment is not installed.", "The lesson’s environment is not installed"],
    ["hub_environment_relative", "MODELLAB_HUB_MODELS_PYTHON is set to 'bin/python', which is not a full path, so the lab cannot tell which Python it means.", "MODELLAB_HUB_MODELS_PYTHON is not a full path"],
    ["unsupported_platform", "Running the model needs macOS's sandbox-exec, which this computer does not have.", "Not available on this computer"],
    ["hub_run_teardown_unconfirmed", "The lab could not confirm that the model process ended, so it keeps the model slot held.", "The model slot is still held"],
    ["hub_run_slot_still_held", "The model process of the last run ended, but the lab could not confirm that the model slot was free, so it is holding the slot. Nothing is running.", "The model slot is still held"],
  ])("%s: %s", async (code, message, title) => {
    const user = userEvent.setup();
    mount({}, { "POST /api/hub-lesson/runs": refused(code, message) });
    await user.click(await runButton());
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(message);
    expect(alert).toHaveTextContent("Do this.");
    expect(screen.getByRole("heading", { name: title })).toBeInTheDocument();
    expect(await runButton()).toHaveFocus();
  });

  it.each(["hub_model_not_downloaded", "hub_model_downloading", "hub_model_files_changed", "hub_picture_not_downloaded", "hub_picture_changed"])(
    "%s links to step 1", async (code) => {
      const user = userEvent.setup();
      mount({}, { "POST /api/hub-lesson/runs": refused(code, "The files are not ready.") });
      await user.click(await runButton());
      expect(await screen.findByRole("alert")).toHaveTextContent("The files are not ready.");
      expect(screen.getByRole("link", { name: "Step 1, Read the card" })).toHaveAttribute("href", "/hub-model/card");
    });
});

describe("a run that ended without a result", () => {
  it.each([
    ["hub_picture_unreadable", "The model process could not read the picture as a PNG or JPEG.", "The picture could not be read"],
    ["hub_picture_too_large", "The picture is too large once decoded: at most 4,096 pixels a side and 16,777,216 pixels in all.", "The picture is too large"],
    ["hub_phrase_too_long", "A phrase is longer than CLIPSeg's 77 tokens.", "A phrase is too long"],
    ["hub_model_files_unreadable", "The model process could not load CLIPSeg's files.", "The model’s files could not be loaded"],
    ["hub_model_files_changed", "The model files changed after they were checked.", "The model’s files changed"],
    ["hub_run_deadline", "The run did not finish within its time limit, so the lab ended it.", "The run passed its time limit of 30 s"],
    ["hub_run_memory", "The model process used more memory than the lab allows it, so the lab ended it.", "The run passed its memory limit of 3.5 GiB"],
    ["hub_run_wrote_too_much", "The model process wrote more files than the lab allows it, so the lab ended it.", "The model process wrote too much"],
    ["hub_run_reply_too_large", "The model process sent a reply larger than the lab accepts, so the lab ended it.", "The model process’s reply was refused"],
    ["hub_run_bad_reply", "The model process ended without a reply the lab could read.", "The model process’s reply was refused"],
    ["hub_run_maps_invalid", "The model process did not leave a scores file of the expected size.", "The model process’s reply was refused"],
    ["hub_run_token_refused", "The model process refused to start because a Hugging Face token was in its environment.", "The model process refused to start"],
    ["hub_run_ended_itself", "The model process ended itself: its own time limit passed, or it lost track of the lab.", "The model process ended itself"],
    ["hub_run_crashed", "The model process ended with an error before it replied.", "The model process ended with an error"],
    ["hub_run_failed", "The run could not be completed.", "The run could not be completed"],
  ])("failed with %s", async (code, message, title) => {
    const run = result({ state: "failed", reply: null, maps: null, error: { code, message, hint: "What to do." } });
    mount({ latest_run: summary(run) }, { "/api/hub-lesson/runs/latest": { body: run } });
    expect(await screen.findByRole("heading", { name: title })).toBeInTheDocument();
    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent(message);
    expect(alert).toHaveTextContent("What to do.");
    expect(screen.getByRole("button", { name: "Clear this run" })).toBeInTheDocument();
  });

  it("says, after a deadline, that the first run after a download was the slowest on the owner's Mac", async () => {
    const run = result({ state: "failed", reply: null, maps: null,
      error: { code: "hub_run_deadline", message: "The run did not finish within its time limit, so the lab ended it.", hint: "Run again." } });
    mount({ latest_run: summary(run) }, { "/api/hub-lesson/runs/latest": { body: run } });
    expect(await screen.findByText(deadlineNote())).toBeInTheDocument();
  });

  it("says when the end of the model process was not confirmed, and offers no Clear", async () => {
    const run = result({ state: "teardown_unconfirmed", reply: null, maps: null, error: {
      code: "hub_run_teardown_unconfirmed", message: "The lab could not confirm that the model process ended, so it keeps the model slot held.",
      hint: "Restart the lab to free the slot. When it starts, the lab checks whether the model process has ended." } });
    mount({ latest_run: summary(run) }, { "/api/hub-lesson/runs/latest": { body: run } });
    expect(await screen.findByRole("heading", { name: "The model process may still be running" })).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("Restart the lab to free the slot. When it starts, the lab checks whether the model process has ended.");
    expect(screen.queryByRole("button", { name: "Clear this run" })).toBeNull();
  });

  it("says, before a restart, that the model process ended and the slot is held, and offers no Clear (lab-4dn)", async () => {
    const run = result({ state: "teardown_unconfirmed", reply: null, maps: null, error: {
      code: "hub_run_slot_still_held",
      message: "The model process ended, but the lab could not confirm that the model slot was free, so it is holding the slot. Nothing is running.",
      hint: "Restart the lab to free the slot." } });
    mount({ latest_run: summary(run) }, { "/api/hub-lesson/runs/latest": { body: run } });
    expect(await screen.findByRole("heading", { name: "The model slot is held until the lab restarts" })).toBeInTheDocument();
    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent("The model process ended, but the lab could not confirm that the model slot was free, so it is holding the slot. Nothing is running.");
    expect(alert).toHaveTextContent("Restart the lab to free the slot.");
    expect(screen.getByText("Until then, training and other jobs that need the model slot do not start.")).toBeInTheDocument();
    expect(screen.queryByText(/may still be running|beside it/)).toBeNull();
    expect(screen.queryByRole("button", { name: "Clear this run" })).toBeNull();
  });

  it("says, after a restart, that the slot was held although the model process ended, and offers Clear (lab-26g)", async () => {
    const run = result({ state: "failed", reply: null, maps: null, error: {
      code: "hub_run_slot_held",
      message: "The model process ended, but the lab could not confirm that the model slot was free, so it held the slot until it restarted. Nothing is running now.",
      hint: "Clear this run, or run again." } });
    mount({ latest_run: summary(run) }, { "/api/hub-lesson/runs/latest": { body: run } });
    expect(await screen.findByRole("heading", { name: "The model slot was held until the lab restarted" })).toBeInTheDocument();
    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent("The model process ended, but the lab could not confirm that the model slot was free, so it held the slot until it restarted. Nothing is running now.");
    expect(alert).toHaveTextContent("Clear this run, or run again.");
    expect(screen.queryByText(/may still be running/)).toBeNull();
    expect(screen.getByRole("button", { name: "Clear this run" })).toBeInTheDocument();
  });

  it("says an earlier run may still be ending", async () => {
    const run = result({ state: "teardown_unconfirmed", reply: null, maps: null, error: {
      code: "hub_run_still_ending", message: "An earlier Hub run may still be ending: its model process was not confirmed to have ended.",
      hint: "It ends itself within its time limit. Run again after that; if this stays, restart the computer." } });
    mount({ latest_run: summary(run) }, { "/api/hub-lesson/runs/latest": { body: run } });
    expect(await screen.findByRole("heading", { name: "An earlier run may still be ending" })).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("It ends itself within its time limit.");
  });

  it("says a run the lab stopped part-way is stopped, with no result kept", async () => {
    const run = result({ state: "stopped", reply: null, maps: null, error: { code: "hub_run_interrupted", message: "The lab stopped before this run finished.", hint: "Run again." } });
    mount({ latest_run: summary(run) }, { "/api/hub-lesson/runs/latest": { body: run } });
    expect(await screen.findByRole("heading", { name: "Stopped" })).toBeInTheDocument();
    expect(screen.getByText(/The lab stopped before this run finished./)).toBeInTheDocument();
  });

  it("does not say the model process's own stages were not reached when it ended without a reply", async () => {
    const run = result({ state: "failed", reply: null, maps: null, stages: (standIn.stages as RunResult["stages"]).slice(0, 2), error: {
      code: "hub_phrase_too_long", message: "A phrase is longer than CLIPSeg's 77 tokens.", hint: "Shorten the phrase, then run again." } });
    mount({ latest_run: summary(run) }, { "/api/hub-lesson/runs/latest": { body: run } });
    const stages = await screen.findByRole("list", { name: "Stages of this run" });
    // The processor did load before the tokens were counted; protocol 1 reports the child's stages only with its reply.
    expect(within(stages).getByText("Load the processor").closest("li")).toHaveTextContent("Not reported");
    expect(within(stages).queryByText("Not reached")).toBeNull();
  });

  it("shows an error, with Try again, when the run cannot be read", async () => {
    mount({ latest_run: summary(result()) }, { "/api/hub-lesson/runs/latest": { status: 500, body: { error: { code: "boom", message: "The run could not be read.", hint: null } } } });
    expect(await screen.findByText("The run could not be read.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Try again" })).toBeInTheDocument();
  });
});

describe("the result", () => {
  function mountResult(run = result(), extra: Replies = {}) {
    return mount({ latest_run: summary(run) }, {
      "/api/hub-lesson/runs/latest": { body: run },
      "/api/hub-lesson/runs/latest/picture": { text: "picture bytes", headers: { "Content-Type": "image/png" } },
      ...extra,
    });
  }

  it("redraws the latest run after a reload, its picture read back from the lab", async () => {
    const net = mountResult();
    expect(await screen.findByRole("heading", { name: "Result" })).toBeInTheDocument();
    await waitFor(() => expect(calls(net)).toContain("GET /api/hub-lesson/runs/latest/picture"));
    await waitFor(() => expect(bitmapCalls).toHaveLength(1));
    expect(bitmapCalls[0]![1]).toEqual({ imageOrientation: "from-image" });
    expect(screen.getByRole("textbox", { name: "Phrase 1" })).toHaveValue("a cat");
    expectEveryControlExplained();
  });

  it.each([
    ["scores of the wrong length", (run: RunResult) => ({ ...run, maps: base64(new Float32Array(10)) })],
    ["a reply naming fewer phrases than the run", (run: RunResult) => ({ ...run, reply: { ...run.reply!, phrases: 2 } })],
  ])("says the scores could not be read, and keeps the step, for %s", async (_, change) => {
    mountResult(change(result()));
    expect(await screen.findByText(/^The run’s scores could not be read:/)).toBeInTheDocument();
    expect(screen.getByRole("list", { name: "Stages of this run" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Clear this run" })).toBeInTheDocument();
    expect(screen.queryByRole("table")).toBeNull();
  });

  it("reopens a run on the person's own picture with its phrases, and asks for the picture again", async () => {
    mountResult(result({ picture: "own" }));
    expect(await screen.findByRole("heading", { name: "Result" })).toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole("radio", { name: "Your own picture" })).toBeChecked());
    expect(screen.getByRole("textbox", { name: "Phrase 1" })).toHaveValue("a cat");
    expect(screen.getByText("Choose the picture again to run on it: a reloaded page does not keep the file you chose. This run’s result is below.")).toBeInTheDocument();
    expect(screen.queryByText("Choose a picture to run.")).toBeNull();
  });

  it("keeps the phrases being written when a run is started in another tab", async () => {
    const user = userEvent.setup();
    let latest: RunResult | null = null;
    mount({}, {
      "/api/hub-lesson": () => ({ body: lessonStatus({ ...ready, latest_run: latest ? summary(latest) : null }) }),
      "/api/hub-lesson/runs/latest": () => latest ? { body: latest }
        : { status: 404, body: { error: { code: "hub_run_absent", message: "There is no run yet.", hint: null } } },
    });
    const first = await screen.findByRole("textbox", { name: "Phrase 1" });
    await user.clear(first);
    await user.type(first, "a dog");
    latest = result({ state: "running", stage: "running_model", reply: null, maps: null, finished_at: null });
    act(() => {
      eventSources[0]!.open();
      eventSources[0]!.emit({ type: "hub_lesson.run", run: summary(latest!) });
    });
    expect(await screen.findByRole("list", { name: "Stages of this run" })).toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: "Phrase 1" })).toHaveValue("a dog");
  });

  it("does not make the threshold's value a second live region beside the slider", async () => {
    mountResult();
    await screen.findByRole("slider", { name: "Threshold" });
    expect(screen.getByText("0.50", { selector: "output" })).toHaveAttribute("aria-live", "off");
  });

  it("sizes the picture from the model process's width and height, not the file's header", async () => {
    const run = result({ picture_width: 500, picture_height: 300 });
    run.reply = { ...run.reply!, image_width: 300, image_height: 500 };
    bitmaps = [{ width: 300, height: 500 }];
    mountResult(run);
    const picture = await screen.findByRole("group", { name: /^Your picture with each phrase’s mask/ });
    expect(picture.style.getPropertyValue("--hub-mask-width")).toBe("300");
    expect(picture.style.getPropertyValue("--hub-mask-height")).toBe("500");
    expect(screen.queryByText(/may not line up/)).toBeNull();
  });

  it("warns when the browser turned the picture differently from the model process", async () => {
    const run = result();
    run.reply = { ...run.reply!, image_width: 48, image_height: 64 };
    bitmaps = [{ width: 64, height: 48 }];
    mountResult(run);
    expect(await screen.findByText("The browser drew this picture at 64 × 48 pixels, but the model process read it at 48 × 64, so the squares may not line up with it.")).toBeInTheDocument();
  });

  it("names each phrase in a legend with its numbers, draws one layer each, and hides one on request", async () => {
    const user = userEvent.setup();
    mountResult();
    const legend = await screen.findByRole("list", { name: "The phrases, their colours and their masks" });
    const items = within(legend).getAllByRole("listitem");
    expect(items).toHaveLength(3);
    expect(items[0]).toHaveTextContent(/^Showa cat, blue: 200 of 123,904 squares \(0\.16%\) at or above 0\.50/);
    expect(items[2]).toHaveTextContent(/^Showa blanket, green: no square at or above 0\.50/);
    // Each phrase is named once in its line.
    expect(items[0]!.textContent!.match(/a cat/g)).toHaveLength(1);
    expect(document.querySelectorAll(".hub-mask__layer")).toHaveLength(3);
    const show = within(items[0]!).getByRole("checkbox", { name: "Show a cat" });
    expect(show).toBeChecked();
    await user.click(show);
    expect(document.querySelectorAll(".hub-mask__layer")[0]).toHaveAttribute("hidden");
    expect(items[0]).toHaveTextContent("Hidden");
  });

  it("puts every phrase's numbers in a table equal to the statistics, and the threshold changes them", async () => {
    mountResult();
    const table = await screen.findByRole("table", { name: /^Each phrase’s numbers at the threshold 0.50/ });
    const want = statisticsAt(scores(), 3, 0.5, 64, 48);
    const row = within(table).getByRole("rowheader", { name: "a cat" }).closest("tr")!;
    expect(row).toHaveTextContent(want[0]!.highest.toFixed(4));
    expect(row).toHaveTextContent(`(${want[0]!.highestRow}, ${want[0]!.highestCol})`);
    expect(row).toHaveTextContent(`(${want[0]!.highestX}, ${want[0]!.highestY})`);
    expect(row).toHaveTextContent(want[0]!.mean.toFixed(4));
    expect(row).toHaveTextContent("200");
    expect(row).toHaveTextContent(`(${want[0]!.box!.join(", ")})`);
    expect(row).toHaveTextContent("-1.500");
    expect(row).toHaveTextContent("-1.000");
    const slider = screen.getByRole("slider", { name: "Threshold" });
    expect(slider).toHaveAttribute("min", "0.05");
    expect(slider).toHaveAttribute("max", "0.95");
    expect(slider).toHaveAttribute("step", "0.05");
    // jsdom does not move a range input by key; the browser spec moves it by keyboard.
    fireEvent.change(slider, { target: { value: "0.3" } });
    expect(await screen.findByRole("table", { name: /^Each phrase’s numbers at the threshold 0.30/ })).toBeInTheDocument();
    expect(within(screen.getByRole("table")).getByRole("rowheader", { name: "a blanket" }).closest("tr")).toHaveTextContent("none");
    expect(screen.getByText("0.30", { selector: "output" })).toBeInTheDocument();
  });

  it("says what the colours and the scores mean, without calling a score a chance or a probability", async () => {
    mountResult();
    const about = await screen.findByRole("region", { name: "Result" });
    expect(about).toHaveTextContent("CLIPSeg gives a logit for each of 352 × 352 squares");
    expect(about).toHaveTextContent("The squares are coarse");
    expect(about).toHaveTextContent("each square covers 0.18 × 0.14 of your picture’s pixels");
    expect(about).toHaveTextContent("A score is the model’s output for that square");
    expect(about).toHaveTextContent("The library’s example stops before this step.");
    expect(about.textContent).not.toMatch(/chance|probabilit/i);
    await expectGlossaryAtFirstUseSoon();
  });

  it("lists the stages with their seconds and shapes, what was measured, and links to the code step's lines", async () => {
    const run = result();
    run.reply!.stages[3] = { ...run.reply!.stages[3]!, shapes: { logits: [3, 352, 352] }, dtypes: { logits: "float32" } };
    mountResult(run);
    const stages = await screen.findByRole("list", { name: "Stages of this run" });
    expect(within(stages).getByText("Prepare the inputs").closest("li")).toHaveTextContent("pixel_values float32 [3, 3, 352, 352]");
    expect(within(stages).getByText("Call the model").closest("li")).toHaveTextContent("logits float32 [3, 352, 352]");
    expect(screen.getByRole("link", { name: "See these shapes beside the example’s lines: step 2, Read the code" })).toHaveAttribute("href", "/hub-model/code");
    const measured = screen.getByRole("region", { name: "What was measured" });
    expect(measured).toHaveTextContent("20.0 MiB");
    expect(measured).toHaveTextContent("the highest of 8 samples taken every 125 ms; sampled, so a short peak can be missed");
    expect(measured).toHaveTextContent("cpu");
    expect(measured).toHaveTextContent("999e0328d9e10b484360c477313983f9afdd7050");
    expect(measured).toHaveTextContent("The lab ends a run after 30 s, or when its model process holds more than 3.5 GiB");
  });

  it("moves a cursor over the squares by keyboard and reads every phrase's score there", async () => {
    const user = userEvent.setup();
    mountResult();
    const picture = await screen.findByRole("group", { name: /^Your picture with each phrase’s mask/ });
    act(() => picture.focus());
    const readout = screen.getByTestId("mask-readout");
    expect(readout).toHaveAttribute("aria-live", "polite");
    await waitFor(() => expect(readout).toHaveTextContent("row 10, column 20: a cat 0.9000, a remote 0.2500, a blanket 0.1000"));
    await user.keyboard("{ArrowRight}");
    await waitFor(() => expect(readout).toHaveTextContent("row 10, column 21:"));
    await user.keyboard("{Shift>}{ArrowDown}{/Shift}");
    await waitFor(() => expect(readout).toHaveTextContent("row 26, column 21: a cat 0.2500"));
  });

  it("clears the run on request", async () => {
    const user = userEvent.setup();
    const run = result();
    let cleared = false;
    mountResult(run, {
      [`DELETE /api/hub-lesson/runs/${run.id}`]: () => { cleared = true; return { body: { id: run.id, cleared: true } }; },
      "/api/hub-lesson": () => ({ body: lessonStatus({ ...ready, latest_run: cleared ? null : summary(run) }) }),
      "/api/hub-lesson/runs/latest": () => cleared
        ? { status: 404, body: { error: { code: "hub_run_absent", message: "There is no run yet.", hint: "Run the model from step 3." } } }
        : { body: run },
    });
    await user.click(await screen.findByRole("button", { name: "Clear this run" }));
    await waitFor(() => expect(cleared).toBe(true));
    expect(await screen.findByText("No run yet")).toBeInTheDocument();
    // The button is gone with the run: the focus goes to the panel's heading, not the page's body.
    expect(screen.getByRole("heading", { name: "The run" })).toHaveFocus();
  });

  it("shows the example picture's attribution with the result", async () => {
    mountResult(result({ picture: "example" }));
    const about = await screen.findByRole("region", { name: "Result" });
    expect(about).toHaveTextContent("“Cats and remote controllers” by DocChewbacca");
  });
});

describe("the code step after a run", () => {
  it("shows the run's shapes beside the example's lines, with the run's time", async () => {
    const user = userEvent.setup();
    const run = result({ finished_at: Date.UTC(2026, 11, 21, 14, 2, 9) / 1000 });
    fakeFetch({ "/api/hub-lesson": { body: lessonStatus({ ...ready, latest_run: summary(run) }) }, "/api/hub-lesson/runs/latest": { body: run } });
    renderWithApp(<Routes><Route path="/hub-model/*" element={<HubLesson />} /></Routes>, { path: "/hub-model/code" });
    const list = await screen.findByRole("listbox");
    const line = within(list).getAllByRole("option").find((option) => option.textContent?.includes("inputs = processor("))!;
    await user.click(line);
    expect(await screen.findByText(/From your run at/)).toHaveTextContent("pixel_values float32 [3, 3, 352, 352]");
  });
});

describe("a recorded result, before any run of your own", () => {
  const recordedMaps = () => readFileSync("src/features/hubLesson/fixtures/recorded-example-maps.f32");

  it("is not loaded until asked for, then is drawn and labelled as recorded on the owner's Mac", async () => {
    const user = userEvent.setup();
    const net = mount({}, { [recordedMapsUrl]: () => new Response(recordedMaps()) });
    const disclosure = await screen.findByText("See a recorded result of the example picture");
    expect(calls(net).some((call) => call.includes(".f32"))).toBe(false);
    await user.click(disclosure);
    const recorded = await screen.findByRole("region", { name: "A recorded result of the example picture" });
    expect(recorded).toHaveTextContent("Recorded, not run now: measured on the owner’s Mac on 21 December 2026");
    const table = await within(recorded).findByRole("table");
    expect(table).toHaveTextContent("47,041");
    expect(within(recorded).queryByRole("button", { name: "Clear this run" })).toBeNull();
    expect(calls(net).filter((call) => call.includes(".f32"))).toEqual([`GET ${recordedMapsUrl}`]);
    expect(calls(net).some((call) => call.includes("/runs/latest/picture"))).toBe(false);
  });

  it("is not offered once there is a run", async () => {
    const run = result();
    mount({ latest_run: summary(run) }, { "/api/hub-lesson/runs/latest": { body: run }, "/api/hub-lesson/runs/latest/picture": { text: "x" } });
    await screen.findByRole("heading", { name: "Result" });
    expect(screen.queryByText("See a recorded result of the example picture")).toBeNull();
  });
});
