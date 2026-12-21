import { act, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { beforeEach, expect, it } from "vitest";
import { fakeEventSource, fakeFetch, type Routes as Replies } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { HubLesson } from "./HubLesson";
import { lessonStatus } from "./statusFixture";

beforeEach(() => {
  fakeEventSource();
});

function mount(path = "/hub-model", routes: Replies = {}) {
  const net = fakeFetch({ "/api/hub-lesson": { body: lessonStatus() }, ...routes });
  renderWithApp(<Routes><Route path="/hub-model/*" element={<HubLesson />} /></Routes>, { path });
  return net;
}

const requested = (net: ReturnType<typeof fakeFetch>) => net.mock.calls.map(([input, init]) =>
  `${(init?.method ?? "GET").toUpperCase()} ${String(input).replace(/^https?:\/\/[^/]+/, "")}`);

it("says what the page is for, and that it runs CLIPSeg because SAM 3 cannot run here, before the step list", async () => {
  mount();
  expect(await screen.findByRole("heading", { level: 1, name: "Use a model from the Hub" })).toBeInTheDocument();
  const purpose = screen.getByText(/^You found a model on the/);
  const swap = screen.getByText(/^The model you may have been looking at, SAM 3, needs approval from Meta/);
  expect(swap).toHaveTextContent("so the lab cannot run it. This page runs CLIPSeg, a smaller open model that also takes a picture and a phrase, and explains SAM 3’s code beside it without running it.");
  const steps = screen.getByRole("navigation", { name: "Steps of this lesson" });
  expect(purpose.compareDocumentPosition(steps) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(swap.compareDocumentPosition(steps) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(await screen.findByRole("figure", { name: "The five steps of this page" })).toBeInTheDocument();
  const path = screen.getByRole("figure", { name: /One example’s path through the library’s example code/ });
  expect(path).toHaveTextContent("line 1262");
  expect(path).toHaveTextContent("torch.Size([3, 352, 352])");
  expect(screen.getByRole("link", { name: "Start with step 1: Read the card" })).toHaveAttribute("href", "/hub-model/card");
});

it("lists the five steps as links, none current on the first screen", async () => {
  mount();
  const steps = await screen.findByRole("navigation", { name: "Steps of this lesson" });
  const links = within(steps).getAllByRole("link");
  expect(links.map((link) => link.getAttribute("href"))).toEqual(
    ["/hub-model/card", "/hub-model/code", "/hub-model/run", "/hub-model/yourself", "/hub-model/kinds"]);
  expect(links.filter((link) => link.hasAttribute("aria-current"))).toEqual([]);
  expect(within(steps).getByRole("button", { name: "The 5 steps" })).toHaveAttribute("aria-expanded", "false");
});

it("marks the open step, names it on the folded button, and moves between steps with the arrow keys", async () => {
  const user = userEvent.setup();
  mount("/hub-model/code");
  const steps = await screen.findByRole("navigation", { name: "Steps of this lesson" });
  const code = within(steps).getByRole("link", { name: "Read the code" });
  expect(code).toHaveAttribute("aria-current", "page");
  expect(code).toHaveAccessibleDescription("The example Python, one line at a time.");
  const toggle = within(steps).getByRole("button", { name: "Step 2 of 5: Read the code" });
  await user.click(toggle);
  expect(toggle).toHaveAttribute("aria-expanded", "true");
  code.focus();
  await user.keyboard("{ArrowDown}");
  const run = within(steps).getByRole("link", { name: "Run it here" });
  expect(run).toHaveFocus();
  expect(run).toHaveAttribute("aria-current", "page");
  expect(within(steps).getByRole("button", { name: "Step 3 of 5: Run it here" })).toBeInTheDocument();
  await user.keyboard("{End}");
  expect(within(steps).getByRole("link", { name: "Other kinds of model" })).toHaveAttribute("aria-current", "page");
  await user.keyboard("{Home}");
  expect(within(steps).getByRole("link", { name: "Read the card" })).toHaveFocus();
  expect(await screen.findByRole("heading", { level: 2, name: "Read the card" })).toBeInTheDocument();
});

it("moves focus to the step's title when a step is chosen from the list", async () => {
  const user = userEvent.setup();
  mount();
  const steps = await screen.findByRole("navigation", { name: "Steps of this lesson" });
  await user.click(within(steps).getByRole("link", { name: "Other kinds of model" }));
  expect(await screen.findByRole("heading", { level: 2, name: "Other kinds of model" })).toHaveFocus();
  expect(screen.getByText("Step 5 of 5")).toBeInTheDocument();
  await user.click(screen.getByRole("link", { name: "Previous: Run it yourself" }));
  expect(await screen.findByRole("heading", { level: 2, name: "Run it yourself" })).toHaveFocus();
});

it("shows the loading state while it reads the lesson's status", async () => {
  mount("/hub-model/card", { "/api/hub-lesson": () => new Promise(() => undefined) });
  expect(await screen.findByText("Reading what the lab recorded about the two models…")).toBeInTheDocument();
});

it("shows the error state with a retry when the status cannot be read", async () => {
  mount("/hub-model/card", { "/api/hub-lesson": { status: 500, body: { error: { code: "broken", message: "The lesson's manifest is unreadable.", hint: "Restart the lab." } } } });
  expect(await screen.findByText("The lesson's manifest is unreadable.")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Try again" })).toBeInTheDocument();
});

it("says a step that does not exist is not one", async () => {
  mount("/hub-model/nowhere");
  expect(await screen.findByRole("heading", { name: "There is no such step" })).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Open the first screen" })).toHaveAttribute("href", "/hub-model");
});

it.each(["card", "code", "run", "yourself", "kinds"])("step %s is built: none says it is not", async (step) => {
  mount(`/hub-model/${step}`, { "/api/system": { body: { operating_system: "Darwin", container: false } } });
  expect((await screen.findAllByRole("heading", { level: 2 }))[0]).toBeInTheDocument();
  expect(screen.queryByText(/not built/i)).toBeNull();
});

it.each(["/hub-model", "/hub-model/card", "/hub-model/code", "/hub-model/run", "/hub-model/yourself", "/hub-model/kinds"])(
  "opening %s asks the lab only for the lesson's status", async (path) => {
    const net = mount(path);
    expect(await screen.findByRole("navigation", { name: "Steps of this lesson" })).toBeInTheDocument();
    await act(async () => { await new Promise((resolve) => setTimeout(resolve, 20)); });
    expect(requested(net)).toEqual(["GET /api/hub-lesson"]);
  });
