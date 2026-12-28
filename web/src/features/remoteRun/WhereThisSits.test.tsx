import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it } from "vitest";
import { fakeFetch, type Routes as Replies } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import type { RemoteRunJourney } from "./api";
import fresh from "./fixtures/journey-fresh.json";
import { WhereThisSits } from "./WhereThisSits";

// The route's whole reply on a fresh lab (server/tests/test_remote_run_journey.py checks it).
const journey = fresh as unknown as RemoteRunJourney;
const PATH = "/api/remote-run/journey";

function mount(routes: Replies = {}) {
  const net = fakeFetch({ [PATH]: { body: journey }, ...routes });
  renderWithApp(<WhereThisSits />);
  return net;
}

it("says who does this, what stays fixed and what moves, and what has not been run on the Mac it was built on", async () => {
  mount();
  const section = screen.getByRole("region", { name: "Where this sits" });
  expect(section).toHaveTextContent("What stays fixed is the base: Mistral 7B Instruct v0.2");
  expect(section).toHaveTextContent("What moves is the adapter alone: two files, about 6.8 MB worked out from the base's shapes (not measured)");
  expect(section).toHaveTextContent("no Mistral adapter had been trained on the Mac the lesson was built on");
  expect(section).toHaveTextContent("the deploy and the comparison only against the lab's stand-in for Cloudflare");
  expect(within(section).getByRole("link", { name: "Read the guide to running an adapter elsewhere" }))
    .toHaveAttribute("href", "/guides/run-an-adapter-elsewhere");
  const group = await screen.findByRole("group", { name: /From training here to running there/ });
  // Drawn as this lab's record: no "Nothing has run yet" over boxes whose state is the record.
  expect(section).not.toHaveTextContent("Nothing has run yet");
  expect(within(group).getAllByRole("button")[1]).toHaveAccessibleName(/Train the adapter\. Not reached\./);
});

it("shows a loading state while this lab's records are read", async () => {
  mount({ [PATH]: () => new Promise(() => undefined) });
  expect(await screen.findByText("Reading this lab's records…")).toBeInTheDocument();
});

it("shows the server's error with a retry", async () => {
  const user = userEvent.setup();
  const net = mount({ [PATH]: { status: 500, body: { error: { code: "boom", message: "The records could not be read.", hint: null } } } });
  expect(await screen.findByText("The records could not be read.")).toBeInTheDocument();
  const calls = net.mock.calls.length;
  await user.click(screen.getByRole("button", { name: "Try again" }));
  await waitFor(() => expect(net.mock.calls.length).toBeGreaterThan(calls));
});

it("shows an empty state when the server lists no steps", async () => {
  mount({ [PATH]: { body: { ...journey, steps: [], edges: [] } } });
  expect(await screen.findByText("No steps to show")).toBeInTheDocument();
});

it("gives each step, by keyboard, what the code does and what this lab's records hold", async () => {
  const user = userEvent.setup();
  mount({ [PATH]: { body: { ...journey, steps: journey.steps.map(step => step.id === "upload"
    ? { ...step, record: "stand_in_only", note: "Only 2 deploys answered by the lab's stand-in for Cloudflare; nothing was sent to Cloudflare." }
    : step) } } });
  const group = await screen.findByRole("group", { name: /From training here to running there/ });
  const boxes = within(group).getAllByRole("button");
  expect(boxes).toHaveLength(6);
  expect(boxes[4]).toHaveAccessibleName(/Send to Cloudflare/);
  expect(boxes[4]).toHaveAccessibleName(/Not reached\..*stand-in only/);
  boxes[0]!.focus();
  for (let i = 0; i < 4; i++) await user.keyboard("{ArrowRight}");
  expect(boxes[4]).toHaveFocus();
  await user.keyboard("{Enter}");
  const detail = screen.getByRole("region", { name: "Details of Send to Cloudflare" });
  expect(detail).toHaveTextContent("Runs on: Cloudflare.");
  expect(detail).toHaveTextContent("Sends the deploy plan you were shown, and nothing else");
  expect(detail).toHaveTextContent("This lab's records: Only 2 deploys answered by the lab's stand-in for Cloudflare; nothing was sent to Cloudflare.");
});
