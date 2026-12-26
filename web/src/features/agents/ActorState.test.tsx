/**
 * The agent's folder, mailbox and timers, drawn from actorFixture.json: states the lab's
 * server code returned for real child processes against the tests' scripted fake Ollama
 * (not a real model's output; the fixture's `about` says so).
 */
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import type { ActorView } from "./actorApi";
import { MailboxTable, span, TimersTable } from "./ActorMailbox";
import { ActorState, KEEPS_NOTHING, ProcessLine } from "./ActorState";
import fixture from "./actorFixture.json";

const view = (key: keyof typeof fixture) => fixture[key] as unknown as ActorView;
const base = "/api/agents/actors/greenhouse-keeper";

describe("the process line", () => {
  it("says no process holds an asleep agent and the server keeps nothing but its files", () => {
    renderWithApp(<ActorState view={view("after_wake_1")} />);
    expect(screen.getByText("Held by a process: none.")).toBeVisible();
    expect(screen.getByText(/no process exists for it, and the lab’s server holds nothing of it beyond its files/)).toBeVisible();
    expect(screen.getByText(KEEPS_NOTHING)).toBeVisible();
  });

  it("names the process of an awake agent and how long it has been awake, from the server's own clock", () => {
    const awake = view("awake");
    renderWithApp(<ProcessLine view={awake} />);
    // held.started_at 10:42:41.299, now 10:42:41.613: 0.3 s.
    expect(screen.getByText("Held by a process: process 46643, awake for 0.3 s")).toBeVisible();
  });

  it("says another process holds a locked agent, and names it", () => {
    renderWithApp(<ProcessLine view={{ ...view("after_wake_1"), state: "locked", lock: { held_by_other_process: true, pid: 4242 } }} />);
    expect(screen.getByText(/Held by another process \(process 4242\)\./)).toBeVisible();
  });
});

describe("the files", () => {
  it("lists every file with its bytes and the start of its SHA-256, and says which are not written yet", () => {
    const after = view("after_wake_1");
    renderWithApp(<ActorState view={after} />);
    const table = screen.getByRole("table", { name: /The agent’s files on disk/ });
    const memory = within(table).getByRole("row", { name: /memory\.json/ });
    expect(within(memory).getByText("127")).toBeVisible();
    expect(within(memory).getByText(after.files.find(f => f.name === "memory.json")!.sha256!.slice(0, 12))).toBeVisible();
    expect(within(within(table).getByRole("row", { name: /board\.txt/ })).getByText("Not written yet")).toBeVisible();
    expect(screen.getByRole("table", { name: /\(2\.0 kB in all\)/ })).toBeVisible();
  });

  it("reads a file from disk on request, says how, and gives focus back when it is hidden", async () => {
    const calls = fakeFetch({ [`${base}/files/memory.json`]: { text: fixture.files["memory.json"] } });
    renderWithApp(<ActorState view={view("after_wake_1")} />);
    const show = screen.getByRole("button", { name: "Show the content of memory.json" });
    fireEvent.click(show);
    const heading = await screen.findByRole("heading", { name: "memory.json, read from disk" });
    expect(heading).toHaveFocus();
    expect(await screen.findByText(/tomatoes planted 26 December/)).toBeVisible();
    expect(screen.getByText(`GET ${base}/files/memory.json`)).toBeVisible();
    expect(calls.mock.calls.every(([, init]) => (init?.method ?? "GET") === "GET")).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "Hide the file" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Show the content of memory.json" })).toHaveFocus());
  });

  it("shows the server's error when a file cannot be read", async () => {
    fakeFetch({ [`${base}/files/memory.json`]: { status: 409, body: { error: { code: "actor_file",
      message: "This file is a link or not a plain file, so the lab does not read it.", hint: null } } } });
    renderWithApp(<ActorState view={view("after_wake_1")} />);
    fireEvent.click(screen.getByRole("button", { name: "Show the content of memory.json" }));
    expect(await screen.findByText("This file is a link or not a plain file, so the lab does not read it.")).toBeVisible();
  });

  it("names a damaged file and says a wake is refused", () => {
    const after = view("after_wake_1");
    const damaged = { ...after, state: "damaged" as const, damaged: ["memory.json"],
      files: after.files.map(f => f.name === "memory.json" ? { ...f, damaged: true } : f) };
    renderWithApp(<ActorState view={damaged} />);
    expect(screen.getByText(/^Damaged: memory\.json\./)).toBeVisible();
    expect(screen.getByText(/a wake is refused before any call/)).toBeVisible();
    expect(screen.getByRole("row", { name: /memory\.json \(damaged\)/ })).toBeVisible();
  });

  it("lists the unfinished turn's journal beside the files after a crash", () => {
    renderWithApp(<ActorState view={view("crashed")} />);
    expect(screen.getByRole("row", { name: /journal\.json \(the unfinished turn’s journal\)/ })).toBeVisible();
  });
});

describe("the mailbox and the timers", () => {
  it("shows each message's state, and a failed message's reason", () => {
    const crashed = view("crashed");
    const failed = { ...crashed, mailbox: [...crashed.mailbox, { ...crashed.mailbox[0]!, id: "000003", status: "failed" as const, turn: 3,
      detail: "The agent was allowed 6 model calls for this message and used them all." }] };
    renderWithApp(<MailboxTable view={failed} />);
    expect(screen.getByText("Handled in turn 1")).toBeVisible();
    expect(screen.getByText("Unfinished: turn 2, attempt 1 did not finish")).toBeVisible();
    expect(screen.getByText("Failed in turn 3: The agent was allowed 6 model calls for this message and used them all.")).toBeVisible();
  });

  it("says when the mailbox is empty", () => {
    renderWithApp(<MailboxTable view={view("created")} />);
    expect(screen.getByText("The mailbox is empty")).toBeVisible();
  });

  it("shows a timer waiting, due and delivered, with how late it was delivered", () => {
    const { unmount } = renderWithApp(<TimersTable view={view("after_wake_1")} />);
    expect(screen.getByText(/^Waiting: due in 2\.0 min$/)).toBeVisible();
    unmount();
    renderWithApp(<TimersTable view={view("timer_due")} />);
    expect(screen.getByText(/^Due for 0\.5 s: waiting for you to deliver it$/)).toBeVisible();
    renderWithApp(<TimersTable view={view("carried_on")} />);
    expect(screen.getByText(/0\.5 s after it was due \(measured\), as message 000002$/)).toBeVisible();
  });

  it("says when no timer is set", () => {
    renderWithApp(<TimersTable view={view("created")} />);
    expect(screen.getByText("No timers set")).toBeVisible();
  });

  it("writes spans of time as a person reads them", () => {
    expect(span(0.524)).toBe("0.5 s");
    expect(span(45)).toBe("45 s");
    expect(span(119.898)).toBe("2.0 min");
    expect(span(7200)).toBe("2.0 h");
  });
});
