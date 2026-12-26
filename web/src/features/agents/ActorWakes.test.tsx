/**
 * The measurements panel drawn from actorFixture.json (real child processes against the
 * tests' scripted fake Ollama, not a real model's output). The figures expected here were
 * worked out by hand from the fixture's wakes.json.
 */
import { fireEvent, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { renderWithApp } from "../../test/render";
import type { ActorView } from "./actorApi";
import { ActorWakes, KILLED } from "./ActorWakes";
import fixture from "./actorFixture.json";

const view = (key: keyof typeof fixture) => fixture[key] as unknown as ActorView;
/** The row of wake n, found by its header cell ("1 (process 43488)"). */
const wakeRow = (n: number) => screen.getAllByRole("row").find(r => r.querySelector("th")?.textContent?.startsWith(`${n} (process`))!;

describe("the measurements of each wake", () => {
  it("says there are no wakes yet", () => {
    renderWithApp(<ActorWakes view={view("created")} />);
    expect(screen.getByText("No wakes yet")).toBeVisible();
  });

  it("labels every figure measured, worked out, reported by Ollama, or counted", () => {
    renderWithApp(<ActorWakes view={view("carried_on")} />);
    const table = screen.getByRole("table", { name: "Each wake: one process’s life, from start to exit" });
    const headers = within(table).getAllByRole("columnheader").map(h => h.textContent);
    expect(headers.slice(3)).toEqual(["Cold start (measured)", "Time to wake (measured)", "Awake (worked out)", "Processor time (measured)",
      "Processor ÷ wall time (worked out)", "Peak memory (measured)", "State at start (measured)", "Model calls sent, replayed (counted)"]);
    const totals = screen.getByRole("heading", { name: "Totals over the agent’s life" }).nextElementSibling!;
    for (const term of within(totals as HTMLElement).getAllByRole("term")) expect(term.textContent).toMatch(/\((measured|worked out|reported by Ollama|counted)\)|^Wakes$/);
  });

  it("shows wake 1's measurements as the fixture recorded them", () => {
    renderWithApp(<ActorWakes view={view("carried_on")} />);
    const row = wakeRow(1);
    expect(within(row).getByText("Wake the agent (or Wake to carry on)")).toBeVisible();
    expect(within(row).getByText("284.6 ms")).toBeVisible();
    expect(within(row).getByText("8.2 ms")).toBeVisible();
    expect(within(row).getByText("first request sent")).toBeVisible();
    expect(within(row).getByText("0.467 s")).toBeVisible();
    expect(within(row).getByText("0.271 s")).toBeVisible();
    // 0.271 s of 465.5 ms: 58%. 59,899,904 bytes is 57.1 MiB. 644 bytes at the start; 2 sent, 0 replayed.
    expect(within(row).getByText("58%")).toBeVisible();
    expect(within(row).getByText("57.1 MiB")).toBeVisible();
    expect(within(row).getByText("644 bytes")).toBeVisible();
    expect(within(row).getByText("2, 0")).toBeVisible();
  });

  it("says what is not known of the killed wake, and names its signal and the crash point chosen, not that it died there", () => {
    renderWithApp(<ActorWakes view={view("carried_on")} />);
    const row = wakeRow(2);
    expect(within(row).getByText("Ended by signal 9 (SIGKILL). You chose the crash point “After the line is written, before the journal records it”")).toBeVisible();
    expect(within(row).getAllByText(KILLED).length).toBeGreaterThanOrEqual(4);
    expect(within(row).getByText("0.275 s")).toBeVisible();
  });

  it("shows the resumed wake's first request replayed from the journal", () => {
    renderWithApp(<ActorWakes view={view("carried_on")} />);
    const row = wakeRow(3);
    expect(within(row).getByText("first request replayed from the journal")).toBeVisible();
    expect(within(row).getByText("1, 3")).toBeVisible();
  });

  it("names a stop's signal", () => {
    renderWithApp(<ActorWakes view={view("stopped")} />);
    expect(screen.getByText(/^Stopped: ended by signal 15 \(SIGTERM\) after a stop from the lab/)).toBeVisible();
  });
});

describe("the totals", () => {
  it("shows the server's totals of awake and asleep, and the duration worked out as the pricing page's examples do", () => {
    renderWithApp(<ActorWakes view={view("carried_on")} />);
    const totals = screen.getByRole("heading", { name: "Totals over the agent’s life" }).nextElementSibling as HTMLElement;
    const value = (name: RegExp) => within(totals).getByText(name).nextElementSibling?.textContent;
    expect(value(/^Awake/)).toBe("1.044 s");
    expect(value(/^Asleep/)).toBe("120.555 s");
    expect(value(/^Processor time, 2 of 3 wakes/)).toBe("0.513 s");
    // 0.5125 s over 465.5 + 301.0 ms = 66.86%.
    expect(value(/^Processor ÷ wall time, those wakes/)).toBe("67%");
    expect(value(/^Model calls sent/)).toBe("6");
    expect(value(/^Replayed from a journal/)).toBe("3");
    expect(value(/^Tokens read, written/)).toBe("600, 60");
    // The pricing page's examples: seconds * 128 MB / 1 GB, so 1.044 s × 0.128 = 0.133632 GB-s. Labelled worked out, with no price.
    expect(document.querySelector(".ag-actor-gbs")?.textContent).toMatch(/1\.044 s awake × 128 MB \/ 1 GB = 0\.134 GB-s, beside 0\.513 s of processor time/);
    expect(screen.getByText(/Duration as Cloudflare’s Durable Objects pricing page counts it/).textContent).toMatch(/worked out/);
    const basis = screen.getByText(/Worked out the way the/);
    expect(basis.textContent).toContain("“1,000,000 seconds * 128 MB / 1 GB = 128,000 GB-s.”");
    expect(basis.textContent).toMatch(/counts 128 MB as 0\.128 GB/);
    expect(basis.textContent).toMatch(/128 MB is the memory the page says each object is billed for, whatever it\s+uses/);
    expect(basis.textContent).toMatch(/It is not a bill and has no price/);
    expect(document.body.textContent).not.toMatch(/[$£€]|USD|per million/);
  });

  it("draws awake against asleep and gives the same intervals as a table", () => {
    renderWithApp(<ActorWakes view={view("carried_on")} />);
    expect(screen.getByRole("img", { name: "Awake 0.86% of the time, asleep 99.1%." })).toBeInTheDocument();
    fireEvent.click(screen.getByText("The same intervals as a table"));
    const rows = within(screen.getByRole("table", { name: /Each interval since the agent was made/ })).getAllByRole("row").slice(1);
    expect(rows.map(r => r.querySelector("th")?.textContent)).toEqual(["Asleep: no process", "Awake: wake 1", "Asleep: no process", "Awake: wake 2",
      "Asleep: no process", "Awake: wake 3", "Asleep: no process"]);
  });

  it("says a wake with no recorded end is left out of both", () => {
    const crashed = view("crashed");
    renderWithApp(<ActorWakes view={{ ...crashed, wakes: crashed.wakes.map(w => w.n === 2 ? { ...w, ended_at: null, outcome: "ended_with_lab" as const } : w),
      totals: { ...crashed.totals, end_unknown: 1, awake_s: 0.467, unknown_s: 0.286, asleep_s: 120.522 } }} />);
    expect(screen.getByText(/One wake has no recorded end/)).toBeVisible();
    const totals = screen.getByRole("heading", { name: "Totals over the agent’s life" }).nextElementSibling as HTMLElement;
    const value = (name: RegExp) => within(totals).getByText(name).nextElementSibling?.textContent;
    expect(value(/^Asleep/)).toBe("120.522 s");
    expect(value(/^Not known: a wake with no recorded end/)).toBe("0.286 s");
    expect(screen.getByText("Ended when the lab stopped: when its process ended is not known")).toBeVisible();
  });
});
